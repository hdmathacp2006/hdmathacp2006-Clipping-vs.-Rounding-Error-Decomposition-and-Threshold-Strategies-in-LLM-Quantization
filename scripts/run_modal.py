"""Modal cloud provisioning for A100-80GB Qwen3-1.7B stages (PyTorch-only)."""
from __future__ import annotations

import sys
from pathlib import Path, PurePosixPath

import modal

REMOTE_ROOT = PurePosixPath("/root/qwen-a3")
ROOT = Path(__file__).resolve().parents[1] if modal.is_local() else Path("/root/qwen-a3")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.checkpoint import prepare_assets
from src.config import Config
from src.io import read_json, verify_inventory
from src.runner import ExperimentRunner, run_directory
from src.strategies import STRATEGY_NAMES

CONFIG = Config.load(ROOT / "config.yaml")
SETTINGS = CONFIG["modal"]
ASSETS_MOUNT = "/assets"
RUNS_MOUNT = "/runs"

app = modal.App("numerical-methods-a3-qwen1p7b")
assets = modal.Volume.from_name(SETTINGS["assets_volume"], create_if_missing=True)
runs = modal.Volume.from_name(SETTINGS["runs_volume"], create_if_missing=True)
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install_from_requirements(str(ROOT / "requirements.txt"))
    .pip_install_from_requirements(str(ROOT / "requirements-gpu.txt"))
    .env({"PYTHONPATH": REMOTE_ROOT.as_posix()})
    .add_local_dir(str(ROOT / "src"), (REMOTE_ROOT / "src").as_posix(), ignore=["**/__pycache__/**"])
    .add_local_file(str(ROOT / "config.yaml"), (REMOTE_ROOT / "config.yaml").as_posix())
)
resources = {
    "image": image,
    "cpu": SETTINGS["cpu"],
    "memory": SETTINGS["memory_mib"],
    "timeout": SETTINGS["timeout_s"],
    "volumes": {ASSETS_MOUNT: assets, RUNS_MOUNT: runs},
}


@app.function(**resources, max_containers=1)
def prepare_remote() -> str:
    """Download pinned Qwen3-1.7B weights and WikiText-2 parquet on Modal."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    manifest = prepare_assets(config, Path(ASSETS_MOUNT))
    assets.commit()
    return str(manifest["model_revision"])


@app.function(**resources, max_containers=1)
def export_remote(run_id: str) -> list[str]:
    """Finalize SHA-256 snapshot manifest on Modal and return file list."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    assets.reload()
    runs.reload()
    runner = ExperimentRunner(config, Path(ASSETS_MOUNT), Path(RUNS_MOUNT), run_id, runs.commit)
    runner.export()
    snapshot_dir = runner.root / "snapshot"
    manifest = read_json(snapshot_dir / "manifest.json")
    return ["manifest.json", *manifest["files"].keys()]


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def gpu_stage(run_id: str, stage: str, strategy: str = "") -> None:
    """Execute one A100-80GB GPU stage (``sweep``, ``pilot``, or ``evaluate``)."""
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    assets.reload()
    runs.reload()
    runner = ExperimentRunner(config, Path(ASSETS_MOUNT), Path(RUNS_MOUNT), run_id, runs.commit)
    if stage == "sweep":
        runner.sweep(device="cuda:0", strategy=strategy)
    elif stage in {"pilot", "evaluate"}:
        runner.evaluate(pilot=(stage == "pilot"), device="cuda:0")
    else:
        raise ValueError(f"Unsupported GPU stage: {stage}")


@app.local_entrypoint()
def main(run_id: str, stage: str = "all", strategy: str = "") -> None:
    """Run requested Modal stages and pull verified snapshots to ``data/saved_runs``."""
    valid = {"prepare", "pilot", "sweep", "evaluate", "export", "all"}
    if stage not in valid:
        raise ValueError(f"Invalid Modal stage {stage!r}; expected one of {sorted(valid)}.")
    if strategy and strategy not in STRATEGY_NAMES:
        raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(STRATEGY_NAMES)}.")

    snapshots = CONFIG.path("snapshots")
    local_run = run_directory(snapshots / "strategies" / strategy if strategy else snapshots, run_id)
    remote_run_id = f"strategy-{strategy}-{run_id}" if strategy else run_id

    if stage in {"prepare", "all"}:
        print(f"Prepared checkpoint {prepare_remote.remote()}")
    if stage in {"sweep", "all"}:
        gpu_stage.remote(remote_run_id, "sweep", strategy)
    if stage in {"pilot"}:
        gpu_stage.remote(remote_run_id, "pilot")
    if stage in {"evaluate", "all"}:
        gpu_stage.remote(remote_run_id, "evaluate")
    if stage in {"export", "all"}:
        files = export_remote.remote(remote_run_id)
        local_snap = local_run / "snapshot"
        local_snap.mkdir(parents=True, exist_ok=True)
        for name in [*sorted(set(files) - {"manifest.json"}), "manifest.json"]:
            tmp = local_snap / f"{name}.part"
            with tmp.open("wb") as stream:
                for block in runs.read_file(f"{remote_run_id}/snapshot/{name}"):
                    stream.write(block)
            tmp.replace(local_snap / name)
        manifest = read_json(local_snap / "manifest.json")
        verify_inventory(local_snap, manifest["files"])
        print(f"Verified snapshot saved at {local_snap}")

@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def lambda_gpu(weight: int, pilot: bool, run_id: str) -> dict:
    import hashlib
    import importlib.metadata
    import tempfile
    import time

    import torch

    from src.config import compute_fingerprint
    from src.io import sha256_file

    start = time.perf_counter()
    assets.reload()
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    base_fingerprint = config.fingerprint
    config.data["quantization"].update(bits=[4], clip_weight=weight)
    config = Config(config.root, config.data, compute_fingerprint(config.data))
    asset_manifest = read_json(Path(ASSETS_MOUNT) / "manifest.json")
    if (asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured revisions")
    source = hashlib.sha256()
    for path in sorted((config.root / "src").glob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    with tempfile.TemporaryDirectory() as work:
        runner = ExperimentRunner(config, Path(ASSETS_MOUNT), work, run_id)
        sweep = runner.sweep(strategy="clip_weighted_hist")
        evaluation = runner.evaluate(pilot=pilot)
    return dict(run_id=run_id, pilot=pilot, weight=weight, bits=4,
                base_fingerprint=base_fingerprint, fingerprint=config.fingerprint,
                source_sha256=source.hexdigest(), assets=asset_manifest,
                packages={p: importlib.metadata.version(p) for p in
                          ("torch", "transformers", "numpy", "safetensors")},
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                bins=config["quantization"]["histogram_bins"],
                elapsed_gpu_function_s=time.perf_counter()-start,
                sweep=sweep, evaluation=evaluation)


@app.local_entrypoint()
def lambda_pair(run_id: str, stage: str = "pilot", weight: int = 0):
    import subprocess
    from src.io import write_json, sha256_file

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    directory = run_directory(CONFIG.path("snapshots") / "lambda_pair", run_id)
    directory.mkdir(parents=True, exist_ok=True)
    if weight not in (0, 1, 5):
        raise ValueError("weight must be 0 (both), 1 or 5")
    weights = (1, 5) if weight == 0 else (weight,)
    for weight in weights:
        path = directory / f"{stage}-lambda{weight}.json"
        if path.exists():
            raise FileExistsError(f"{path} already exists. Use a fresh run ID.")
    for weight in weights:
        payload = lambda_gpu.remote(weight, stage == "pilot", run_id)
        commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                capture_output=True, text=True)
        payload["checkout_commit"] = commit.stdout.strip() or None
        payload["launcher_sha256"] = sha256_file(Path(__file__))
        write_json(directory / f"{stage}-lambda{weight}.json", payload)
    names = [f"{stage}-lambda{w}.json" for w in (1, 5)]
    if not all((directory / n).is_file() for n in names):
        return
    write_json(directory / f"{stage}-manifest.json",
               {"files": {name: sha256_file(directory / name) for name in names}})
    print(directory)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def matrix_gpu(run_id: str, pilot: bool) -> dict:
    """Measure all four integer strategies and FP16 storage against one FP32 reference."""
    import hashlib
    import importlib.metadata
    import tempfile
    import time

    import torch

    from src.config import compute_fingerprint
    from src.io import sha256_file

    start = time.perf_counter()
    assets.reload()
    asset_dir = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    asset_manifest = read_json(asset_dir / "manifest.json")
    if (asset_manifest["model_repo"] != config["model"]["repo"]
            or asset_manifest["model_revision"] != config["model"]["revision"]
            or asset_manifest["dataset_repo"] != config["dataset"]["repo"]
            or asset_manifest["dataset_revision"] != config["dataset"]["revision"]):
        raise ValueError("Prepared assets differ from the configured model or dataset")
    if sha256_file(asset_dir / asset_manifest["dataset_parquet"]) != asset_manifest["dataset_sha256"]:
        raise ValueError("Dataset checksum mismatch")

    config.data["evaluation"]["include_fp16_storage"] = True
    config = Config(config.root, config.data, compute_fingerprint(config.data))
    source = hashlib.sha256()
    for path in sorted((config.root / "src").glob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    with tempfile.TemporaryDirectory() as work:
        runner = ExperimentRunner(config, asset_dir, work, run_id)
        sweep = runner.sweep()
        evaluation = runner.evaluate(pilot=pilot)
    return dict(run_id=run_id, pilot=pilot, config_fingerprint=config.fingerprint, config=config.data,
                source_sha256=source.hexdigest(), assets=asset_manifest,
                packages={name: importlib.metadata.version(name) for name in
                          ("torch", "transformers", "numpy", "safetensors")},
                gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                gpu_function_seconds=time.perf_counter()-start, sweep=sweep, evaluation=evaluation)


@app.local_entrypoint()
def matrix(run_id: str, stage: str = "pilot"):
    """Run a standalone pilot or full calibration and evaluate all storage modes."""
    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "matrix", run_id) / stage
    path = folder / "matrix.json"
    if path.exists():
        raise FileExistsError(f"{path} already exists")
    payload = matrix_gpu.remote(run_id, stage == "pilot")
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(path, payload)
    write_json(folder / "manifest.json", {"files": {path.name: sha256_file(path)}})
    print(folder)


@app.function(**resources, gpu=SETTINGS["gpu"], max_containers=1)
def output_clip_gpu(run_id: str, pilot: bool) -> dict:
    """Calibrate on WikiText-2 train and evaluate the three selectors on test."""
    import hashlib
    import importlib.metadata
    import tempfile
    import time

    import torch
    from huggingface_hub import hf_hub_download

    from src.io import sha256_file
    from src.output_clip import calibrate

    start = time.perf_counter()
    assets.reload()
    asset_root = Path(ASSETS_MOUNT)
    config = Config.load(Path("/root/qwen-a3/config.yaml"))
    manifest = read_json(asset_root / "manifest.json")
    for name in ("model", "dataset"):
        for field in ("repo", "revision"):
            if manifest[f"{name}_{field}"] != config[name][field]:
                raise ValueError(f"Prepared {name} {field} differs from config")
    test_file = asset_root / manifest["dataset_parquet"]
    if sha256_file(test_file) != manifest["dataset_sha256"]:
        raise ValueError("Test parquet checksum mismatch")
    calibration_file = config["output_clip"]["calibration_file"]
    if Path(calibration_file).name.split("-")[0] != "train" or calibration_file == config["dataset"]["file"]:
        raise ValueError("Expected a separate WikiText-2 training split for calibration")

    source = hashlib.sha256()
    for path in sorted((config.root / "src").glob("*.py")):
        source.update(path.name.encode() + sha256_file(path).encode())
    with tempfile.TemporaryDirectory() as temp:
        folder = Path(temp)
        parquet = Path(hf_hub_download(repo_id=config["dataset"]["repo"], repo_type="dataset",
                                       revision=config["dataset"]["revision"], filename=calibration_file,
                                       local_dir=str(folder / "calibration")))
        if sha256_file(parquet) == manifest["dataset_sha256"]:
            raise ValueError("Calibration content matches the evaluation parquet")
        sweep, curve, calibration = calibrate(config, asset_root, parquet)
        runner = ExperimentRunner(config, asset_root, folder / "runs", run_id)
        runner.store.save_artifact("sweep_summary.json", sweep)
        results = runner.evaluate(pilot=pilot)
    return dict(run_id=run_id, pilot=pilot, config=config.data, config_fingerprint=config.fingerprint,
                source_sha256=source.hexdigest(), assets=manifest, calibration=calibration, curve=curve,
                sweep=sweep, evaluation=results, gpu=torch.cuda.get_device_name(), cuda=torch.version.cuda,
                packages={p: importlib.metadata.version(p) for p in ("torch", "transformers", "numpy")},
                gpu_function_seconds=time.perf_counter()-start)


@app.local_entrypoint()
def output_clip(run_id: str, stage: str = "pilot"):
    """Run output-SSE clipping and persist a separately verified pilot or full snapshot."""
    from src.io import sha256_file, write_json

    if stage not in ("pilot", "full"):
        raise ValueError("stage must be pilot or full")
    folder = run_directory(CONFIG.path("snapshots") / "output_clip", run_id) / stage
    snapshot = folder / "output_clip.json"
    if snapshot.exists():
        raise FileExistsError(snapshot)
    payload = output_clip_gpu.remote(run_id, stage == "pilot")
    payload["launcher_sha256"] = sha256_file(Path(__file__))
    write_json(snapshot, payload)
    write_json(folder / "manifest.json", {"files": {snapshot.name: sha256_file(snapshot)}})
    print(folder)

"""Download the pinned Qwen3-1.7B-Base checkpoint and WikiText-2 test parquet locally, then verify them.

    python scripts/download_assets.py               # download into data/assets (about 3.4 GB) and verify
    python scripts/download_assets.py --verify-only # only check files already in data/assets

Integrity: model.safetensors must match ``checkpoint_sha256`` recorded in data/blocks/parent.json (the
checkpoint the CPU blocks were cut from); the parquet must match the SHA-256 written at download time,
which is also stored in every GPU snapshot (``assets.dataset_sha256``).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.config import Config  # noqa: E402
from src.io import read_json, sha256_file  # noqa: E402


def verify(config: Config) -> None:
    assets = config.path("assets")
    manifest = read_json(assets / "manifest.json")
    if manifest["model_revision"] != config["model"]["revision"] or manifest["dataset_revision"] != config["dataset"]["revision"]:
        raise SystemExit("data/assets was prepared for other revisions than config.yaml")
    expected = read_json(config.path("blocks") / "parent.json")["checkpoint_sha256"]
    model = assets / "model" / "model.safetensors"
    if sha256_file(model) != expected:
        raise SystemExit(f"SHA-256 mismatch: {model}")
    snapshot = read_json(config.path("snapshots") / config["a3"]["trait_snapshot"] / "matrix.json")["assets"]
    parquet = assets / Path(manifest["dataset_parquet"].replace("\\", "/"))
    if sha256_file(parquet) != snapshot["dataset_sha256"]:
        raise SystemExit(f"SHA-256 mismatch: {parquet}")
    print(f"OK: {model.name} and {parquet.name} match the recorded SHA-256 digests")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=ROOT / "config.yaml", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    config = Config.load(args.config)
    if not args.verify_only:
        from src.checkpoint import prepare_assets

        prepare_assets(config, config.path("assets"))
    verify(config)


if __name__ == "__main__":
    main()

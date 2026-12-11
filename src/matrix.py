"""GPU (Modal) sweep, model evaluation and snapshot export."""
from __future__ import annotations

import hashlib
from pathlib import Path
import struct
import time
from time import perf_counter
from typing import Any, Callable, Iterable

from src.checkpoint import Checkpoint, VariantCodec, load_wikitext_articles
from src.config import Config
from src.evaluator import ModelEvaluator, QwenModel, ReferenceCache, WindowBuilder
from src.io import ensure_clean_dir, host_peak_rss_bytes, print_progress, read_json, sha256_file, write_json
from src.ops import ops_for
from src.quantize import ErrorBreakdown
from src.strategies import ClipStrategy, Group128Asym, ThresholdRequest, build_all_strategies


def run_directory(base_dir: str | Path, run_id: str) -> Path:
    """Return the validated run directory for ``run_id`` under ``base_dir``."""
    if not run_id or "/" in run_id or "\\" in run_id or ".." in run_id:
        raise ValueError(f"Invalid run_id: {run_id!r}")
    return Path(base_dir) / run_id


class SnapshotStore:
    """Manage atomic persistence and SHA-256 verification of run snapshots."""

    def __init__(self, root: str | Path) -> None:
        """Initialize the snapshot store at ``root``."""
        self.root = ensure_clean_dir(root)
        self.snapshot_dir = ensure_clean_dir(self.root / "snapshot")

    def save_artifact(self, name: str, payload: Any) -> Path:
        """Write a JSON artifact inside the snapshot directory."""
        return write_json(self.snapshot_dir / name, payload)

    def finalize_manifest(self, config_fingerprint: str) -> Path:
        """Compute SHA-256 hashes of all snapshot JSON files and write ``manifest.json``."""
        files: dict[str, str] = {}
        for path in sorted(self.snapshot_dir.glob("*.json")):
            if path.name == "manifest.json":
                continue
            files[path.name] = sha256_file(path)
        manifest = {
            "config_fingerprint": config_fingerprint,
            "files": files,
        }
        return write_json(self.snapshot_dir / "manifest.json", manifest)


class WeightSweeper:
    """Sweep all clipping strategies across a stream of weight tensors in float64."""

    def __init__(
        self,
        strategies: dict[str, ClipStrategy],
        bits_list: tuple[int, ...],
        chunk_elements: int = 1_048_576,
    ) -> None:
        """Initialize the weight sweeper."""
        self.strategies = strategies
        self.bits_list = bits_list
        self.chunk_elements = int(chunk_elements)

    def run(self, tensors: Iterable[tuple[str, Any]]) -> dict[str, Any]:
        """Run all strategies over ``tensors`` and aggregate exact float64 MSE breakdowns."""
        totals: dict[tuple[str, int], ErrorBreakdown] = {
            (m, b): ErrorBreakdown.empty()
            for m in self.strategies
            for b in self.bits_list
        }
        thresholds: dict[tuple[str, int], dict[str, float]] = {
            (m, b): {} for m in self.strategies for b in self.bits_list
        }
        elapsed: dict[tuple[str, int], float] = {
            (m, b): 0.0 for m in self.strategies for b in self.bits_list
        }

        for name, tensor in tensors:
            backend = ops_for(tensor)
            st = backend.stats(tensor)
            for bits in self.bits_list:
                req = ThresholdRequest(
                    values=tensor,
                    bits=bits,
                    stats=st,
                    chunk_elements=self.chunk_elements,
                )
                for m_name, strategy in self.strategies.items():
                    t0 = time.perf_counter()
                    res = strategy.quantize(req)
                    elapsed[(m_name, bits)] += time.perf_counter() - t0
                    totals[(m_name, bits)] = totals[(m_name, bits)] + res.breakdown
                    thresholds[(m_name, bits)][name] = res.threshold

        summary: dict[str, Any] = {}
        for (m_name, bits), brk in totals.items():
            key = f"{m_name}_int{bits}"
            strat = self.strategies[m_name]
            summary[key] = {
                "method": m_name,
                "bits": bits,
                "granularity": strat.granularity,
                "group_size": getattr(strat, "group_size", None),
                "elapsed_s": elapsed[(m_name, bits)],
                "peak_rss_bytes": host_peak_rss_bytes(),
                **brk.to_row(),
                "thresholds": thresholds[(m_name, bits)],
            }
        return summary


def clear_cuda_cache(device: str) -> None:
    """Release unused CUDA allocator blocks when running on GPU."""
    if device.startswith("cuda"):
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def no_grad_context() -> Any:
    """Return ``torch.no_grad()`` context manager lazily."""
    import torch

    return torch.no_grad()


class EvaluationStage:
    """Coordinate FP32 reference and quantized variant evaluations on WikiText-2."""

    def __init__(self, config: Config, assets_root: Path, run_root: Path) -> None:
        """Initialize the evaluation stage."""
        self.config = config
        self.assets_root = assets_root
        self.run_root = run_root

    def load_eval_windows(self, pilot: bool) -> tuple[Any, ...]:
        """Tokenize WikiText-2 articles locally and build non-overlapping sliding windows."""
        from transformers import AutoTokenizer

        manifest = read_json(self.assets_root / "manifest.json")
        articles = load_wikitext_articles(
            self.assets_root / manifest["dataset_parquet"],
            self.config["dataset"]["article_heading"],
        )
        eval_cfg = self.config["evaluation"]
        if pilot:
            articles = articles[: int(eval_cfg["pilot_articles"])]
        tokenizer = AutoTokenizer.from_pretrained(
            str(self.assets_root / "model"), local_files_only=True
        )
        doc_tokens = [tokenizer.encode(text, add_special_tokens=False) for text in articles]
        builder = WindowBuilder(context=int(eval_cfg["context"]), stride=int(eval_cfg["stride"]))
        windows = builder.build(doc_tokens)
        builder.verify_no_duplicates(windows, [len(tokens) for tokens in doc_tokens])
        if not pilot:
            return windows
        by_doc: dict[int, list[Any]] = {}
        for window in windows:
            by_doc.setdefault(window.doc_index, []).append(window)
        selected: list[Any] = []
        for column in range(max((len(group) for group in by_doc.values()), default=0)):
            selected.extend(group[column] for group in by_doc.values() if column < len(group))
            if len(selected) >= int(eval_cfg["pilot_windows"]):
                break
        return tuple(selected[: int(eval_cfg["pilot_windows"])])

    def ensure_variant_file(
        self,
        checkpoint: Checkpoint,
        codec: VariantCodec,
        tensor_names: tuple[str, ...],
        key: str,
        entry: dict[str, Any],
        device: str,
    ) -> tuple[Path, int]:
        """Reuse an existing compressed variant file or create it on ``device``."""
        variant_file = self.run_root / "variants" / f"{key}.safetensors"
        if variant_file.exists():
            return variant_file, variant_file.stat().st_size
        group_quant_fn = None
        if entry.get("method") == Group128Asym.name:
            group_asym = Group128Asym(group_size=int(entry["group_size"]))
            group_quant_fn = lambda t, b, _g: group_asym.quantize_with_scales_and_zps(
                ThresholdRequest(t, b)
            )
        saved = codec.save_variant(
            checkpoint=checkpoint,
            tensor_names=tensor_names,
            thresholds=entry["thresholds"],
            bits=int(entry["bits"]),
            output_path=variant_file,
            device=device,
            group_size=entry.get("group_size"),
            group_quant_fn=group_quant_fn,
        )
        return variant_file, int(saved["bytes"])

    def restore_original_weights(
        self,
        state_dict: dict[str, Any],
        backup_weights: dict[str, Any] | None,
        checkpoint: Checkpoint,
        tensor_names: tuple[str, ...],
        device: str,
    ) -> None:
        """Restore original FP32 model weights from VRAM backup or disk shards."""
        with no_grad_context():
            if backup_weights is not None:
                for name, orig in backup_weights.items():
                    state_dict[name].copy_(orig)
            else:
                for name, orig in checkpoint.iter_tensors(tensor_names, device="cpu"):
                    state_dict[name].copy_(orig.to(device=device, dtype=state_dict[name].dtype))

    def _score_variant(self, evaluator: ModelEvaluator, label: str) -> dict:
        import torch

        device = evaluator.model.device
        if str(device).startswith("cuda"):
            torch.cuda.reset_peak_memory_stats(device)
        score = evaluator.evaluate(reference=False, label=label, batch_size=int(self.config["evaluation"]["batch_size"]))
        if str(device).startswith("cuda"):
            score["forward_peak_allocated_bytes"] = torch.cuda.max_memory_allocated(device)
        return score

    @staticmethod
    def _load_storage_weights(state_dict: dict, path: Path) -> None:
        import torch

        stored = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        with no_grad_context():
            for name, value in stored.items():
                state_dict[name].copy_(value)

    def run(self, sweep_summary: dict[str, Any], pilot: bool, device: str) -> dict[str, Any]:
        """Evaluate FP32 baseline and quantized variants on WikiText-2 windows."""
        eval_cfg = self.config["evaluation"]
        batch_size = int(eval_cfg.get("batch_size", 128))
        windows = self.load_eval_windows(pilot=pilot)

        window_hash = hashlib.sha256()
        for window in windows:
            window_hash.update(
                struct.pack(
                    "<4Q",
                    window.doc_index,
                    window.window_index,
                    window.scored_start,
                    len(window.token_ids),
                )
            )
            window_hash.update(struct.pack(f"<{len(window.token_ids)}I", *window.token_ids))

        qwen = QwenModel(self.assets_root / "model", device=device)
        evaluator = ModelEvaluator(
            model=qwen,
            windows=windows,
            cache=ReferenceCache(cache_dir=None),
            logits_positions_per_window=int(eval_cfg["logits_positions_per_window"]),
        )
        ref = evaluator.evaluate(reference=True, label="fp32_ref", batch_size=batch_size)
        ref["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
        ref["windows_sha256"] = window_hash.hexdigest()
        if eval_cfg.get("repeat_fp32_reference", False):
            repeat = self._score_variant(evaluator, "fp32_reference_repeat")
            if "forward_peak_allocated_bytes" in repeat:
                ref["forward_peak_allocated_bytes"] = repeat["forward_peak_allocated_bytes"]
            ref["fp32_repeat_max_doc_nll_per_token_delta"] = max(
                abs(a["nll"] - b["nll"]) / a["tokens"]
                for a, b in zip(ref["doc_stats"], repeat["doc_stats"], strict=True)
            )
        results: dict[str, Any] = {"fp32_reference": ref}
        print_progress(
            0, len(sweep_summary), "fp32_reference", f"PPL={ref['ppl']:.4f} | {ref['elapsed_s']:.1f}s"
        )

        checkpoint = Checkpoint(self.assets_root / "model")
        codec = VariantCodec()
        tensor_names = self.config.target_tensor_names()
        state_dict = qwen.model.state_dict()
        import torch

        weight_dir = self.run_root / "weight_sizes"
        weight_dir.mkdir(parents=True, exist_ok=True)
        reference_path = weight_dir / "fp32.pt"
        torch.save(state_dict, reference_path)
        ref["model_weight_bytes"] = reference_path.stat().st_size
        target_set = set(tensor_names)
        shared_path = weight_dir / "unquantized.pt"
        torch.save({k: v for k, v in state_dict.items() if k not in target_set}, shared_path)
        shared_bytes = shared_path.stat().st_size
        backup = (
            {k: state_dict[k].detach().clone() for k in tensor_names}
            if int(self.config["model"]["layers"]) <= 32
            else None
        )
        for idx, (key, entry) in enumerate(sweep_summary.items(), start=1):
            variant_file, variant_bytes = self.ensure_variant_file(
                checkpoint, codec, tensor_names, key, entry, device
            )
            qwen.synchronize()
            restore_start = perf_counter()
            restored = codec.restore_variant(variant_file, device="cpu")
            with no_grad_context():
                for k, v in restored.items():
                    state_dict[k].copy_(v.to(device=device, dtype=state_dict[k].dtype))
            del restored
            qwen.synchronize()
            restore_seconds = perf_counter() - restore_start
            eval_res = self._score_variant(evaluator, key)
            eval_res["restore_seconds"] = restore_seconds
            eval_res["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
            eval_res["delta_ppl"] = eval_res["ppl"] - ref["ppl"]
            eval_res["variant_bytes"] = variant_bytes
            eval_res["unquantized_weight_bytes"] = shared_bytes
            eval_res["model_weight_bytes"] = shared_bytes + variant_bytes
            results[key] = eval_res
            print_progress(
                idx,
                len(sweep_summary),
                key,
                f"PPL={eval_res['ppl']:.4f} | dPPL={eval_res['delta_ppl']:+.4f} | {eval_res['elapsed_s']:.1f}s",
            )
            self.restore_original_weights(state_dict, backup, checkpoint, tensor_names, device)
            clear_cuda_cache(device)
        float_modes = [
            ("float16_storage", torch.float16, "include_fp16_storage"),
            ("bfloat16_storage", torch.bfloat16, "include_bfloat16_storage"),
        ]
        for index, (label, dtype, _) in enumerate(mode for mode in float_modes if eval_cfg.get(mode[2])):
            if index:
                self._load_storage_weights(state_dict, reference_path)
            path = weight_dir / f"{label}.pt"
            torch.save({k: v.to(device="cpu", dtype=dtype) if v.is_floating_point() else v.cpu()
                        for k, v in state_dict.items()}, path)
            qwen.synchronize()
            restore_start = perf_counter()
            self._load_storage_weights(state_dict, path)
            qwen.synchronize()
            restore_seconds = perf_counter() - restore_start
            result = self._score_variant(evaluator, label)
            result["inference_timing"] = qwen.inference_seconds(windows, eval_cfg)
            result["model_weight_bytes"] = path.stat().st_size
            result["delta_ppl"] = result["ppl"] - ref["ppl"]
            result["restore_seconds"] = restore_seconds
            results[label] = result
            path.unlink()
        reference_path.unlink()
        return results


class ExperimentRunner:
    """Top-level orchestrator for GPU A100 Modal runs and snapshot export."""

    def __init__(
        self,
        config: Config,
        assets_root: str | Path,
        runs_root: str | Path,
        run_id: str,
        commit_hook: Callable[[], None] | None = None,
    ) -> None:
        """Initialize the experiment runner."""
        self.config = config
        self.assets_root = Path(assets_root)
        self.root = run_directory(runs_root, run_id)
        self.store = SnapshotStore(self.root)
        self.commit_hook = commit_hook

    def sweep(self, device: str = "cuda:0", strategy: str = "") -> dict[str, Any]:
        """Sweep all target linear projections for the requested strategies."""
        q_cfg = self.config["quantization"]
        strategies = build_all_strategies(q_cfg)
        if strategy == Group128Asym.name:
            strategies = {
                Group128Asym.name: Group128Asym(
                    group_size=int(q_cfg["group_size"]),
                )
            }
        elif strategy:
            if strategy not in strategies:
                raise ValueError(f"Unknown strategy {strategy!r}. Choose from {list(strategies)}.")
            strategies = {strategy: strategies[strategy]}
        checkpoint = Checkpoint(self.assets_root / "model")
        bits_list = tuple(int(b) for b in self.config["quantization"]["bits"])
        sweeper = WeightSweeper(
            strategies=strategies,
            bits_list=bits_list,
            chunk_elements=int(self.config["quantization"]["chunk_elements"]),
        )
        summary = sweeper.run(
            checkpoint.iter_tensors(self.config.target_tensor_names(), device=device)
        )
        self.store.save_artifact("sweep_summary.json", summary)
        if self.commit_hook is not None:
            self.commit_hook()
        return summary

    def evaluate(self, pilot: bool = False, device: str = "cuda:0") -> dict[str, Any]:
        """Run FP32 reference and quantized variant evaluations on WikiText-2."""
        sweep_summary = read_json(self.store.snapshot_dir / "sweep_summary.json")
        stage = EvaluationStage(self.config, self.assets_root, self.root)
        results = stage.run(sweep_summary, pilot=pilot, device=device)
        filename = "pilot_eval.json" if pilot else "eval_summary.json"
        self.store.save_artifact(filename, results)
        if self.commit_hook is not None:
            self.commit_hook()
        return results

    def export(self) -> Path:
        """Finalize the SHA-256 snapshot manifest for local CPU reporting."""
        manifest_path = self.store.finalize_manifest(self.config.fingerprint)
        if self.commit_hook is not None:
            self.commit_hook()
        return manifest_path

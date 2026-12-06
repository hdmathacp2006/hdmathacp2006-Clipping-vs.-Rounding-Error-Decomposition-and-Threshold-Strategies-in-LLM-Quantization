"""Checkpoint asset preparation, zero-copy shard reading, and Safetensors codec."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Iterator

from src.core.config import Config
from src.core.io import read_json, sha256_file, write_json
from src.core.ops import ops_for
from src.core.quantize import quantize_groupwise, quantize_tensor


def prepare_assets(config: Config, assets_root: str | Path) -> dict[str, Any]:
    """Download pinned Qwen3-1.7B-Base checkpoint and WikiText-2 parquet into ``assets_root``.

    Args:
        config: Loaded experiment ``Config``.
        assets_root: Destination directory (typically a Modal Volume mount).

    Returns:
        Manifest dictionary with resolved revisions and local paths.
    """
    from huggingface_hub import hf_hub_download, snapshot_download

    root = Path(assets_root)
    model_dir = root / "model"
    dataset_dir = root / "dataset"
    model_dir.mkdir(parents=True, exist_ok=True)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    model_cfg = config["model"]
    snapshot_download(
        repo_id=model_cfg["repo"],
        revision=model_cfg["revision"],
        local_dir=str(model_dir),
    )

    ds_cfg = config["dataset"]
    parquet_path = hf_hub_download(
        repo_id=ds_cfg["repo"],
        repo_type="dataset",
        revision=ds_cfg["revision"],
        filename=ds_cfg["file"],
        local_dir=str(dataset_dir),
    )

    manifest = {
        "model_repo": model_cfg["repo"],
        "model_revision": model_cfg["revision"],
        "dataset_repo": ds_cfg["repo"],
        "dataset_revision": ds_cfg["revision"],
        "dataset_parquet": str(Path(parquet_path).relative_to(root)),
        "dataset_sha256": sha256_file(parquet_path),
    }
    write_json(root / "manifest.json", manifest)
    return manifest


def load_wikitext_articles(parquet_path: str | Path, heading_pattern: str) -> list[str]:
    """Read WikiText-2 test split parquet and group lines into non-empty articles.

    Args:
        parquet_path: Path to ``wikitext-2-raw-v1/test-*.parquet``.
        heading_pattern: Regex identifying top-level article headings.

    Returns:
        List of article text strings.
    """
    import pyarrow.parquet as pq

    table = pq.read_table(parquet_path, columns=["text"])
    lines = table.column("text").to_pylist()
    matcher = re.compile(heading_pattern)
    articles: list[str] = []
    current: list[str] = []
    for line in lines:
        if not line:
            continue
        if matcher.match(line) and current:
            articles.append("\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        articles.append("\n".join(current))
    return articles


class Checkpoint:
    """Zero-copy safetensors reader for sharded or single-file Qwen3 checkpoints."""

    def __init__(self, model_dir: str | Path) -> None:
        """Initialize the checkpoint index from ``model_dir``.

        Args:
            model_dir: Directory containing ``model.safetensors`` or index JSON.
        """
        self.model_dir = Path(model_dir)
        index_path = self.model_dir / "model.safetensors.index.json"
        if index_path.exists():
            self.weight_map: dict[str, str] = read_json(index_path)["weight_map"]
        else:
            single = self.model_dir / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No safetensors checkpoint found in {self.model_dir}")
            from safetensors import safe_open

            with safe_open(str(single), framework="pt", device="cpu") as handle:
                self.weight_map = {k: "model.safetensors" for k in handle.keys()}

    def iter_tensors(
        self,
        names: tuple[str, ...],
        device: str = "cpu",
    ) -> Iterator[tuple[str, Any]]:
        """Yield ``(tensor_name, tensor)`` pairs grouped by shard to minimize disk I/O.

        Args:
            names: Ordered tensor names to read.
            device: Target PyTorch device string (e.g. ``cpu`` or ``cuda:0``).

        Yields:
            Pairs of ``(tensor_name, torch.Tensor)``.
        """
        from safetensors import safe_open

        by_shard: dict[str, list[str]] = {}
        for name in names:
            shard = self.weight_map[name]
            by_shard.setdefault(shard, []).append(name)
        for shard, tensor_names in by_shard.items():
            with safe_open(str(self.model_dir / shard), framework="pt", device=device) as handle:
                for name in tensor_names:
                    yield name, handle.get_tensor(name)


def pack_uint4_torch(codes: Any) -> Any:
    """Pack unsigned INT4 codes in ``[0, 15]`` into ``uint8`` bytes (2 per byte)."""
    import torch

    flat = codes.reshape(-1).to(dtype=torch.uint8)
    if flat.numel() % 2 == 1:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.uint8, device=flat.device)])
    pairs = flat.reshape(-1, 2)
    return (pairs[:, 0] & 0x0F) | ((pairs[:, 1] & 0x0F) << 4)


def unpack_uint4_torch(packed: Any, shape: tuple[int, ...]) -> Any:
    """Unpack ``uint8`` packed unsigned INT4 bytes back to ``uint8`` codes of ``shape``."""
    import math
    import torch

    n = int(math.prod(shape))
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F
    return torch.stack((low, high), dim=1).reshape(-1)[:n].reshape(shape)


def dequantize_group_tensor(
    codes: Any,
    scales: Any,
    shape: tuple[int, ...],
    group_size: int,
    zero_points: Any | None = None,
) -> Any:
    """Dequantize a group-wise integer tensor back to ``torch.float32`` of ``shape``.

    Args:
        codes: Integer ``torch.Tensor`` of quantized codes.
        scales: 1D float32 tensor of per-group scale factors.
        shape: Target weight tensor shape.
        group_size: Elements per scale group.
        zero_points: Optional 1D uint8 tensor of per-group integer zero-points.

    Returns:
        Reconstructed ``torch.float32`` tensor of shape ``shape``.
    """
    import math
    import torch

    flat = codes.to(dtype=torch.float32).reshape(-1)
    n = int(math.prod(shape))
    pad = (group_size - (n % group_size)) % group_size
    padded = torch.cat([flat, torch.zeros(pad, dtype=torch.float32, device=flat.device)]) if pad else flat
    groups = padded.reshape(-1, group_size)
    if zero_points is not None:
        groups = groups - zero_points.to(dtype=torch.float32)[:, None]
    deq = (groups * scales.to(dtype=torch.float32)[:, None]).reshape(-1)[:n]
    return deq.reshape(shape)


class VariantCodec:
    """Serialize and restore quantized Qwen3 weight variants in Safetensors format."""

    def save_variant(
        self,
        checkpoint: Checkpoint,
        tensor_names: tuple[str, ...],
        thresholds: dict[str, float],
        bits: int,
        output_path: str | Path,
        device: str = "cpu",
        group_size: int | None = None,
        group_quant_fn: Any | None = None,
    ) -> dict[str, Any]:
        """Quantize target weights (per-tensor or group-wise), pack INT4, and save Safetensors.

        Args:
            checkpoint: Source ``Checkpoint`` reader.
            tensor_names: Weight names to quantize.
            thresholds: Mapping from tensor name to selected threshold ``c`` (per-tensor).
            bits: Target integer bit-width (4 or 8).
            output_path: Destination ``.safetensors`` path.
            device: Compute device string.
            group_size: Optional group size (e.g. ``128``) for group-wise quantization.

        Returns:
            Metadata summary including exact compressed byte size on disk.
        """
        import torch
        from safetensors.torch import save_file

        payload: dict[str, Any] = {}
        meta: dict[str, Any] = {"bits": bits, "group_size": group_size, "asymmetric": False, "tensors": {}}
        for name, tensor in checkpoint.iter_tensors(tensor_names, device=device):
            if group_size is not None:
                if group_quant_fn is not None:
                    out_tuple = group_quant_fn(tensor, bits, group_size)
                else:
                    out_tuple = quantize_groupwise(tensor, bits=bits, group_size=group_size)
                if len(out_tuple) == 3:
                    res, g_scales, g_zps = out_tuple
                    payload[f"{name}__zps"] = g_zps.to(dtype=torch.uint8).cpu()
                    meta["asymmetric"] = True
                else:
                    res, g_scales = out_tuple
                payload[f"{name}__scales"] = g_scales.to(dtype=torch.float32).cpu()
                scale_val = 0.0
                c_val = float(res.threshold)
            else:
                c_val = float(thresholds[name])
                res = quantize_tensor(tensor, bits=bits, threshold=c_val)
                scale_val = float(res.scale)
            if bits == 4:
                packed = (
                    pack_uint4_torch(res.codes).cpu()
                    if meta["asymmetric"]
                    else ops_for(res.codes).pack_int4(res.codes).cpu()
                )
                payload[name] = packed
            else:
                payload[name] = res.codes.cpu()
            meta["tensors"][name] = {
                "shape": list(tensor.shape),
                "scale": scale_val,
                "threshold": c_val,
            }
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        save_file(payload, str(out), metadata={"a3_meta": json.dumps(meta, sort_keys=True)})
        return {"path": str(out), "bytes": out.stat().st_size, "bits": bits}

    def restore_variant(
        self,
        variant_path: str | Path,
        device: str = "cpu",
    ) -> dict[str, Any]:
        """Load and dequantize all tensors from a saved Safetensors variant into FP32.

        Args:
            variant_path: Path to saved ``.safetensors`` variant file.
            device: Target PyTorch device string.

        Returns:
            Mapping from tensor name to dequantized ``torch.float32`` tensor.
        """
        import torch
        from safetensors import safe_open

        restored: dict[str, Any] = {}
        with safe_open(str(variant_path), framework="pt", device=device) as handle:
            meta = json.loads(handle.metadata()["a3_meta"])
            bits = int(meta["bits"])
            group_size = meta.get("group_size")
            asymmetric = bool(meta.get("asymmetric", False))
            for name, info in meta["tensors"].items():
                raw = handle.get_tensor(name)
                shape = tuple(int(d) for d in info["shape"])
                if bits == 4:
                    codes = (
                        unpack_uint4_torch(raw, shape)
                        if asymmetric
                        else ops_for(raw).unpack_int4(raw, shape)
                    )
                else:
                    codes = raw.reshape(shape)
                if group_size is not None:
                    zps = handle.get_tensor(f"{name}__zps") if asymmetric else None
                    restored[name] = dequantize_group_tensor(
                        codes,
                        handle.get_tensor(f"{name}__scales"),
                        shape,
                        int(group_size),
                        zero_points=zps,
                    )
                else:
                    restored[name] = codes.to(dtype=torch.float32) * float(info["scale"])
        return restored

"""Core numerical primitives, configuration, I/O, checkpoint codec, and evaluator."""
from __future__ import annotations

from src.core.checkpoint import Checkpoint, VariantCodec, load_wikitext_articles, prepare_assets
from src.core.config import Config, compute_fingerprint, validate_schema
from src.core.evaluator import LogitsModel, ModelEvaluator, ReferenceCache, TokenWindow, build_windows
from src.core.io import read_csv_rows, read_json, save_table, sha256_file, verify_inventory, write_csv_rows, write_json
from src.core.ops import NUMPY_OPS, ArrayOps, NumpyOps, TensorStats, ops_for
from src.core.quantize import ErrorBreakdown, FormatSpec, QuantResult, qmax_for_bits, quantize_groupwise, quantize_groupwise_asym, quantize_tensor

__all__ = [
    "ArrayOps",
    "Checkpoint",
    "Config",
    "ErrorBreakdown",
    "FormatSpec",
    "LogitsModel",
    "ModelEvaluator",
    "NUMPY_OPS",
    "NumpyOps",
    "QuantResult",
    "ReferenceCache",
    "TensorStats",
    "TokenWindow",
    "VariantCodec",
    "build_windows",
    "compute_fingerprint",
    "load_wikitext_articles",
    "ops_for",
    "prepare_assets",
    "qmax_for_bits",
    "quantize_groupwise",
    "quantize_groupwise_asym",
    "quantize_tensor",
    "read_csv_rows",
    "read_json",
    "save_table",
    "sha256_file",
    "validate_schema",
    "verify_inventory",
    "write_csv_rows",
    "write_json",
]

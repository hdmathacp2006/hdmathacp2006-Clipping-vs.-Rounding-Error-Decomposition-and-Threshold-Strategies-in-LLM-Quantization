"""Configuration loading, schema validation, and SHA-256 fingerprinting."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

REQUIRED_SECTIONS = (
    "seed",
    "owners",
    "model",
    "dataset",
    "quantization",
    "evaluation",
    "analysis",
    "modal",
    "paths",
)


def validate_schema(raw: dict[str, Any]) -> None:
    """Validate that required top-level sections and types exist in config data.

    Args:
        raw: Parsed YAML mapping loaded from ``config.yaml``.

    Raises:
        ValueError: If any mandatory section or core parameter is missing or invalid.
    """
    missing = [key for key in REQUIRED_SECTIONS if key not in raw]
    if missing:
        raise ValueError(f"Missing required config sections: {missing}")
    if not isinstance(raw["seed"], int):
        raise ValueError("Config 'seed' must be an integer.")
    bits = raw["quantization"].get("bits", [])
    if not bits or any(not isinstance(b, int) or b < 2 for b in bits):
        raise ValueError("Config 'quantization.bits' must contain integers >= 2.")
    sizes = raw["analysis"].get("complexity_sizes", [])
    if len(sizes) < 4:
        raise ValueError("Config 'analysis.complexity_sizes' must have at least 4 sizes.")
    owners = raw["owners"]
    if not isinstance(owners, dict) or not owners:
        raise ValueError("Config 'owners' must map each method name to an owner.")


def compute_fingerprint(raw: dict[str, Any]) -> str:
    """Compute a deterministic SHA-256 hex digest of a configuration mapping.

    Args:
        raw: Validated configuration dictionary.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    canonical = json.dumps(raw, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(canonical).hexdigest()


@dataclass(frozen=True, slots=True)
class Config:
    """Immutable experiment configuration loaded from ``config.yaml``.

    Attributes:
        root: Project root directory (parent of ``config.yaml``).
        data: Validated configuration dictionary.
        fingerprint: Deterministic SHA-256 fingerprint of ``data``.
    """

    root: Path
    data: dict[str, Any]
    fingerprint: str

    @classmethod
    def load(cls, path: str | Path) -> Config:
        """Load, validate, and fingerprint a YAML configuration file.

        Args:
            path: Path to ``config.yaml``.

        Returns:
            An immutable ``Config`` instance.
        """
        resolved = Path(path).resolve()
        raw = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError(f"Config file {resolved} must contain a YAML mapping.")
        validate_schema(raw)
        return cls(root=resolved.parent, data=raw, fingerprint=compute_fingerprint(raw))

    def __getitem__(self, key: str) -> Any:
        """Return a top-level section from the configuration dictionary.

        Args:
            key: Top-level YAML key.

        Returns:
            Section value associated with ``key``.
        """
        return self.data[key]

    def path(self, name: str) -> Path:
        """Resolve a configured relative path against the project root.

        Args:
            name: Key under ``config["paths"]``.

        Returns:
            Resolved ``Path`` inside the project workspace.
        """
        raw_path = Path(self.data["paths"][name])
        if raw_path.is_absolute():
            raise ValueError(f"Absolute path not permitted in config['paths']['{name}'].")
        return (self.root / raw_path).resolve()

    def owner_for(self, method_name: str) -> str:
        """Look up the responsible team member for a numerical method.

        Args:
            method_name: Canonical method identifier (e.g. ``minmax``).

        Returns:
            Owner name string from ``config["owners"]``.
        """
        owners = self.data["owners"]
        base = method_name.split("@", 1)[0].split("_", 1)[0]
        if method_name in owners:
            return str(owners[method_name])
        for key, value in owners.items():
            if method_name.startswith(key) or base == key:
                return str(value)
        return str(next(iter(owners.values())))

    def target_tensor_names(self) -> tuple[str, ...]:
        """Enumerate all target linear projection weight names for Qwen3.

        Returns:
            Ordered tuple of ``safetensors`` weight tensor names.
        """
        layers = int(self.data["model"]["layers"])
        projections = self.data["model"]["projections"]
        names: list[str] = []
        for idx in range(layers):
            for group, projs in projections.items():
                for proj in projs:
                    names.append(f"model.layers.{idx}.{group}.{proj}.weight")
        return tuple(names)

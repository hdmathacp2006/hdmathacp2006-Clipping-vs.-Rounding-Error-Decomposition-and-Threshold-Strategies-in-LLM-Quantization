"""Atomic file I/O, CSV/JSON helpers, SHA-256 verification, and memory stats."""
from __future__ import annotations

import csv
import ctypes
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any, Iterable, Sequence


class ProcessMemoryCounters(ctypes.Structure):
    """Windows ``PROCESS_MEMORY_COUNTERS`` layout for peak RSS queries."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def atomic_write_text(path: str | Path, text: str) -> Path:
    """Write UTF-8 text atomically via a temporary sibling file.

    Args:
        path: Destination file path.
        text: Text content to persist.

    Returns:
        Resolved destination ``Path``.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    temp.write_text(text, encoding="utf-8", newline="\n")
    temp.replace(target)
    return target


def write_json(path: str | Path, payload: Any) -> Path:
    """Serialize an object to deterministically sorted UTF-8 JSON.

    Args:
        path: Destination JSON file path.
        payload: JSON-serializable object.

    Returns:
        Destination ``Path``.
    """
    text = json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    return atomic_write_text(path, text)


def read_json(path: str | Path) -> Any:
    """Read and parse a UTF-8 JSON file.

    Args:
        path: Source JSON file path.

    Returns:
        Parsed Python object.
    """
    return json.loads(Path(path).read_text(encoding="utf-8"))


def format_csv_value(value: Any) -> str:
    """Format a scalar value deterministically for CSV output.

    Args:
        value: Scalar value (float, int, bool, str, or None).

    Returns:
        Deterministic string representation.
    """
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return f"{value:.12g}"
    return str(value)


def write_csv_rows(
    path: str | Path,
    fieldnames: Sequence[str],
    rows: Iterable[dict[str, Any]],
) -> Path:
    """Write rows to a UTF-8 CSV file atomically with deterministic formatting.

    Args:
        path: Destination CSV path.
        fieldnames: Ordered column names.
        rows: Iterable of row dictionaries.

    Returns:
        Destination ``Path``.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    temp = target.with_suffix(target.suffix + ".tmp")
    with temp.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({col: format_csv_value(row.get(col, "")) for col in fieldnames})
    temp.replace(target)
    return target


def read_csv_rows(path: str | Path) -> list[dict[str, str]]:
    """Read all rows from a UTF-8 CSV file as dictionaries.

    Args:
        path: Source CSV path.

    Returns:
        List of row dictionaries mapping column name to string value.
    """
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def save_table(path: str | Path, rows: Iterable[dict[str, Any]]) -> Path:
    """Write a non-empty sequence of row dictionaries to CSV using the first row's keys.

    Args:
        path: Destination CSV path.
        rows: Iterable of row dictionaries sharing consistent keys.

    Returns:
        Destination ``Path``.

    Raises:
        ValueError: If ``rows`` is empty.
    """
    materialized = list(rows)
    if not materialized:
        raise ValueError(f"Cannot save empty table to {path}.")
    return write_csv_rows(path, tuple(materialized[0]), materialized)


def sha256_file(path: str | Path, chunk_bytes: int = 1_048_576) -> str:
    """Compute the SHA-256 digest of a file using streaming reads.

    Args:
        path: Path to the file to hash.
        chunk_bytes: Read buffer size in bytes.

    Returns:
        64-character lowercase hexadecimal SHA-256 digest.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while block := handle.read(chunk_bytes):
            digest.update(block)
    return digest.hexdigest()


def verify_inventory(directory: str | Path, expected: dict[str, str]) -> None:
    """Verify that every listed file exists and matches its SHA-256 digest.

    Args:
        directory: Base directory containing the files.
        expected: Mapping from relative filename to expected SHA-256 hex digest.

    Raises:
        FileNotFoundError: If a listed file is missing.
        ValueError: If any file's SHA-256 digest does not match ``expected``.
    """
    base = Path(directory)
    for rel_name, expected_hash in expected.items():
        file_path = base / rel_name
        if not file_path.exists():
            raise FileNotFoundError(f"Missing inventory file: {file_path}")
        actual_hash = sha256_file(file_path)
        if actual_hash != expected_hash:
            raise ValueError(
                f"SHA-256 mismatch for {file_path}: expected {expected_hash}, got {actual_hash}"
            )


def host_peak_rss_bytes() -> int:
    """Return peak resident set size of the current process in bytes.

    Works cross-platform on both Windows (via Win32 ``GetProcessMemoryInfo``)
    and POSIX/Linux (via ``resource.getrusage``).

    Returns:
        Peak RSS memory usage in bytes, or ``0`` if unavailable.
    """
    if sys.platform == "win32":
        counters = ProcessMemoryCounters()
        counters.cb = ctypes.sizeof(ProcessMemoryCounters)
        handle = ctypes.windll.kernel32.GetCurrentProcess()
        ok = ctypes.windll.psapi.GetProcessMemoryInfo(
            ctypes.c_void_p(handle), ctypes.byref(counters), counters.cb
        )
        return int(counters.PeakWorkingSetSize) if ok else 0
    try:
        import resource

        usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        multiplier = 1 if sys.platform == "darwin" else 1024
        return int(usage) * multiplier
    except ImportError:
        return 0


def ensure_clean_dir(path: str | Path) -> Path:
    """Ensure a directory exists and return it as a ``Path``.

    Args:
        path: Directory path to create if absent.

    Returns:
        Created or existing ``Path``.
    """
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    return target


def print_progress(
    step: int,
    total: int,
    label: str,
    detail: str = "",
    width: int = 20,
) -> None:
    """Print a clean ASCII progress bar line with immediate stdout flush.

    Args:
        step: Current completed step count (1-indexed).
        total: Total number of steps.
        label: Short stage or item label.
        detail: Optional trailing metrics string (e.g. elapsed time or PPL).
        width: Character width of the bar.
    """
    ratio = min(1.0, max(0.0, step / max(1, total)))
    filled = int(round(ratio * width))
    bar = "#" * filled + "-" * (width - filled)
    suffix = f" | {detail}" if detail else ""
    print(f"[{step:3d}/{total:3d} | {bar} {ratio * 100:5.1f}%] {label}{suffix}", flush=True)

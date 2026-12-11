"""Package the clean A3 submission archive excluding virtual environments and caches.

Before zipping, every snapshot manifest under ``data/saved_runs`` is re-hashed from the
working tree and ``pytest -q`` must pass, so a CRLF-converted snapshot can never be shipped.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.io import verify_inventory  # noqa: E402

ARCHIVE_ROOT = "doan-A3-01"
ARCHIVE_NAME = "01_A3.zip"  # MaNhom_MaDeTai.zip, required by section 3.1
EXCLUDED_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache", ".claude"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".part", ".zip"}
EXCLUDED_FILES = {"danh_gia_do_an.md", "danh_gia_lai_do_an.md", "BAN_GIAO_PHIEN.md", "phieu_goi_y_du_doan.md"}  # internal notes, not deliverables


def verify_snapshots(root: Path) -> int:
    """Re-hash every file listed by a ``manifest.json``/``*-manifest.json``; return files checked."""
    checked = 0
    for manifest in sorted((root / "data/saved_runs").rglob("*manifest.json")):
        files = json.loads(manifest.read_text(encoding="utf-8"))["files"]
        verify_inventory(manifest.parent, files)
        checked += len(files)
    return checked


def build_archive(root: Path, output_zip: Path) -> tuple[int, int]:
    """Create a deterministic submission ZIP under ``output_zip`` and return ``(files, bytes)``."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        path for path in sorted(root.rglob("*"))
        if path.is_file()
        and not (EXCLUDED_DIRS & set(path.relative_to(root).parts))
        and path.relative_to(root).parts[:2] not in {("data", "assets"), ("data", "runs")}
        and path.suffix not in EXCLUDED_SUFFIXES
        and path.relative_to(root).as_posix() not in EXCLUDED_FILES
        and path.resolve() != output_zip.resolve()
    ]
    with NamedTemporaryFile(dir=output_zip.parent, suffix=".tmp", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                member = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{path.relative_to(root).as_posix()}")
                archive.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        size = temporary.stat().st_size
        if size > 100 * 1024**2:
            raise ValueError(f"Submission archive exceeds 100 MiB ({size / 1024**2:.2f} MiB)")
        temporary.replace(output_zip)
    finally:
        temporary.unlink(missing_ok=True)
    return len(paths), size


def main() -> None:
    """CLI entrypoint: verify snapshots, run tests, then package ``01_A3.zip`` next to the repo."""
    parser = argparse.ArgumentParser(description="Package clean A3 submission zip (<= 100 MB).")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT.parent / ARCHIVE_NAME,
        help="Destination zip file path.",
    )
    args = parser.parse_args()
    print(f"Verified {verify_snapshots(ROOT)} snapshot files against their SHA-256 manifests")
    subprocess.run([sys.executable, "-m", "pytest", "-q"], cwd=ROOT, check=True)
    count, size_bytes = build_archive(ROOT, args.output.resolve())
    size_mb = size_bytes / (1024 * 1024)
    print(f"Created {args.output.resolve()} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

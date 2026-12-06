"""Package the clean A3 submission archive excluding virtual environments and caches."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

EXCLUDED_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".part"}


def build_archive(root: Path, output_zip: Path) -> tuple[int, int]:
    """Create a deterministic submission ZIP under ``output_zip`` and return ``(files, bytes)``."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    paths = [
        path for path in sorted(root.rglob("*"))
        if path.is_file()
        and not (EXCLUDED_DIRS & set(path.relative_to(root).parts))
        and path.relative_to(root).parts[:2] not in {("data", "assets"), ("data", "runs")}
        and path.suffix not in EXCLUDED_SUFFIXES
        and path.resolve() != output_zip.resolve()
    ]
    with NamedTemporaryFile(dir=output_zip.parent, suffix=".tmp", delete=False) as pending:
        temporary = Path(pending.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in paths:
                member = zipfile.ZipInfo(f"doan-A3-01/{path.relative_to(root).as_posix()}")
                archive.writestr(member, path.read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        size = temporary.stat().st_size
        if size > 100 * 1024**2:
            raise ValueError(f"Submission archive exceeds 100 MiB ({size / 1024**2:.2f} MiB)")
        temporary.replace(output_zip)
    finally:
        temporary.unlink(missing_ok=True)
    return len(paths), size


def main() -> None:
    """CLI entrypoint to package ``doan-A3-01.zip`` at repo parent or custom path."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Package clean A3 submission zip (<= 100 MB).")
    parser.add_argument(
        "--output",
        type=Path,
        default=root.parent / "doan-A3-01.zip",
        help="Destination zip file path.",
    )
    args = parser.parse_args()
    count, size_bytes = build_archive(root, args.output.resolve())
    size_mb = size_bytes / (1024 * 1024)
    print(f"Created {args.output.resolve()} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

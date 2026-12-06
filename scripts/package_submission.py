"""Package the clean A3 submission archive excluding virtual environments and caches."""
from __future__ import annotations

import argparse
from pathlib import Path
import zipfile

EXCLUDED_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".tmp", ".part"}


def build_archive(root: Path, output_zip: Path) -> tuple[int, int]:
    """Create a deterministic submission ZIP under ``output_zip`` and return ``(files, bytes)``."""
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    file_count = 0
    with zipfile.ZipFile(output_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(root.rglob("*")):
            if not path.is_file():
                continue
            rel = path.relative_to(root)
            if any(part in EXCLUDED_DIRS for part in rel.parts):
                continue
            if path.suffix in EXCLUDED_SUFFIXES or path.resolve() == output_zip.resolve():
                continue
            zf.write(path, arcname=rel.as_posix())
            file_count += 1
    return file_count, output_zip.stat().st_size


def main() -> None:
    """CLI entrypoint to package ``Nhom01_A3.zip`` at repo parent or custom path."""
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Package clean A3 submission zip (<= 100 MB).")
    parser.add_argument(
        "--output",
        type=Path,
        default=root.parent / "Nhom01_A3.zip",
        help="Destination zip file path.",
    )
    args = parser.parse_args()
    count, size_bytes = build_archive(root, args.output.resolve())
    size_mb = size_bytes / (1024 * 1024)
    if size_mb > 100.0:
        raise RuntimeError(f"Submission archive exceeds 100 MB limit: {size_mb:.2f} MB")
    print(f"Created {args.output.resolve()} ({count} files, {size_mb:.2f} MB)")


if __name__ == "__main__":
    main()

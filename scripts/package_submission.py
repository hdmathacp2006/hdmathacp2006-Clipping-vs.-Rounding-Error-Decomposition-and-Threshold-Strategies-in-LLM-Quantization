"""Build and validate the A3 submission archive before publishing it."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import subprocess
import sys
from tempfile import NamedTemporaryFile
import zipfile

ARCHIVE_ROOT = "doan-A3-01"
MAX_BYTES = 100_000_000
PROJECT_FILES = {".gitattributes", ".gitignore", "README.md", "PROJECT_HANDOFF.md",
                 "config.yaml", "requirements.txt", "requirements-gpu.txt", "requirements-gpu.lock.txt"}
PROJECT_DIRS = {"src", "scripts", "tests", "data", "results", "report"}
PROJECT_SUFFIXES = {".py", ".json", ".csv", ".md", ".png", ".npy", ".pdf", ".txt"}
EXCLUDED_DIRS = {".venv", "__pycache__", ".git", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
EXCLUDED_DATA = {("data", "assets"), ("data", "runs")}


def submission_paths(root: Path) -> list[str]:
    """Return ordered repository-relative paths for the submission."""
    names = []
    for path in sorted(root.rglob("*")):
        relative = path.relative_to(root)
        parts = relative.parts
        if not path.is_file() or path.is_symlink() or EXCLUDED_DIRS.intersection(parts):
            continue
        if parts[:2] in EXCLUDED_DATA or path.name.lower().startswith("danh_gia_do_an"):
            continue
        if relative.as_posix() in PROJECT_FILES or (
            parts[0] in PROJECT_DIRS
            and (path.suffix in PROJECT_SUFFIXES or path.name == "LICENSE")
        ):
            names.append(relative.as_posix())
    return names


def verify_snapshot_manifests(names, read) -> None:
    """Check exact bytes from the worktree or archive without newline conversion."""
    available = set(names)
    manifests = [
        name for name in sorted(available)
        if name.startswith("data/saved_runs/") and name.endswith("manifest.json")
    ]
    if not manifests:
        raise ValueError("No snapshot manifests found")
    covered = set(manifests)
    for manifest in manifests:
        entries = json.loads(read(manifest))["files"]
        if not isinstance(entries, dict) or not entries:
            raise ValueError(f"Empty snapshot manifest: {manifest}")
        for name, expected in entries.items():
            relative = PurePosixPath(name)
            if relative.is_absolute() or ".." in relative.parts or "\\" in name:
                raise ValueError(f"Unsafe file in snapshot manifest: {name}")
            member = (PurePosixPath(manifest).parent / relative).as_posix()
            if member not in available:
                raise ValueError(f"Missing snapshot member: {member}")
            covered.add(member)
            actual = hashlib.sha256(read(member)).hexdigest()
            if actual != expected:
                raise ValueError(f"SHA-256 mismatch for {member}: expected {expected}, got {actual}")
    unverified = {name for name in available if name.startswith("data/saved_runs/")} - covered
    if unverified:
        raise ValueError(f"Snapshot files without a manifest: {sorted(unverified)}")


def build_archive(root: Path, output_zip: Path) -> tuple[int, int]:
    """Verify the source and the proposed archive before replacing the previous ZIP."""
    names = submission_paths(root)
    verify_snapshot_manifests(names, lambda name: (root / name).read_bytes())
    output_zip.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_zip.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        with zipfile.ZipFile(temporary, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for name in names:
                member = zipfile.ZipInfo(f"{ARCHIVE_ROOT}/{name}")
                archive.writestr(member, (root / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED)
        size = temporary.stat().st_size
        if size > MAX_BYTES:
            raise ValueError(f"Submission archive exceeds {MAX_BYTES:,} bytes")
        with zipfile.ZipFile(temporary) as archive:
            corrupt = archive.testzip()
            if corrupt:
                raise ValueError(f"CRC mismatch for {corrupt}")
            verify_snapshot_manifests(names, lambda name: archive.read(f"{ARCHIVE_ROOT}/{name}"))
        temporary.replace(output_zip)
    finally:
        temporary.unlink(missing_ok=True)
    return len(names), size


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=root.parent / "01_A3.zip")
    args = parser.parse_args()
    names = submission_paths(root)
    verify_snapshot_manifests(names, lambda name: (root / name).read_bytes())
    subprocess.run([sys.executable, "-m", "pytest", "-q", "--disable-warnings"], cwd=root, check=True)
    output = args.output.resolve()
    count, size = build_archive(root, output)
    print(f"Created {output} ({count} files, {size:,} bytes)")


if __name__ == "__main__":
    main()

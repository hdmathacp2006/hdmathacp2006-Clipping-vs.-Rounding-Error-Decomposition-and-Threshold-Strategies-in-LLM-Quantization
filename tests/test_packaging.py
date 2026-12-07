"""Submission gate tests for byte-preserving snapshots."""

import hashlib
import json
from zipfile import ZipFile

import pytest

from scripts.package_submission import build_archive


def sample_snapshot(tmp_path, content):
    folder = tmp_path / "data/saved_runs/test"
    folder.mkdir(parents=True)
    snapshot = folder / "snapshot.json"
    snapshot.write_bytes(content)
    digest = hashlib.sha256(content).hexdigest()
    (folder / "manifest.json").write_text(json.dumps({"files": {"snapshot.json": digest}}), encoding="utf-8")
    return snapshot


def test_packager_rejects_unexpected_crlf_and_preserves_previous_zip(tmp_path):
    snapshot = sample_snapshot(tmp_path, b'{\n  "ok": true\n}\n')
    archive = tmp_path / "release.zip"
    build_archive(tmp_path, archive)
    previous = archive.read_bytes()
    snapshot.write_bytes(snapshot.read_bytes().replace(b"\n", b"\r\n"))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        build_archive(tmp_path, archive)
    assert archive.read_bytes() == previous


def test_packager_preserves_valid_crlf_and_excludes_assessments(tmp_path):
    content = b'{\r\n  "ok": true\r\n}\r\n'
    sample_snapshot(tmp_path, content)
    report = tmp_path / "report"
    report.mkdir()
    (report / "danh_gia_do_an (1).md").write_text("review", encoding="utf-8")
    output = tmp_path / "release.zip"
    build_archive(tmp_path, output)
    with ZipFile(output) as archive:
        assert archive.read("doan-A3-01/data/saved_runs/test/snapshot.json") == content
        assert len(archive.namelist()) == 2


def test_packager_rejects_snapshot_data_written_before_its_manifest(tmp_path):
    sample_snapshot(tmp_path, b'{"ok": true}')
    orphan = tmp_path / "data/saved_runs/unconfirmed.json"
    orphan.write_text("{}", encoding="utf-8")
    with pytest.raises(ValueError, match="without a manifest"):
        build_archive(tmp_path, tmp_path / "release.zip")

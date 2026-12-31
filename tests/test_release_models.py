"""scripts/release_models.py: fetch places only hash-verified files and fails closed."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import release_models as rm  # noqa: E402


@pytest.fixture
def repo(tmp_path, monkeypatch):
    files = {"data/models/a.pkl": b"alpha", "data/models/idx/index.faiss": b"index"}
    lines = [f"{hashlib.sha256(b).hexdigest()}  {p}" for p, b in files.items()]
    manifest = tmp_path / "data" / "models" / "MANIFEST.sha256"
    manifest.parent.mkdir(parents=True)
    manifest.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")  # CRLF, as on Windows
    remote = tmp_path / "remote"
    remote.mkdir()
    for p, b in files.items():
        (remote / rm.asset_name(p)).write_bytes(b)
    monkeypatch.setattr(rm, "ROOT", tmp_path)
    monkeypatch.setattr(rm, "MANIFEST", manifest)
    calls = []

    def fake_download(url: str, dest: Path, attempts: int = 3) -> None:
        calls.append(url)
        dest.write_bytes((remote / url.rsplit("/", 1)[1]).read_bytes())

    monkeypatch.setattr(rm, "_download", fake_download)
    return tmp_path, remote, calls


def test_asset_name_flattens_and_tag_ignores_line_endings(repo):
    root, _, _ = repo
    assert rm.asset_name("data/models/x/index.faiss") == "models__x__index.faiss"
    crlf = rm.release_tag()
    rm.MANIFEST.write_text(rm.MANIFEST.read_text("utf-8").replace("\r\n", "\n"), "utf-8")
    assert rm.release_tag() == crlf and crlf.startswith("models-")


def test_fetch_downloads_once_then_uses_cache(repo):
    root, _, calls = repo
    assets = root / ".model-assets"
    assert rm.fetch(assets, offline=False, base_url="https://x/rel") == 2
    assert (root / "data/models/idx/index.faiss").read_bytes() == b"index"
    rm.verify()
    assert rm.fetch(assets, offline=True, base_url="https://x/rel") == 0
    assert len(calls) == 2


def test_offline_cache_miss_fails_closed(repo):
    root, _, calls = repo
    with pytest.raises(SystemExit, match="MISSING in cache"):
        rm.fetch(root / ".model-assets", offline=True, base_url="https://x/rel")
    assert calls == []


def test_tampered_release_asset_is_rejected(repo):
    root, remote, _ = repo
    (remote / "models__a.pkl").write_bytes(b"evil")
    with pytest.raises(SystemExit, match="HASH MISMATCH"):
        rm.fetch(root / ".model-assets", offline=False, base_url="https://x/rel")
    assert not (root / ".model-assets" / "models__a.pkl").exists()
    assert not (root / "data/models/a.pkl").exists()


def test_corrupt_cache_entry_is_redownloaded(repo):
    root, _, calls = repo
    assets = root / ".model-assets"
    rm.fetch(assets, offline=False, base_url="https://x/rel")
    (assets / "models__a.pkl").write_bytes(b"bitrot")
    assert rm.fetch(assets, offline=False, base_url="https://x/rel") == 1


def test_verify_reports_drift(repo):
    root, _, _ = repo
    rm.fetch(root / ".model-assets", offline=False, base_url="https://x/rel")
    (root / "data/models/a.pkl").write_bytes(b"changed")
    with pytest.raises(SystemExit, match="mismatch data/models/a.pkl"):
        rm.verify()


def test_manifest_rejects_paths_outside_data(tmp_path):
    bad = tmp_path / "M"
    bad.write_text("0" * 64 + "  data/../etc/passwd\n", "utf-8")
    with pytest.raises(ValueError):
        rm.read_manifest(bad)

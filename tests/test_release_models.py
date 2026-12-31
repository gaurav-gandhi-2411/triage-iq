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
    monkeypatch.setenv("HF_TOKEN", "test-token-not-real")
    calls = []

    def fake_download(url: str, dest: Path, token: str, attempts: int = 3) -> None:
        assert token == "test-token-not-real"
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


def test_default_source_is_the_private_hf_dataset_at_the_manifest_tag(repo, monkeypatch):
    root, _, calls = repo
    rm.fetch(root / ".model-assets", offline=False)
    tag = rm.release_tag()
    assert calls and all(
        u.startswith(f"https://huggingface.co/datasets/{rm.HF_REPO}/resolve/{tag}/") for u in calls
    )
    src = Path(rm.__file__).read_text("utf-8")
    assert "releases/download" not in src and "github.com/" not in src  # no public fallback
    assert "storage.googleapis" not in src and "gs://" not in src


def test_missing_token_fails_before_any_request(repo, monkeypatch):
    root, _, calls = repo
    monkeypatch.delenv("HF_TOKEN")
    with pytest.raises(SystemExit, match="HF_TOKEN is not set.*no public or Cloud Storage"):
        rm.fetch(root / ".model-assets", offline=False, base_url="https://x/rel")
    assert calls == []


def test_full_cache_needs_no_token(repo, monkeypatch):
    root, _, _ = repo
    assets = root / ".model-assets"
    rm.fetch(assets, offline=False, base_url="https://x/rel")
    monkeypatch.delenv("HF_TOKEN")
    assert rm.fetch(assets, offline=False, base_url="https://x/rel") == 0


class _Resp:
    def __init__(self, body: bytes) -> None:
        self.body = body

    def __enter__(self):
        import io

        return io.BytesIO(self.body)

    def __exit__(self, *a) -> None:
        return None


def test_token_is_sent_but_not_forwarded_on_redirect(tmp_path, monkeypatch):
    seen = []

    def fake_urlopen(req, timeout):
        seen.append(req)
        return _Resp(b"data")

    monkeypatch.setattr(rm.urllib.request, "urlopen", fake_urlopen)
    rm._download("https://huggingface.co/datasets/x/resolve/t/f", tmp_path / "f", "tok")
    req = seen[0]
    assert req.unredirected_hdrs.get("Authorization") == "Bearer tok"
    assert "Authorization" not in req.headers  # urllib copies req.headers onto redirects
    assert (tmp_path / "f").read_bytes() == b"data"


@pytest.mark.parametrize("code", [401, 403, 404])
def test_auth_and_missing_tag_errors_are_not_retried(tmp_path, monkeypatch, code):
    import urllib.error

    attempts = []

    def fake_urlopen(req, timeout):
        attempts.append(1)
        raise urllib.error.HTTPError(req.full_url, code, "x", {}, None)

    monkeypatch.setattr(rm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(rm.time, "sleep", lambda s: None)
    with pytest.raises(SystemExit, match=f"HTTP {code}"):
        rm._download("https://h/resolve/t/models__a.pkl", tmp_path / "a", "tok")
    assert len(attempts) == 1
    assert not (tmp_path / "a").exists() and not (tmp_path / "a.part").exists()


def test_manifest_rejects_paths_outside_data(tmp_path):
    bad = tmp_path / "M"
    bad.write_text("0" * 64 + "  data/../etc/passwd\n", "utf-8")
    with pytest.raises(ValueError):
        rm.read_manifest(bad)

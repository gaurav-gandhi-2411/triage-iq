"""The service refuses to start when an image-baked model file does not match MANIFEST.sha256.

The .pkl/.joblib artifacts are unpickled at startup, which runs code. The check used to log
ARTIFACT_DRIFT and carry on, so a drifted file was loaded anyway. These tests plant each failure
and expect startup to stop before any loader is called.
"""

from __future__ import annotations

import hashlib
import importlib
import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from triage_iq.api import loader
from triage_iq.models import component_classifier as cc

pytestmark = pytest.mark.real_manifest_check

ROOT = Path(__file__).resolve().parents[1]
FILES = {
    "models/component_classifier_microsoft_vscode.pkl": b"pickled classifier bytes",
    "processed/microsoft_vscode_temporal_train.parquet": b"parquet bytes",
}


def _data_dir(tmp_path: Path) -> Path:
    data = tmp_path / "data"
    lines = []
    for rel, body in FILES.items():
        p = data / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(body)
        lines.append(f"{hashlib.sha256(body).hexdigest()}  data/{rel}")
    (data / "models" / "MANIFEST.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return data


@pytest.fixture
def loads(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record every classifier load: none may happen once the check fails."""
    seen: list[str] = []

    def record(models_dir: Path, *a: object, **kw: object) -> None:
        seen.append("loaded")
        raise AssertionError("a model was loaded after the manifest check should have failed")

    for name in ("load_classifier", "load_family_v2_classifier", "load_sig_v1_classifier"):
        monkeypatch.setattr(cc, name, record)
    return seen


def test_matching_files_pass(tmp_path: Path) -> None:
    loader._check_manifest_drift(_data_dir(tmp_path))


def test_planted_mismatch_stops_load_all_before_any_model_loads(
    tmp_path: Path, loads: list[str]
) -> None:
    data = _data_dir(tmp_path)
    (data / "models" / "component_classifier_microsoft_vscode.pkl").write_bytes(b"tampered")
    with pytest.raises(loader.ArtifactDriftError, match="sha256 mismatch"):
        loader.ModelStore.load_all(data_dir=data, groq_api_key="k")
    assert loads == []


def test_planted_mismatch_stops_service_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, loads: list[str]
) -> None:
    """Through the real FastAPI lifespan: the app does not come up, so the revision never serves."""
    data = _data_dir(tmp_path)
    (data / "processed" / "microsoft_vscode_temporal_train.parquet").write_bytes(b"tampered")
    app_module = importlib.import_module("triage_iq.api.app")  # not the FastAPI object `app`
    cfg = SimpleNamespace(
        rate_limit_enabled=False,
        llm_cache_enabled=False,
        data_dir=data,
        groq_api_key=SecretStr("k"),
        triage_max_tokens=256,
    )
    monkeypatch.setattr(app_module, "get_settings", lambda: cfg)
    with pytest.raises(loader.ArtifactDriftError, match="refusing to start"), TestClient(
        app_module.app
    ):
        pass
    assert loads == []


@pytest.mark.parametrize(
    ("plant", "message"),
    [
        (lambda d: (d / "models" / "component_classifier_microsoft_vscode.pkl").unlink(), "missing"),
        (lambda d: (d / "models" / "MANIFEST.sha256").unlink(), "not found"),
        (lambda d: (d / "models" / "MANIFEST.sha256").write_text("\n"), "lists no artifacts"),
        (lambda d: (d / "models" / "MANIFEST.sha256").write_text("abc data/x.pkl\n"), "malformed"),
    ],
    ids=["file-missing", "manifest-missing", "manifest-empty", "manifest-malformed"],
)
def test_every_unverifiable_state_fails_closed(tmp_path: Path, plant, message: str) -> None:
    data = _data_dir(tmp_path)
    plant(data)
    with pytest.raises(loader.ArtifactDriftError, match=message):
        loader._check_manifest_drift(data)


def test_the_committed_manifest_parses_under_the_strict_rules() -> None:
    """The real manifest must not be rejected as malformed, or every deploy would fail to start."""
    lines = (ROOT / "data" / "models" / "MANIFEST.sha256").read_text("utf-8").split("\n")
    entries = [ln for ln in lines if ln.strip()]
    assert entries
    for ln in entries:
        assert re.fullmatch(r"[0-9a-f]{64}  data/(models|processed)/\S+", ln.strip()), ln

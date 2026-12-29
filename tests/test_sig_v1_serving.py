"""TRIAGE_K8S_CLASSIFIER=sig_v1 (D98.1): loader, fail-closed checks, startup wiring, parity script.

Network-free and hermetic: every artifact is a tiny synthetic bundle written under tmp_path.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from triage_iq.api import loader
from triage_iq.models import component_classifier as cc
from triage_iq.models import triage

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import verify_sig_v1_serving as parity  # noqa: E402

FLAG = "TRIAGE_K8S_CLASSIFIER"
CLASSES = ["sig/node", "sig/network", "other"]


def _bundle(kind: str = "tfidf_lr_k8s_sig_v1") -> dict:
    texts = ["kubelet pod", "kubelet node", "dns service", "service proxy", "docs typo", "typo"]
    y = ["sig/node", "sig/node", "sig/network", "sig/network", "other", "other"]
    vec = TfidfVectorizer()
    model = LogisticRegression(random_state=42).fit(vec.fit_transform(texts), y)
    return {"model_kind": kind, "vectorizer": vec, "model": model, "classes": CLASSES}


def _write(tmp_path: Path, *, listed: bool = True, sha: str | None = None, **kw: str) -> Path:
    f = tmp_path / cc.SIG_V1_FILENAME
    joblib.dump(_bundle(**kw), f)
    digest = sha or hashlib.sha256(f.read_bytes()).hexdigest()
    line = f"{digest}  data/models/{cc.SIG_V1_FILENAME}\n" if listed else ""
    (tmp_path / "MANIFEST.sha256").write_text(line, encoding="utf-8")
    return f


def test_loads_with_the_training_recipe_and_other_can_rank_first(tmp_path: Path) -> None:
    _write(tmp_path)
    clf = cc.load_sig_v1_classifier(tmp_path)
    assert clf.uses_raw_body_text and list(clf.classes_()) == CLASSES
    assert clf.serving_text("T", "x" * 5000) == "T\n" + "x" * 4000
    p = clf.predict_proba_calibrated(pd.Series(["docs typo"]))
    assert clf.classes_()[p[0].argmax()] == "other"


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"listed": False}, "0 entries"),
        ({"sha": "0" * 64}, "sha256"),
        ({"kind": "tfidf_lr_family_only_v2"}, "model_kind"),
    ],
)
def test_bad_bundle_fails_closed(tmp_path: Path, kwargs: dict, match: str) -> None:
    _write(tmp_path, **kwargs)
    with pytest.raises(cc.K8sClassifierArtifactError, match=match):
        cc.load_sig_v1_classifier(tmp_path)


def test_missing_file_and_missing_manifest_fail_closed(tmp_path: Path) -> None:
    with pytest.raises(cc.K8sClassifierArtifactError, match="unreadable"):
        cc.load_sig_v1_classifier(tmp_path)
    _write(tmp_path).unlink()
    with pytest.raises(cc.K8sClassifierArtifactError, match="cannot read"):
        cc.load_sig_v1_classifier(tmp_path)


def test_hash_is_checked_before_unpickling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _write(tmp_path, sha="0" * 64)
    monkeypatch.setattr(cc.joblib, "load", lambda *a: pytest.fail("unpickled an unverified file"))
    with pytest.raises(cc.K8sClassifierArtifactError, match="sha256"):
        cc.load_sig_v1_classifier(tmp_path)


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stub everything load_all builds and record which classifier loader each repo used."""
    seen: list[str] = []

    def served(models_dir: Path, slug: str) -> str:
        seen.append(f"served:{slug}")
        return "clf"

    def sig(models_dir: Path) -> str:
        seen.append("sig_v1")
        return "clf"

    monkeypatch.setattr(cc, "load_classifier", served)
    monkeypatch.setattr(cc, "load_sig_v1_classifier", sig)
    monkeypatch.setattr(triage, "TriageAssistant", lambda **kw: object())
    for name in ("_load_detector", "_load_predictor", "_load_train"):
        monkeypatch.setattr(loader, name, lambda *a, **kw: None)
    for flag in (FLAG, "TRIAGE_VSCODE_CLASSIFIER", "TRIAGE_K8S_INDEX", "TRIAGE_VSCODE_INDEX",
                 "TRIAGE_PRIORITY_MODEL", "TRIAGE_RESOLUTION_EVIDENCE",
                 "TRIAGE_K8S_RECENT_MEDIAN", "TRIAGE_RATE_LIMIT_FALLBACK"):  # fmt: skip
        monkeypatch.delenv(flag, raising=False)
    return seen


@pytest.mark.parametrize(
    ("value", "k8s"),
    [(None, "served:kubernetes_kubernetes"), ("", "served:kubernetes_kubernetes"),
     ("sig_v1", "sig_v1")],
)  # fmt: skip
def test_flag_selects_the_k8s_loader_and_leaves_vscode_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str], value: str | None, k8s: str
) -> None:
    if value is not None:
        monkeypatch.setenv(FLAG, value)
    loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")
    assert calls == ["served:microsoft_vscode", k8s]


def test_bad_value_raises_out_of_load_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    monkeypatch.setenv(FLAG, "sig_v2")
    with pytest.raises(cc.K8sClassifierArtifactError, match="expected unset"):
        loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")


def test_bundle_failure_is_not_skipped_by_load_all(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, calls: list[str]
) -> None:
    def broken(models_dir: Path) -> Any:
        raise cc.K8sClassifierArtifactError("bad bundle")

    monkeypatch.setattr(cc, "load_sig_v1_classifier", broken)
    monkeypatch.setenv(FLAG, "sig_v1")
    with pytest.raises(cc.K8sClassifierArtifactError, match="bad bundle"):
        loader.ModelStore.load_all(data_dir=tmp_path, groq_api_key="k")


def test_parity_script_passes_on_matching_probs_and_fails_on_drift(tmp_path: Path) -> None:
    bundle = _write(tmp_path)
    clf = cc.load_sig_v1_classifier(tmp_path)
    issues = pd.DataFrame(
        {"number": [1, 2], "title": ["kubelet pod", None], "body": [None, "dns service"]}
    )
    texts = pd.Series(["kubelet pod\n", "\ndns service"])
    probs = pd.DataFrame(clf.predict_proba_calibrated(texts), columns=CLASSES)
    probs.insert(0, "number", [1, 2])
    issues.to_parquet(tmp_path / "issues.parquet")
    argv = ["--bundle", str(bundle), "--probs", str(tmp_path / "p.parquet"),
            "--issues", str(tmp_path / "issues.parquet"), "--out", str(tmp_path / "o.json")]  # fmt: skip
    probs.to_parquet(tmp_path / "p.parquet")
    assert parity.main(argv) == 0
    for bad in (probs["other"] + 1e-3, np.nan):
        probs.assign(other=bad).to_parquet(tmp_path / "p.parquet")
        assert parity.main(argv) == 1
    probs.assign(number=[1, 3]).to_parquet(tmp_path / "p.parquet")
    assert parity.main(argv) == 2

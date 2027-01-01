"""Model loading for the triage API.

Loads all per-repo models once at startup and caches them as app state.
Models are intentionally not reloaded between requests.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


@contextmanager
def _timed(step: str):
    """Log wall-clock ms for one startup step (prod cold-start profiling, see PR notes)."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        logger.info("startup_step %s took %.1f ms", step, ms, extra={"step": step, "ms": ms})


_REPO_SLUGS = {
    "microsoft/vscode": "microsoft_vscode",
    "kubernetes/kubernetes": "kubernetes_kubernetes",
}


@dataclass
class RepoBundle:
    classifier: Any
    detector: Any
    predictor: Any
    train_df: pd.DataFrame
    assistant: Any


# v2 (2026-10): k8s Q re-calibrated on features actually served post-#150 (query-embedding emb_*),
# vscode entry carried over byte-identical. The v1 file (cqr_conformal_adjustments.json) is no longer
# read at serving; it stays published only because the eval artifact fingerprint pins it.
CQR_ADJUSTMENTS_FILENAME = "cqr_conformal_adjustments_v2.json"


def _load_conformal_adjustments(models_dir: Path) -> dict[str, dict]:
    """Load per-repo CQR conformal adjustments from JSON (CQR_ADJUSTMENTS_FILENAME).

    Returns a dict keyed by repo canonical name (e.g. "microsoft/vscode").
    Returns empty dict and logs a warning if the file is missing or invalid.
    Falls back gracefully — callers must handle missing repos.
    """
    import json
    p = models_dir / CQR_ADJUSTMENTS_FILENAME
    if not p.exists():
        logger.warning(
            "%s not found at %s — "
            "resolution_interval_conformal will be None for all repos. "
            "Upload the file to GCS and rebuild the image to enable conformal intervals.",
            CQR_ADJUSTMENTS_FILENAME,
            p,
        )
        return {}
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception as exc:
        logger.warning(
            "Failed to parse %s: %s — falling back to raw intervals",
            CQR_ADJUSTMENTS_FILENAME,
            exc,
        )
        return {}

    result: dict[str, dict] = {}
    repos_data = raw.get("repos", {})
    target_coverage = float(raw.get("target_coverage", 0.80))

    for repo, data in repos_data.items():
        # vscode has split sub-dicts; kubernetes has a flat dict
        if "40_60" in data:
            adj = data["40_60"]
        elif "30_70" in data:
            adj = data["30_70"]
        else:
            adj = data  # flat dict (kubernetes case)
        result[repo] = {
            "q_adjustment_hours": float(adj["q_adjustment_hours"]),
            "target_coverage": target_coverage,
            "empirical_coverage": float(adj["empirical_test_coverage"]),
            "coverage_ci95_lower": float(adj["coverage_ci95_lower"]),
            "coverage_ci95_upper": float(adj["coverage_ci95_upper"]),
        }
        logger.info(
            "Conformal adjustment loaded for %s: Q=%.4fh empirical_coverage=%.3f [%.3f, %.3f]",
            repo,
            result[repo]["q_adjustment_hours"],
            result[repo]["empirical_coverage"],
            result[repo]["coverage_ci95_lower"],
            result[repo]["coverage_ci95_upper"],
        )

    return result


class ModelStore:
    """Per-repo model bundles, loaded once at startup."""

    def __init__(
        self,
        bundles: dict[str, RepoBundle],
        start_time: float,
        conformal_adjustments: dict[str, dict] | None = None,
    ) -> None:
        self._bundles = bundles
        self.start_time = start_time
        self.conformal_adjustments: dict[str, dict] = conformal_adjustments if conformal_adjustments is not None else {}

    @property
    def repos(self) -> list[str]:
        return list(self._bundles.keys())

    def get(self, repo: str) -> RepoBundle:
        if repo not in self._bundles:
            raise KeyError(f"Repo '{repo}' not loaded. Available: {self.repos}")
        return self._bundles[repo]

    @classmethod
    def load_all(
        cls,
        data_dir: Path | None = None,
        groq_api_key: str | None = None,
        cache=None,
        max_tokens: int | None = None,
    ) -> ModelStore:
        import time

        from triage_iq.model_config import TRIAGE_FALLBACK_MODEL
        from triage_iq.models.triage import TriageAssistant

        if data_dir is None:
            data_dir = Path(__file__).parent.parent.parent.parent / "data"
        data_dir = Path(data_dir)
        models_dir = data_dir / "models"
        processed_dir = data_dir / "processed"

        with _timed("manifest_drift_check"):
            _check_manifest_drift(data_dir)  # fail closed: raises before any file is unpickled

        key = (groq_api_key if groq_api_key else os.environ.get("GROQ_API_KEY", "")).strip()
        # 2026-08-29: single source of truth is Settings.triage_max_tokens (config.py); this
        # env fallback exists so direct callers (scripts, tests) that don't build a Settings
        # object still get the same documented default instead of TriageAssistant's own bare
        # constructor default. See config.py's triage_max_tokens comment for the incident.
        effective_max_tokens = (
            max_tokens if max_tokens is not None else int(os.environ.get("TRIAGE_MAX_TOKENS", "2048"))
        )
        # Serving path only: bound the LLM stage so a Groq rate limit degrades to the
        # signals-only plan instead of stalling the request (default 15 s, ~5x the 2.8-3.1 s
        # unthrottled median). Scripts/recorder construct TriageAssistant directly: unbounded.
        llm_time_budget_s = float(os.environ.get("TRIAGE_LLM_TIME_BUDGET_S", "15"))

        # Loaded first: the served interval is the conformal one and is fixed before synthesis.
        with _timed("conformal_adjustments"):
            conformal = _load_conformal_adjustments(models_dir)

        # Outside the loop: a mistyped flag must raise, not skip a repo.
        recent_median = _flag("TRIAGE_K8S_RECENT_MEDIAN")
        score_shares = _flag("TRIAGE_PROMPT_SCORE_SHARES")
        fallback_model = TRIAGE_FALLBACK_MODEL if _flag("TRIAGE_RATE_LIMIT_FALLBACK") else None

        bundles: dict[str, RepoBundle] = {}
        for repo, slug in _REPO_SLUGS.items():
            try:
                logger.info("Loading models for %s …", repo)
                from triage_iq.models.component_classifier import (
                    FamilyV2ArtifactError,
                    K8sClassifierArtifactError,
                    load_classifier,
                    load_family_v2_classifier,
                    load_sig_v1_classifier,
                )
                # Any: the loaders return different classes sharing the duck-typed
                # predict_proba_calibrated/classes_ interface that RepoBundle.classifier holds.
                clf: Any
                with _timed(f"{slug}.classifier"):
                    if slug == "microsoft_vscode" and _family_v2_requested():
                        clf = load_family_v2_classifier(models_dir)
                    elif slug == _K8S_SLUG and _k8s_sig_v1_requested():
                        clf = load_sig_v1_classifier(models_dir)
                    else:
                        clf = load_classifier(models_dir, slug)
                with _timed(f"{slug}.detector(bge+faiss)"):
                    det = _load_detector(
                        models_dir,
                        slug,
                        v2=_k8s_index_v2_requested(slug),
                        vscode_dirname=_vscode_index_dirname(slug),
                    )
                with _timed(f"{slug}.predictor"):
                    pred = _load_predictor(models_dir, slug)
                with _timed(f"{slug}.train_parquet"):
                    train_df = _load_train(processed_dir, slug)
                priority_model = (
                    _load_priority_model(models_dir, slug)
                    if os.environ.get("TRIAGE_PRIORITY_MODEL") == "1"
                    and slug in _PRIORITY_MODEL_SLUGS
                    else None
                )
                resolution_evidence = (
                    _load_resolution_evidence(models_dir, slug)
                    if os.environ.get("TRIAGE_RESOLUTION_EVIDENCE") == "1"
                    and slug in _RESOLUTION_EVIDENCE_SLUGS
                    else None
                )
                asst = TriageAssistant(
                    repo=repo,
                    classifier=clf,
                    detector=det,
                    predictor=pred,
                    train_df=train_df,
                    groq_api_key=key,
                    cache=cache,
                    max_tokens=effective_max_tokens,
                    conformal_adjustment=conformal.get(repo),
                    llm_time_budget_s=llm_time_budget_s,
                    classifier_decides_component=(
                        os.environ.get("TRIAGE_CLASSIFIER_DECIDES_COMPONENT") == "1"
                    ),
                    priority_model=priority_model,
                    resolution_evidence=resolution_evidence,
                    serve_recent_median=recent_median and slug == "kubernetes_kubernetes",
                    fallback_model=fallback_model,
                    prompt_score_shares=score_shares,
                )
                bundles[repo] = RepoBundle(clf, det, pred, train_df, asst)
                logger.info("Loaded %s — OK", repo)
            except FamilyV2ArtifactError:
                raise  # fail closed: the operator asked for family_v2, never skip or fall back
            except K8sClassifierArtifactError:
                raise  # fail closed: the operator asked for sig_v1, never skip or fall back
            except K8sIndexArtifactError:
                raise  # fail closed: the operator asked for the v2 index, never skip or fall back
            except VscodeIndexArtifactError:
                raise  # fail closed: the operator asked for a vscode index, never skip or fall back
            except Exception as exc:
                logger.error("Failed to load %s: %s — skipping", repo, exc)

        if not bundles:
            raise RuntimeError("No repo models could be loaded; check data/models/")

        return cls(bundles, start_time=time.monotonic(), conformal_adjustments=conformal)


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------

# Phase 3b flag 1: only k8s has a priority model (vscode has no priority labels).
_PRIORITY_MODEL_SLUGS = frozenset({"kubernetes_kubernetes"})


def _flag(name: str) -> bool:
    """An off-by-default switch: unset/empty = off, "1" = on. Any other value is a typo and raises
    rather than silently serving the default.

    TRIAGE_K8S_RECENT_MEDIAN (ADR-0074, D97.2): k8s serves the 2023-2025 closed-issue median (35.1 d)
    and its fixed interval instead of the training-window median (3.0 d).
    TRIAGE_RATE_LIMIT_FALLBACK (D97.3): a 429 from TRIAGE_MODEL is retried on TRIAGE_FALLBACK_MODEL.
    TRIAGE_PROMPT_SCORE_SHARES (D99.2): the prompt says that the scores of a softmax classifier
    (family_v2, sig_v1) sum to 1; the one-vs-rest classifiers keep their text.
    """
    v = os.environ.get(name, "")
    if v in ("", "1"):
        return v == "1"
    raise ValueError(f"{name}={v!r}: expected unset or '1'")


def _family_v2_requested() -> bool:
    """TRIAGE_VSCODE_CLASSIFIER: unset/empty = the served pickle; "family_v2" = the retrained
    bundle (vscode only). Any other value is a typo and raises rather than silently serving the
    default."""
    from triage_iq.models.component_classifier import FamilyV2ArtifactError

    v = os.environ.get("TRIAGE_VSCODE_CLASSIFIER", "")
    if v in ("", "family_v2"):
        return v == "family_v2"
    # FamilyV2ArtifactError so load_all's per-repo "skip on error" does not swallow it
    raise FamilyV2ArtifactError(f"TRIAGE_VSCODE_CLASSIFIER={v!r}: expected unset or 'family_v2'")


def _k8s_sig_v1_requested() -> bool:
    """TRIAGE_K8S_CLASSIFIER (D98.1): unset/empty = the served pickle; "sig_v1" = the sig/* bundle
    (kubernetes only). Any other value is a typo and raises rather than silently serving the
    default."""
    from triage_iq.models.component_classifier import K8sClassifierArtifactError

    v = os.environ.get("TRIAGE_K8S_CLASSIFIER", "")
    if v in ("", "sig_v1"):
        return v == "sig_v1"
    raise K8sClassifierArtifactError(f"TRIAGE_K8S_CLASSIFIER={v!r}: expected unset or 'sig_v1'")


class K8sIndexArtifactError(RuntimeError):
    """TRIAGE_K8S_INDEX was set to something unusable; load_all re-raises it (fail closed)."""


_K8S_SLUG = "kubernetes_kubernetes"
_K8S_INDEX_V2_DIRNAME = "similar_issue_index_kubernetes_kubernetes_bge_v2"


def _k8s_index_v2_requested(slug: str) -> bool:
    """TRIAGE_K8S_INDEX (D92.4): unset/empty = the served k8s index; "v2" = the candidate index
    in data/models/similar_issue_index_kubernetes_kubernetes_bge_v2/ (index.faiss + meta.pkl,
    sha256-checked against MANIFEST.sha256). Applies to kubernetes_kubernetes only; any other
    value is a typo and raises rather than silently serving the default."""
    v = os.environ.get("TRIAGE_K8S_INDEX", "")
    if v not in ("", "v2"):
        # K8sIndexArtifactError so load_all's per-repo "skip on error" does not swallow it
        raise K8sIndexArtifactError(f"TRIAGE_K8S_INDEX={v!r}: expected unset or 'v2'")
    return v == "v2" and slug == _K8S_SLUG


class VscodeIndexArtifactError(RuntimeError):
    """TRIAGE_VSCODE_INDEX was set to something unusable; load_all re-raises it (fail closed)."""


_VSCODE_SLUG = "microsoft_vscode"
# value of TRIAGE_VSCODE_INDEX -> directory under data/models/ (unset/empty = the served index)
_VSCODE_INDEX_DIRNAMES = {
    "served_dated": "similar_issue_index_microsoft_vscode_served_dated",
    "v2": "similar_issue_index_microsoft_vscode_bge_v2_dated",
}


def _vscode_index_dirname(slug: str) -> str | None:
    """TRIAGE_VSCODE_INDEX: unset/empty = the served vscode index (None); "served_dated" or "v2" =
    the candidate index directory in _VSCODE_INDEX_DIRNAMES (index.faiss + meta.pkl, sha256-checked
    against MANIFEST.sha256). Applies to microsoft_vscode only; any other value is a typo and
    raises rather than silently serving the default."""
    v = os.environ.get("TRIAGE_VSCODE_INDEX", "")
    if v and v not in _VSCODE_INDEX_DIRNAMES:
        # VscodeIndexArtifactError so load_all's per-repo "skip on error" does not swallow it
        raise VscodeIndexArtifactError(
            f"TRIAGE_VSCODE_INDEX={v!r}: expected unset, 'served_dated' or 'v2'"
        )
    return _VSCODE_INDEX_DIRNAMES.get(v) if slug == _VSCODE_SLUG else None


def _verify_index_v2_manifest(
    models_dir: Path,
    dirname: str,
    flag: str = "TRIAGE_K8S_INDEX=v2",
    error: type[RuntimeError] = K8sIndexArtifactError,
) -> None:
    """Check index.faiss and meta.pkl of models_dir/dirname against MANIFEST.sha256 (exactly one
    line each); a missing manifest, line or file, or a hash mismatch raises `error`.
    Runs BEFORE meta.pkl is unpickled."""
    import hashlib

    manifest = models_dir / "MANIFEST.sha256"
    try:
        parts = [ln.split(None, 1) for ln in manifest.read_text(encoding="utf-8").splitlines()]
    except OSError as e:
        raise error(f"{flag} but {manifest} is unreadable") from e
    for name in ("index.faiss", "meta.pkl"):
        suffix = f"/{dirname}/{name}"
        expected = [p[0].lower() for p in parts if len(p) == 2 and p[1].strip().endswith(suffix)]
        if len(expected) != 1:
            raise error(
                f"{flag} but {manifest} has {len(expected)} entries for "
                f"{dirname}/{name} (need exactly 1)"
            )
        path = models_dir / dirname / name
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as e:
            raise error(f"{flag} but cannot read {path}") from e
        if actual != expected[0]:
            raise error(f"{dirname}/{name} sha256 {actual} != MANIFEST {expected[0]}")


def _load_priority_model(models_dir: Path, slug: str):
    """Load the packaged P4 priority model; None (one warning) if missing or unreadable.

    Called once per repo at startup, so the warning is emitted once. None means the flag
    behaves exactly as if it were off. The artifact is image-baked, not in MANIFEST.sha256.
    """
    from triage_iq.models.priority import PriorityModel

    p = models_dir / f"priority_model_{slug}.joblib"
    if not p.exists():
        logger.warning(
            "TRIAGE_PRIORITY_MODEL=1 but artifact %s is missing: serving the LLM priority",
            p, extra={"event": "priority_model_missing", "repo_slug": slug},
        )
        return None
    try:
        return PriorityModel.load(p)
    except Exception as exc:
        logger.warning(
            "TRIAGE_PRIORITY_MODEL=1 but %s failed to load (%s): serving the LLM priority",
            p, exc, extra={"event": "priority_model_unreadable", "repo_slug": slug},
        )
        return None


# Phase 3b flag 2: evidence exists for k8s only until a refreshed vscode index exists.
_RESOLUTION_EVIDENCE_SLUGS = frozenset({"kubernetes_kubernetes"})


def _load_resolution_evidence(models_dir: Path, slug: str):
    """Load resolution_evidence_<slug>.parquet; None (one warning) if missing or unreadable.

    Called once per repo at startup, so the warning is emitted once. None means the flag
    behaves exactly as if it were off. The artifact is image-baked, not in MANIFEST.sha256.
    """
    from triage_iq.models.resolution_evidence import ResolutionEvidence

    p = models_dir / f"resolution_evidence_{slug}.parquet"
    if not p.exists():
        logger.warning(
            "TRIAGE_RESOLUTION_EVIDENCE=1 but artifact %s is missing: prompting without evidence",
            p, extra={"event": "resolution_evidence_missing", "repo_slug": slug},
        )
        return None
    try:
        ev = ResolutionEvidence.load(p)
    except Exception as exc:
        logger.warning(
            "TRIAGE_RESOLUTION_EVIDENCE=1 but %s failed to load (%s): prompting without evidence",
            p, exc, extra={"event": "resolution_evidence_unreadable", "repo_slug": slug},
        )
        return None
    if not ev.dated:  # v1 artifact: the as-of filter cannot be applied, so do not use it
        logger.warning(
            "TRIAGE_RESOLUTION_EVIDENCE=1 but %s has no item dates (v1): prompting without evidence",
            p, extra={"event": "resolution_evidence_undated", "repo_slug": slug},
        )
        return None
    return ev


def _load_detector(
    models_dir: Path, slug: str, v2: bool = False, vscode_dirname: str | None = None
):
    from triage_iq.models.similar_issues import SimilarIssueRetriever
    if v2:  # TRIAGE_K8S_INDEX=v2, k8s only: no fallback to the served index, ever
        _verify_index_v2_manifest(models_dir, _K8S_INDEX_V2_DIRNAME)
        try:
            det = SimilarIssueRetriever.load(str(models_dir / _K8S_INDEX_V2_DIRNAME))
        except Exception as e:
            raise K8sIndexArtifactError(
                f"TRIAGE_K8S_INDEX=v2 but {_K8S_INDEX_V2_DIRNAME} failed to load: {e}"
            ) from e
        logger.info("Loaded similar-issue index %s (TRIAGE_K8S_INDEX=v2)", _K8S_INDEX_V2_DIRNAME)
        return det
    if vscode_dirname:  # TRIAGE_VSCODE_INDEX set, vscode only: no fallback to the served index
        flag = "TRIAGE_VSCODE_INDEX"
        _verify_index_v2_manifest(models_dir, vscode_dirname, flag, VscodeIndexArtifactError)
        try:
            det = SimilarIssueRetriever.load(str(models_dir / vscode_dirname))
        except Exception as e:
            raise VscodeIndexArtifactError(f"{flag} but {vscode_dirname} failed to load: {e}") from e
        logger.info("Loaded similar-issue index %s (%s)", vscode_dirname, flag)
        return det
    p = models_dir / f"similar_issue_index_{slug}_bge"
    if p.exists():
        return SimilarIssueRetriever.load(str(p))
    # Transitional fallback for issue #3's cutover window: old-named GCS artifacts are kept
    # until the new names are verified serving in prod, so a candidate revision built from a
    # not-yet-updated image (or a local dev tree that hasn't re-pulled) still loads. Remove
    # once the dup_index_* GCS objects are deleted.
    legacy = models_dir / f"dup_index_{slug}_bge"
    if legacy.exists():
        logger.warning("Loaded similar-issue index from legacy path %s — see issue #3", legacy)
        return SimilarIssueRetriever.load(str(legacy))
    raise FileNotFoundError(f"Detector not found: {p} (legacy path {legacy} also missing)")


def _load_predictor(models_dir: Path, slug: str):
    from triage_iq.models.resolution import ResolutionTimePredictor
    p = models_dir / f"resolution_predictor_{slug}.pkl"
    if p.exists():
        return ResolutionTimePredictor.load(str(p))
    raise FileNotFoundError(f"Predictor not found: {p}")


def _load_train(processed_dir: Path, slug: str) -> pd.DataFrame:
    for suffix in ["temporal_train", "classifier_train", "train"]:
        p = processed_dir / f"{slug}_{suffix}.parquet"
        if p.exists():
            return pd.read_parquet(p)
    raise FileNotFoundError(f"No train split for {slug} in {processed_dir}")


class ArtifactDriftError(RuntimeError):
    """An image-baked artifact is missing or differs from MANIFEST.sha256: the service must not start."""


def _check_manifest_drift(data_dir: Path) -> None:
    """Refuse to start unless every artifact MANIFEST.sha256 lists is present and matches it.

    Runs before any model is loaded. The .pkl/.joblib files are unpickled, which runs code, so a
    file that differs from the manifest must never reach a loader. This used to log ARTIFACT_DRIFT
    and carry on, which loaded the drifted file anyway. It now fails closed: a missing, empty or
    malformed manifest, a missing file, or a sha256 mismatch all raise ArtifactDriftError, the
    lifespan startup fails, and Cloud Run keeps serving the previous revision.
    """
    import hashlib

    manifest = data_dir / "models" / "MANIFEST.sha256"
    if not manifest.is_file():
        raise ArtifactDriftError(
            f"ARTIFACT_DRIFT: MANIFEST.sha256 not found at {manifest}; refusing to load model files "
            "that cannot be verified. The image must ship data/models/MANIFEST.sha256."
        )

    lines = [ln.strip() for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ArtifactDriftError(f"ARTIFACT_DRIFT: {manifest} lists no artifacts")
    drifted: list[str] = []
    for line in lines:
        expected, sep, rel_path = line.partition("  ")
        if not sep or len(expected) != 64 or not rel_path:
            raise ArtifactDriftError(f"ARTIFACT_DRIFT: malformed MANIFEST.sha256 line: {line!r}")
        # rel_path is repo-relative (e.g. data/models/foo.pkl or data/processed/bar.parquet)
        p = data_dir / rel_path.removeprefix("data/")
        if not p.is_file():
            logger.error("ARTIFACT_DRIFT: missing %s", rel_path)
            drifted.append(f"{rel_path} (missing)")
            continue
        h = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):  # 1 MiB: files reach ~320 MiB
                h.update(chunk)
        actual = h.hexdigest()
        if actual != expected.lower():
            logger.error(
                "ARTIFACT_DRIFT: %s — manifest=%s actual=%s",
                rel_path, expected[:16], actual[:16],
            )
            drifted.append(f"{rel_path} (sha256 mismatch)")

    if drifted:
        raise ArtifactDriftError(
            f"ARTIFACT_DRIFT: {len(drifted)}/{len(lines)} artifact(s) do not match MANIFEST.sha256, "
            f"refusing to start: {', '.join(drifted)}"
        )
    logger.info("Manifest check: all %d artifacts verified OK", len(lines))

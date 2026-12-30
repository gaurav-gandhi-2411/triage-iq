"""TF-IDF + Logistic Regression baseline for component classification.

Trained per-repo since label vocabularies differ across projects.
"""

from __future__ import annotations

import hashlib
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit as _sigmoid
from scipy.special import softmax
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

logger = logging.getLogger(__name__)


class TemperatureScaler:
    """Single-parameter temperature calibrator for multi-class LR pipelines.

    Scales LR decision_function logits by 1/T before softmax.  Preserves
    argmax (test accuracy is unchanged by construction).  T < 1 sharpens
    distributions (fixes underconfidence); T > 1 flattens them.
    """

    def __init__(self, pipeline: Pipeline, T: float) -> None:
        self.pipeline = pipeline
        self.T = T

    def predict_proba(self, X: pd.Series) -> np.ndarray:
        X_tfidf = self.pipeline["tfidf"].transform(X)
        logits = self.pipeline["lr"].decision_function(X_tfidf)
        return softmax(logits / self.T, axis=1)


def _build_text(title: pd.Series, body: pd.Series) -> pd.Series:
    """Concatenate title and body for richer signal."""
    return title.fillna("").str.strip() + ". " + body.fillna("").str.strip()


class TFIDFComponentClassifier:
    """TF-IDF + Logistic Regression baseline for component classification."""

    def __init__(
        self,
        repo: str,
        max_features: int = 50_000,
        ngram_range: tuple = (1, 2),
    ) -> None:
        self.repo = repo
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.pipeline: Pipeline | None = None
        self.label_encoder: LabelEncoder | None = None
        self.calibrator: TemperatureScaler | None = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X_train: pd.Series,
        y_train: pd.Series,
        X_val: pd.Series | None = None,
        y_val: pd.Series | None = None,
    ) -> TFIDFComponentClassifier:
        self.label_encoder = LabelEncoder()
        y_enc = self.label_encoder.fit_transform(y_train)

        self.pipeline = Pipeline([
            (
                "tfidf",
                TfidfVectorizer(
                    max_features=self.max_features,
                    ngram_range=self.ngram_range,
                    stop_words="english",
                    strip_accents="unicode",
                    min_df=2,
                    sublinear_tf=True,
                ),
            ),
            (
                "lr",
                LogisticRegression(
                    class_weight="balanced",
                    max_iter=1000,
                    n_jobs=-1,
                    C=1.0,
                    solver="saga",
                ),
            ),
        ])

        t0 = time.perf_counter()
        self.pipeline.fit(X_train, y_enc)
        elapsed = time.perf_counter() - t0
        logger.info("Trained %s in %.1fs", self.repo, elapsed)

        if X_val is not None and y_val is not None:
            from sklearn.metrics import accuracy_score, f1_score
            y_val_enc = self.label_encoder.transform(y_val)
            y_pred = self.pipeline.predict(X_val)
            acc = accuracy_score(y_val_enc, y_pred)
            f1 = f1_score(y_val_enc, y_pred, average="macro", zero_division=0)
            logger.info("Val — accuracy=%.3f  macro_f1=%.3f", acc, f1)

        return self

    def predict(self, X: pd.Series) -> np.ndarray:
        assert self.pipeline is not None, "Model not fitted"
        assert self.label_encoder is not None
        encoded = self.pipeline.predict(X)
        return self.label_encoder.inverse_transform(encoded)

    def predict_encoded(self, X: pd.Series) -> np.ndarray:
        assert self.pipeline is not None
        return self.pipeline.predict(X)

    def predict_proba(self, X: pd.Series) -> np.ndarray:
        assert self.pipeline is not None
        return self.pipeline.predict_proba(X)

    def predict_proba_calibrated(self, X: pd.Series) -> np.ndarray:
        """Return calibrated probabilities; falls back to predict_proba if no calibrator is set."""
        if self.calibrator is not None:
            return self.calibrator.predict_proba(X)
        return self.predict_proba(X)

    def classes_(self) -> np.ndarray:
        assert self.label_encoder is not None
        return self.label_encoder.classes_

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "pipeline": self.pipeline,
            "label_encoder": self.label_encoder,
            "repo": self.repo,
            "max_features": self.max_features,
            "ngram_range": self.ngram_range,
            "calibrator": self.calibrator,
        }, path)
        logger.info("Saved model to %s", path)

    @classmethod
    def load(cls, path: str) -> TFIDFComponentClassifier:
        data = joblib.load(path)
        obj = cls(repo=data["repo"], max_features=data["max_features"],
                  ngram_range=data["ngram_range"])
        obj.pipeline = data["pipeline"]
        obj.label_encoder = data["label_encoder"]
        obj.calibrator = data.get("calibrator")
        return obj


class MultiLabelTFIDFComponentClassifier:
    """TF-IDF + one-vs-rest Logistic Regression, trained on ALL valid component labels per
    issue (not just the single collapsed one -- ADR-0036). Drop-in replacement for
    TFIDFComponentClassifier: identical public interface (predict/predict_proba/
    predict_proba_calibrated/classes_/save/load), so triage.py needs zero changes to
    consume this class -- only which .pkl gets loaded changes.

    Temperature calibration here is a single shared scalar T dividing every class's
    independent decision_function logit before sigmoid (not a softmax over classes, since
    OvR has no single normalized distribution) -- a shared positive T preserves the
    across-class ranking (sigmoid is monotonic), so argmax/argsort (top-1/top-3) are
    unchanged by calibration, verified empirically in scripts/calibrate_multilabel_classifier.py,
    not just assumed. T is optimized against top-1-confidence-vs-correctness NLL (what ECE
    measures), not full-matrix multi-label BCE -- the latter is dominated by true-negative
    classes and does not target the metric production actually reads.
    """

    def __init__(
        self,
        repo: str,
        max_features: int = 50_000,
        ngram_range: tuple = (1, 2),
    ) -> None:
        self.repo = repo
        self.max_features = max_features
        self.ngram_range = ngram_range
        self.vectorizer: TfidfVectorizer | None = None
        self.ovr: OneVsRestClassifier | None = None
        self.label_encoder: LabelEncoder | None = None
        self.T: float | None = None  # calibration temperature; None = uncalibrated

    def fit(self, X_train: pd.Series, Y_train_multihot: np.ndarray, classes: list[str]) -> MultiLabelTFIDFComponentClassifier:
        self.label_encoder = LabelEncoder()
        self.label_encoder.classes_ = np.array(classes)

        self.vectorizer = TfidfVectorizer(
            max_features=self.max_features, ngram_range=self.ngram_range,
            stop_words="english", strip_accents="unicode", min_df=2, sublinear_tf=True,
        )
        X_tfidf = self.vectorizer.fit_transform(X_train)
        self.ovr = OneVsRestClassifier(
            LogisticRegression(class_weight="balanced", max_iter=1000, n_jobs=-1, C=1.0, solver="liblinear"),
            n_jobs=-1,
        )
        self.ovr.fit(X_tfidf, Y_train_multihot)
        return self

    def _logits(self, X: pd.Series) -> np.ndarray:
        assert self.vectorizer is not None and self.ovr is not None
        return self.ovr.decision_function(self.vectorizer.transform(X))

    def predict_proba(self, X: pd.Series) -> np.ndarray:
        return _sigmoid(self._logits(X))

    def predict_proba_calibrated(self, X: pd.Series) -> np.ndarray:
        if self.T is None:
            return self.predict_proba(X)
        return _sigmoid(self._logits(X) / self.T)

    def predict(self, X: pd.Series) -> np.ndarray:
        proba = self.predict_proba_calibrated(X)
        assert self.label_encoder is not None
        return self.label_encoder.inverse_transform(proba.argmax(axis=1))

    def classes_(self) -> np.ndarray:
        assert self.label_encoder is not None
        return self.label_encoder.classes_

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({
            "repo": self.repo, "max_features": self.max_features, "ngram_range": self.ngram_range,
            "vectorizer": self.vectorizer, "ovr": self.ovr, "label_encoder": self.label_encoder,
            "T": self.T, "model_kind": "multilabel_ovr",
        }, path)
        logger.info("Saved multi-label model to %s", path)

    @classmethod
    def load(cls, path: str) -> MultiLabelTFIDFComponentClassifier:
        data = joblib.load(path)
        obj = cls(repo=data["repo"], max_features=data["max_features"], ngram_range=data["ngram_range"])
        obj.vectorizer = data["vectorizer"]
        obj.ovr = data["ovr"]
        obj.label_encoder = data["label_encoder"]
        obj.T = data.get("T")
        return obj


def load_classifier(
    models_dir: str | Path, slug: str
) -> TFIDFComponentClassifier | MultiLabelTFIDFComponentClassifier:
    """THE single entry point for loading a saved component classifier -- every caller (the
    live API, eval harness, one-off scripts) must go through this, not instantiate
    TFIDFComponentClassifier/MultiLabelTFIDFComponentClassifier.load() directly.

    Dispatches on the pkl's model_kind marker (ADR-0036: "multilabel_ovr" vs absent =>
    legacy single-label). Before this was centralized, 15 call sites each hardcoded
    TFIDFComponentClassifier.load() independently -- when the multi-label format shipped,
    every one of them became a latent KeyError, and only the 3 that happened to be
    exercised by the test suite were caught before someone hit it manually. One function,
    everyone uses it, a future format change can't fragment the same way again.
    """
    models_dir = Path(models_dir)
    for prefix in ("component_classifier", "tfidf_classifier"):
        p = models_dir / f"{prefix}_{slug}.pkl"
        if p.exists():
            kind = joblib.load(str(p)).get("model_kind")
            if kind == "multilabel_ovr":
                return MultiLabelTFIDFComponentClassifier.load(str(p))
            return TFIDFComponentClassifier.load(str(p))
    raise FileNotFoundError(f"No classifier for {slug} in {models_dir}")


# --- vscode family_v2 bundle (D92.1, ADR-0072/0073) ---------------------------------------------

FAMILY_V2_FILENAME = "component_classifier_microsoft_vscode_family_v2_2026-10-22.joblib"
FAMILY_V2_MODEL_KIND = "tfidf_lr_family_only_v2"
FAMILY_V2_BODY_CHARS = 4000  # the retrain window's text recipe (scripts/vscode_retrain_lib.assemble)


class FamilyV2ArtifactError(RuntimeError):
    """The family_v2 bundle is missing, unlisted in MANIFEST.sha256, hash-mismatched or malformed.

    Raised (never swallowed) at startup when TRIAGE_VSCODE_CLASSIFIER=family_v2: serving a
    different classifier than the one the operator asked for must fail the revision, not degrade.
    """


class FamilyV2Classifier:
    """The monthly-retrained vscode classifier (bundle kind tfidf_lr_family_only_v2).

    Same interface the top-3 code in TriageAssistant reads (predict_proba_calibrated / classes_).
    Probabilities are the plain LR softmax over the bundle classes, in bundle order. The bundle's
    abstention threshold (tau) and RAPS conformal set are NOT used: the response schema has no
    field for them, and the offline evaluation scored the plain top-3. `other` (absent from the
    model) and `tree-sitter-autoindent-candidate` (no positive training rows) are listed classes
    with probability exactly 0, so they never reach the top-3.

    Text recipe (train/serve parity): the model was trained and evaluated on
    ``title + "\\n" + raw_body[:4000]`` (RAW body, not preprocess.clean_text output).
    `serving_text` builds exactly that; TriageAssistant passes it the raw body (`body_raw`, set by
    /triage when TRIAGE_CLEAN_REQUEST_BODY=1, else the unmodified body). The separator is
    irrelevant to TF-IDF; the cleaning and the 4000-character cut are not (measured: serving the
    cleaned text changes the top-3 on 27% of the 1694 retrain holdout issues).
    """

    uses_raw_body_text = True  # marker read by TriageAssistant._collect_signals
    scores_sum_to_one = True  # softmax over all classes; read by TriageAssistant (D99.2)

    def __init__(self, bundle: dict) -> None:
        self.vectorizer = bundle["vectorizer"]
        self.model = bundle["model"]
        self.classes: list[str] = [str(c) for c in bundle["classes"]]
        self.tau = bundle.get("tau")  # unused at serving, kept for provenance
        self.conformal = bundle.get("conformal")  # unused at serving, kept for provenance
        self._cols = np.array([self.classes.index(str(c)) for c in self.model.classes_])

    @staticmethod
    def serving_text(title: str, raw_body: str) -> str:
        return title + "\n" + raw_body[:FAMILY_V2_BODY_CHARS]

    def predict_proba_calibrated(self, X: pd.Series) -> np.ndarray:
        """Probabilities aligned to classes_(); a class the model never saw gets 0."""
        out = np.zeros((len(X), len(self.classes)))
        out[:, self._cols] = self.model.predict_proba(self.vectorizer.transform(X))
        return out

    def classes_(self) -> np.ndarray:
        return np.array(self.classes)


def _load_verified_bundle(
    models_dir: str | Path,
    filename: str,
    model_kind: str,
    label: str,
    error: type[RuntimeError],
) -> dict:
    """Unpickle models_dir/filename only after its sha256 matches MANIFEST.sha256.

    The expected sha256 comes from models_dir/MANIFEST.sha256 (exactly one line for the bundle
    file name); a missing manifest, a missing line, a missing file, a hash mismatch or a wrong
    model_kind all raise `error`. The hash is checked BEFORE the file is unpickled.
    """
    models_dir = Path(models_dir)
    manifest, path = models_dir / "MANIFEST.sha256", models_dir / filename
    try:
        lines = manifest.read_text(encoding="utf-8").splitlines()
    except OSError as e:
        raise error(f"{label} requested but {manifest} is unreadable") from e
    parts = [ln.split(None, 1) for ln in lines]
    expected = [
        p[0].lower() for p in parts if len(p) == 2 and p[1].strip().endswith("/" + filename)
    ]
    if len(expected) != 1:
        raise error(
            f"{label} requested but {manifest} has {len(expected)} entries for "
            f"{filename} (need exactly 1)"
        )
    try:
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as e:
        raise error(f"{label} requested but cannot read {path}") from e
    if actual != expected[0]:
        raise error(f"{path.name} sha256 {actual} != MANIFEST {expected[0]}")
    bundle = joblib.load(path)
    if bundle.get("model_kind") != model_kind:
        raise error(f"{path.name} model_kind {bundle.get('model_kind')!r}")
    return bundle


def load_family_v2_classifier(models_dir: str | Path) -> FamilyV2Classifier:
    """Load the family_v2 bundle, failing closed (FamilyV2ArtifactError) on any doubt."""
    return FamilyV2Classifier(
        _load_verified_bundle(
            models_dir,
            FAMILY_V2_FILENAME,
            FAMILY_V2_MODEL_KIND,
            "family_v2",
            FamilyV2ArtifactError,
        )
    )


# --- kubernetes sig/* bundle (D98.1, ADR-0067) --------------------------------------------------

SIG_V1_FILENAME = "component_classifier_kubernetes_kubernetes_sig_v1_2026-10-20.joblib"
SIG_V1_MODEL_KIND = "tfidf_lr_k8s_sig_v1"


class K8sClassifierArtifactError(RuntimeError):
    """TRIAGE_K8S_CLASSIFIER is unusable: bad value, or a bundle that fails verification.

    Raised (never swallowed) at startup, for the same reason as FamilyV2ArtifactError.
    """


def load_sig_v1_classifier(models_dir: str | Path) -> FamilyV2Classifier:
    """Load the kubernetes sig/* bundle, failing closed (K8sClassifierArtifactError).

    Same interface and text recipe as family_v2, so it reuses FamilyV2Classifier. Unlike the
    vscode bundle, this model is trained on an `other` class (ADR-0067: the sig/* labels below the
    support threshold), so `other` can appear in the top-3. It is deliberately not suppressed.
    """
    return FamilyV2Classifier(
        _load_verified_bundle(
            models_dir,
            SIG_V1_FILENAME,
            SIG_V1_MODEL_KIND,
            "sig_v1",
            K8sClassifierArtifactError,
        )
    )

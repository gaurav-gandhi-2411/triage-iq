"""Offline parity check: frozen evaluation probabilities vs the serving path for the sig_v1 bundle.

Every number in --probs (column `number` + one column per bundle class) is scored one issue at a
time as serving does it: FamilyV2Classifier.serving_text(title, raw body), then
predict_proba_calibrated. A null title or body is "", as in qp1_tfidf_lr.load_split. Resident
memory is not reported: psutil is not a project dependency.

Usage:
  python scripts/verify_sig_v1_serving.py --bundle B.joblib --probs P.parquet \
      --issues derived/issues.parquet --out OUT.json
Exit 0 iff every ordered top-3 is identical and max |prob diff| <= 1e-6; 1 if not; 2 if the inputs
do not line up. --bundle is unpickled, so pass only a file you trust.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from triage_iq.models.component_classifier import SIG_V1_MODEL_KIND, FamilyV2Classifier

TOL = 1e-6


def compare(clf: FamilyV2Classifier, probs: pd.DataFrame, issues: pd.DataFrame) -> dict[str, Any]:
    """Score every issue in `probs` through the serving calls and compare with the frozen values.

    Raises ValueError if the class columns differ from the bundle's, a number is repeated, or a
    number has no issue row.
    """
    classes = [str(c) for c in clf.classes_()]
    if set(probs.columns) != {"number", *classes}:
        raise ValueError("--probs columns must be `number` plus exactly the bundle classes")
    if len(probs) == 0 or probs["number"].duplicated().any():
        raise ValueError("--probs is empty or repeats a number")
    by_number = issues.drop_duplicates("number").set_index("number")[["title", "body"]].fillna("")
    missing = probs.loc[~probs["number"].isin(by_number.index), "number"].tolist()
    if missing:
        raise ValueError(f"{len(missing)} numbers not in --issues, first {missing[:5]}")
    frozen = probs[classes].to_numpy(dtype=float)
    identical, max_diff, ms = 0, 0.0, []
    for number, expected in zip(probs["number"], frozen, strict=True):
        title, body = by_number.loc[number]
        t0 = time.perf_counter()
        got = clf.predict_proba_calibrated(pd.Series([clf.serving_text(title, body)]))[0]
        ms.append((time.perf_counter() - t0) * 1000.0)
        # the ordering TriageAssistant._collect_signals uses, applied to both sides
        identical += bool((np.argsort(got)[::-1][:3] == np.argsort(expected)[::-1][:3]).all())
        # np.maximum keeps a NaN, so a NaN in --probs fails the check instead of being ignored
        max_diff = float(np.maximum(max_diff, np.abs(got - expected).max()))
    return {
        "n": len(probs),
        "top3_labels_and_order_identical": identical,
        "max_abs_diff": max_diff,
        "ms_per_issue_p50": float(np.median(ms)),
        "pass": identical == len(probs) and max_diff <= TOL,
    }


def main(argv: list[str] | None = None) -> int:
    """CLI entry point; see the module docstring."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--bundle", type=Path, required=True)
    ap.add_argument("--probs", type=Path, required=True)
    ap.add_argument("--issues", type=Path, required=True, help="number, title, raw body")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    bundle = joblib.load(a.bundle)
    if bundle.get("model_kind") != SIG_V1_MODEL_KIND:
        print(f"model_kind {bundle.get('model_kind')!r} is not sig_v1", file=sys.stderr)
        return 2
    issues = pd.read_parquet(a.issues, columns=["number", "title", "body"])
    try:
        res = compare(FamilyV2Classifier(bundle), pd.read_parquet(a.probs), issues)
    except ValueError as e:
        print(e, file=sys.stderr)
        return 2
    res["bundle_bytes"] = a.bundle.stat().st_size
    res["bundle_sha256"] = hashlib.sha256(a.bundle.read_bytes()).hexdigest()
    a.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res))
    return 0 if res["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

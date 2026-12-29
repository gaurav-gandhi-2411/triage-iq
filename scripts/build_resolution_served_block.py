"""Build reports/eval_summary.json["resolution_served"] from its source reports (ADR-0064).

The /eval page's resolution table used to read ``leakage.honest_metrics``, which describes the
superseded 2026-05-30 k8s model (104.05 d vs 106.29 d, n=1498) and a point estimate that is no
longer served. This block describes what production serves: the training-window median as the
point, the bucket classifier (k8s) and the CQR interval. Every number is copied from a committed
source report so ``tests/test_eval_summary_drift.py`` can recompute the block and fail on drift.

Sources:
  reports/served_k8s_metrics.json         k8s served-path metrics (30e6fd8, 2,992 test rows)
  reports/vscode_naive_serving_eval.json  vscode 616-row reconstructed window
  reports/d7_resolution_before_after.json offline before/after of the D7 change (both repos)
  reports/k8s_constant_35d_calibration.json k8s served constant (G3, D88) + interval + validation
  data/models/MANIFEST.sha256             artifact hashes the numbers were produced against

Usage: python scripts/build_resolution_served_block.py [--write]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPORTS = ROOT / "reports"
SUMMARY = REPORTS / "eval_summary.json"

K8S = "kubernetes/kubernetes"
VSCODE = "microsoft/vscode"


def _manifest() -> dict[str, str]:
    out: dict[str, str] = {}
    for line in (ROOT / "data/models/MANIFEST.sha256").read_text(encoding="utf-8").splitlines():
        if line.strip():
            digest, path = line.strip().split("  ", 1)
            out[path] = digest
    return out


def _load(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def build() -> dict:
    """Return the resolution_served block computed from the source reports."""
    k = _load("served_k8s_metrics.json")
    km = k["served_metrics"]
    v = _load("vscode_naive_serving_eval.json")
    d7 = _load("d7_resolution_before_after.json")
    man = _manifest()
    k8s_pred = "data/models/resolution_predictor_kubernetes_kubernetes.pkl"
    vs_pred = "data/models/resolution_predictor_microsoft_vscode.pkl"
    cqr = "data/models/cqr_conformal_adjustments_v2.json"
    c2 = v["interval"]["split_40_60"]["candidates"]["C2_naive_scaled_model_width_stored_Q"]
    g3 = _load("k8s_constant_35d_calibration.json")
    tail = _load("k8s_gain_tail.json")["tails"]["top_20pct_by_true_resolution"]
    return {
        "point_estimate": {
            "served": "median of past resolution times (vscode: training window; "
            "kubernetes: 2023-2025 closed issues)",
            "decision": "owner decision D7, 2026-10-08 (ADR-0064); k8s constant changed by G3 (D88)",
            "definition": "vscode: median(resolution_hours of the training window) / 24. "
            "kubernetes: the 2023-2025 closed-issue median, 35.0954 d, pinned in "
            "models/resolution.py.",
            "why": "The learned point estimate is not served. vscode: its median absolute error "
            "is worse than the training-window median's. kubernetes: on the 2014-2016 test its "
            "median absolute error was worse than the previous 3.04 d median's; the served point "
            "is now the 2023-2025 closed-issue median (G3, D88), not significantly different from "
            "3.04 d on validation median error. The learned parts that stay are the kubernetes "
            "bucket classifier and the vscode conformal interval.",
        },
        "provenance": {
            "k8s_metrics": "reports/served_k8s_metrics.json at " + k["git_sha_at_run"][:7],
            "vscode_metrics": "reports/vscode_naive_serving_eval.json",
            "before_after": "reports/d7_resolution_before_after.json",
            "manifest_sha256": {
                k8s_pred: man[k8s_pred],
                vs_pred: man[vs_pred],
                cqr: man[cqr],
            },
        },
        "repos": {
            K8S: {
                "window": "ADR-0041 re-split temporal test, served path through _collect_signals",
                "n_test": km["n"],
                "served_point_days": g3["served"]["point_days"],
                # G3 (D88): the constant served now, scored on the qp4 validation closed issues.
                "served": {
                    "window": "qp4 validation (2023-2025), closed eligible issues",
                    "n_closed": g3["validation"]["n_closed"],
                    "mae_days": round(g3["validation"]["mean_ae_days"], 4),
                    "mae_ci95_days": [round(x, 4) for x in g3["validation"]["mean_ae_ci95"]],
                    "median_ae_days": round(g3["validation"]["median_ae_days"], 4),
                    "median_ae_ci95_days": [
                        round(x, 4) for x in g3["validation"]["median_ae_ci95"]
                    ],
                },
                # The constant served from D7 (2026-10-08) until G3, on the ADR-0041 test window.
                "previous_served": {
                    "point_days": km["naive_train_median_days"],
                    "window": "ADR-0041 re-split temporal test, n_test rows",
                    "mae_days": km["naive_mae_days"][0],
                    "median_ae_days": km["naive_median_ae_days"],
                },
                "learned_model_not_served": {
                    "mae_days": km["served_mae_days"][0],
                    "mae_ci95_days": km["served_mae_days"][1:],
                    "median_ae_days": km["served_median_ae_days"],
                    "mae_gain_vs_naive_days": km["mae_gain_vs_naive_days_boot"][0],
                    "mae_gain_ci95_days": km["mae_gain_vs_naive_days_boot"][1:],
                    # reports/k8s_gain_tail.json (scripts/analysis_k8s_gain_tail.py): where the
                    # +2% mean-error gain comes from. Backs the public "long-running issues" clause.
                    "mae_gain_tail_share": {
                        "longest_resolving_fraction": 0.20,
                        "k_issues": tail["k_issues"],
                        "min_resolution_days": round(tail["min_true_days_in_tail"], 1),
                        "share_of_total_gain": tail["share_of_total_gain"],
                        "share_ci95": tail["share_ci95"],
                    },
                },
                "bucket": {
                    "served": "classifier",
                    "accuracy": km["served_bucket_accuracy_wilson"][0],
                    "accuracy_ci95": km["served_bucket_accuracy_wilson"][1:],
                    "naive_majority_accuracy": km["naive_majority_bucket_accuracy_wilson"][0],
                    "delta_pp": km["bucket_delta_vs_naive_pp_boot"][0],
                    "delta_ci95_pp": km["bucket_delta_vs_naive_pp_boot"][1:],
                },
                # G3 (D88): served interval = fixed constant-point CQR interval. The coverage_* keys
                # without a "validation" marker below still describe the PREVIOUS model-quantile
                # interval (model Q10/Q90 + CQR v2) on the ADR-0041 window, kept as history.
                "interval": {
                    "served": "constant 2023-2025 closed-issue quantiles + CQR (G3, fixed interval)",
                    "previous_served": "model Q10/Q90 + CQR v2",
                    "nominal_coverage": km["nominal_coverage"],
                    "lower_days": g3["served"]["lo_days"],
                    "upper_days": g3["served"]["hi_days"],
                    "coverage_validation_closed": round(g3["validation"]["closed_coverage"], 4),
                    "coverage_validation_closed_ci95": [
                        round(x, 4) for x in g3["validation"]["closed_coverage_ci95"]
                    ],
                    "n_validation_closed": g3["validation"]["n_closed"],
                    "coverage_validation_censored_aware_bounds": [
                        round(x, 4) for x in g3["validation"]["censored_aware_coverage_bounds_all"]
                    ],
                    "mean_width_days": round(g3["validation"]["mean_width_days"], 1),
                    "method": g3["method"],
                    "coverage_raw_full_test": km["coverage_raw_interval_wilson"][0],
                    "coverage_cqr_v2_heldout": k["cqr_v2"]["holdout"]["hold_v2_q_wilson"][0],
                    "coverage_cqr_v2_heldout_ci95": k["cqr_v2"]["holdout"]["hold_v2_q_wilson"][1:],
                    "n_heldout": k["cqr_v2"]["holdout"]["n_hold"],
                    "split": "PREVIOUS interval, not served since 2026-12-28: the coverage and n in "
                    "this table are for it (chronological 30/70 split by created_at of the ADR-0041 "
                    "re-split temporal test, 897 calibration / 2,095 held-out). The served fixed "
                    "interval covers "
                    f"{g3['validation']['censored_aware_coverage_bounds_all'][0]:.1%} to "
                    f"{g3['validation']['censored_aware_coverage_bounds_all'][1]:.1%} "
                    "(censoring-aware bounds, 2023-2025 validation, ADR-0074). Served MAE / median "
                    "AE are from that validation window; the learned-model and bucket figures are "
                    "from the 2014-2016 test, so the two are not comparable",
                },
                "unchanged_by_d7": {
                    "interval_lo_hi_bit_identical": d7[K8S]["lo_hi_bit_identical"],
                    "bucket_identical": d7[K8S]["bucket_identical"],
                    "note": "Describes the D7 change (2026-10-08) only. The kubernetes interval "
                    "changed afterwards (G3, served since 2026-12-28).",
                },
            },
            VSCODE: {
                "window": "reconstructed last 616 closed issues, 2026-04-21..27",
                "n_test": v["point"]["n"],
                "served_point_days": round(v["train_median_days"], 4),
                "served": {
                    "mae_days": v["point"]["mae_after_served_d"],
                    "median_ae_days": round(d7[VSCODE]["served_after_median_ae_days"], 4),
                },
                "learned_model_not_served": {
                    "mae_days": v["point"]["mae_before_model_d"],
                    "median_ae_days": round(d7[VSCODE]["model_before_median_ae_days"], 4),
                    "mae_gain_vs_naive_days": v["point"]["paired_gain_before_vs_naive_d_boot1000"][
                        0
                    ],
                    "mae_gain_ci95_days": v["point"]["paired_gain_before_vs_naive_d_boot1000"][1:],
                },
                "bucket": {
                    "served": "naive majority prior (classifier not trusted, ADR-0025)",
                    "accuracy": v["bucket"]["acc_served"],
                    "naive_majority_accuracy": v["bucket"]["acc_naive_majority"],
                    "delta_pp": 0.0,
                },
                "interval": {
                    "served": "model relative width re-centred on the median + stored CQR Q",
                    "nominal_coverage": 0.8,
                    "coverage_heldout": c2["coverage_wilson95"][0],
                    "coverage_heldout_ci95": c2["coverage_wilson95"][1:],
                    "n_heldout": v["interval"]["split_40_60"]["n_hold"],
                    "median_width_days": c2["median_width_d"],
                    "split": "chronological 40/60 split by created_at of the 616-issue "
                    "2026-04-21..27 window: first 40% (246 issues) calibrate Q, last 60% "
                    "(370 issues) held out",
                    "caveat": "single 7-day window; train median 3.84 d vs test median "
                    "0.049 d; coverage is a measurement, not a guarantee",
                },
            },
        },
    }


def main() -> None:
    """Print the block, or write it into eval_summary.json with --write."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    block = build()
    if not args.write:
        print(json.dumps(block, indent=2))
        return
    text = SUMMARY.read_text(encoding="utf-8")
    nl = "\r\n" if "\r\n" in text else "\n"
    data = json.loads(text)
    data["resolution_served"] = block
    # Additive: the UI keeps reading leakage.honest_metrics (renaming it blanked /eval once), so it
    # stays, labelled as history instead of as the deployed model.
    data["leakage"]["honest_metrics_status"] = (
        "historical: the 2026-05-30 retrain scored on the created_at split (k8s n=1498, vscode n=616). "
        "NOT what production serves today; see resolution_served (ADR-0064)."
    )
    data["_sources"]["resolution_served"] = (
        "scripts/build_resolution_served_block.py from reports/served_k8s_metrics.json + "
        "reports/vscode_naive_serving_eval.json + reports/d7_resolution_before_after.json + "
        "reports/k8s_gain_tail.json (scripts/analysis_k8s_gain_tail.py) + "
        "reports/k8s_constant_35d_calibration.json (scripts/k8s_constant_calibration.py) + "
        "data/models/MANIFEST.sha256 + docs/architecture/adr/0064"
    )
    SUMMARY.write_text(
        json.dumps(data, indent=2, ensure_ascii=False).replace("\n", nl) + nl, encoding="utf-8"
    )
    print("wrote", SUMMARY)


if __name__ == "__main__":
    main()

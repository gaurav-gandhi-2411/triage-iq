"""One-shot run of the frozen vscode conformal method on the ADR-0069 confirmation set.

PRE-REGISTERED DESIGN (2026-12-26, written before any confirmation score exists; ADR-0069
decisions 2-4, ADR-0071 with its alpha amendment). Nothing is re-fitted, re-selected or tuned here.
 * Frozen model: tfidf_lr_family_only_v2 = models/microsoft__vscode/phase1/best_v2.joblib. This is
   the OFFLINE Phase 1 model, not the served family_v2_2026-10-22 bundle. The pickle holds no
   vectoriser, so it is refit on the train split exactly as qp1_vscode_phase1.stage_test does and
   must reproduce the saved validation probabilities (atol 1e-6).
 * Method: RAPS(lambda 0.1, k_reg 1), alpha 0.05, fixed uniform seed 42, calibrated on the full
   in-family validation set, as stage_conformal_test.
 * Population: issues created strictly after the TEST split's last created_at, at least 30 days old
   at evaluation time, >= 1 non-excluded label at final state, classifier_eligible by the
   qp0_make_splits rule (train, validation and test are the earlier splits). Refused below 500.
 * Headline population: in-family issues (ADR-0071); all labelled issues are reported beside it.
 * Reported: coverage (primary and any-valid, Wilson 95%), mean and median set size, each with a
   2,000-resample bootstrap CI (seed 42), empty-set rate, the same over 20 randomisation seeds
   (42..61), and whether the coverage lower bound is below 0.95.

Stages: `prepare` builds the table and a hash manifest and prints counts only; `selfcheck` pushes
the already-published TEST split through the same scoring path and must reproduce the report
exactly; `run` scores the confirmation set ONCE. `run` accepts only the pinned manifest and a
committed copy of this script, and is refused if the output report holds a result or the per-issue
parquet beside the manifest exists (a guard that does not depend on the checkout).
The raw scrape under <confirm-dir>/raw is made first with qp0_scrape_github.py (issues),
qp0_scrape_timelines.py, qp0_derive_tables.py and qp0_scrape_dup_targets.py (--data-dir).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qp0_derive_tables as dtab  # noqa: E402
import qp0_make_splits as ms  # noqa: E402
import qp0_scrape_dup_targets as dt  # noqa: E402
import qp1_conformal as qc  # noqa: E402
import qp1_eval as ev  # noqa: E402
import qp1_tfidf_lr as t1  # noqa: E402
import qp1_vscode_lib as lib  # noqa: E402
import qp2_vscode_taxonomy as tax  # noqa: E402

REPO, SLUG = "microsoft/vscode", "microsoft__vscode"
ROOT = Path(__file__).resolve().parents[1]
MIN_N, MIN_AGE = 500, timedelta(days=30)
SENSITIVITY_SEEDS = range(qc.SEED, qc.SEED + 20)
HEADLINE = "in_family_only"
# sha256 of the manifest written by `prepare` and reviewed before the scored run
MANIFEST_SHA256 = "42df3393094e3e2781c99eafaac2fcf6a78907f332c0d637f2cc07d016975219"
MODEL_NOTE = (
    "Confirms the frozen OFFLINE model tfidf_lr_family_only_v2 (phase1/best_v2.joblib), "
    "NOT the served family_v2_2026-10-22 bundle."
)
Derive = Callable[[Path, Path], dict[str, pd.DataFrame]]


@dataclass(frozen=True)
class Paths:
    """Every file location; the existing data folders are only read."""

    derived: Path
    splits: Path
    models: Path
    confirm: Path
    phase1_report: Path
    report: Path

    @property
    def table(self) -> Path:
        return self.confirm / "confirm" / "confirm_table.parquet"

    @property
    def manifest(self) -> Path:
        return self.confirm / "confirm" / "manifest.json"

    @property
    def per_issue(self) -> Path:
        return self.confirm / "confirm" / "per_issue.parquet"

    @property
    def model(self) -> Path:
        return self.models / "phase1" / "best_v2.joblib"

    @property
    def validation(self) -> Path:
        return self.models / "phase1" / "validation_v2.parquet"


@dataclass(frozen=True)
class Frozen:
    """What the frozen method needs: probabilities for texts, classes, spec, calibration set."""

    predict: Callable[[pd.Series], np.ndarray]
    classes: list[str]
    spec: dict[str, Any]
    pv: np.ndarray
    yv: np.ndarray


def default_paths(data: Path, confirm: Path) -> Paths:
    return Paths(
        derived=data / "derived_v2" / SLUG,
        splits=data / "splits" / SLUG,
        models=data / "models" / SLUG,
        confirm=confirm,
        phase1_report=ROOT / "reports" / "qp1_vscode_phase1_2026-10.json",
        report=ROOT / "reports" / "qp1_vscode_confirmation_2026-12.json",
    )


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def refuse_if_scored(report: Path) -> None:
    """Run-once guard: an output report that already holds a result blocks prepare and run."""
    if report.exists() and "confirmation" in _read_json(report):
        raise ev.TestGuardError(f"confirmation already evaluated in {report.name}")


# ------------------------------------------------------------------------------------ population


def window_mask(created: pd.Series, after: pd.Timestamp, eval_time: datetime) -> pd.Series:
    """Created strictly after `after` and at least 30 days old at `eval_time`."""
    return (created > after) & (created <= pd.Timestamp(eval_time) - MIN_AGE)


def eligibility(earlier: pd.DataFrame, current: pd.DataFrame, pairs: pd.DataFrame) -> pd.DataFrame:
    """number, classifier_eligible for `current`, by the qp0_make_splits rule.

    make_splits assigns splits from dates, so `earlier` issues are re-dated into its train period;
    only the split ORDER matters to the leakage flags. `current` must be dated in its test period.
    """
    cols = ["number", "created_at", "text_hash", "labels_final"]
    if not (current["created_at"] >= ms.TEST_START).all():
        raise AssertionError("current issues must be dated in the make_splits test period")
    # same dtype as `current`, else concat of two UTC flavours degrades to object
    early = pd.Series(pd.Timestamp("2000-01-01", tz="UTC"), index=earlier.index)
    old = earlier[cols].assign(created_at=early.astype(current["created_at"].dtype))
    both = pd.concat([old, current[cols]], ignore_index=True)
    df, _ = ms.make_splits(both, pairs, tax.not_excluded)
    out = df[df["number"].isin(current["number"])]
    return out[["number", "classifier_eligible"]].reset_index(drop=True)


def derive_raw(confirm: Path, out: Path) -> dict[str, pd.DataFrame]:
    """The existing derivation code on the fresh raw scrape; writes the derived tables to `out`."""
    raw = confirm / "raw" / SLUG
    tables = dtab.build_tables(REPO, raw)
    dtab.write_outputs(tables, REPO, raw, out)
    return tables


def check_scrape_complete(confirm: Path, derived: Path, first: date, last: date) -> None:
    """Every creation day scraped in full, every duplicate-signal issue re-scraped."""
    raw = confirm / "raw" / SLUG
    days = _read_json(raw / "issues" / "checkpoint.json")["windows"]
    want = [str(first + timedelta(days=i)) for i in range((last - first).days + 1)]
    if missing := [d for d in want if d not in days]:
        raise AssertionError(f"issue scrape lacks {len(missing)} days, first {missing[0]}")
    ck = raw / "dup_targets" / "checkpoint.json"
    done = set(_read_json(ck)["done"]) if ck.exists() else set()
    if left := set(dt.build_scope(derived)) - done:
        raise AssertionError(f"dup-target scrape lacks {len(left)} issues")


def read_table(path: Path) -> pd.DataFrame:
    d = pd.read_parquet(path)
    d["final"] = d["final"].map(lambda x: frozenset(x))
    return d


def prepare(paths: Paths, eval_time: datetime, derive: Derive = derive_raw) -> dict[str, Any]:
    """Build the confirmation table and manifest. Reads labels for counting; scores nothing."""
    refuse_if_scored(paths.report)
    cols = ["number", "created_at", "text_hash", "labels_final"]
    old = pd.read_parquet(paths.derived / "issues.parquet", columns=cols)
    test = pd.read_parquet(paths.splits / "test.parquet", columns=["number"])
    last_test = old.loc[old["number"].isin(test["number"]), "created_at"].max()

    out_derived = paths.confirm / "derived" / SLUG
    new = derive(paths.confirm, out_derived)
    check_scrape_complete(
        paths.confirm, out_derived, last_test.date(), (eval_time - MIN_AGE).date()
    )
    iss = new["issues"]
    aged = iss[window_mask(iss["created_at"], last_test, eval_time)].copy()
    if set(aged["number"]) & set(old["number"]):
        raise AssertionError("window issues overlap the existing train / validation / test tables")
    direct_or_gone = (aged["timeline_source"] == "direct") | aged["timeline_direct_missing"]
    if not direct_or_gone.all():
        raise AssertionError(f"{int((~direct_or_gone).sum())} issues lack a direct timeline scrape")

    pairs = pd.concat(
        [
            pd.read_parquet(paths.derived / "duplicate_pairs.parquet"),
            new["duplicate_pairs"],
        ],
        ignore_index=True,
    )[["source", "canonical"]]
    paths.table.parent.mkdir(parents=True, exist_ok=True)
    elig = eligibility(old, aged, pairs)
    elig.to_parquet(paths.table.parent / "confirm.parquet", index=False)
    d = lib.load_split(out_derived, paths.table.parent, "confirm")
    d["final"] = d["final"].map(sorted)
    keep = ["number", "created_at", "text", "final", "primary", "classifier_eligible"]
    d[keep].to_parquet(paths.table, index=False)

    report = _read_json(paths.phase1_report)
    classes = report["classes"]
    if lib.classes_sha256(classes[:-1]) != lib.FROZEN_SHA or classes[-1] != lib.OTHER:
        raise AssertionError("report class list differs from ADR-0070")
    val_sha = ev.file_sha256(paths.validation)
    if val_sha != report["models"][lib.IDS["v2"]]["validation"]["pred_sha256"]:
        raise AssertionError("validation parquet differs from the one in the Phase 1 report")

    table = read_table(paths.table)
    labelled = table["final"].map(bool).astype(bool)
    pop = lib.labelled_eligible(table)
    gold_other = sum(c == lib.OTHER for c in lib.gold(pop, classes)[0])
    man = {
        "sha256": {
            "table": ev.file_sha256(paths.table),
            "model": ev.file_sha256(paths.model),
            "validation": val_sha,
            "classes": lib.classes_sha256(classes),
        },
        "counts": {
            "aged": len(table),
            "labelled": int(labelled.sum()),
            "eligible": len(pop),
            "labelled_leak_excluded": int(labelled.sum()) - len(pop),
            "in_family": len(pop) - gold_other,
            "gold_other": gold_other,
            "direct_timeline_missing": int(aged["timeline_direct_missing"].sum()),
        },
        "window": {
            "created_after": last_test.isoformat(),
            "created_at_or_before": (pd.Timestamp(eval_time) - MIN_AGE).isoformat(),
            "created_at_min": table["created_at"].min().isoformat(),
            "created_at_max": table["created_at"].max().isoformat(),
        },
        "evaluation_time": eval_time.isoformat(),
    }
    paths.manifest.write_text(json.dumps(man, indent=1, sort_keys=True), encoding="utf-8")
    return man


def verify_manifest(paths: Paths) -> dict[str, Any]:
    """Refuse unless table, model, validation parquet and class list match the manifest."""
    man = _read_json(paths.manifest)
    now = {
        "table": ev.file_sha256(paths.table),
        "model": ev.file_sha256(paths.model),
        "validation": ev.file_sha256(paths.validation),
        "classes": lib.classes_sha256(_read_json(paths.phase1_report)["classes"]),
    }
    if bad := sorted(k for k, v in now.items() if man["sha256"].get(k) != v):
        raise RuntimeError(f"manifest hash mismatch: {', '.join(bad)}")
    return man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="vscode conformal confirmation run (ADR-0069)")
    ap.add_argument("--stage", choices=["prepare"], required=True)
    ap.add_argument("--data-dir", type=Path, default=Path(r"D:\triageiq-data"))
    ap.add_argument("--confirm-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    paths = default_paths(a.data_dir, a.confirm_dir or a.data_dir / "confirm_vscode_2026-12")
    t1.lower_priority()
    with threadpool_limits(limits=4):
        r = prepare(paths, datetime.now(UTC).replace(microsecond=0))
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

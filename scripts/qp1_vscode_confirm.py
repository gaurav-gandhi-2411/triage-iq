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
 * Reported: coverage (primary and any-valid, Wilson 95%), mean set size with a 2,000-resample
   bootstrap CI (seed 42), median set size, empty-set rate, the same over 20 randomisation seeds
   (42..61), and whether the coverage lower bound is below 0.95.

Stages: `prepare` builds the table and a hash manifest and prints counts only; `selfcheck` pushes
the already-published TEST split through the same scoring path and must reproduce the report
exactly; `run` scores the confirmation set ONCE (refused if the output report holds a result).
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

import joblib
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
import qp1_vscode_phase1 as p1  # noqa: E402
import qp2_vscode_taxonomy as tax  # noqa: E402

REPO, SLUG = "microsoft/vscode", "microsoft__vscode"
ROOT = Path(__file__).resolve().parents[1]
MIN_N, MIN_AGE = 500, timedelta(days=30)
SENSITIVITY_SEEDS = range(qc.SEED, qc.SEED + 20)
HEADLINE = "in_family_only"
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


# --------------------------------------------------------------------------------------- scoring


def load_frozen(paths: Paths) -> Frozen:
    """The frozen model with its train-split vectoriser, verified against saved validation."""
    report = _read_json(paths.phase1_report)
    classes, sel = report["classes"], report["conformal_selection"]
    if report["selected_model"] != lib.IDS["v2"] or sel["alpha"] != lib.CONF_ALPHA:
        raise AssertionError("report no longer names the frozen model / alpha")
    if sel["selected"]["name"] != "raps_l0.1_k1":
        raise AssertionError("report no longer names the frozen conformal score")
    classes_now, _, vec, _ = p1.prepare_train(paths.derived, paths.splits)
    if classes_now != classes:
        raise AssertionError("class definition drifted since model selection")
    model = joblib.load(paths.model)["model"]

    def predict(texts: pd.Series) -> np.ndarray:
        return t1.proba_full(model, vec.transform(texts), classes)

    va = lib.labelled_eligible(lib.load_split(paths.derived, paths.splits, "validation"))
    saved = pd.read_parquet(paths.validation)
    if not (saved["number"].to_numpy() == va["number"].to_numpy()).all():
        raise AssertionError("validation issue order differs from the saved probabilities")
    pv = saved[classes].to_numpy()
    if not np.allclose(predict(va["text"]), pv, atol=1e-6):
        raise AssertionError("refit vectoriser + model do not reproduce validation probabilities")
    yv = ev.to_idx(lib.gold(va, classes)[0], classes)
    return Frozen(predict, classes, sel["selected"], pv, yv)


def conformal_sets(f: Frozen, p: np.ndarray, seed: int = qc.SEED) -> tuple[float, np.ndarray]:
    """(qhat, set mask): calibrate on in-family validation, apply to `p` (stage_conformal_test)."""
    kv = f.yv != f.classes.index(lib.OTHER)
    u_cal = qc.uniforms(int(kv.sum()), 0, seed)
    q = qc.calibrate(f.pv[kv], f.yv[kv], f.spec, u_cal, lib.CONF_ALPHA)
    return q, qc.predict_mask(p, q, f.spec, qc.uniforms(len(p), 1, seed))


def score_frame(f: Frozen, d: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Probabilities, gold primary index and any-valid mask for a labelled frame."""
    prim, sets = lib.gold(d, f.classes)
    return f.predict(d["text"]), ev.to_idx(prim, f.classes), ev.set_mask(sets, f.classes)


def population_masks(f: Frozen, y: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "all_labelled": np.ones(len(y), bool),
        "in_family_only": y != f.classes.index(lib.OTHER),
    }


def evaluate(f: Frozen, d: pd.DataFrame) -> dict[str, Any]:
    """The full confirmation report body for the labelled, eligible frame `d`."""
    p, y, sm = score_frame(f, d)
    by_seed = {s: conformal_sets(f, p, s) for s in SENSITIVITY_SEEDS}
    qhat, mask = by_seed[qc.SEED]
    pops: dict[str, Any] = {}
    for name, keep in population_masks(f, y).items():
        rep = qc.mask_report(mask[keep], y[keep], sm[keep])
        size = mask[keep].sum(axis=1)
        rep["n"] = len(size)
        rep["set_size_mean_ci95"] = ev.bootstrap(
            lambda i, a=size: float(a[i].mean()), len(size), ev.N_BOOT, qc.SEED
        )["ci95"]
        for key in ("coverage_primary", "coverage_any_valid"):
            rep[f"{key}_lower_bound_below_{1 - lib.CONF_ALPHA:.2f}"] = (
                rep[key]["wilson95"][0] < 1 - lib.CONF_ALPHA
            )
        runs = []
        for s, (q, m) in by_seed.items():
            r = qc.mask_report(m[keep], y[keep], sm[keep])
            runs.append({
                "seed": s, "qhat": q,
                "coverage_primary": r["coverage_primary"]["rate"],
                "coverage_any_valid": r["coverage_any_valid"]["rate"],
                **{k: r[k] for k in ("set_size_mean", "set_size_median", "empty_set_rate")},
            })  # fmt: skip
        summary = {}
        for k in (k for k in runs[0] if k != "seed"):
            v = np.array([r[k] for r in runs])
            summary[k] = {"min": float(v.min()), "mean": float(v.mean()), "max": float(v.max())}
        rep["seed_sensitivity"] = {"summary": summary, "runs": runs}
        pops[name] = rep
    return {
        "model": lib.IDS["v2"],
        "model_note": MODEL_NOTE,
        "alpha": lib.CONF_ALPHA,
        "spec": f.spec,
        "qhat": qhat,
        "seed": qc.SEED,
        "headline_population": HEADLINE,
        "headline_coverage_primary_lower_bound_below_target": pops[HEADLINE]["coverage_primary"][
            "wilson95"
        ][0]
        < 1 - lib.CONF_ALPHA,
        "populations": pops,
    }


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


def run(paths: Paths, load: Callable[[Paths], Frozen] = load_frozen) -> dict[str, Any]:
    """Score the confirmation set exactly once and write the report."""
    refuse_if_scored(paths.report)
    man = verify_manifest(paths)
    pop = lib.labelled_eligible(read_table(paths.table))
    if len(pop) < MIN_N:
        raise RuntimeError(f"confirmation set has {len(pop)} labelled issues, needs {MIN_N}")
    writer = ev.ResultsWriter(paths.report, paths.manifest)
    writer.data.pop("models", None)
    writer.data["confirmation"] = evaluate(load(paths), pop)
    writer.data["manifest"] = man
    writer.data["design"] = __doc__.split("PRE-REGISTERED DESIGN", 1)[1].strip()
    writer.save()
    return writer.data["confirmation"]


def selfcheck(paths: Paths, load: Callable[[Paths], Frozen] = load_frozen) -> dict[str, Any]:
    """Reproduce the published TEST conformal numbers and test eligibility; raise on any drift."""
    want = _read_json(paths.phase1_report)["conformal_test"]
    f = load(paths)
    te = lib.labelled_eligible(lib.load_split(paths.derived, paths.splits, "test"))
    p, y, sm = score_frame(f, te)
    q, mask = conformal_sets(f, p)
    got = {"qhat": q} | {
        k: qc.mask_report(mask[m], y[m], sm[m]) for k, m in population_masks(f, y).items()
    }
    expected = {k: want[k] for k in got}
    saved = pd.read_parquet(paths.models / "phase1" / f"test_{lib.IDS['v2']}.parquet")
    drift = float(np.abs(saved[f.classes].to_numpy() - p).max())

    cols = ["number", "created_at", "text_hash", "labels_final"]
    iss = pd.read_parquet(paths.derived / "issues.parquet", columns=cols)
    split = pd.read_parquet(paths.splits / "test.parquet")[["number", "classifier_eligible"]]
    in_test = iss["number"].isin(split["number"])
    pairs = pd.read_parquet(paths.derived / "duplicate_pairs.parquet")
    elig = eligibility(iss[~in_test], iss[in_test], pairs).merge(
        split, on="number", suffixes=("_now", "_frozen")
    )
    differ = int((elig["classifier_eligible_now"] != elig["classifier_eligible_frozen"]).sum())

    # JSON round trip: the report stores lists where Python holds the same values
    res = {
        "expected": expected,
        "actual": json.loads(json.dumps(got)),
        "max_abs_diff_vs_saved_test_probabilities": drift,
        "test_eligibility_rows_compared": len(elig),
        "test_eligibility_rows_differing": differ,
    }
    if res["actual"] != expected or differ or len(elig) != len(split):
        raise AssertionError(f"selfcheck failed: {json.dumps(res)}")
    return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="vscode conformal confirmation run (ADR-0069)")
    ap.add_argument("--stage", choices=["prepare", "selfcheck", "run"], required=True)
    ap.add_argument("--data-dir", type=Path, default=Path(r"D:\triageiq-data"))
    ap.add_argument("--confirm-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    paths = default_paths(a.data_dir, a.confirm_dir or a.data_dir / "confirm_vscode_2026-12")
    t1.lower_priority()
    with threadpool_limits(limits=4):
        if a.stage == "prepare":
            r = prepare(paths, datetime.now(UTC).replace(microsecond=0))
        elif a.stage == "selfcheck":
            r = selfcheck(paths)
        else:
            r = run(paths)
    print(json.dumps(r, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())

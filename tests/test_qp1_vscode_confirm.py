"""Synthetic-data tests for the one-shot vscode confirmation run; every path is under tmp_path."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

_S = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(_S))
_SPEC = importlib.util.spec_from_file_location("qp1vc", _S / "qp1_vscode_confirm.py")
vc = importlib.util.module_from_spec(_SPEC)
sys.modules["qp1vc"] = vc
_SPEC.loader.exec_module(vc)

CLASSES = ["editor", "git", "terminal", "other"]
EVAL = datetime(2026, 12, 26, 12, tzinfo=UTC)
LAST_TEST = pd.Timestamp("2026-10-22T21:00:02Z")


def _paths(tmp_path: Path) -> vc.Paths:
    return vc.Paths(
        derived=tmp_path / "derived",
        splits=tmp_path / "splits",
        models=tmp_path / "models",
        confirm=tmp_path / "confirm",
        phase1_report=tmp_path / "phase1.json",
        report=tmp_path / "out.json",
    )


def _frozen(_: vc.Paths) -> vc.Frozen:
    """A fake frozen model: the text names the class it favours."""

    def predict(texts: pd.Series) -> np.ndarray:
        p = np.full((len(texts), len(CLASSES)), 0.1)
        for i, t in enumerate(texts):
            p[i, CLASSES.index(t)] = 0.7
        p[:, CLASSES.index("other")] = 0.0
        return p / p.sum(axis=1, keepdims=True)

    pv = predict(pd.Series(["editor", "git", "terminal"] * 40))
    yv = np.array([0, 1, 2] * 40)
    return vc.Frozen(predict, CLASSES, {"name": "raps_l0.1_k1", "lam": 0.1, "k_reg": 1}, pv, yv)


def _ready(tmp_path: Path, n: int) -> vc.Paths:
    """Table, stand-in model / validation files and a matching manifest for `n` issues."""
    paths = _paths(tmp_path)
    paths.table.parent.mkdir(parents=True)
    paths.model.parent.mkdir(parents=True)
    paths.model.write_bytes(b"model")
    paths.validation.write_bytes(b"validation")
    paths.phase1_report.write_text(json.dumps({"classes": CLASSES}))
    pd.DataFrame(
        {
            "number": range(n),
            "text": ["editor"] * n,
            "final": [["editor"]] * (n - 1) + [["brand-new-area"]],
            "primary": ["editor"] * (n - 1) + ["brand-new-area"],
            "classifier_eligible": True,
        }
    ).to_parquet(paths.table, index=False)
    sha = {
        "table": vc.ev.file_sha256(paths.table),
        "model": vc.ev.file_sha256(paths.model),
        "validation": vc.ev.file_sha256(paths.validation),
        "classes": vc.lib.classes_sha256(CLASSES),
    }
    paths.manifest.write_text(json.dumps({"sha256": sha}))
    return paths


def test_window_is_strictly_after_the_boundary_and_at_least_30_days_old() -> None:
    newest = pd.Timestamp(EVAL) - timedelta(days=30)
    created = pd.Series(
        [
            LAST_TEST,
            LAST_TEST + timedelta(seconds=1),
            newest,
            newest + timedelta(seconds=1),
        ]
    )
    assert vc.window_mask(created, LAST_TEST, EVAL).tolist() == [False, True, True, False]


def test_eligibility_drops_text_and_duplicate_leaks_and_unlabelled() -> None:
    def rows(nums: list[int], hashes: list[str], labels: list[list[str]], day: str) -> pd.DataFrame:
        return pd.DataFrame(
            {
                "number": nums,
                "created_at": pd.Timestamp(day, tz="UTC"),
                "text_hash": hashes,
                "labels_final": labels,
            }
        )

    earlier = rows([1, 2], ["a", "b"], [["git"], ["git"]], "2024-01-01")
    current = rows(
        [10, 11, 12, 13],
        ["a", "c", "d", "d"],
        [["git"], ["git"], ["bug"], ["git"]],
        "2026-11-01",
    )
    pairs = pd.DataFrame({"source": [11], "canonical": [2]})
    out = vc.eligibility(earlier, current, pairs)
    # 10 repeats an earlier text, 11 duplicates an earlier issue, 12 has only an excluded label,
    # 13 shares a text only within the current window (not leakage)
    assert dict(zip(out["number"], out["classifier_eligible"], strict=True)) == {
        10: False,
        11: False,
        12: False,
        13: True,
    }


def _run(paths: vc.Paths) -> dict:
    """The whole run path, pinned to this synthetic manifest and a stand-in commit."""
    pin = vc.ev.file_sha256(paths.manifest)
    return vc.run(paths, _frozen, manifest_pin=pin, commit=lambda: "abc123")


def test_run_writes_hashed_rows_and_report_with_median_ci(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N)
    pin = vc.ev.file_sha256(paths.manifest)
    res = _run(paths)
    report = json.loads(paths.report.read_text(encoding="utf-8"))
    assert report["confirm_manifest_sha256"] == pin
    assert "split_manifest_sha256" not in report and "models" not in report
    assert report["code_commit"] == "abc123"
    assert report["per_issue"] == {
        "path": str(paths.per_issue),
        "sha256": vc.ev.file_sha256(paths.per_issue),
    }
    for name, pop in res["populations"].items():
        lo, hi = pop["set_size_median_ci95"]
        assert lo <= pop["set_size_median"] <= hi, name
    rows = pd.read_parquet(paths.per_issue)
    flags = ["number", "in_family", "primary_covered", "any_valid_covered", "set_size"]
    assert list(rows.columns) == flags + CLASSES
    assert rows["number"].tolist() == list(range(vc.MIN_N))
    assert int(rows["in_family"].sum()) == vc.MIN_N - 1
    everyone = res["populations"]["all_labelled"]
    assert int(rows["primary_covered"].sum()) == everyone["coverage_primary"]["k"]
    assert rows["set_size"].mean() == pytest.approx(everyone["set_size_mean"])
    assert res["notes"]["n_labelled_eligible"] == vc.MIN_N
    assert res["notes"]["n_in_family"] == vc.MIN_N - 1


def test_sample_notes_state_precision_and_bound() -> None:
    notes = vc.sample_notes(987, 372)
    assert "(987)" in notes["minimum_n_rule"]
    assert "n=372" in notes["in_family_precision"]
    assert "about 2.3 points at 0.95" in notes["in_family_precision"]
    assert "372/987" in notes["all_labelled_bound"]


def test_run_refuses_existing_per_issue_file_from_any_checkout(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N)
    paths.per_issue.write_bytes(b"earlier run")
    with pytest.raises(vc.ev.TestGuardError, match="per_issue"):
        _run(paths)
    assert not paths.report.exists()
    assert paths.per_issue.read_bytes() == b"earlier run"
    with pytest.raises(FileExistsError):
        vc.write_once(pd.DataFrame({"a": [1]}), paths.per_issue)


def test_run_refuses_an_unpinned_manifest(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N)
    with pytest.raises(RuntimeError, match="pinned"):
        vc.run(paths, _frozen, commit=lambda: "abc123")  # default pin: the real manifest
    assert not paths.report.exists() and not paths.per_issue.exists()


def test_code_commit_refuses_untracked_or_dirty_script(tmp_path: Path) -> None:
    hooks = tmp_path / "nohooks"
    hooks.mkdir()

    def git(*args: str) -> str:
        cfg = ["-c", "user.name=t", "-c", "user.email=t@example.invalid"]
        cfg += ["-c", f"core.hooksPath={hooks}", "-c", "commit.gpgsign=false"]
        cmd = ["git", "-C", str(tmp_path), *cfg, *args]
        return subprocess.run(cmd, capture_output=True, text=True, check=True).stdout.strip()

    script = tmp_path / "s.py"
    script.write_text("a = 1\n")
    git("init", "-q")
    with pytest.raises(subprocess.CalledProcessError):
        vc.code_commit(script)  # untracked
    git("add", "s.py")
    git("commit", "-q", "-m", "c")
    assert vc.code_commit(script) == git("rev-parse", "HEAD")
    script.write_text("a = 2\n")
    with pytest.raises(RuntimeError, match="uncommitted"):
        vc.code_commit(script)


def test_run_writes_nothing_when_the_script_is_dirty(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N)

    def dirty() -> str:
        raise RuntimeError("s.py has uncommitted changes")

    with pytest.raises(RuntimeError, match="uncommitted"):
        vc.run(paths, _frozen, manifest_pin=vc.ev.file_sha256(paths.manifest), commit=dirty)
    assert not paths.report.exists() and not paths.per_issue.exists()


def test_run_scores_once_then_refuses(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N)
    res = _run(paths)
    assert res["headline_population"] == "in_family_only"
    assert res["populations"]["all_labelled"]["n"] == vc.MIN_N
    assert res["populations"]["in_family_only"]["n"] == vc.MIN_N - 1
    low = res["populations"]["in_family_only"]["coverage_primary"]["wilson95"][0]
    assert res["headline_coverage_primary_lower_bound_below_target"] is (low < 0.95)
    assert len(res["populations"]["in_family_only"]["seed_sensitivity"]["runs"]) == 20
    saved = paths.report.read_bytes()
    with pytest.raises(vc.ev.TestGuardError):
        _run(paths)
    with pytest.raises(vc.ev.TestGuardError):
        vc.prepare(paths, EVAL)
    assert paths.report.read_bytes() == saved


def test_run_refuses_below_500(tmp_path: Path) -> None:
    paths = _ready(tmp_path, vc.MIN_N - 1)
    with pytest.raises(RuntimeError, match="needs 500"):
        _run(paths)
    assert not paths.report.exists() and not paths.per_issue.exists()


@pytest.mark.parametrize("name", ["table", "model", "validation", "classes"])
def test_run_refuses_on_hash_mismatch(tmp_path: Path, name: str) -> None:
    paths = _ready(tmp_path, vc.MIN_N)
    man = json.loads(paths.manifest.read_text())
    man["sha256"][name] = "0" * 64
    paths.manifest.write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match=name):
        _run(paths)
    assert not paths.report.exists()


def _issues(rows: list[tuple[int, str, str]]) -> pd.DataFrame:
    """(number, created_at, label) rows in the derived issues schema."""
    nums, created, labels = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "number": nums,
            "created_at": pd.to_datetime(list(created), utc=True),
            "title": "t",
            "body": "b",
            "labels_final": [[x] for x in labels],
            "labels_t72h": [[x] for x in labels],
            "text_hash": [f"h{n}" for n in nums],
            "closed_as_duplicate": False,
            "canon_self": 0,
            "canon_foreign_repo": 0,
            "timeline_source": "direct",
            "timeline_direct_missing": False,
        }
    )


def test_prepare_applies_the_window_and_writes_matching_hashes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths = _paths(tmp_path)
    monkeypatch.setattr(vc.lib, "FROZEN_SHA", vc.lib.classes_sha256(CLASSES[:-1]))
    for d in (paths.derived, paths.splits, paths.model.parent):
        d.mkdir(parents=True)
    _issues([(1, str(LAST_TEST), "git")]).to_parquet(paths.derived / "issues.parquet")
    pd.DataFrame({"number": [1]}).to_parquet(paths.splits / "test.parquet")
    pd.DataFrame({"source": [], "canonical": []}, dtype="int64").to_parquet(
        paths.derived / "duplicate_pairs.parquet"
    )
    paths.model.write_bytes(b"model")
    paths.validation.write_bytes(b"validation")
    val = {"validation": {"pred_sha256": vc.ev.file_sha256(paths.validation)}}
    paths.phase1_report.write_text(
        json.dumps({"classes": CLASSES, "models": {vc.lib.IDS["v2"]: val}})
    )
    raw = paths.confirm / "raw" / vc.SLUG / "issues"
    raw.mkdir(parents=True)
    days = pd.date_range("2026-10-22", "2026-11-26")
    (raw / "checkpoint.json").write_text(
        json.dumps({"windows": {f"{d:%Y-%m-%d}": {} for d in days}})
    )

    def derive(_: Path, out: Path) -> dict[str, pd.DataFrame]:
        iss = _issues(
            [
                (2, "2026-10-22T20:00:00Z", "git"),  # not strictly after the boundary
                (3, "2026-10-23T00:00:00Z", "git"),
                (4, "2026-11-01T00:00:00Z", "bug"),  # unlabelled for the task
                (5, "2026-11-02T00:00:00Z", "brand-new-area"),
                (6, "2026-11-26T13:00:00Z", "git"),  # younger than 30 days
            ]
        )
        out.mkdir(parents=True)
        iss.to_parquet(out / "issues.parquet")
        ts = pd.to_datetime(["2026-10-23T01:00:00Z"], utc=True)
        pd.DataFrame({"number": [3], "ts": ts, "action": ["labeled"], "label": ["git"]}).to_parquet(
            out / "label_events.parquet"
        )
        return {"issues": iss, "duplicate_pairs": pd.DataFrame(columns=["source", "canonical"])}

    man = vc.prepare(paths, EVAL, derive)
    assert man["counts"] == {
        "aged": 3,
        "labelled": 2,
        "eligible": 2,
        "labelled_leak_excluded": 0,
        "in_family": 1,
        "gold_other": 1,
        "direct_timeline_missing": 0,
    }
    assert man["window"]["created_after"] == LAST_TEST.isoformat()
    assert vc.verify_manifest(paths) == man
    assert not paths.report.exists()


def test_scrape_completeness_names_a_missing_day(tmp_path: Path) -> None:
    ck = tmp_path / "raw" / vc.SLUG / "issues" / "checkpoint.json"
    ck.parent.mkdir(parents=True)
    ck.write_text(json.dumps({"windows": {"2026-10-22": {}}}))
    with pytest.raises(AssertionError, match="2026-10-23"):
        vc.check_scrape_complete(
            tmp_path, tmp_path, datetime(2026, 10, 22).date(), datetime(2026, 10, 23).date()
        )

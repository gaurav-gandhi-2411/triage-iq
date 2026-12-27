"""Synthetic-data tests for the one-shot vscode confirmation run; every path is under tmp_path."""

from __future__ import annotations

import importlib.util
import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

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

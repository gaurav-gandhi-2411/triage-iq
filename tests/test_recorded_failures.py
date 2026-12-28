"""D97.5: an issue the model could not answer is a miss in every metric, not a dropped row."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))

import recording_config as rc  # noqa: E402
import run_eval  # noqa: E402

from triage_iq.evaluation import objective_metrics as om  # noqa: E402

K8S = "kubernetes/kubernetes"
SET = ROOT / "eval" / "sets" / "quality_push_2026-10"


def _pair(i: str, record: dict | None) -> om.Pair:
    row = {"id": i, "repo": K8S, "gold_component": "sig/node", "gold_priority": "high",
           "actual_resolution_days": 5.0, "similar_issues": [{"number": 7}],
           "meta": {"gold_priority_source": "label", "indexable_targets": [7], "weight": 1.0}}  # fmt: skip
    return om.Pair(row, record)


GOOD = {"plan": {"predicted_component": "sig/node", "priority_guess": "high",
                 "similar_issues": [{"number": 7}], "suggested_next_steps": ["see #7"],
                 "resolution_point_days": 5.0, "expected_resolution_lower_days": 1.0,
                 "expected_resolution_upper_days": 9.0}, "metadata": {}}  # fmt: skip
FAILED = {"plan": None, "metadata": {"recorded_failure": "output_limit"}}


def test_a_failed_issue_is_a_miss_in_every_metric() -> None:
    s = om.score_population([_pair("a", GOOD), _pair("b", FAILED)], {K8S: {7: True}})
    assert (s["n_rows"], s["n_with_plan"], s["n_recorded_failures"]) == (2, 1, 1)
    component, relevance = s["component"], s["similar_issue_relevance"]
    for rate in (component["strict"]["unweighted"], component["k8s_convention"]["unweighted"],
                 s["priority"], relevance["retrieved_hit_rate"], relevance["cited_hit_rate"],
                 relevance["retrieved_recall_at_k"], s["next_step_grounding"]["step_grounded_share"],
                 s["next_step_grounding"]["rows_with_grounded_step"],
                 s["resolution"]["interval_coverage"]):  # fmt: skip
        assert (rate["n"], rate["point"]) == (2, 0.5)
    # there is no estimate to measure in days, and the report says so
    assert s["resolution"]["excluded_reasons"] == {"recorded_failure": 1}


def test_an_issue_that_was_never_recorded_is_still_excluded() -> None:
    s = om.score_population([_pair("a", GOOD), _pair("b", None)], {K8S: {7: True}})
    assert s["component"]["excluded_reasons"] == {"no_plan": 1} and "n_recorded_failures" not in s


def test_the_committed_failure_is_one_issue_of_the_set() -> None:
    failures = rc.recorded_failures(ROOT, SET / "cassettes")
    ids = {json.loads(x)["id"] for x in (SET / "eval_set.jsonl").read_text("utf-8").splitlines() if x}
    assert set(failures) == {"k8s-143136"} and set(failures) <= ids
    assert rc.recorded_failures(ROOT, ROOT / "eval" / "cassettes") == {}


def test_a_malformed_failure_file_is_an_error(tmp_path: Path) -> None:
    (tmp_path / rc.FAILURES_FILENAME).write_text('["k8s-1"]', encoding="utf-8")
    with pytest.raises(rc.RecordingConfigError):
        rc.recorded_failures(ROOT, tmp_path)


def test_run_eval_scores_the_failure_zero_without_any_call(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / rc.FAILURES_FILENAME).write_text('{"k8s-1": "output_limit"}', encoding="utf-8")
    cassette, eval_set = tmp_path / "eval_cassette.json", tmp_path / "eval_set.jsonl"
    cassette.write_text('{"entries": {}}', encoding="utf-8")
    eval_set.write_text(json.dumps({"id": "k8s-1", "repo": K8S}) + "\n", encoding="utf-8")
    monkeypatch.setattr(run_eval, "build_frozen_retrievers", lambda _p: {})
    monkeypatch.setattr(run_eval, "_load_models", lambda *_a, **_k: {})
    k8s = run_eval.compute_scores(cassette, eval_set)["per_repo"][K8S]
    assert (k8s["n"], k8s["mean"], k8s["floor_fail_rate"], k8s["fabrication_rate"]) == (1, 0, 1, 1)

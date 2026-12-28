"""Pure parts of scripts/fallback_model_probe.py (D97.3): selection, counting, paired difference."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_PATH = Path(__file__).resolve().parents[1] / "scripts" / "fallback_model_probe.py"
_spec = importlib.util.spec_from_file_location("fallback_model_probe", _PATH)
probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(probe)
K8S, VSCODE = probe.REPOS


def _issues() -> list[dict]:
    return [{"id": f"{p}-{i:03d}", "repo": r} for r, p in ((K8S, "k8s"), (VSCODE, "vs")) for i in range(75)]


def test_selection_is_fixed_and_k8s_comes_only_from_issues_with_a_120b_answer() -> None:
    recorded = {f"k8s-{i:03d}" for i in range(20)}
    ids = probe.select(_issues(), recorded)
    assert ids == probe.select(list(reversed(_issues())), recorded)
    k8s, vscode = ids[:15], ids[15:]
    assert len(set(k8s)) == len(set(vscode)) == 15
    assert set(k8s) <= recorded and all(i.startswith("vs-") for i in vscode)


def _row(status: str, exact: bool, exact_120b: bool | None = True, tokens: int = 900) -> dict:
    return {"status": status, "component_exact": exact, "component_exact_120b": exact_120b,
            "llm_latency_ms": 1000.0, "completion_tokens": tokens}  # fmt: skip


def test_failed_answers_stay_in_the_denominator() -> None:
    rows = [_row("ok", True), _row("parse_retry_succeeded", False),
            _row("degraded_truncated", False, tokens=2048), _row("degraded_schema_invalid", False, tokens=-1)]  # fmt: skip
    s = probe.summarise(rows)
    assert (s["n"], s["parsed"], s["parsed_first_time"]) == (4, 2, 1)
    assert (s["truncated"], s["missing_fields"], s["component_exact"]) == (1, 1, 1)
    assert s["component_exact_120b"] == 4 and s["completion_tokens_max"] == 2048


def test_a_schema_rejection_caused_by_the_token_limit_counts_as_truncated() -> None:
    row = {**_row("degraded_schema_invalid", False, tokens=-1),
           "error": "... 'max completion tokens reached before generating a valid document ..."}  # fmt: skip
    s = probe.summarise([row])
    assert (s["parsed"], s["truncated"], s["missing_fields"]) == (0, 1, 0)


def test_no_120b_count_without_120b_answers() -> None:
    assert probe.summarise([_row("ok", True, None)])["component_exact_120b"] is None


def test_paired_difference() -> None:
    d = probe.paired_difference([10.0, 11.0, 12.0], [11.0, 12.0, 13.0])
    assert d["difference"] == pytest.approx(-1.0) and d["ci95"] == pytest.approx([-1.0, -1.0])
    assert probe.paired_difference([], []) == {"n": 0}


def test_report_reads_partial_results(tmp_path: Path) -> None:
    r = probe.report(tmp_path)
    assert r["all"]["n"] == 0 and r["repos"][K8S]["judge_paired"] == {"n": 0}

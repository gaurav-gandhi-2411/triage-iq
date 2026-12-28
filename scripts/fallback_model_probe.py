"""Can gpt-oss-20b stand in for gpt-oss-120b on a rate limit? 30 issues, D97.3.

Rules fixed before the first call (2026-12-28):
  * Issues: 15 per repo from the 150-issue set, random.Random(42). For k8s they are drawn from the
    issues that have a recorded 120b answer; vscode has none yet, so its 15 come from all 75.
  * One attempt per issue with the request production would send (same prompt, max_tokens, and one
    parse retry). A rate limit or outage is not an answer: the issue is tried again later.
  * Parse rate, truncation and component exact match count every issue; a failed answer is a miss.
  * The judge (local qwen3:8b) scores 20b and 120b plans for the same issues. The mean difference is
    paired with a bootstrap 95% CI, on issues where both models gave a plan.
  * Report only. No threshold: enabling the fallback is GG's decision.

Every call goes through the machine-wide Groq ledger under gpt-oss-20b's own daily pool.

Usage: fallback_model_probe.py {record,judge,report} SET_DIR OUT_DIR [--repo REPO] [--max-minutes N]
SET_DIR is a copy of eval/sets/quality_push_2026-10 with the recorded cassettes.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
for _p in ("src", "eval", "tools/groq_budget"):
    sys.path.insert(0, str(ROOT / _p))

SEED, PER_REPO, N_BOOT = 42, 15, 2000
REPOS = ("kubernetes/kubernetes", "microsoft/vscode")
PROJECT = "triageiq-fallback-probe"
SECONDS_BETWEEN_CALLS = 62  # two requests exceed the 8,000 tokens-per-minute limit
CALL_ESTIMATE = 7_000  # largest recorded k8s request on 120b: 6,618 tokens
ANSWERED = ("ok", "parse_retry_succeeded")
FAILED = ("degraded_truncated", "degraded_schema_invalid", "parse_failure")


def select(issues: list[dict], answered_by_120b: set[str]) -> list[str]:
    """15 issue ids per repo; repos with recorded 120b answers are sampled from those only."""
    chosen: list[str] = []
    for repo in REPOS:
        ids = sorted(i["id"] for i in issues if i["repo"] == repo)
        with_answer = [i for i in ids if i in answered_by_120b]
        chosen += sorted(random.Random(SEED).sample(with_answer or ids, PER_REPO))  # noqa: S311
    return chosen


def is_truncated(row: dict) -> bool:
    """Ran out of output tokens. Groq also reports that as json_validate_failed, so for a schema
    rejection only the message tells (added after the k8s half, from its saved log)."""
    return row["status"] == "degraded_truncated" or "max completion tokens reached" in (
        row.get("error") or ""
    )


class _LastWarning(logging.Handler):
    """Keeps the last warning: the serving code logs Groq's rejection message but does not return it."""

    text = ""

    def emit(self, record: logging.LogRecord) -> None:
        self.text = record.getMessage()


def summarise(rows: list[dict]) -> dict[str, Any]:
    """Counts for one group of recorded rows (every row counts, failures included)."""
    n = len(rows)
    lat = [r["llm_latency_ms"] for r in rows]
    out = [r["completion_tokens"] for r in rows if r["completion_tokens"] > 0]
    return {
        "n": n,
        "parsed": sum(r["status"] in ANSWERED for r in rows),
        "parsed_first_time": sum(r["status"] == "ok" for r in rows),
        "truncated": sum(is_truncated(r) for r in rows),
        "missing_fields": sum(
            r["status"] == "degraded_schema_invalid" and not is_truncated(r) for r in rows
        ),
        "component_exact": sum(r["component_exact"] for r in rows),
        "component_exact_120b": (
            sum(r["component_exact_120b"] for r in rows)
            if n and all(r["component_exact_120b"] is not None for r in rows)
            else None
        ),
        "latency_ms_p50": statistics.median(lat) if lat else None,
        "latency_ms_max": max(lat, default=None),
        "completion_tokens_max": max(out, default=None),
    }


def paired_difference(a: list[float], b: list[float]) -> dict[str, Any]:
    """mean(a - b) with a percentile bootstrap 95% CI over issues."""
    d = [x - y for x, y in zip(a, b, strict=True)]
    if not d:
        return {"n": 0}
    rng = random.Random(SEED)  # noqa: S311
    boots = sorted(statistics.fmean(rng.choices(d, k=len(d))) for _ in range(N_BOOT))
    return {
        "n": len(d), "mean_20b": statistics.fmean(a), "mean_120b": statistics.fmean(b),
        "difference": statistics.fmean(d),
        "ci95": [boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT) - 1]],
    }  # fmt: skip


def _rows(out: Path) -> dict[str, dict]:
    path = out / "results.jsonl"
    if not path.exists():
        return {}
    lines = path.read_text(encoding="utf-8").splitlines()
    return {r["id"]: r for r in map(json.loads, lines)}


def _exact(predicted: str | None, gold: str) -> bool:
    from triage_iq.evaluation.objective_metrics import norm_label

    return predicted is not None and norm_label(predicted) == norm_label(gold)


def _context(set_dir: Path, repos: tuple[str, ...]):
    os.environ["TRIAGEIQ_RECORDING_SET_DIR"] = str(set_dir)
    os.environ["TRIAGEIQ_RECORDING_REPOS"] = ",".join(repos)  # load only the models in use
    import checkpoint_validation as cv

    issues, recorded, assistants, _ = cv.build_replay_context(need_judge=False)
    return {i["id"]: i for i in issues}, recorded, assistants


def _recorded_ids(set_dir: Path) -> set[str]:
    path = set_dir / "cassettes" / "recording_checkpoint.json"
    done = json.loads(path.read_text(encoding="utf-8"))["done"]
    return {r["issue_id"] for r in done.values() if r.get("plan") is not None}


def _all_issues(set_dir: Path) -> list[dict]:
    text = (set_dir / "eval_set.jsonl").read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def record(set_dir: Path, out: Path, repo: str, max_minutes: float) -> int:
    import groq_budget
    from cassette import CassettePlayer
    from recording_config import issue_to_row

    from triage_iq.config import get_settings
    from triage_iq.model_config import TRIAGE_FALLBACK_MODEL as MODEL

    out.mkdir(parents=True, exist_ok=True)
    recorded_ids = _recorded_ids(set_dir)
    chosen = select(_all_issues(set_dir), recorded_ids)
    by_id, recorded, assistants = _context(set_dir, (repo,))
    asst = assistants[repo]
    player = CassettePlayer(out / "cassette_20b.json", strict=False, allow_record=True)
    warning = _LastWarning(logging.WARNING)
    logging.getLogger("triage_iq.models.triage").addHandler(warning)
    ledger, stop_at =groq_budget.Ledger(), time.monotonic() + max_minutes * 60
    key, model_120b = get_settings().groq_api_key.get_secret_value(), asst.model
    todo = [i for i in chosen if i in by_id and i not in _rows(out)]
    for n, issue_id in enumerate(todo):
        if n:
            time.sleep(SECONDS_BETWEEN_CALLS)
        if time.monotonic() > stop_at:
            print("time limit reached; run again to continue")
            return 3
        decision = ledger.check(PROJECT, MODEL, CALL_ESTIMATE)
        if not decision.allowed:
            print(f"STOP, ledger: {decision.detail}")
            return 4
        issue, row = by_id[issue_id], issue_to_row(by_id[issue_id])
        exact_120b = None
        if issue_id in recorded_ids:  # strict replay, no network
            asst.model, asst._cache = model_120b, recorded
            exact_120b = _exact(asst.triage(row).predicted_component, issue["gold_component"])
        asst.model, asst._cache, asst._groq_key = MODEL, player, key
        warning.text = ""
        plan, meta = asst.triage_with_metadata(row)
        status, reason = meta["llm_status"], meta.get("llm_status_reason")
        used = max(meta["groq_tokens_prompt"], 0) + max(meta["groq_tokens_completion"], 0)
        if status not in ANSWERED + FAILED:
            print(f"STOP on {issue_id}: {status} {reason} (not an answer, will be retried)")
            return 5
        # Usage covers only the last call and is missing on a schema rejection: book an estimate
        # for whatever is not reported, so the ledger never undercounts.
        two_calls = status in ("parse_retry_succeeded", "parse_failure")
        booked = (used or CALL_ESTIMATE) + (CALL_ESTIMATE if two_calls else 0)
        ledger.record(PROJECT, MODEL, booked, f"fallback_probe:{issue_id}",
                      cached_tokens=meta.get("groq_tokens_cached"))  # fmt: skip
        parsed = status in ANSWERED
        result = {
            "id": issue_id, "repo": repo, "status": status, "reason": reason,
            "error": None if status in ANSWERED else warning.text[:600],
            "component_exact": parsed and _exact(plan.predicted_component, issue["gold_component"]),
            "component_exact_120b": exact_120b,
            "prompt_tokens": meta["groq_tokens_prompt"],
            "completion_tokens": meta["groq_tokens_completion"],
            "cached_tokens": meta.get("groq_tokens_cached"),
            "llm_latency_ms": meta["system4_latency_ms"],
        }  # fmt: skip
        with (out / "results.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(result) + "\n")
        print(f"{n + 1}/{len(todo)} {issue_id} {status} tokens={used}", flush=True)
    print(f"{repo}: done")
    return 0


def judge(set_dir: Path, out: Path, repo: str) -> int:
    """Score the 20b plan and, where one is recorded, the 120b plan. Local model, no Groq call."""
    from cassette import CassettePlayer
    from recording_config import issue_to_row

    from triage_iq.evaluation.triage_eval import TriageJudge
    from triage_iq.model_config import TRIAGE_FALLBACK_MODEL as MODEL

    by_id, recorded, assistants = _context(set_dir, (repo,))
    asst = assistants[repo]
    model_120b, recorded_ids = asst.model, _recorded_ids(set_dir)
    replay = CassettePlayer(out / "cassette_20b.json", strict=True)
    scores = CassettePlayer(out / "judge.json", strict=False, allow_record=True)
    scorer = TriageJudge(
        model="qwen3:8b", provider="ollama", temperature=0.0, ollama_seed=42, cache=scores
    )
    scorer._ollama_completion([{"role": "user", "content": "Reply with just: OK"}])  # ADR-0019
    path = out / "judged.json"
    judged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    for issue_id, r in _rows(out).items():
        if r["repo"] != repo or r["status"] not in ANSWERED or issue_id in judged:
            continue
        issue, totals = by_id[issue_id], {}
        for name, model, cache in (("20b", MODEL, replay), ("120b", model_120b, recorded)):
            if name == "120b" and issue_id not in recorded_ids:
                continue
            asst.model, asst._cache = model, cache
            plan, _ = asst.triage_with_metadata(issue_to_row(issue))
            totals[name] = scorer.score(
                issue_title=issue["title"],
                issue_body=issue["body"][:600],
                triage_plan_json=json.dumps(
                    plan.model_dump(exclude={"declared_attribution", "abstention_status"}),
                    ensure_ascii=False,
                ),
                gold={
                    "component": issue["gold_component"],
                    "priority": issue["gold_priority"],
                    "actual_resolution_days": issue["actual_resolution_days"],
                },
            ).total()
        judged[issue_id] = {"repo": repo, **totals}
        path.write_text(json.dumps(judged, indent=1), encoding="utf-8")
        print(issue_id, totals, flush=True)
    return 0


def report(out: Path) -> dict[str, Any]:
    rows = list(_rows(out).values())
    path = out / "judged.json"
    judged = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    result: dict[str, Any] = {"planned_per_repo": PER_REPO, "seed": SEED, "repos": {}}
    for repo in REPOS:
        mine = [j for j in judged.values() if j["repo"] == repo]
        both = [j for j in mine if "20b" in j and "120b" in j]
        result["repos"][repo] = {
            **summarise([r for r in rows if r["repo"] == repo]),
            "judge_mean_20b": statistics.fmean(j["20b"] for j in mine) if mine else None,
            "judge_paired": paired_difference([j["20b"] for j in both], [j["120b"] for j in both]),
        }
    result["all"] = summarise(rows)
    result["issues"] = rows
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["record", "judge", "report"])
    ap.add_argument("set_dir", type=Path)
    ap.add_argument("out_dir", type=Path)
    ap.add_argument("--repo", choices=REPOS, default=REPOS[0])
    ap.add_argument("--max-minutes", type=float, default=25)
    a = ap.parse_args()
    if a.stage == "record":
        return record(a.set_dir, a.out_dir, a.repo, a.max_minutes)
    if a.stage == "judge":
        return judge(a.set_dir, a.out_dir, a.repo)
    result = report(a.out_dir)
    text = json.dumps(result, indent=2)
    (a.out_dir / "report.json").write_text(text + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "issues"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

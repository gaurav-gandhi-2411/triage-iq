from __future__ import annotations

"""One-time recording pass: runs the full TriageIQ pipeline + judge over
eval/eval_set.jsonl and saves ALL LLM interactions to
eval/cassettes/eval_cassette.json.

Run ONCE locally with live GROQ_API_KEY set.  CI never runs this script.

Usage:
    python eval/record_cassettes.py                  # full: synthesis + judge per issue
    python eval/record_cassettes.py --mode synthesis  # Groq only, no Ollama load at all
    python eval/record_cassettes.py --mode judge      # local judge only, replays stored plans
    python eval/record_cassettes.py --validate-checkpoint        # report stale 'done' entries
    python eval/record_cassettes.py --validate-checkpoint --fix  # ...and rewrite the checkpoint

Every mode validates the checkpoint at start (eval/checkpoint_validation.py): a 'done' entry
whose request, recomputed through the CURRENT code, no longer hits the cassette is treated as
pending, so a plain resume re-records exactly the stale ones. Fail-closed: if validation
cannot run, the recorder stops instead of trusting the checkpoint.

2026-09-06 (ADR-0060): split synthesis from judging because the local Ollama judge (qwen3:8b)
sits resident in RAM+VRAM through every multi-minute Groq quota wait for zero benefit --
~5 GB RAM / ~5.5 GB VRAM held idle on an 8 GB card, for a judge call that takes seconds once
synthesis is actually done. --mode synthesis never imports TriageJudge or touches Ollama at
all; --mode judge does a single batch pass over already-synthesized entries and loads no
classifier/predictor/retriever. --mode full (the default) preserves the original combined
per-issue behavior for any caller that doesn't care about the split.

Exit codes:
    0 — all issues recorded successfully
    0 — recording stopped cleanly due to Groq TPD (tokens-per-day) limit;
        cassette has partial entries, script reports what was done
    1 — unexpected error
"""

import argparse
import atexit
import ctypes
import hashlib
import json
import logging
import numpy as np
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).parent))

from dotenv import load_dotenv

load_dotenv(ROOT / ".env")

import os

import artifact_fingerprint
import checkpoint_validation as cv
import repo_fingerprint as rf
import tpd_budget_gate
from cassette import CassettePlayer
from frozen_retriever import build_frozen_retrievers
from triage_iq.model_config import TRIAGE_MODEL
from triage_iq.evaluation.triage_eval import DIMENSION_MAX, JudgeScore, compute_judge_prompt_hash
from triage_iq.api.loader import _load_conformal_adjustments
from recording_config import (
    build_assistant, filter_issues, issue_to_row, load_recording_config, recorded_failures, recording_repo_filter,
)
from triage_iq.models.triage import TruncatedCompletionError

# TriageJudge (and therefore Ollama) is imported lazily, only inside _build_judge() -- a
# --mode synthesis run must never import it, let alone construct one (2026-09-06, ADR-0060).

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# TRIAGEIQ_RECORDING_SET_DIR (2026-10-16): record a SEPARATE set (e.g. the vscode expansion) without touching the
# committed eval set or its cassette. The directory holds eval_set.jsonl and a cassettes/ folder; unset (the
# default) keeps every path exactly as before.
_SET_DIR = Path(os.environ["TRIAGEIQ_RECORDING_SET_DIR"]) if os.environ.get("TRIAGEIQ_RECORDING_SET_DIR") else None
EVAL_SET = _SET_DIR / "eval_set.jsonl" if _SET_DIR else ROOT / "eval" / "eval_set.jsonl"
_CASSETTE_DIR = _SET_DIR / "cassettes" if _SET_DIR else ROOT / "eval" / "cassettes"
CASSETTE_PATH = _CASSETTE_DIR / "eval_cassette.json"
CHECKPOINT_PATH = _CASSETTE_DIR / "recording_checkpoint.json"
# 2026-09-06: this used to be written only by scripts/run_recording_unattended.py, once per
# subprocess pass -- fine for the old combined mode (a pass usually meant "this issue"), but
# under --mode synthesis a single pass can quietly run for tens of minutes (Groq TPM backoff
# retries happen INSIDE this process, invisible to the launcher until it exits), so the file
# could show a stale "iteration 1" the whole time even while the checkpoint was advancing
# issue by issue. record_cassettes.py now writes it directly after every issue -- this is
# the file meant for a human checking progress without a CC session, so it must reflect
# reality at per-issue granularity, not per-subprocess-invocation granularity.
STATUS_PATH = _CASSETTE_DIR / "RECORDING_STATUS.txt"

# ADR-0059: the 2026-09-05 incident that made artifact fingerprinting necessary was this
# exact checkout being resolved as ROOT by a script actually invoked from it (ROOT is always
# `Path(__file__).parent.parent`, so an accidental main-checkout invocation is
# indistinguishable from a legitimate one by any check confined to THIS worktree's own code).
# The general fix is the expected-artifact-hash gate below, which catches ANY wrong-checkout
# or wrong-artifact-version mistake, not just this one -- this constant is a cheap, specific
# tripwire for the exact incident pattern, defense in depth on top of that general gate.
_KNOWN_OTHER_CHECKOUT = Path(r"C:\Users\gaura\ml-projects\triage-iq")

REPO_MAP = {
    "microsoft/vscode": "microsoft_vscode",
    "kubernetes/kubernetes": "kubernetes_kubernetes",
}

SYNTHESIS_DELAY = 1.5  # seconds between synthesis calls (8B model: high TPM, 1.5s is safe)
# Local judge (ADR-0019): no rate limit, no delay needed between judge calls.
JUDGE_DELAY = 0.0
JUDGE_MODEL = "qwen3:8b"
JUDGE_PROVIDER = "ollama"


_RECORDING_FLAG_SET = False


def _enforce_budget_reserve(groq_key: str) -> None:
    """Stop (exit 3, marker for the unattended launcher) before the shared Groq daily budget
    drops below the protected reserve. See eval/tpd_budget_gate.py."""
    global _RECORDING_FLAG_SET
    if not _RECORDING_FLAG_SET and not os.environ.get("GROQ_BUDGET_RECORDING_PARENT"):
        # Standalone live run: tell other projects on the shared Groq ledger to wait. The unattended
        # launcher sets the flag itself (and GROQ_BUDGET_RECORDING_PARENT) for its child runs.
        _RECORDING_FLAG_SET = True
        tpd_budget_gate.start_recording()
        atexit.register(tpd_budget_gate.stop_recording)
    try:
        msg = tpd_budget_gate.check_budget()
    except tpd_budget_gate.BudgetReserveError as exc:
        print(f"\n{exc}", flush=True)
        sys.exit(3)
    logger.info(msg)


def _is_tpd_error(exc: Exception) -> bool:
    """True only for genuine per-day token exhaustion (cannot retry same day)."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ("tokens per day", "daily limit", "tpd"))


def _is_rate_limit_error(exc: Exception) -> bool:
    """True for any Groq 429 — per-minute or per-day."""
    return "rate_limit_exceeded" in str(exc).lower() or _is_tpd_error(exc)


def _is_connection_error(exc: Exception) -> bool:
    """True for network/connectivity failures that should PAUSE recording, not mark issues failed."""
    msg = str(exc).lower()
    return any(kw in msg for kw in ("connection error", "connection refused", "getaddrinfo",
                                    "connecterror", "apiconnectionerror", "timed out", "timeout"))


# 2026-09-06: moved here from scripts/run_recording_unattended.py -- THIS process sees the
# raw Groq error text first (the launcher only sees it later, re-parsed out of captured
# stdout), so it can report the actual next-resume estimate in RECORDING_STATUS.txt at the
# moment it hits the wall, not just after the fact. run_recording_unattended.py imports
# these from here rather than keeping its own copy (one function, not two that can drift).
_TPD_WAIT_RE = re.compile(r"try again in\s+(?:(\d+)m)?\s*(?:([\d.]+)s)?", re.IGNORECASE)
_DEFAULT_TPD_WAIT_S = 30 * 60


def _parse_tpd_wait(text: str) -> int:
    m = _TPD_WAIT_RE.search(text)
    if not m:
        return _DEFAULT_TPD_WAIT_S
    minutes = int(m.group(1)) if m.group(1) else 0
    seconds = float(m.group(2)) if m.group(2) else 0.0
    total = minutes * 60 + seconds
    return int(total) if total > 0 else _DEFAULT_TPD_WAIT_S


_PRIORITY_CLASS_NAMES = {
    0x00000040: "IDLE",
    0x00004000: "BELOW_NORMAL",
    0x00000020: "NORMAL",
    0x00008000: "ABOVE_NORMAL",
    0x00000080: "HIGH",
    0x00000100: "REALTIME",
}


def _current_priority_class() -> str:
    """Best-effort human-readable Windows priority class of THIS process, for the status
    file (so a human can confirm Phase 3a's BelowNormal launch actually took effect without
    needing Task Manager). Returns 'unknown' off Windows or if the WinAPI call fails."""
    try:
        from ctypes import wintypes

        kernel32 = ctypes.windll.kernel32
        # Without explicit restype/argtypes ctypes treats the HANDLE as a 32-bit int, the
        # pseudo-handle gets mangled on 64-bit Python, and GetPriorityClass returns 0 --
        # which the status file showed as "UNKNOWN(0x0)" while the process was really
        # BELOW_NORMAL (verified via Get-Process, 2026-09-23).
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.GetPriorityClass.argtypes = [wintypes.HANDLE]
        kernel32.GetPriorityClass.restype = wintypes.DWORD
        handle = kernel32.GetCurrentProcess()
        value = kernel32.GetPriorityClass(handle)
        return _PRIORITY_CLASS_NAMES.get(value, f"UNKNOWN(0x{value:x})")
    except (AttributeError, OSError):
        return "unknown"


def write_live_status(
    mode: str, model: str, prompt_hash: str, artifact_hash: str, total_issues: int,
    last_issue_id: str | None = None, next_resume_at: str | None = None,
    extra: list[str] | None = None,
) -> None:
    """The one function that writes RECORDING_STATUS.txt -- called after every issue (from
    run_synthesis/run_judge/run_full), not just once per subprocess pass, so a human
    checking progress without a CC session sees per-issue granularity, matching what the
    checkpoint file already has. Reads CHECKPOINT_PATH fresh from disk rather than trusting
    an in-memory snapshot, since this is meant to reflect ground truth."""
    entries: list[dict] = []
    if CHECKPOINT_PATH.exists():
        data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        repos = _repos_for(artifact_hash)
        entries = [
            rec for rec in data.get("done", {}).values()
            if rf.entry_is_current(rec, model, prompt_hash, artifact_hash, repos)
        ]
        if recording_repo_filter() is not None:
            ids = {i["id"] for i in load_eval_set()}
            entries = [rec for rec in entries if rec.get("issue_id") in ids]
    synthesized = sum(1 for rec in entries if rec.get("plan") is not None)
    judged = sum(1 for rec in entries if rec.get("judge_score") is not None and _judge_config_current(rec))
    dead = [
        rec.get("issue_id", "?") for rec in entries
        if rec.get("plan") is None and not rec.get("tpd_hit") and not rec.get("schema_invalid_retry")
    ]
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    lines = [
        f"Mode: {mode}  Updated: {now}",
        f"Model: {model}  Prompt hash: {prompt_hash}  Artifact hash: {artifact_hash}",
        f"Synthesis-done: {synthesized}/{total_issues}   Judged: {judged}/{total_issues}"
        f"   Permanently dead: {len(dead)} {dead}",
        f"Last issue processed: {last_issue_id or 'n/a'}",
        f"Process priority: {_current_priority_class()}",
        f"Next quota-resume time: {next_resume_at or 'n/a (no rate limit hit this pass)'}",
        *(extra or []),
    ]
    STATUS_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _compute_prompt_hash() -> str:
    """Fingerprint of the exact system prompt + few-shot messages + wire JSON schema this
    run will send, mirroring TriageAssistant._call_llm_verbose's prompt-selection
    (triage.py) so a prompt OR schema change is caught by the checkpoint the same way a
    model change is caught by TRIAGE_MODEL. Assumes use_structured_output=True (the
    SYSTEM_PROMPT_PROSE branch), which is what recording uses. Prompt selection goes through
    attribution_prompt_enabled() -- the same function triage.py uses -- so an unset env var
    hashes to the same config production runs (default ON since 2026-09-23).

    2026-09-03 (ADR-0054/0055): the wire schema (TriagePlan's response_format, via
    _build_triage_plan_response_format) was NOT part of this hash until now -- the
    schema-reduction fix changed which fields Groq's strict decoding demands without
    touching the prompt text at all, which this hash would have silently missed,
    letting a resume reuse pre-schema-change checkpoint entries as if they were
    recorded under the new contract. They are not comparable: a synthesis call made
    under the old (18-required-field) schema is a different request than one made
    under the new (11-required-field) schema, even with identical prompt text."""
    from triage_iq.prompts.triage_prompt import (
        SYSTEM_PROMPT_LEGACY,
        attribution_prompt_enabled,
        build_few_shot_examples_legacy,
        prompt_prefix,
    )
    from triage_iq.models.triage import _TRIAGE_PLAN_RESPONSE_FORMAT

    if attribution_prompt_enabled():
        # The set's config says whether its prompts carry the score-share text (D99.2).
        shares = load_recording_config(ROOT, _CASSETTE_DIR).prompt_score_shares
        system_prompt, few_shots = prompt_prefix(shares)
    else:
        system_prompt = SYSTEM_PROMPT_LEGACY
        few_shots = build_few_shot_examples_legacy()
    payload = json.dumps(
        {
            "system_prompt": system_prompt,
            "few_shots": few_shots,
            "wire_schema": _TRIAGE_PLAN_RESPONSE_FORMAT,
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


def _repos_for(artifact_hash: rf.ArtifactHash) -> dict[str, str]:
    """{issue_id: repo} when `artifact_hash` is per-repo; {} for a plain str (repo is irrelevant)."""
    return {} if isinstance(artifact_hash, str) else rf.repo_by_issue(EVAL_SET)


def _checkpoint_key(issue_id: str, model: str, prompt_hash: str, artifact_hash: str) -> str:
    return f"{issue_id}::{model}::{prompt_hash}::{artifact_hash}"


def _record_done(
    checkpoint: dict, issue_id: str, record: dict, model: str, prompt_hash: str, artifact_hash: str,
) -> dict:
    """Tag and store a done-entry under a composite (issue_id, model, prompt_hash,
    artifact_hash) key so a model, prompt, OR classifier/predictor/index/conformal-store
    change can never be silently mistaken for "already recorded". model/prompt_hash fixes the
    2026-08-31 incident (a stale checkpoint recorded under the retired llama-3.1-8b-instant,
    keyed by bare issue_id, was silently accepted as complete for openai/gpt-oss-120b).
    artifact_hash fixes the 2026-09-05 incident (ADR-0059): a classifier retrain changed what
    every prompt actually said without changing the model name or prompt/schema text at all --
    the two dimensions this key already covered -- so it was invisible to this exact
    resume-safety mechanism until now."""
    # Per-repo (rf.RepoHashes): the entry is keyed by the hash of ITS repo's artifacts only, so a
    # change to the other repo's artifacts never invalidates it. A plain str is used as-is.
    entry_hash = rf.hash_for(artifact_hash, _repos_for(artifact_hash).get(issue_id))
    if entry_hash is None:
        raise ValueError(f"no artifact hash for issue {issue_id!r}: not in the eval set {EVAL_SET}")
    tagged = {
        **record, "issue_id": issue_id, "model": model,
        "prompt_hash": prompt_hash, "artifact_hash": entry_hash,
    }
    checkpoint["done"][_checkpoint_key(issue_id, model, prompt_hash, entry_hash)] = tagged
    return tagged


def load_checkpoint(
    current_model: str, current_prompt_hash: str, current_artifact_hash: str,
) -> tuple[dict, dict[str, dict]]:
    """Load the checkpoint file and partition its done-entries into those matching the
    currently configured (model, prompt_hash, artifact_hash) vs. everything else. Any entry
    missing one of these three tags (i.e. written before that tag existed) is treated as
    untrustworthy and halts the run -- it cannot be proven to belong to the current
    configuration, which is exactly the silent-reuse failure this keying scheme exists to
    prevent."""
    if not CHECKPOINT_PATH.exists():
        return {"done": {}}, {}

    data = json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
    all_done = data.get("done", {})

    current_done: dict[str, dict] = {}
    stale_by_config: dict[str, int] = {}
    repos = _repos_for(current_artifact_hash)
    for key, rec in all_done.items():
        rec_model = rec.get("model")
        rec_hash = rec.get("prompt_hash")
        rec_artifact_hash = rec.get("artifact_hash")
        if rec_model is None or rec_hash is None or rec_artifact_hash is None:
            logger.error(
                "STOP: recording_checkpoint.json entry %r is missing a model/prompt_hash/"
                "artifact_hash tag -- it predates the composite-key fix (ADR-0058/ADR-0059) "
                "and cannot be trusted to belong to the currently configured model+artifacts "
                "(%s, artifact_hash=%s). Refusing to resume silently. Archive or delete this "
                "checkpoint file to start fresh, or manually re-tag its entries if you can "
                "confirm what actually recorded them.",
                key, current_model, current_artifact_hash,
            )
            sys.exit(1)
        if rf.entry_is_current(rec, current_model, current_prompt_hash, current_artifact_hash, repos):
            current_done[rec["issue_id"]] = rec
        else:
            config_id = f"{rec_model}@{rec_hash[:8]}@{rec_artifact_hash[:8]}"
            stale_by_config[config_id] = stale_by_config.get(config_id, 0) + 1

    logger.info(
        "Checkpoint recorded under configured model=%s prompt_hash=%s artifact_hash=%s: "
        "%d issue(s) already done.",
        current_model, current_prompt_hash, current_artifact_hash, len(current_done),
    )
    if stale_by_config:
        logger.warning(
            "Checkpoint also holds %d entries recorded under a DIFFERENT model/prompt/"
            "artifact configuration -- ignored for resume, not deleted: %s",
            sum(stale_by_config.values()), stale_by_config,
        )
    return data, current_done


def save_checkpoint(data: dict) -> None:
    CHECKPOINT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n": eval/cassettes/*.json is declared `text eol=lf` in .gitattributes (same
    # reasoning as CassettePlayer._save() in cassette.py -- see ADR-0025).
    CHECKPOINT_PATH.write_text(
        json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n"
    )


def load_eval_set() -> list[dict]:
    issues = []
    with open(EVAL_SET, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                issues.append(json.loads(line))
    # TRIAGEIQ_RECORDING_REPOS: every later step (prompts, LLM calls, counts) sees only these issues.
    return filter_issues(issues, recording_repo_filter())


def _filter_done_to_issues(done: dict[str, dict], issues: list[dict]) -> dict[str, dict]:
    """With a repo filter active, drop checkpoint entries of issues outside it so they are neither
    validated (a prompt rebuild) nor counted. No filter: `done` is returned untouched."""
    if recording_repo_filter() is None:
        return done
    ids = {i["id"] for i in issues}
    return {k: v for k, v in done.items() if k in ids}


def _resolve_and_verify_artifacts() -> dict[str, str]:
    """ADR-0059: print exactly which checkout and which artifact files this run resolved,
    and refuse to proceed unless they match the committed expected-hash file. This is the
    check that would have caught the 2026-09-05 incident immediately, at the top of the run,
    instead of hours later as an unexplained CassetteMissError on replay."""
    resolved_root = ROOT.resolve()
    logger.info("Resolved ROOT for this invocation: %s", resolved_root)
    try:
        other = _KNOWN_OTHER_CHECKOUT.resolve()
    except OSError:
        other = None
    if other is not None and resolved_root == other:
        logger.error(
            "STOP: this invocation resolved ROOT to %s -- the known OTHER TriageIQ checkout, "
            "not this worktree. That is exactly the 2026-09-05 incident shape (a script "
            "executed against the wrong checkout's classifier/artifacts). Run this script "
            "from the intended worktree, not %s.",
            resolved_root, resolved_root,
        )
        sys.exit(1)

    current_hashes = artifact_fingerprint.compute_artifact_hashes(ROOT, config=load_recording_config(ROOT, _CASSETTE_DIR))
    logger.info("Model artifacts resolved for this run:")
    for rel, h in sorted(current_hashes.items()):
        abs_path = (ROOT / rel).resolve()
        logger.info("  %s  %s  (%s)", h[:16], rel, abs_path)
        if h == "MISSING":
            logger.error("STOP: artifact missing on disk: %s", abs_path)
            sys.exit(1)

    expected = artifact_fingerprint.load_expected_hashes(ROOT)
    expected_path = artifact_fingerprint.expected_hashes_path(ROOT)
    if expected is None:
        logger.error(
            "STOP: %s does not exist. This file is the explicit, committed statement of "
            "which artifacts this branch intends to record against (ADR-0059) -- a missing "
            "file is refused, never treated as 'no expectation, proceed anyway' (rule 98a: "
            "fail closed, not open). Create it deliberately "
            "(artifact_fingerprint.save_expected_hashes) once you've confirmed the resolved "
            "artifacts above are the ones you actually intend to record against.",
            expected_path,
        )
        sys.exit(1)

    mismatches = artifact_fingerprint.diff_against_expected(current_hashes, expected)
    if mismatches:
        logger.error(
            "STOP: resolved artifacts do not match %s. Refusing to record -- a mismatch "
            "here means either the wrong checkout executed this script, or the artifacts "
            "changed without a deliberate update to the expected-hash file:\n%s",
            expected_path, "\n".join(mismatches),
        )
        sys.exit(1)

    logger.info("Artifact check: resolved artifacts match %s -- proceeding.", expected_path)
    return current_hashes


_JUDGE_EXCLUDED_PLAN_FIELDS = {"declared_attribution", "abstention_status"}
# exclude={"declared_attribution", "abstention_status"}: must match run_eval.py's plan_json
# exactly (same fields) so the judge cache key computed here at record time is the same one
# run_eval.py's replay looks up later. Both fields are unconditional on TriagePlan (always
# serialize, even as None) but never populated by this eval harness -- see run_eval.py's
# ADR-0020/ADR-0021 comment for detail.


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--mode", choices=("full", "synthesis", "judge"), default="full",
        help="full: synthesis+judge per issue (original combined behavior). synthesis: Groq "
             "calls only -- never imports TriageJudge, never touches Ollama. judge: local-"
             "judge-only batch pass over already-synthesized (judge_pending) entries -- loads "
             "no classifier/predictor/retriever, makes zero Groq calls.",
    )
    parser.add_argument(
        "--validate-checkpoint", action="store_true",
        help="Report-only: recompute every 'done' checkpoint entry's request through the "
             "current code and report valid / stale_synthesis / stale_judge. Makes no "
             "Groq/Ollama call. Exit 0 if all valid, 2 if any stale, 1 if it cannot run.",
    )
    parser.add_argument(
        "--fix", action="store_true",
        help="With --validate-checkpoint: rewrite the checkpoint (timestamped backup first), "
             "moving stale_synthesis entries out of 'done' and resetting stale_judge entries "
             "to judge-pending with the replayed plan.",
    )
    parser.add_argument(
        "--migrate-checkpoint", action="store_true",
        help="Report-only: list entries recorded under the old combined artifact hash that can be "
             "re-keyed to their own repo's hash (proven by the cassette's stamped provenance AND "
             "valid under checkpoint validation). With --fix, back up and rewrite the checkpoint.",
    )
    args = parser.parse_args()
    if args.fix and not (args.validate_checkpoint or args.migrate_checkpoint):
        parser.error("--fix is only valid together with --validate-checkpoint or --migrate-checkpoint")
    return args


def _apply_validation_to_checkpoint(
    checkpoint: dict, reconciled: dict[str, dict], results: dict, model: str,
    prompt_hash: str, artifact_hash: str,
) -> None:
    """Mirror a reconciliation of current_done onto the raw checkpoint dict, so the later
    save_checkpoint() calls and run_judge's final count see the same truth (a stale entry left
    in checkpoint['done'] would otherwise still be counted as judged)."""
    repos = _repos_for(artifact_hash)
    for issue_id in results:
        key = _checkpoint_key(issue_id, model, prompt_hash, rf.hash_for(artifact_hash, repos.get(issue_id)))
        if issue_id not in reconciled:
            checkpoint["done"].pop(key, None)
        elif key in checkpoint["done"] and reconciled[issue_id] is not checkpoint["done"][key]:
            checkpoint["done"][key] = reconciled[issue_id]


def _validated_current_done(
    mode: str, checkpoint: dict, current_done: dict[str, dict],
    model: str, prompt_hash: str, artifact_hash: str,
) -> dict[str, dict]:
    """Fail-closed checkpoint validation shared by every recording mode: stale entries are
    removed from the 'done' view (stale_judge -> judge-pending in judge mode) so the mode's
    normal pending logic re-does exactly them. synthesis mode never imports TriageJudge
    (ADR-0060), so it validates the synthesis stage only."""
    if not current_done:
        return current_done
    try:
        results = cv.validate_from_disk(current_done, check_judge=(mode != "synthesis"))
    except cv.CheckpointValidationUnavailable as exc:
        logger.error(
            "STOP: CHECKPOINT VALIDATION UNAVAILABLE -- %s. Refusing to trust the checkpoint "
            "(rule 98a: fail closed). Fix the cause or archive the checkpoint.", exc,
        )
        sys.exit(1)
    logger.info(cv.summarize(results))
    reconciled = cv.reconcile_current_done(current_done, results, mode)
    n_stale = sum(1 for r in results.values() if r.status != cv.VALID)
    if n_stale:
        logger.warning(
            "%d stale checkpoint entr%s treated as pending: %s", n_stale,
            "y" if n_stale == 1 else "ies",
            {i: r.status for i, r in results.items() if r.status != cv.VALID},
        )
    _apply_validation_to_checkpoint(checkpoint, reconciled, results, model, prompt_hash, artifact_hash)
    return reconciled


def _current_repo_hashes() -> rf.RepoHashes:
    """Run the (unchanged, all-artifacts) startup gate, then return the per-repo checkpoint hashes."""
    return rf.per_repo_hashes(_resolve_and_verify_artifacts(), load_recording_config(ROOT, _CASSETTE_DIR))


def run_validate_checkpoint(fix: bool) -> int:
    """--validate-checkpoint [--fix]. Returns the process exit code."""
    artifact_hash = _current_repo_hashes()
    model, prompt_hash = TRIAGE_MODEL, _compute_prompt_hash()
    checkpoint, current_done = load_checkpoint(model, prompt_hash, artifact_hash)
    current_done = _filter_done_to_issues(current_done, load_eval_set())
    if not current_done:
        print("Checkpoint has no entries under the current model/prompt/artifact config.")
        return 0
    try:
        results = cv.validate_from_disk(current_done, check_judge=True)
    except cv.CheckpointValidationUnavailable as exc:
        print(f"CHECKPOINT VALIDATION UNAVAILABLE: {exc}")
        return 1
    print(cv.summarize(results))
    stale = {i: r for i, r in results.items() if r.status != cv.VALID}
    if not stale:
        print("All plan-bearing checkpoint entries are valid.")
        return 0
    if not fix:
        print("Report only (no changes written). Re-run with --fix to rewrite the checkpoint.")
        return 2
    backup = CHECKPOINT_PATH.with_name(
        f"recording_checkpoint.json.bak-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    backup.write_bytes(CHECKPOINT_PATH.read_bytes())
    reconciled = cv.reconcile_current_done(current_done, results, "judge")
    _apply_validation_to_checkpoint(checkpoint, reconciled, results, model, prompt_hash, artifact_hash)
    save_checkpoint(checkpoint)
    print(f"Backup written: {backup}")
    print(f"Checkpoint rewritten: {len(stale)} stale entr{'y' if len(stale) == 1 else 'ies'} "
          "moved out of 'done' (stale_synthesis) or reset to judge-pending (stale_judge).")
    return 0


def _pid_alive(pid: int) -> bool:
    """True iff process `pid` exists (Windows: OpenProcess + exit code; elsewhere: signal 0)."""
    if sys.platform == "win32":
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ok = kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        kernel32.CloseHandle(handle)
        return bool(ok) and code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def _live_recorder_pid() -> str | None:
    """The pid in the set's unattended_recorder.pid if that process is alive, or "unreadable" when
    the file exists but cannot be verified (fail closed); None when no live recorder is recorded."""
    pid_file = CHECKPOINT_PATH.parent / "unattended_recorder.pid"
    if not pid_file.exists():
        return None
    try:
        pid = int(pid_file.read_text(encoding="utf-8").strip())
    except (OSError, ValueError):
        return "unreadable"
    return str(pid) if _pid_alive(pid) else None


def _write_atomic(path: Path, data: bytes) -> None:
    """Temp file in the same directory, then os.replace: readers see the old or the new file."""
    tmp = path.with_name(path.name + ".tmp-migrate")
    tmp.write_bytes(data)
    os.replace(tmp, path)


def run_migrate_checkpoint(fix: bool) -> int:
    """--migrate-checkpoint [--fix]: re-key entries recorded under the old combined (both-repos)
    artifact hash to their own repo's hash, but ONLY those proven by rf.plan_migration AND still
    VALID under checkpoint validation. Everything else stays under its old key, i.e. stale and
    re-recorded. Report-only without --fix; with --fix a timestamped backup is written first.

    Refused while TRIAGEIQ_RECORDING_REPOS is set: the filter would hide the other repos' entries
    from validation and mark them stale, and a whole-checkpoint rewrite must see every entry.
    --fix is refused while a recorder is alive, and aborts if the checkpoint changed since it was read
    (validation takes minutes; nothing a recorder wrote may be overwritten)."""
    if recording_repo_filter() is not None:
        print("REFUSED: unset TRIAGEIQ_RECORDING_REPOS to migrate; the migration rewrites the whole "
              "checkpoint and must validate every repo's entries.")
        return 1
    if fix and (live := _live_recorder_pid()) is not None:
        print(f"REFUSED: --fix while a recorder is running (unattended_recorder.pid: {live}). "
              "Stop it (at a budget wait) and re-run.")
        return 1
    full_hashes = _resolve_and_verify_artifacts()
    config = load_recording_config(ROOT, _CASSETTE_DIR)
    current = rf.per_repo_hashes(full_hashes, config)
    model, prompt_hash = TRIAGE_MODEL, _compute_prompt_hash()
    repos = rf.repo_by_issue(EVAL_SET)
    cassette = CassettePlayer(CASSETTE_PATH, strict=True, allow_record=False)
    snapshot = CHECKPOINT_PATH.read_bytes() if CHECKPOINT_PATH.exists() else b'{"done": {}}'
    checkpoint = json.loads(snapshot.decode("utf-8"))
    candidates, rejected = rf.plan_migration(
        checkpoint["done"], model=model, prompt_hash=prompt_hash, current=current,
        legacy_combined=artifact_fingerprint.combined_hash(full_hashes), repos=repos,
        current_provenance={
            repo: artifact_fingerprint.compute_artifact_hashes(ROOT, repo=repo, config=config) for repo in current
        },
        provenance_of=cassette.get_provenance,
    )
    try:
        results = cv.validate_from_disk(
            {rec["issue_id"]: rec for rec in candidates.values()}, check_judge=True
        ) if candidates else {}
    except cv.CheckpointValidationUnavailable as exc:
        print(f"CHECKPOINT VALIDATION UNAVAILABLE: {exc}")
        return 1
    print(f"{len(candidates)} provable by stamped provenance / unchanged combined hash; {cv.summarize(results)}")
    ok = [k for k, rec in candidates.items() if results.get(rec["issue_id"]) is None
          or results[rec["issue_id"]].status == cv.VALID]
    for k, rec in candidates.items():
        if k not in ok:
            rejected[rec["issue_id"]] = f"checkpoint validation: {results[rec['issue_id']].status}"
    print(f"Per-repo migration: {len(ok)} entr{'y' if len(ok) == 1 else 'ies'} provable and valid, "
          f"{len(rejected)} stay stale under their old key.")
    for issue_id, why in sorted(rejected.items()):
        print(f"  stale  {issue_id}  ({why})")
    if not fix:
        print("Report only (no changes written). Re-run with --fix to re-key the provable entries.")
        return 2 if ok else 0
    if not ok:
        return 0
    if (live := _live_recorder_pid()) is not None:
        print(f"REFUSED: a recorder is running (unattended_recorder.pid: {live}); nothing written.")
        return 1
    if CHECKPOINT_PATH.read_bytes() != snapshot:
        print("REFUSED: the checkpoint changed since it was read; nothing written. Re-run.")
        return 1
    backup = CHECKPOINT_PATH.with_name(
        f"recording_checkpoint.json.bak-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"
    )
    backup.write_bytes(snapshot)
    rf.apply_migration(checkpoint["done"], ok, current, repos)
    _write_atomic(CHECKPOINT_PATH, json.dumps(checkpoint, indent=2, ensure_ascii=False).encode("utf-8"))
    print(f"Backup written: {backup}")
    print(f"Checkpoint rewritten: {len(ok)} entries re-keyed per repo.")
    return 0


def _load_common(mode: str) -> tuple[str, list[dict], CassettePlayer, str, str, str, dict, dict[str, dict]]:
    """Shared setup for every mode: GROQ key (skipped for judge -- it makes no Groq calls),
    artifact verification, eval set, cassette, and the filtered checkpoint."""
    groq_key = ""
    if mode != "judge":
        groq_key = os.environ.get("GROQ_API_KEY", "")
        if not groq_key:
            logger.error("GROQ_API_KEY not set. Add it to .env or export it.")
            sys.exit(1)

    # ADR-0059: judge mode makes no Groq calls and never touches the classifier, but it
    # still needs to know WHICH checkpoint entries belong to the current configuration --
    # running the same artifact gate here (rather than skipping it) means a classifier
    # retrained between the synthesis pass and the judge pass is caught explicitly instead
    # of the judge pass silently scoring plans whose provenance no longer matches anything
    # "current".
    current_artifact_hash = _current_repo_hashes()

    issues = load_eval_set()
    logger.info("Eval set: %d issues (%s)",
                len(issues),
                ", ".join(f"{r}: {sum(1 for i in issues if i['repo']==r)}"
                          for r in sorted(set(i['repo'] for i in issues))))

    cassette = CassettePlayer(CASSETTE_PATH, strict=False, allow_record=True)
    logger.info("Cassette: %d entries already recorded at %s", cassette.stats()["entries"], CASSETTE_PATH)

    current_model = TRIAGE_MODEL
    current_prompt_hash = _compute_prompt_hash()
    logger.info(
        "Configured for this run (mode=%s): model=%s prompt_hash=%s artifact_hash=%s",
        mode, current_model, current_prompt_hash, current_artifact_hash,
    )

    checkpoint, current_done = load_checkpoint(current_model, current_prompt_hash, current_artifact_hash)
    if recording_repo_filter() is not None:
        logger.info("Repo filter active (%s): only %d issue(s) in scope; other repos are never "
                    "prompted, called or counted.", sorted(recording_repo_filter()), len(issues))
    current_done = _filter_done_to_issues(current_done, issues)
    current_done = _validated_current_done(
        mode, checkpoint, current_done, current_model, current_prompt_hash, current_artifact_hash,
    )
    return groq_key, issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done


def _load_models(groq_key: str, cassette: CassettePlayer) -> dict[str, dict]:
    """Classifier + resolution predictor + train_df + TriageAssistant per repo. Only called
    by synthesis/full mode -- judge mode never needs any of this."""
    try:
        frozen_retrievers = build_frozen_retrievers(EVAL_SET)
    except ValueError as exc:
        logger.error("%s", exc)
        sys.exit(1)

    models: dict[str, dict] = {}
    config = load_recording_config(ROOT, _CASSETTE_DIR)
    for repo, slug in REPO_MAP.items():
        if repo not in frozen_retrievers or (
            recording_repo_filter() is not None and repo not in recording_repo_filter()
        ):
            # A separate recording set (TRIAGEIQ_RECORDING_SET_DIR) may hold one repo only; the committed
            # set has both, so its behaviour is unchanged.
            logger.info("No %s issues in %s; its models are not loaded", repo, EVAL_SET.name)
            continue
        models_dir = ROOT / "data" / "models"
        processed_dir = ROOT / "data" / "processed"
        try:
            # ADR-0059: only THIS repo's own artifacts, so a cassette entry's provenance
            # names exactly what fed its prompt (not the other repo's classifier too).
            repo_artifact_hashes = artifact_fingerprint.compute_artifact_hashes(ROOT, repo=repo, config=config)
            models[repo] = build_assistant(
                repo,
                slug,
                models_dir=models_dir,
                processed_dir=processed_dir,
                detector=frozen_retrievers[repo],  # frozen, not live FAISS
                config=config,
                groq_api_key=groq_key,
                cache=cassette,
                artifact_hashes=repo_artifact_hashes,
                conformal_adjustment=_load_conformal_adjustments(models_dir).get(repo),
            )
            logger.info("Models loaded for %s", repo)
        except Exception as exc:
            logger.error("Failed to load models for %s: %s", repo, exc)
            sys.exit(1)
    return models


def _build_judge(cassette: CassettePlayer):
    """Lazy import + construct + warm up TriageJudge (Ollama). Only ever called from
    judge/full mode -- --mode synthesis must never reach this function (ADR-0060)."""
    from triage_iq.evaluation.triage_eval import TriageJudge

    judge = TriageJudge(
        model=JUDGE_MODEL, provider=JUDGE_PROVIDER, temperature=0.0, ollama_seed=42, cache=cassette,
    )
    # Throwaway warm-up call (ADR-0019): the first inference after a fresh Ollama model
    # load produces different output than subsequent calls on the same loaded instance —
    # each mode is independently reproducible, but they differ from each other. Absorbing
    # that one-time cold-start here means every REAL judge call below is uniformly
    # warm-mode, so a from-scratch re-run reproduces the identical cassette.
    logger.info("Ollama judge warm-up call (absorbing cold-start variance)...")
    judge._ollama_completion([{"role": "user", "content": "Reply with just: OK"}])
    logger.info("Warm-up done — judge is now in steady warm-mode for the rest of this run.")
    return judge


def _unload_judge_model() -> None:
    """Phase 3c: explicitly unload JUDGE_MODEL from Ollama (keep_alive=0) the moment a
    judge pass ends, instead of restarting Ollama's server with OLLAMA_KEEP_ALIVE=0/
    OLLAMA_MAX_LOADED_MODELS=1 globally -- this machine's Ollama instance may be serving
    other concurrent sessions/tools, and a global server restart would disrupt those for a
    setting this script only needs scoped to its own model. `_ollama_completion`'s own
    per-call keep_alive=-1 (deliberately: never idle-unload mid-pass, avoiding a cold-start
    reload before every one of the ~64 judge calls in a batch) is left unchanged; this is
    the explicit unload for AFTER the batch, achieving the same net VRAM-freed outcome
    without touching that per-call setting or the shared server's global config."""
    try:
        import ollama as _ollama

        host = __import__("os").environ.get("OLLAMA_HOST", "http://localhost:11434")
        _ollama.Client(host=host).generate(model=JUDGE_MODEL, prompt="", keep_alive=0)
        logger.info("Ollama model %s unloaded (keep_alive=0) after the judge pass.", JUDGE_MODEL)
    except Exception as exc:
        logger.warning("Could not explicitly unload Ollama model %s: %s", JUDGE_MODEL, exc)


def _synthesize_one(
    assistant, issue: dict, issue_id: str, i: int, total: int, current_done: dict, checkpoint: dict,
    current_model: str, current_prompt_hash: str, current_artifact_hash: str,
    cassette: CassettePlayer, n_synthesis_recorded: int, mode: str = "synthesis",
) -> tuple[object | None, str | None, int, bool, str | None]:
    """Run synthesis for one issue. Returns (plan_or_None, triage_error_or_None,
    updated_n_synthesis_recorded, already_finalized, synthesis_cache_key_or_None).
    already_finalized=True means this function already wrote and saved a checkpoint entry
    for issue_id (the degraded_schema_invalid residual case) -- the caller must NOT also
    record one, just move on to the next issue. synthesis_cache_key is the cassette key of
    the synthesis call that produced `plan` (None whenever plan is None) -- the caller
    stores it in the checkpoint record so a later judge pass can stamp judge_provenance
    with its real parent (2026-09-23, judge-provenance fix). Every hard-stop condition calls
    sys.exit(1) directly, exactly as the original combined loop did. Shared by --mode full
    and --mode synthesis so the two can never diverge (this project's "one function,
    everyone uses it" precedent)."""
    row = issue_to_row(issue)

    plan = None
    triage_error = None
    synthesis_cache_key: str | None = None
    try:
        plan, meta = assistant.triage_with_metadata(row)
        synthesis_cache_key = meta.get("synthesis_cache_key")
        # 2026-08-30: TruncatedCompletionError is caught INSIDE _call_llm_verbose (Part
        # B3's degrade path, PR #113) and converted to a clean fallback plan before it ever
        # reaches this caller -- confirmed by a zero-quota dry run
        # (scripts/record_cassettes_dry_run_check.py) that this except-TruncatedCompletion
        # -Error block below never fires anymore. Without this check, a truncated (or
        # otherwise degraded) completion would silently proceed and get checkpointed as
        # "done" with no synthesis entry ever reaching the cassette (_call_llm_verbose
        # returns before cache.set() on that path) -- a permanent, silent mismatch between
        # the checkpoint (says done) and the cassette (has nothing for that issue),
        # invisible until some later replay hits a CassetteMissError with no link back to
        # this run. Same failure shape as this engagement's other instrumentation-found-
        # after-the-spend incidents; catch it here, at the one place that knows llm_status.
        llm_status = meta.get("llm_status")
        if llm_status == "degraded_schema_invalid":
            # 2026-09-03 (ADR-0055 Part P1a/2c): a syntactically-complete completion Groq's
            # post-hoc schema validator rejected (missing field or malformed key -- ADR-0055's
            # finding). Empirically non-reproducible on retry (Part A: failed once in 2 live
            # attempts on the same issue) -- treat a FIRST occurrence on a given issue as
            # expected residual, not a systemic problem: log it, checkpoint it excluded from
            # done_ids (retried on the next resume, same mechanism as tpd_hit), and continue
            # to the NEXT issue in THIS run rather than stopping. A SECOND failure of this
            # same kind on the SAME issue (i.e. this checkpoint entry already has
            # schema_invalid_retry=True from a prior run) means it reproduced -- that's no
            # longer "rare residual", stop loudly, matching every other hard-stop's severity.
            prior = current_done.get(issue_id)
            if prior is not None and prior.get("schema_invalid_retry"):
                logger.error(
                    "STOP: schema-validation failure REPRODUCED on #%s (2nd attempt) "
                    "after %d synthesis calls. Cassette has %d entries. This is no "
                    "longer treated as rare residual -- investigate before resuming.",
                    issue_id, n_synthesis_recorded, cassette.stats()["entries"],
                )
                save_checkpoint({"done": checkpoint.get("done", {})})
                print("\n=== SCHEMA VALIDATION FAILURE REPRODUCED (2nd attempt on same issue) ===")
                print(f"Issue: {issue_id}")
                print(f"Synthesis recorded before stop: {n_synthesis_recorded}")
                print(f"Cassette entries: {cassette.stats()['entries']}")
                sys.exit(1)
            logger.warning(
                "Schema-validation failure on #%s (1st occurrence, expected residual "
                "per ADR-0055 Part A) -- logging and continuing to the next issue.",
                issue_id,
            )
            rec = {
                "error": meta.get("groq_error_code", "json_validate_failed"),
                "plan": None, "judge_score": None, "schema_invalid_retry": True,
            }
            _record_done(checkpoint, issue_id, rec, current_model, current_prompt_hash, current_artifact_hash)
            save_checkpoint(checkpoint)
            write_live_status(mode, current_model, current_prompt_hash, current_artifact_hash, total, last_issue_id=issue_id)
            return None, None, n_synthesis_recorded, True, None
        reason = str(meta.get("llm_status_reason") or "")
        if llm_status == "degraded_provider_error" and reason.startswith("rate_limited"):
            # PR #156 turns a provider 429 into a degraded plan instead of an exception, so the
            # TPD branch of the except below no longer sees it. Same handling, same marker: the
            # launcher waits and resumes; this issue is NOT checkpointed (re-running retries it).
            logger.error(
                "STOP: Groq rate limit (%s) after %d synthesis calls. Cassette has %d entries.",
                reason, n_synthesis_recorded, cassette.stats()["entries"],
            )
            save_checkpoint({"done": checkpoint.get("done", {})})
            resume_in_s = _DEFAULT_TPD_WAIT_S
            resume_at = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + resume_in_s, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S UTC")
            write_live_status(
                mode, current_model, current_prompt_hash, current_artifact_hash, total,
                last_issue_id=issue_id, next_resume_at=resume_at,
                extra=[f"STOPPED: Groq rate limit ({reason}) on {issue_id}. Resume in ~{resume_in_s}s."],
            )
            print("\n=== TPD HIT ===")
            print(f"Synthesis recorded: {n_synthesis_recorded}")
            print(f"Cassette entries: {cassette.stats()['entries']}")
            sys.exit(1)
        if llm_status not in ("ok", "parse_retry_succeeded"):
            logger.error(
                "STOP: synthesis degraded (llm_status=%s) after %d synthesis calls. "
                "Cassette has %d entries. This issue is NOT marked done -- re-running "
                "will retry it, not skip it.",
                llm_status, n_synthesis_recorded, cassette.stats()["entries"],
            )
            save_checkpoint({"done": checkpoint.get("done", {})})
            write_live_status(
                mode, current_model, current_prompt_hash, current_artifact_hash, total,
                last_issue_id=issue_id,
                extra=[f"STOPPED: synthesis degraded (llm_status={llm_status}) on {issue_id}."],
            )
            print("\n=== SYNTHESIS DEGRADED (not a genuine completion) ===")
            print(f"Issue: {issue_id}")
            print(f"llm_status={llm_status}")
            print(f"Synthesis recorded before stop: {n_synthesis_recorded}")
            print(f"Cassette entries: {cassette.stats()['entries']}")
            sys.exit(1)
        n_synthesis_recorded += 1
        if not meta.get("llm_cache_hit"):
            # Shared rolling-24h ledger behind the 80 pct recorder cap (tpd_budget_gate.py).
            tpd_budget_gate.record_usage(
                int(meta.get("groq_tokens_prompt", 0) or 0) + int(meta.get("groq_tokens_completion", 0) or 0),
                f"record_cassettes:{issue_id}",
                cached_tokens=meta.get("groq_tokens_cached"),
            )
        logger.info("  synthesis → %s (cache_hit=%s)", plan.predicted_component, meta.get("llm_cache_hit"))
    except TruncatedCompletionError as exc:
        # 2026-08-28: a truncated completion means max_tokens is too small for this model --
        # every subsequent issue is likely to hit the same wall, so this stops the run
        # loudly rather than silently skipping entries (and burning TPD budget) under a
        # config already known to be broken. Raise max_tokens and restart -- the resume
        # mechanism picks up from recording_checkpoint.json as usual.
        logger.error(
            "STOP: completion truncated after %d synthesis calls "
            "(completion_tokens=%d, max_tokens=%d). Cassette has %d entries. "
            "Raise max_tokens and re-run -- resume will continue from checkpoint.",
            n_synthesis_recorded, exc.completion_tokens, exc.max_tokens, cassette.stats()["entries"],
        )
        save_checkpoint({"done": checkpoint.get("done", {})})
        write_live_status(
            mode, current_model, current_prompt_hash, current_artifact_hash, total,
            last_issue_id=issue_id,
            extra=[f"STOPPED: completion truncated on {issue_id} -- raise max_tokens and re-run."],
        )
        print("\n=== TRUNCATED COMPLETION ===")
        print(f"Issue: {issue_id}")
        print(f"completion_tokens={exc.completion_tokens} max_tokens={exc.max_tokens}")
        print(f"Synthesis recorded before stop: {n_synthesis_recorded}")
        print(f"Cassette entries: {cassette.stats()['entries']}")
        sys.exit(1)  # incomplete recording -- see TPD-exit comment below
    except Exception as exc:
        # 2026-08-30: was `if _is_tpd_error(exc)` only -- too narrow. _groq_completion
        # already retries a RateLimitError internally (6 attempts, exponential backoff)
        # before this exception ever reaches here, so by the time we see one, it has
        # already survived real backoff and is not a transient blip. But its message does
        # not reliably contain "daily"/"tpd" (Groq's rate-limit body uses 'code':
        # 'rate_limit_exceeded' whether the underlying cause is a per-minute or per-day
        # ceiling -- confirmed directly from this session's captured raw Groq error
        # bodies). Under the old check, a sustained-but-not-explicitly-"daily" rate limit
        # fell through to the generic except branch below and got recorded as a permanent
        # per-issue failure (checkpointed done, never retried) -- the same silent-mismatch
        # shape the llm_status check above this block exists to prevent, just for a
        # different trigger. _is_rate_limit_error covers both.
        if _is_rate_limit_error(exc):
            logger.error(
                "STOP: Groq rate limit (TPD or sustained TPM) hit after %d synthesis "
                "calls. Cassette has %d entries. Groq error: %s",
                n_synthesis_recorded, cassette.stats()["entries"], exc,
            )
            save_checkpoint({"done": checkpoint.get("done", {})})
            tpd_budget_gate.observe_tpd_429(str(exc))
            resume_in_s = _parse_tpd_wait(str(exc))
            resume_at = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + resume_in_s, tz=timezone.utc
            ).strftime("%Y-%m-%d %H:%M:%S UTC")
            write_live_status(
                mode, current_model, current_prompt_hash, current_artifact_hash, total,
                last_issue_id=issue_id, next_resume_at=resume_at,
                extra=[f"STOPPED: Groq rate limit on {issue_id}. Resume in ~{resume_in_s}s."],
            )
            print(f"\n=== TPD HIT ===")
            print(f"Synthesis recorded: {n_synthesis_recorded}")
            print(f"Cassette entries: {cassette.stats()['entries']}")
            # exit(1): this recording is INCOMPLETE. exit(0) here previously let a partial
            # cassette look like a clean run to the shell -- CI's "Update eval baseline"
            # step would then hit CassetteMissError on the first un-recorded issue with no
            # indication the recording itself was short. Local resumable use is unaffected:
            # re-running still resumes from recording_checkpoint.json regardless of exit code.
            sys.exit(1)
        if _is_connection_error(exc):
            logger.error(
                "STOP: connection lost after %d synthesis calls. Cassette has %d entries. Error: %s",
                n_synthesis_recorded, cassette.stats()["entries"], exc,
            )
            save_checkpoint({"done": checkpoint.get("done", {})})
            write_live_status(
                mode, current_model, current_prompt_hash, current_artifact_hash, total,
                last_issue_id=issue_id,
                extra=[f"STOPPED: connection lost on {issue_id}."],
            )
            print("\n=== CONNECTION LOST ===")
            print(f"Synthesis recorded: {n_synthesis_recorded}")
            print(f"Cassette entries: {cassette.stats()['entries']}")
            sys.exit(1)  # incomplete recording -- see TPD-exit comment above
        logger.warning("  synthesis FAILED: %s", exc)
        triage_error = str(exc)

    return plan, triage_error, n_synthesis_recorded, False, synthesis_cache_key


def _judge_one(
    judge, issue: dict, plan_dict: dict, n_judge_recorded: int,
    cassette: CassettePlayer, parent_synthesis_key: str | None,
) -> tuple[dict | None, int, bool]:
    """Score one already-synthesized plan (plan_dict already excludes
    _JUDGE_EXCLUDED_PLAN_FIELDS). Returns (judge_score_dict_or_None, updated
    n_judge_recorded, hit_fatal_tpd) -- the caller decides the exit message/checkpoint
    write for hit_fatal_tpd, since that differs between --mode full and --mode judge.

    parent_synthesis_key is the checkpoint's synthesis_cache_key for this issue -- passed
    through to judge.score() so a fresh (non-cache-hit) judge call gets stamped with
    judge_provenance (2026-09-23, judge-provenance fix). The artifact_hashes stamped are
    INHERITED from that parent synthesis cassette entry (cassette.get_provenance), never
    recomputed here -- a judge call has no direct classifier/predictor/retrieval-index
    dependency of its own. parent_synthesis_key may be None (e.g. a checkpoint entry
    recorded before this fix) -- judge.score() simply skips stamping in that case, same as
    it always has for callers that don't pass it."""
    time.sleep(JUDGE_DELAY)
    plan_json = json.dumps(plan_dict, ensure_ascii=False)
    gold = {
        "component": issue["gold_component"],
        "priority": issue["gold_priority"],
        "actual_resolution_days": issue["actual_resolution_days"],
    }
    inherited_artifact_hashes = (
        cassette.get_provenance(parent_synthesis_key) if parent_synthesis_key else None
    )

    judge_score = None
    _judge_exc: Exception | None = None
    for _attempt in range(6):
        try:
            score = judge.score(
                issue_title=issue["title"], issue_body=issue["body"][:600],
                triage_plan_json=plan_json, gold=gold,
                parent_synthesis_key=parent_synthesis_key,
                artifact_hashes=inherited_artifact_hashes,
            )
            judge_score = score.model_dump()
            n_judge_recorded += 1
            logger.info("  judge → %d/%d", score.total(), sum(DIMENSION_MAX.values()))
            _judge_exc = None
            break
        except Exception as exc:
            if _is_tpd_error(exc):
                _judge_exc = exc
                break  # genuine daily limit — stop outer loop below (local judge: effectively unreachable, kept for defense in depth)
            if _is_connection_error(exc):
                logger.error("STOP: connection lost during judging: %s", exc)
                print("\n=== CONNECTION LOST (during judge) ===")
                print(f"Judge recorded: {n_judge_recorded}")
                sys.exit(1)
            if _is_rate_limit_error(exc):
                _wait = 20 * (2 ** _attempt)
                logger.warning("  judge TPM rate limit (per-minute) — waiting %ds (attempt %d/6): %s",
                               _wait, _attempt + 1, str(exc)[:200])
                time.sleep(_wait)
                continue
            logger.warning("  judge FAILED: %s", exc)
            break

    if _judge_exc is not None:
        return None, n_judge_recorded, True
    return judge_score, n_judge_recorded, False


def run_full(groq_key, issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done) -> None:
    """Original combined behavior: synthesis + judge per issue, one pass. Default mode --
    kept for any caller that doesn't care about the RAM/VRAM split (ADR-0060)."""
    models = _load_models(groq_key, cassette)
    judge = _build_judge(cassette)

    done_ids = {k for k, v in current_done.items() if not v.get("tpd_hit") and not v.get("schema_invalid_retry")}
    n_tpd_retry = len(current_done) - len(done_ids)
    logger.info("Checkpoint: %d issues already processed under current config (%d tpd_hit will retry)",
                len(done_ids), n_tpd_retry)

    n_synthesis_recorded = 0
    n_judge_recorded = 0
    n_skipped = 0
    results: dict[str, dict] = {}

    for i, issue in enumerate(issues):
        issue_id = issue["id"]
        repo = issue["repo"]

        if issue_id in done_ids:
            logger.info("[%d/%d] %s — skipped (checkpoint)", i + 1, len(issues), issue_id)
            results[issue_id] = current_done[issue_id]
            n_skipped += 1
            continue

        if i > 0 and issue_id not in done_ids:
            time.sleep(SYNTHESIS_DELAY)

        _enforce_budget_reserve(groq_key)
        logger.info("[%d/%d] %s — triaging …", i + 1, len(issues), issue_id)
        assistant = models[repo]["assistant"]
        plan, triage_error, n_synthesis_recorded, already_finalized, synthesis_cache_key = _synthesize_one(
            assistant, issue, issue_id, i, len(issues), current_done, checkpoint,
            current_model, current_prompt_hash, current_artifact_hash, cassette, n_synthesis_recorded,
            mode="full",
        )
        if already_finalized:
            continue
        if plan is None:
            rec = {"error": triage_error, "plan": None, "judge_score": None}
            results[issue_id] = rec
            _record_done(checkpoint, issue_id, rec, current_model, current_prompt_hash, current_artifact_hash)
            save_checkpoint(checkpoint)
            write_live_status("full", current_model, current_prompt_hash, current_artifact_hash, len(issues), last_issue_id=issue_id)
            continue

        plan_dict = plan.model_dump(exclude=_JUDGE_EXCLUDED_PLAN_FIELDS)
        judge_score, n_judge_recorded, hit_fatal_tpd = _judge_one(
            judge, issue, plan_dict, n_judge_recorded, cassette, synthesis_cache_key,
        )
        if hit_fatal_tpd:
            logger.error("STOP: Groq TPD (daily quota) hit during judging after %d judge calls.", n_judge_recorded)
            rec = {"plan": plan.model_dump(), "judge_score": None, "tpd_hit": True,
                   "synthesis_cache_key": synthesis_cache_key}
            results[issue_id] = rec
            _record_done(checkpoint, issue_id, rec, current_model, current_prompt_hash, current_artifact_hash)
            save_checkpoint(checkpoint)
            write_live_status(
                "full", current_model, current_prompt_hash, current_artifact_hash, len(issues),
                last_issue_id=issue_id, extra=[f"STOPPED: Groq TPD during judging on {issue_id}."],
            )
            print(f"\n=== TPD HIT (during judge) ===")
            print(f"Synthesis recorded: {n_synthesis_recorded}")
            print(f"Judge recorded: {n_judge_recorded}")
            sys.exit(1)

        rec = {
            "plan": plan.model_dump(), "judge_score": judge_score, "error": triage_error,
            "synthesis_cache_key": synthesis_cache_key,
        }
        if judge_score is not None:
            rec["judge_model_used"] = JUDGE_MODEL
            rec["judge_prompt_hash_used"] = compute_judge_prompt_hash()
        results[issue_id] = rec
        _record_done(checkpoint, issue_id, rec, current_model, current_prompt_hash, current_artifact_hash)
        save_checkpoint(checkpoint)
        write_live_status("full", current_model, current_prompt_hash, current_artifact_hash, len(issues), last_issue_id=issue_id)

    _print_summary_full(issues, results, current_model, current_prompt_hash, n_synthesis_recorded, n_skipped, cassette)


def run_synthesis(groq_key, issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done) -> None:
    """--mode synthesis: Groq calls only. Never imports TriageJudge, never touches Ollama --
    RAM/VRAM stay free for whatever else needs them (ADR-0060). Checkpoints each success as
    judge_pending (plan present, judge_score None) instead of calling the judge."""
    models = _load_models(groq_key, cassette)

    # "Already done" for synthesis purposes = has a plan already (judged or judge-pending),
    # OR a permanent non-retryable synthesis failure. Identical formula to run_full's --
    # a synthesis-only pass and a full pass must treat "already synthesized" identically.
    done_ids = {k for k, v in current_done.items() if not v.get("tpd_hit") and not v.get("schema_invalid_retry")}
    done_ids |= set(recorded_failures(ROOT, _CASSETTE_DIR))  # D97.5: counted as failures, never retried
    n_tpd_retry = len(set(current_done) - done_ids)
    logger.info("Checkpoint: %d issues already synthesized (%d retryable will retry)", len(done_ids), n_tpd_retry)

    n_synthesis_recorded = 0
    n_skipped = 0
    n_pending_judge = 0

    for i, issue in enumerate(issues):
        issue_id = issue["id"]
        repo = issue["repo"]

        if issue_id in done_ids:
            logger.info("[%d/%d] %s — skipped (checkpoint)", i + 1, len(issues), issue_id)
            n_skipped += 1
            continue

        if i > 0 and issue_id not in done_ids:
            time.sleep(SYNTHESIS_DELAY)

        _enforce_budget_reserve(groq_key)
        logger.info("[%d/%d] %s — synthesizing …", i + 1, len(issues), issue_id)
        assistant = models[repo]["assistant"]
        plan, triage_error, n_synthesis_recorded, already_finalized, synthesis_cache_key = _synthesize_one(
            assistant, issue, issue_id, i, len(issues), current_done, checkpoint,
            current_model, current_prompt_hash, current_artifact_hash, cassette, n_synthesis_recorded,
            mode="synthesis",
        )
        if already_finalized:
            continue

        rec = {
            "plan": plan.model_dump() if plan is not None else None,
            "judge_score": None,
            "judge_pending": plan is not None,
            "error": triage_error,
            "synthesis_cache_key": synthesis_cache_key,
        }
        _record_done(checkpoint, issue_id, rec, current_model, current_prompt_hash, current_artifact_hash)
        save_checkpoint(checkpoint)
        write_live_status(
            "synthesis", current_model, current_prompt_hash, current_artifact_hash, len(issues),
            last_issue_id=issue_id,
        )
        if plan is not None:
            n_pending_judge += 1

    total_synthesized = n_skipped + n_synthesis_recorded
    print(f"\n=== SYNTHESIS {'COMPLETE' if total_synthesized >= len(issues) else 'PARTIAL'} ===")
    print(f"Model:               {current_model}")
    print(f"Prompt hash:         {current_prompt_hash}")
    print(f"Artifact hash:       {current_artifact_hash}")
    print(f"Issues synthesized:  {total_synthesized}/{len(issues)} (skipped {n_skipped}, new {n_synthesis_recorded})")
    print(f"Awaiting judge pass: {n_pending_judge} new this run (run --mode judge next)")
    if total_synthesized < len(issues):
        sys.exit(1)


def _judge_config_current(rec: dict) -> bool:
    """True iff `rec`'s stored judge_model_used/judge_prompt_hash_used match the CURRENTLY
    configured judge model/rubric. A checkpoint entry judged under a since-changed judge
    model or rubric text must be treated the same as never-judged for scheduling purposes
    -- otherwise a judge config change would silently leave stale scores uncorrected
    (2026-09-23, judge-provenance fix, B4). Deliberately a runtime predicate on stored
    FIELDS rather than folded into the (issue_id, model, prompt_hash, artifact_hash)
    checkpoint key itself: that key already gates whether SYNTHESIS is considered done, and
    a judge-only config change must invalidate judging without also forcing a full,
    quota-burning re-synthesis of every issue -- the two concerns are independent and must
    stay able to invalidate independently."""
    return (
        rec.get("judge_model_used") == JUDGE_MODEL
        and rec.get("judge_prompt_hash_used") == compute_judge_prompt_hash()
    )


def _pending_judge_entries(current_done: dict[str, dict]) -> dict[str, dict]:
    """Entries that are synthesis-done but NOT fully-done under the CURRENT judge config:
    plan present, and either judge_score is still None or it was scored under a
    since-changed judge model/rubric (_judge_config_current). Deliberately NOT the same set
    as run_synthesis's done_ids (which includes fully-judged entries too) -- this is the one
    function that must distinguish "synthesis-done" from "fully-done" (Phase 2c), so both
    run_judge and its test import this same definition rather than each re-deriving it."""
    return {
        issue_id: v for issue_id, v in current_done.items()
        if v.get("plan") is not None
        and (v.get("judge_score") is None or not _judge_config_current(v))
    }


def _fully_judged_count(current_done: dict[str, dict]) -> int:
    """Entries with a real judge_score recorded under the CURRENT judge config -- the ONLY
    thing a completion summary may count toward "N/64 done". Never count len(current_done)
    or a synthesis-only count here; that is exactly the bug this function exists to make
    structurally impossible (Phase 2c). A judge_score scored under a stale judge config
    does not count (Phase B4)."""
    return sum(
        1 for v in current_done.values()
        if v.get("judge_score") is not None and _judge_config_current(v)
    )


def run_judge(issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done) -> None:
    """--mode judge: batch-score every synthesis-done, not-yet-judged entry with the local
    Ollama judge. Loads no classifier/predictor/retriever, makes zero Groq calls -- Ollama
    is the only heavy thing this mode touches, and only for the duration of this pass."""
    by_id = {issue["id"]: issue for issue in issues}

    pending = _pending_judge_entries(current_done)
    already_judged = _fully_judged_count(current_done)
    not_yet_synthesized = len(issues) - len(current_done)

    logger.info(
        "Judge pass: %d already judged, %d pending judge, %d not yet synthesized (need "
        "--mode synthesis for those first).",
        already_judged, len(pending), not_yet_synthesized,
    )
    if not pending:
        print("\n=== NOTHING TO JUDGE ===")
        print(f"Already judged: {already_judged}/{len(issues)}")
        print(f"Not yet synthesized: {not_yet_synthesized}/{len(issues)} (run --mode synthesis first)")
        if not_yet_synthesized:
            sys.exit(1)
        return

    judge = _build_judge(cassette)
    n_judge_recorded = 0

    try:
        for i, (issue_id, rec) in enumerate(pending.items()):
            issue = by_id[issue_id]
            logger.info("[%d/%d] %s — judging …", i + 1, len(pending), issue_id)
            plan_dict = {k: v for k, v in rec["plan"].items() if k not in _JUDGE_EXCLUDED_PLAN_FIELDS}
            judge_score, n_judge_recorded, hit_fatal_tpd = _judge_one(
                judge, issue, plan_dict, n_judge_recorded, cassette, rec.get("synthesis_cache_key"),
            )
            if hit_fatal_tpd:
                logger.error("STOP: judge hit a fatal rate-limit signal after %d judge calls "
                             "(unexpected for a local Ollama judge -- investigate).", n_judge_recorded)
                print(f"\n=== JUDGE PASS STOPPED (unexpected rate-limit signal) ===")
                print(f"Judge recorded this run: {n_judge_recorded}")
                sys.exit(1)

            updated = {
                **rec, "judge_score": judge_score, "judge_pending": False,
                "judge_model_used": JUDGE_MODEL if judge_score is not None else rec.get("judge_model_used"),
                "judge_prompt_hash_used": (
                    compute_judge_prompt_hash() if judge_score is not None
                    else rec.get("judge_prompt_hash_used")
                ),
            }
            _record_done(checkpoint, issue_id, updated, current_model, current_prompt_hash, current_artifact_hash)
            save_checkpoint(checkpoint)
            write_live_status(
                "judge", current_model, current_prompt_hash, current_artifact_hash, len(issues),
                last_issue_id=issue_id,
            )
    finally:
        # Phase 3c: unload the model the moment this pass is done (success, partial, or a
        # sys.exit above) so VRAM is freed immediately rather than waiting for Ollama's own
        # idle-unload timer -- runs even on the early-exit paths, not just the happy path.
        _unload_judge_model()

    # Re-derive from checkpoint["done"] (not the `pending`/`already_judged` snapshot taken
    # before this loop ran) so the final count reflects what THIS run actually wrote.
    current_config_done = {
        v["issue_id"]: v for v in checkpoint["done"].values()
        if rf.entry_is_current(v, current_model, current_prompt_hash, current_artifact_hash, _repos_for(current_artifact_hash))
    }
    current_config_done = _filter_done_to_issues(current_config_done, issues)
    final_judged = _fully_judged_count(current_config_done)
    n_failed = len(set(recorded_failures(ROOT, _CASSETTE_DIR)) & set(by_id))  # nothing to judge (D97.5)
    print(f"\n=== JUDGE {'COMPLETE' if final_judged + n_failed >= len(issues) else 'PARTIAL'} ===")
    print(f"Model:            {current_model}")
    print(f"Prompt hash:      {current_prompt_hash}")
    print(f"Artifact hash:    {current_artifact_hash}")
    print(f"Judge recorded:   {n_judge_recorded} this run")
    print(f"Fully judged:     {final_judged}/{len(issues)} ({n_failed} recorded failures score 0)")
    if final_judged + n_failed < len(issues):
        sys.exit(1)


def _print_summary_full(issues, results, current_model, current_prompt_hash, n_synthesis_recorded, n_skipped, cassette) -> None:
    completed = [v for v in results.values() if v.get("judge_score") is not None]
    if completed and n_synthesis_recorded > 0:
        scores = [JudgeScore.model_validate(v["judge_score"]) for v in completed]
        total_scores = [s.total() for s in scores]
        print(f"\n=== RECORDING COMPLETE ===")
        print(f"Model:              {current_model}")
        print(f"Prompt hash:        {current_prompt_hash}")
        print(f"Issues processed:   {len(results)}")
        print(f"Skipped (cached):   {n_skipped}")
        print(f"Synthesis recorded: {n_synthesis_recorded}")
        print(f"Cassette entries:   {cassette.stats()['entries']}")
        print(f"Judge score (mean): {np.mean(total_scores):.2f}/15 ({np.mean(total_scores)/15*100:.0f}%)")

        by_repo: dict[str, list] = {}
        for issue in issues:
            r = results.get(issue["id"], {})
            if r.get("judge_score"):
                by_repo.setdefault(issue["repo"], []).append(JudgeScore.model_validate(r["judge_score"]).total())
        for repo, repo_scores in by_repo.items():
            print(f"  {repo}: n={len(repo_scores)}, mean={np.mean(repo_scores):.2f}/15")
    elif completed and n_synthesis_recorded == 0:
        print(f"\n=== NOT RECORDING COMPLETE (zero live synthesis calls this run) ===")
        print(f"Model:            {current_model}")
        print(f"Prompt hash:      {current_prompt_hash}")
        print(f"Issues skipped (checkpoint): {n_skipped}/{len(issues)}")
        print(f"Cassette entries: {cassette.stats()['entries']}")
        sys.exit(1)
    else:
        print(f"\n=== RECORDING INCOMPLETE — no judge scores ===")
        print(f"Model:            {current_model}")
        print(f"Prompt hash:      {current_prompt_hash}")
        print(f"Cassette entries: {cassette.stats()['entries']}")

    # --- Completeness assertion ---
    # The loop above can silently leave an issue with judge_score=None without ever hitting
    # one of the sys.exit(1) paths above. Those gaps are invisible here in this script's own
    # output -- they only surface later as a CassetteMissError in run_eval.py's replay, in a
    # different job step, with no link back to this run. Assert it here instead: every issue
    # must have a non-None judge_score, or this is not a usable recording.
    missing = [iid for iid in (i["id"] for i in issues) if results.get(iid, {}).get("judge_score") is None]
    if missing:
        print(f"\n=== INCOMPLETE: {len(missing)}/{len(issues)} issues missing a judge score ===")
        print(f"Missing: {missing[:20]}{' ...' if len(missing) > 20 else ''}")
        sys.exit(1)


def main() -> None:
    args = parse_args()
    if args.validate_checkpoint:
        sys.exit(run_validate_checkpoint(args.fix))
    if args.migrate_checkpoint:
        sys.exit(run_migrate_checkpoint(args.fix))
    (
        groq_key, issues, cassette, current_model, current_prompt_hash,
        current_artifact_hash, checkpoint, current_done,
    ) = _load_common(args.mode)

    if args.mode == "synthesis":
        run_synthesis(groq_key, issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done)
    elif args.mode == "judge":
        run_judge(issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done)
    else:
        run_full(groq_key, issues, cassette, current_model, current_prompt_hash, current_artifact_hash, checkpoint, current_done)


if __name__ == "__main__":
    main()

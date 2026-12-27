"""Replay-validate the 150-issue recording set and capture every synthesis request. No network, no .env.

Usage: validate.py REPO_ROOT SET_DIR OUT_JSON
"""
from __future__ import annotations

import hashlib
import json
import socket
import sys
from importlib.metadata import version
from pathlib import Path
from typing import Any

root, set_dir, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])


def _blocked(*_a: Any, **_k: Any) -> None:
    raise RuntimeError("network access attempted")


socket.socket.connect = _blocked  # type: ignore[method-assign,assignment]
socket.create_connection = _blocked  # type: ignore[assignment]

import dotenv  # noqa: E402

dotenv.load_dotenv = lambda *a, **k: False  # the recorder loads .env at import; never read it here

sys.path[:0] = [str(root / "eval"), str(root / "src")]
import checkpoint_validation as cv  # noqa: E402
import record_cassettes as rc  # noqa: E402
import triage_iq  # noqa: E402
from cassette import CassetteMissError  # noqa: E402
from recording_config import issue_to_row, load_recording_config  # noqa: E402
import artifact_fingerprint  # noqa: E402
import repo_fingerprint as rf  # noqa: E402

assert Path(triage_iq.__file__).is_relative_to(root), triage_iq.__file__

issues, cassette, assistants, _ = cv.build_replay_context(need_judge=False)
orig = cassette.compute_key
calls: list[dict[str, Any]] = []


def spy(provider: str, model: str, messages: list[dict], *a: Any, **k: Any) -> str:
    key = orig(provider, model, messages, *a, **k)
    calls.append({"key": key, "messages_sha256": hashlib.sha256(
        json.dumps(messages, sort_keys=True, ensure_ascii=False).encode()).hexdigest()})
    return key


cassette.compute_key = spy  # type: ignore[method-assign]
rows: dict[str, Any] = {}
for issue in issues:
    calls.clear()
    try:
        _, meta = assistants[issue["repo"]].triage_with_metadata(issue_to_row(issue))
        outcome = f"replayed:{meta.get('llm_status')}"
    except CassetteMissError:
        outcome = "not_in_cassette"
    rows[issue["id"]] = {"repo": issue["repo"], "outcome": outcome, "requests": list(calls)}
cassette.compute_key = orig  # type: ignore[method-assign]

done = json.loads((set_dir / "cassettes" / "recording_checkpoint.json").read_text("utf-8"))["done"]
results = cv.validate_checkpoint_detailed(issues, cassette, {"done": done}, assistants=assistants)
repo_hashes = rf.per_repo_hashes(
    artifact_fingerprint.compute_artifact_hashes(
        root, config=load_recording_config(root, set_dir / "cassettes")),
    load_recording_config(root, set_dir / "cassettes"),
)
res = {
    "versions": {p: version(p) for p in ("torch", "transformers", "sentence-transformers", "tokenizers",
                                          "numpy", "scikit-learn", "lightgbm")},
    "n_issues": len(issues),
    "checkpoint_entries": len(done),
    "entries_without_plan": sorted(r["issue_id"] for r in done.values() if r.get("plan") is None),
    "validated": len(results),
    "status_counts": {s: sum(r.status == s for r in results.values())
                      for s in (cv.VALID, cv.STALE_SYNTHESIS, cv.STALE_JUDGE)},
    "not_valid": {i: [r.status, r.detail] for i, r in results.items() if r.status != cv.VALID},
    "prompt_template_hash": rc._compute_prompt_hash(),
    "recorded_prompt_hashes": sorted({r["prompt_hash"] for r in done.values()}),
    "artifact_hashes": str(repo_hashes),
    "recorded_artifact_hashes": sorted({r["artifact_hash"] for r in done.values()}),
    "issues": rows,
}
out.write_text(json.dumps(res, indent=1), "utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "issues"}, indent=1))

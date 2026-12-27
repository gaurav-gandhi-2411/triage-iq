"""Startup, memory and 20-request check of one image. Usage: serve_check.py old|new RUN_NO."""

from __future__ import annotations

import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from common import OUT, docker, env_args, wait_ram

PROCS = (
    'for p in /proc/[0-9]*; do echo "== ${p#/proc/}"; tr "\\0" " " < $p/cmdline; echo; '
    'grep -E "^(Name|PPid|VmHWM|VmRSS|Threads)" $p/status; done'
)


def memory(name: str) -> dict[str, Any]:
    """cgroup counters plus per-process VmHWM/VmRSS."""
    out: dict[str, Any] = {}
    for key in ("memory.peak", "memory.current", "memory.events", "memory.swap.peak",
                "memory.swap.current", "memory.max", "cpu.max"):
        res = docker("exec", name, "cat", f"/sys/fs/cgroup/{key}")
        out[key] = res.stdout.strip() if res.returncode == 0 else f"ERR {res.stderr.strip()}"
    res = docker("exec", name, "sh", "-c", PROCS)
    procs = []
    for block in res.stdout.split("== ")[1:]:
        lines = block.splitlines()
        info = {"pid": lines[0], "cmdline": lines[1].strip() if len(lines) > 1 else ""}
        for ln in lines[2:]:
            if ":" in ln:
                k, v = ln.split(":", 1)
                info[k] = v.strip()
        procs.append(info)
    out["processes"] = procs
    return out


def pick_requests() -> list[dict[str, Any]]:
    """Per repo: the 5 longest bodies the API accepts plus the first 5 of the seeded draw."""
    rows = [json.loads(ln) for ln in open(OUT / "sample.jsonl", encoding="utf-8")]
    per_repo = []
    for repo in ("microsoft/vscode", "kubernetes/kubernetes"):
        mine = [r for r in rows if r["repo"] == repo]
        ok = [r for r in mine[:20] if len(r["body"]) <= 32000 and len(r["title"]) <= 512][:5]
        drawn = [r for r in mine[20:] if len(r["body"]) <= 32000 and len(r["title"]) <= 512]
        per_repo.append(ok + drawn[: 10 - len(ok)])
    return [r for pair in zip(*per_repo) for r in pair]


def post(name: str, i: int, row: dict[str, Any]) -> dict[str, Any]:
    """One /triage request from inside the container, with its own client IP for the limiter."""
    body = {"repo": row["repo"], "title": row["title"], "body": row["body"],
            "issue_number": row["number"]}
    if row["created_at"]:
        body["created_at"] = row["created_at"]
    t0 = time.monotonic()
    res = docker(
        "exec", "-i", name, "curl", "-s", "-m", "90", "-w", "\n%{http_code}",
        "-H", "Content-Type: application/json", "-H", f"X-Forwarded-For: 10.0.0.{i + 1}",
        "--data-binary", "@-", "http://localhost:8080/triage",
        stdin=json.dumps(body), timeout=150,
    )
    text, _, code = res.stdout.rpartition("\n")
    out: dict[str, Any] = {"repo": row["repo"], "number": row["number"], "http": code,
                           "seconds": round(time.monotonic() - t0, 2)}
    try:
        parsed = json.loads(text)
        out["llm_status"] = parsed.get("_llm_status")
        out["llm_status_reason"] = parsed.get("_llm_status_reason")
        out["neighbours"] = len(parsed.get("similar_issues") or [])
    except json.JSONDecodeError:
        out["body"] = text[:300]
    return out


def main() -> None:
    """Run one container of one image through startup, memory reads and requests."""
    image, run_no = sys.argv[1], sys.argv[2]
    name = f"tiq412-srv-{image}-{run_no}"
    result: dict[str, Any] = {"image": image, "run": run_no, "container": name}
    result["free_kib_before"] = wait_ram(name)
    t0 = time.monotonic()
    res = docker("run", "-d", "--name", name, "--memory=4g", "--cpus=2", "--network", "none",
                 *env_args(), f"triageiq-local:{image}")
    if res.returncode != 0:
        raise SystemExit(f"docker run failed: {res.stderr}")
    result["docker_run_returned_s"] = round(time.monotonic() - t0, 2)
    health = None
    while time.monotonic() - t0 < 600:
        res = docker("exec", name, "curl", "-s", "-m", "5", "-w", "\n%{http_code}",
                     "http://localhost:8080/health")
        text, _, code = res.stdout.rpartition("\n")
        if code == "200":
            health = json.loads(text)
            break
        state = docker("inspect", "-f", "{{.State.Running}} {{.State.ExitCode}} "
                       "{{.State.OOMKilled}}", name).stdout.strip()
        if not state.startswith("true"):
            result["died"] = state
            break
        time.sleep(1)
    result["time_to_healthy_s"] = round(time.monotonic() - t0, 2) if health else None
    result["health"] = health
    if health:
        result["after_load"] = memory(name)
        rows = pick_requests()
        with ThreadPoolExecutor(max_workers=8) as pool:
            result["requests"] = list(pool.map(lambda x: post(name, *x), enumerate(rows)))
        result["after_requests"] = memory(name)
    logs = docker("logs", name)
    full = logs.stdout + "\n--- stderr ---\n" + logs.stderr
    (OUT / f"server_{image}_{run_no}.log").write_text(full, encoding="utf-8")
    bad = re.compile(r"WARN|ERROR|CRITICAL|Traceback|Exception|Error:", re.IGNORECASE)
    result["log_warnings_errors"] = [ln for ln in full.splitlines() if bad.search(ln)]
    result["log_lines"] = len(full.splitlines())
    result["state_before_stop"] = docker(
        "inspect", "-f", "{{.State.Running}} oom={{.State.OOMKilled}} restarts={{.RestartCount}}",
        name).stdout.strip()
    docker("stop", name)
    (OUT / f"server_{image}_{run_no}.json").write_text(json.dumps(result, indent=1),
                                                       encoding="utf-8")
    print(json.dumps({k: result.get(k) for k in ("container", "time_to_healthy_s")}), flush=True)


if __name__ == "__main__":
    main()

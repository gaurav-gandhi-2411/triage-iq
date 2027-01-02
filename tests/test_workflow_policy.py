"""Workflow policy: what a GitHub Actions workflow in this repo is allowed to trigger on and cost.

Why: in Dec 2026 CI ran on every push to every branch, downloaded model files from Cloud Storage
each time (about 650 GiB and INR 6,300 of egress in two weeks), and nothing bounded how long or
how often a workflow could run. tests/test_no_gcs_in_ci.py covers what CI may read and sign in to;
this file covers how often and how long it may run. Every rule fails the build.

  P1  `push` must name specific branches (no `on: push`, no `**`, no branches-ignore).
  P2  every workflow except deploy.yml has `concurrency` with a group and cancel-in-progress: true,
      so 300 quick commits leave one run, not 300. The group must not contain run_id, run_number,
      run_attempt or a sha (a per-run group never cancels anything). A workflow whose only trigger
      is workflow_call is exempt: it runs inside its caller's concurrency.
  P3  every job has timeout-minutes (a positive integer, at most 180).
  P4  no schedule fires more often than hourly (cron evaluated over a full leap year; a
      commented-out, paused schedule is evaluated too, so re-enabling it cannot break the rule).
  P5  no `pull_request_target` trigger (it runs with secrets on fork PRs) and no workflow that
      dispatches another (`gh workflow run`, the /dispatches API): a loop would bypass P2.
  C4  this file is part of the required `test` check: ci.yml runs `pytest tests/` whole, on every
      pull_request and on push to main, with no path filter. The pytest step is exactly one
      command in command position (no `||`, `;`, `&&`, pipe, `set +e`, `exit 0`), with no step
      `if`, `continue-on-error` or `timeout-minutes`, and PYTEST_ADDOPTS is never set.
"""

from __future__ import annotations

import re
from collections import Counter
from datetime import date, timedelta
from pathlib import Path
from typing import Any

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
WORKFLOWS_DIR = ROOT / ".github" / "workflows"

# deploy.yml queues instead of cancelling: cancelling a `gcloud run deploy` mid-cutover can leave
# traffic split between revisions. Adding a name here is a reviewed decision.
CANCEL_EXEMPT = {"deploy.yml"}
MAX_TIMEOUT_MINUTES = 180
MIN_SCHEDULE_GAP_MINUTES = 60
MAX_RUNS_PER_DAY = 24


def _workflow_files() -> list[Path]:
    return sorted([*WORKFLOWS_DIR.glob("*.yml"), *WORKFLOWS_DIR.glob("*.yaml")])


def _on(doc: dict[str, Any]) -> Any:
    """The trigger block. PyYAML (YAML 1.1) parses the bare key `on` as boolean True."""
    if True in doc:
        return doc[True]
    return doc.get("on")


# ---------------------------------------------------------------------------------- P1: push
def push_violations(doc: dict[str, Any]) -> list[str]:
    on = _on(doc)
    if on is None:
        return ["no `on` trigger block"]
    if isinstance(on, str):
        return ["`on: push` triggers on every branch"] if on == "push" else []
    if isinstance(on, list):
        return ["`on: [push, ...]` triggers on every branch"] if "push" in on else []
    if not isinstance(on, dict):
        return [f"unreadable `on` block: {type(on).__name__}"]
    if "push" not in on:
        return []
    cfg = on["push"]
    if not isinstance(cfg, dict):
        return ["`push:` with no branches triggers on every branch"]
    if "branches-ignore" in cfg:
        return ["push uses branches-ignore (everything else runs); list branches instead"]
    branches, tags = cfg.get("branches"), cfg.get("tags")
    if not branches:
        if tags and "tags-ignore" not in cfg:
            return []  # a tags-only push never runs for a branch
        return ["push without a non-empty `branches` list triggers on every branch"]
    if not isinstance(branches, list) or not all(isinstance(b, str) for b in branches):
        return [f"push branches must be a list of names: {branches!r}"]
    return [f"push branch pattern {b!r} matches more than one branch" for b in branches if "*" in b]


# ------------------------------------------------------------------------------ P2: concurrency
# A group that differs on every run (or every commit) never has a second run to cancel.
_PER_RUN_GROUP = re.compile(r"run_id|run_number|run_attempt|\bsha\b|head_commit", re.I)


def is_workflow_call_only(doc: dict[str, Any]) -> bool:
    """True when `workflow_call` is the only trigger: the run belongs to the caller's concurrency."""
    on = _on(doc)
    if isinstance(on, str):
        return on == "workflow_call"
    if isinstance(on, list):
        return on == ["workflow_call"]
    return isinstance(on, dict) and set(on) == {"workflow_call"}


def concurrency_violations(name: str, doc: dict[str, Any]) -> list[str]:
    if name in CANCEL_EXEMPT or is_workflow_call_only(doc):
        return []
    conc = doc.get("concurrency")
    if not isinstance(conc, dict):
        return ["no top-level `concurrency` mapping (group + cancel-in-progress: true)"]
    out = []
    group = conc.get("group")
    if not isinstance(group, str) or not group.strip():
        out.append("concurrency.group is missing or empty")
    elif _PER_RUN_GROUP.search(group):
        out.append(f"concurrency.group {group!r} differs on every run, so nothing is cancelled")
    if conc.get("cancel-in-progress") is not True:
        out.append(f"cancel-in-progress must be true, got {conc.get('cancel-in-progress')!r}")
    return out


# --------------------------------------------------------------------------------- P3: timeout
def timeout_violations(doc: dict[str, Any]) -> list[str]:
    jobs = doc.get("jobs")
    if not isinstance(jobs, dict) or not jobs:
        return ["no jobs"]
    out = []
    for jid, job in jobs.items():
        if not isinstance(job, dict):
            out.append(f"job {jid}: unreadable")
        elif "uses" in job:
            out.append(
                f"job {jid}: calls a reusable workflow, which cannot take timeout-minutes; "
                "not allowed without a reviewed exemption"
            )
        else:
            t = job.get("timeout-minutes")
            if not isinstance(t, int) or isinstance(t, bool) or not 0 < t <= MAX_TIMEOUT_MINUTES:
                out.append(
                    f"job {jid}: timeout-minutes must be an integer 1..{MAX_TIMEOUT_MINUTES}, "
                    f"got {t!r}"
                )
    return out


# ---------------------------------------------------------------------------- P4: cron frequency
_FIELD_RANGES = ((0, 59), (0, 23), (1, 31), (1, 12), (0, 7))
_ITEM = re.compile(r"(\*|\d+(?:-\d+)?)(?:/(\d+))?")


def _cron_field(spec: str, lo: int, hi: int) -> set[int]:
    """One cron field: `*`, `n`, `a-b`, `a,b`, `*/n`, `a-b/n`. Anything else raises (fail closed)."""
    out: set[int] = set()
    for part in spec.split(","):
        m = _ITEM.fullmatch(part)
        if not m:
            raise ValueError(f"unsupported cron item {part!r}")
        base, step = m.groups()
        if base == "*":
            a, b = lo, hi
        elif "-" in base:
            a, b = (int(x) for x in base.split("-"))
        else:
            if step is not None:
                raise ValueError(f"unsupported cron item {part!r}")
            a = b = int(base)
        if not lo <= a <= b <= hi:
            raise ValueError(f"cron item {part!r} out of range {lo}-{hi}")
        stride = int(step) if step is not None else 1
        if stride < 1:
            raise ValueError(f"cron step in {part!r} must be >= 1")
        out.update(range(a, b + 1, stride))
    return out


def _parse_cron(expr: str) -> dict[str, Any]:
    fields = expr.split()
    if len(fields) != 5:
        raise ValueError(f"cron must have 5 fields: {expr!r}")
    minutes, hours, dom, months, dow = (
        _cron_field(f, lo, hi) for f, (lo, hi) in zip(fields, _FIELD_RANGES, strict=True)
    )
    return {
        "minutes": sorted(minutes),
        "hours": sorted(hours),
        "dom": dom,
        "months": months,
        "dow": {d % 7 for d in dow},  # 7 is Sunday too
        # POSIX: with both day fields restricted a day matches if EITHER does. Treating any field
        # other than a bare `*` as restricted is the conservative reading (more days fire).
        "dom_restricted": fields[2] != "*",
        "dow_restricted": fields[4] != "*",
    }


def _fire_minutes(expr: str, year: int = 2028) -> set[int]:
    """Minutes since 00:00 UTC on Jan 1 of `year` at which the cron fires (2028 is a leap year)."""
    c = _parse_cron(expr)
    day_offsets = [h * 60 + m for h in c["hours"] for m in c["minutes"]]
    out: set[int] = set()
    d = date(year, 1, 1)
    for i in range((date(year + 1, 1, 1) - d).days):
        day = d + timedelta(days=i)
        if day.month not in c["months"]:
            continue
        dom_ok = day.day in c["dom"]
        dow_ok = (day.weekday() + 1) % 7 in c["dow"]  # python Monday=0; cron Sunday=0
        if c["dom_restricted"] and c["dow_restricted"]:
            ok = dom_ok or dow_ok
        elif c["dom_restricted"]:
            ok = dom_ok
        elif c["dow_restricted"]:
            ok = dow_ok
        else:
            ok = True
        if ok:
            base = i * 1440
            out.update(base + o for o in day_offsets)
    return out


def schedule_violations(crons: list[str]) -> list[str]:
    """Problems with the COMBINED firing times of every cron entry of one workflow."""
    fires: set[int] = set()
    for expr in crons:
        try:
            fires |= _fire_minutes(expr)
        except ValueError as e:
            return [f"unparseable schedule (refused, fail closed): {e}"]
    out = []
    ordered = sorted(fires)
    gaps = [b - a for a, b in zip(ordered, ordered[1:], strict=False)]
    if gaps and min(gaps) < MIN_SCHEDULE_GAP_MINUTES:
        out.append(f"fires {min(gaps)} minutes after the previous run; the minimum is 60")
    busiest = max(Counter(t // 1440 for t in ordered).values(), default=0)
    if busiest > MAX_RUNS_PER_DAY:
        out.append(f"fires {busiest} times on one day; the maximum is {MAX_RUNS_PER_DAY}")
    return out


# A commented-out `- cron:` entry: single-quoted, double-quoted or unquoted, optional trailing
# comment. Prose after an unquoted cron fails to parse, which is refused (fail closed).
_PAUSED_CRON = re.compile(
    r"^\s*#+\s*-\s*cron:\s*(?:'([^']*)'|\"([^\"]*)\"|([^#\n]*?))\s*(?:#.*)?$", re.MULTILINE
)


def crons_of(doc: dict[str, Any], text: str = "") -> tuple[list[str], list[str]]:
    """(live cron expressions, commented-out paused ones found in the raw text)."""
    on = _on(doc)
    live: list[str] = []
    if isinstance(on, dict) and "schedule" in on:
        sched = on["schedule"]
        if not isinstance(sched, list) or not sched:
            raise ValueError("`schedule` must be a non-empty list of {cron: ...}")
        for item in sched:
            if not isinstance(item, dict) or not isinstance(item.get("cron"), str):
                raise ValueError(f"schedule entry without a cron string: {item!r}")
            live.append(item["cron"])
    elif (isinstance(on, str) and on == "schedule") or (isinstance(on, list) and "schedule" in on):
        raise ValueError("`schedule` trigger without a cron")
    paused = [(m[1] or m[2] or m[3] or "").strip() for m in _PAUSED_CRON.finditer(text)]
    return live, paused


def schedule_problems(doc: dict[str, Any], text: str = "") -> list[str]:
    """Live crons are judged together; each paused cron is judged alone (it would replace them)."""
    try:
        live, paused = crons_of(doc, text)
        out = schedule_violations(live) if live else []
        for expr in paused:
            out += [f"paused cron {expr!r}: {v}" for v in schedule_violations([expr])]
        return out
    except ValueError as e:
        return [f"unparseable schedule (refused, fail closed): {e}"]


# --------------------------------------------------------------- P5: fork secrets, self-dispatch
_DISPATCH = re.compile(r"gh\s+workflow\s+(?:run|enable)|/dispatches\b|createWorkflowDispatch")


def trigger_and_dispatch_violations(doc: dict[str, Any], text: str) -> list[str]:
    on = _on(doc)
    triggers = set(on) if isinstance(on, (dict, list)) else {on}
    out = []
    if "pull_request_target" in triggers:
        out.append("pull_request_target runs with secrets on fork PRs")
    out += [
        f"dispatches a workflow (bypasses P2): {ln}"
        for ln in _logical_lines(text)
        if _DISPATCH.search(ln)
    ]
    return out


# --------------------------------------------------------------------------- C4: required check
_TEST_CMD = re.compile(r"(?:^|\s)pytest\s+tests/(?=\s|$)")
# -k/-m in any short-flag cluster (`-kfoo`, `-vk x`), and the options that select fewer tests.
_NARROWING = re.compile(
    r"(?:^|\s)(?:-[A-Za-z]*[km]|--deselect\b|--ignore\b|--ignore-glob\b|--collect-only\b|--co\b|"
    r"--lf\b|--last-failed\b|--sw\b|--stepwise\b)"
)
# Exactly one command, in command position: no chaining, pipe, redirect or substitution.
_PYTEST_ONLY = re.compile(r"^(?!.*\$\()(?:python3?\s+-m\s+)?pytest\s+tests/(?:\s[^;&|<>`]*)?$")
_SHELL_HIDES_EXIT = re.compile(r"[;&|]|\btrue\b|\bexit\b")


def _logical_lines(run: str) -> list[str]:
    """Non-comment, non-blank lines of a run block, backslash continuations joined."""
    out: list[str] = []
    cur = ""
    for raw in run.splitlines():
        if not cur and raw.lstrip().startswith("#"):
            continue
        if raw.rstrip().endswith("\\"):
            cur += raw.rstrip()[:-1].strip() + " "
            continue
        if ln := (cur + raw.strip()).strip():
            out.append(ln)
        cur = ""
    if cur.strip():
        out.append(cur.strip())
    return out


def _pytest_step_violations(step: dict[str, Any], line: str) -> list[str]:
    out = []
    if not _PYTEST_ONLY.match(line):
        out.append(f"the pytest step must be exactly one pytest command, got {line!r}")
    # only what follows `pytest`: `python -m pytest` has its own -m
    elif _NARROWING.search(line.split("pytest", 1)[1]):
        out.append(f"pytest command is narrowed (-k/-m/--deselect/--ignore): {line!r}")
    for key in ("if", "continue-on-error", "timeout-minutes"):
        if key in step:
            out.append(f"the pytest step has `{key}`")
    return out


def ci_required_check_violations(doc: dict[str, Any], pyproject_text: str) -> list[str]:
    """ci.yml must run the whole tests/ directory on every PR and on push to main, and the
    pytest exit code must decide the job."""
    out = []
    job = (doc.get("jobs") or {}).get("test")
    if not isinstance(job, dict):
        return ["ci.yml has no job named `test` (the required check)"]
    if "if" in job or job.get("continue-on-error"):
        out.append("job `test` is conditional or continue-on-error")
    for label, scope in (("workflow", doc), ("job", job)):
        if "PYTEST_ADDOPTS" in (scope.get("env") or {}):
            out.append(f"PYTEST_ADDOPTS is set in {label} env")
        shell = ((scope.get("defaults") or {}).get("run") or {}).get("shell")
        if isinstance(shell, str) and _SHELL_HIDES_EXIT.search(shell):
            out.append(f"{label} default shell can hide an exit code: {shell!r}")
    found = False
    for step in job.get("steps") or []:
        if not isinstance(step, dict):
            continue
        run = step.get("run") if isinstance(step.get("run"), str) else ""
        if "PYTEST_ADDOPTS" in (step.get("env") or {}) or "PYTEST_ADDOPTS" in run:
            out.append("PYTEST_ADDOPTS is set in the test job")
        shell = step.get("shell")
        if isinstance(shell, str) and _SHELL_HIDES_EXIT.search(shell):
            out.append(f"step shell can hide an exit code: {shell!r}")
        lines = _logical_lines(run)
        if any(_TEST_CMD.search(ln) for ln in lines):
            found = True
            out += _pytest_step_violations(
                step, lines[0] if len(lines) == 1 else " && ".join(lines)
            )
    if not found:
        out.append("job `test` has no step running `pytest tests/`")
    if _NARROWING.search(next(iter(re.findall(r"addopts\s*=\s*\"([^\"]*)\"", pyproject_text)), "")):
        out.append("pyproject addopts narrows the test selection")
    on = _on(doc)
    if not isinstance(on, dict):
        return [*out, "ci.yml `on` must be a mapping with pull_request and push"]
    if "pull_request" not in on:
        out.append("ci.yml does not trigger on pull_request")
    elif isinstance(on["pull_request"], dict):
        bad = {"paths", "paths-ignore"} & set(on["pull_request"])
        if bad:
            out.append(f"pull_request has a path filter: {sorted(bad)}")
    push = on.get("push")
    if not isinstance(push, dict) or "main" not in (push.get("branches") or []):
        out.append("ci.yml does not trigger on push to main")
    elif {"paths", "paths-ignore"} & set(push):
        out.append("push to main has a path filter")
    return out


# =============================================================================== the real repo
def test_workflows_were_found():
    assert len(_workflow_files()) >= 6


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_push_never_triggers_on_all_branches(path: Path):
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert not (v := push_violations(doc)), f"{path.name}: {v}"


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_every_workflow_cancels_superseded_runs(path: Path):
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert not (v := concurrency_violations(path.name, doc)), f"{path.name}: {v}"


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_no_pull_request_target_and_no_workflow_dispatch_chains(path: Path):
    text = path.read_text("utf-8")
    assert not (v := trigger_and_dispatch_violations(yaml.safe_load(text), text)), v


def test_deploy_exemption_is_only_deploy_yml():
    assert {"deploy.yml"} == CANCEL_EXEMPT
    assert (WORKFLOWS_DIR / "deploy.yml").is_file()


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_every_job_has_a_timeout(path: Path):
    doc = yaml.safe_load(path.read_text("utf-8"))
    assert not (v := timeout_violations(doc)), f"{path.name}: {v}"


@pytest.mark.parametrize("path", _workflow_files(), ids=lambda p: p.name)
def test_no_schedule_more_frequent_than_hourly(path: Path):
    text = path.read_text("utf-8")
    assert not (v := schedule_problems(yaml.safe_load(text), text)), f"{path.name}: {v}"


def test_ci_yml_keeps_this_suite_inside_the_required_test_check():
    doc = yaml.safe_load((WORKFLOWS_DIR / "ci.yml").read_text("utf-8"))
    pyproject = (ROOT / "pyproject.toml").read_text("utf-8")
    assert not (v := ci_required_check_violations(doc, pyproject)), v


# ================================================================== detector self-tests (planted)
def _doc(text: str) -> dict[str, Any]:
    return yaml.safe_load(text)


def test_push_detector_catches_the_shapes_it_must():
    for bad in (
        "on: push",
        "on: [push, pull_request]",
        "on:\n  push:\n  pull_request:",
        "on:\n  push:\n    branches: ['**']",
        "on:\n  push:\n    branches: ['*']",
        "on:\n  push:\n    branches: ['release/**']",
        "on:\n  push:\n    branches: []",
        "on:\n  push:\n    branches-ignore: [main]",
        "on:\n  push:\n    paths: ['src/**']",
        "on:\n  push:\n    tags-ignore: ['v*']",
        "name: x",
    ):
        assert push_violations(_doc(bad)), bad
    for good in (
        "on:\n  push:\n    branches: [main]\n  pull_request:",
        "on:\n  push:\n    branches: [main, release]",
        "on:\n  push:\n    tags: ['v*']",
        "on: pull_request",
        "on: [workflow_dispatch]",
        "on:\n  workflow_dispatch:",
    ):
        assert not push_violations(_doc(good)), good


def test_concurrency_detector_catches_the_shapes_it_must():
    base = "on: push\n"
    for bad in (
        base + "jobs: {}",
        base + "concurrency: ci-${{ github.ref }}",
        base + "concurrency:\n  group: g\n  cancel-in-progress: false",
        base + "concurrency:\n  group: g",
        base + "concurrency:\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ''\n  cancel-in-progress: true",
        base + "concurrency:\n  group: g\n  cancel-in-progress: ${{ github.ref != 'main' }}",
        base + "concurrency:\n  group: g\n  cancel-in-progress: 'true'",
        # a group that differs on every run (or commit) never cancels anything
        base + "concurrency:\n  group: ci-${{ github.run_id }}\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ci-${{ github.run_number }}\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ci-${{ github.run_attempt }}\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ci-${{ github.sha }}\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ci-${{ github['sha'] }}\n  cancel-in-progress: true",
        base + "concurrency:\n  group: ${{ github.event.pull_request.head.sha }}\n"
        "  cancel-in-progress: true",
        base + "concurrency:\n  group: ${{ github.ref }}-${{ GITHUB.RUN_ID }}\n"
        "  cancel-in-progress: true",
    ):
        assert concurrency_violations("ci.yml", _doc(bad)), bad
    assert not concurrency_violations(
        "ci.yml",
        _doc(base + "concurrency:\n  group: ci-${{ github.ref }}\n  cancel-in-progress: true"),
    )
    # only the exempt file may queue
    assert not concurrency_violations("deploy.yml", _doc(base + "concurrency:\n  group: g"))
    assert concurrency_violations("other.yml", _doc(base + "concurrency:\n  group: g"))


def test_workflow_call_only_workflows_are_exempt_from_concurrency():
    """A reusable workflow runs inside its caller's concurrency; any other trigger mixed in
    (it can also be started directly) brings the rule back."""
    for on in ("on: workflow_call", "on: [workflow_call]", "on:\n  workflow_call:\n    inputs: {}"):
        wf = _doc(on + "\njobs: {}")
        assert is_workflow_call_only(wf), on
        assert not concurrency_violations("reusable.yml", wf), on
    for on in (
        "on: [workflow_call, push]",
        "on:\n  workflow_call:\n  workflow_dispatch:",
        "on: push",
        "on: workflow_dispatch",
        "name: no triggers",
    ):
        wf = _doc(on + "\njobs: {}")
        assert not is_workflow_call_only(wf), on
        assert concurrency_violations("reusable.yml", wf), on


def test_pull_request_target_and_workflow_dispatch_chains_are_refused():
    def v(text: str) -> list[str]:
        return trigger_and_dispatch_violations(_doc(text), text)

    for bad in (
        "on: pull_request_target",
        "on: [push, pull_request_target]",
        "on:\n  pull_request_target:\n    types: [opened]",
        "on: push\njobs:\n  j:\n    steps:\n      - run: gh workflow run ci.yml",
        "on: push\njobs:\n  j:\n    steps:\n      - run: gh \\\n          workflow \\\n          run x.yml",
        "on: push\njobs:\n  j:\n    steps:\n      - run: gh api repos/o/r/actions/workflows/x.yml/dispatches",
        "on: push\njobs:\n  j:\n    steps:\n      - run: gh workflow enable x.yml",
    ):
        assert v(bad), bad
    assert not v("on: pull_request\njobs:\n  j:\n    steps:\n      - run: echo hi")
    assert not v("on: push\n# gh workflow run ci.yml (paused)\njobs: {}")


def test_timeout_detector_catches_the_shapes_it_must():
    def wf(job: str) -> dict[str, Any]:
        return _doc("jobs:\n  j:\n    " + job)

    for bad in (
        "runs-on: x",
        "runs-on: x\n    timeout-minutes: 0",
        "runs-on: x\n    timeout-minutes: -5",
        "runs-on: x\n    timeout-minutes: 181",
        "runs-on: x\n    timeout-minutes: '10'",
        "runs-on: x\n    timeout-minutes: true",
        "runs-on: x\n    timeout-minutes: 10.5",
        "runs-on: x\n    timeout-minutes: ${{ inputs.t }}",
        "uses: ./.github/workflows/reusable.yml",
        "uses: ./.github/workflows/reusable.yml\n    timeout-minutes: 10",
    ):
        assert timeout_violations(wf(bad)), bad
    assert not timeout_violations(wf("runs-on: x\n    timeout-minutes: 180"))
    assert not timeout_violations(wf("runs-on: x\n    timeout-minutes: 1"))
    # one bad job among good ones fails the workflow
    two = _doc("jobs:\n  a:\n    timeout-minutes: 5\n  b:\n    runs-on: x")
    assert timeout_violations(two)
    assert timeout_violations(_doc("name: x"))


def _sched(*crons: str) -> list[str]:
    return schedule_violations(list(crons))


def test_cron_detector_catches_frequent_schedules():
    for bad in (
        ("*/30 * * * *",),
        ("* * * * *",),
        ("*/59 * * * *",),
        ("0,30 * * * *",),
        ("0-10 * * * *",),
        ("0 * * * *", "30 * * * *"),
        ("0 * * * *", "59 * * * *"),  # 59 to the next :00 is one minute
        ("0 */1 * * *", "15 3 * * *"),  # an extra daily run 15 min after the :00 run at 03:00
        ("5,35 3 * * 1-5",),
    ):
        assert _sched(*bad), bad
    for unparseable in (
        "0 * * *",
        "0 * * * * *",
        "@hourly",
        "0 * * * MON",
        "5/15 * * * *",
        "*/0 * * * *",
        "61 * * * *",
        "0 24 * * *",
        "0 * 0 * *",
        "a b c d e",
        "*/ * * * *",
        "10-5 * * * *",
    ):
        out = _sched(unparseable)
        assert out and "unparseable" in out[0], unparseable


def test_cron_detector_allows_hourly_or_slower():
    for good in (
        ("0 * * * *",),
        ("7 * * * *",),
        ("17 3 2 * *",),
        ("0 */2 * * *",),
        ("0 0 * * 0",),
        ("0 0 * * 7",),
        ("0 0 29 2 *",),
        ("30 6 * * 1-5",),
        ("0 0,12 * * *",),
        ("0 * * * *", "0 * * * *"),  # the same minute twice is one run
        ("15 3 * * *", "45 4 * * *"),
    ):
        assert not _sched(*good), good


def test_cron_day_fields_follow_posix_or_semantics():
    fires = _fire_minutes("0 0 13 * 5")  # Friday OR the 13th
    days = {t // 1440 for t in fires}
    thirteenths = {i for i in range(366) if (date(2028, 1, 1) + timedelta(i)).day == 13}
    assert thirteenths < days  # every Friday fires too, not only Friday the 13th
    assert len(days) > 12 + 50  # 12 thirteenths plus about 52 Fridays
    assert len(_fire_minutes("0 0 1 1 *")) == 1  # once a year
    assert len(_fire_minutes("0 * * * *")) == 366 * 24  # 2028 is a leap year


def test_schedule_problems_reads_live_and_paused_crons():
    live = "on:\n  schedule:\n    - cron: '*/30 * * * *'\n"
    assert schedule_problems(_doc(live), live)
    paused = "on:\n#  schedule:\n#    - cron: '*/30 * * * *'\n  workflow_dispatch:\n"
    assert schedule_problems(_doc(paused), paused)  # re-enabling it would break the rule
    ok = "on:\n#  schedule:\n#    - cron: '0 * * * *'\n  workflow_dispatch:\n"
    assert not schedule_problems(_doc(ok), ok)
    # paused crons in every spelling: unquoted, double-quoted, trailing comment, doubled #
    for spelling in (
        "#  - cron: 0,30 * * * *",
        "#    - cron: */30 * * * *",
        '#  - cron: "*/30 * * * *"',
        "#  - cron: '*/30 * * * *'   # twice an hour",
        "#  - cron: */30 * * * *  # twice an hour",
        "##  - cron: */30 * * * *",
    ):
        text = f"on:\n#  schedule:\n{spelling}\n  workflow_dispatch:\n"
        assert schedule_problems(_doc(text), text), spelling
    for fine in (
        "#  - cron: 0 * * * *",
        "#  - cron: 17 3 2 * *  # monthly",
        '#  - cron: "0 6 * * *"',
    ):
        text = f"on:\n#  schedule:\n{fine}\n  workflow_dispatch:\n"
        assert not schedule_problems(_doc(text), text), fine
    prose = "on:\n#  - cron: see the docs\n  workflow_dispatch:\n"
    assert schedule_problems(_doc(prose), prose)  # unparseable: refused
    monthly = "on:\n  schedule:\n    - cron: '17 3 2 * *'\n"
    assert not schedule_problems(_doc(monthly), monthly)
    two = "on:\n  schedule:\n    - cron: '0 * * * *'\n    - cron: '30 * * * *'\n"
    assert schedule_problems(_doc(two), two)
    for broken in ("on:\n  schedule:\n    - {}\n", "on:\n  schedule: []\n", "on: schedule\n"):
        assert schedule_problems(_doc(broken), broken), broken


_CI_GOOD = """
on:
  push:
    branches: [main]
  pull_request:
jobs:
  test:
    runs-on: ubuntu-latest
    steps:
      - run: python -m pytest tests/ --no-header
"""
_CI_RUN = "run: python -m pytest tests/ --no-header"
_PYPROJECT_OK = '[tool.pytest.ini_options]\naddopts = "--cov=src -v"\n'


def test_required_check_detector_catches_the_shapes_it_must():
    assert not ci_required_check_violations(_doc(_CI_GOOD), _PYPROJECT_OK)
    for bad in (
        _CI_GOOD.replace(
            "pytest tests/ --no-header", "pytest tests/ --ignore=tests/test_workflow_policy.py"
        ),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ -k 'not policy'"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ --deselect tests/x.py::t"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/test_a.py"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest --collect-only tests/"),
        _CI_GOOD.replace("  test:", "  unit:"),
        _CI_GOOD.replace("    runs-on", "    if: github.ref == 'refs/heads/x'\n    runs-on"),
        _CI_GOOD.replace("      - run:", "      - continue-on-error: true\n        run:"),
        _CI_GOOD.replace("  pull_request:", "  pull_request:\n    paths-ignore: ['docs/**']"),
        _CI_GOOD.replace("  pull_request:\n", ""),
        _CI_GOOD.replace("    branches: [main]", "    branches: [dev]"),
        _CI_GOOD.replace("    branches: [main]", "    branches: [main]\n    paths: ['src/**']"),
        # the pytest exit code must decide the job: one command, in command position
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ || true"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ ; true"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ && echo done"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ | tee out.txt"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ > out.txt"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ --no-header; exit 0"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ -kfoo"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ -vk foo"),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ --lf"),
        _CI_GOOD.replace("pytest tests/ --no-header", "echo pytest tests/ # not run"),
        _CI_GOOD.replace(_CI_RUN, "run: |\n          pytest tests/\n          exit 0"),
        _CI_GOOD.replace(_CI_RUN, "run: |\n          pytest tests/\n          echo done"),
        _CI_GOOD.replace(
            _CI_RUN, "run: |\n          set +e\n          pytest tests/\n          true"
        ),
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ $(echo -k no)"),
        _CI_GOOD.replace("      - run:", "      - timeout-minutes: 1\n        run:"),
        _CI_GOOD.replace("      - run:", "      - if: always()\n        run:"),
        _CI_GOOD.replace("      - run:", "      - continue-on-error: ${{ true }}\n        run:"),
        _CI_GOOD.replace("      - run:", "      - shell: bash {0} || true\n        run:"),
        _CI_GOOD.replace("      - run:", "      - env: {PYTEST_ADDOPTS: --co}\n        run:"),
        _CI_GOOD.replace("    steps:", "    env: {PYTEST_ADDOPTS: -k nothing}\n    steps:"),
        _CI_GOOD.replace("jobs:", "env:\n  PYTEST_ADDOPTS: --collect-only\njobs:"),
        _CI_GOOD.replace(
            "    steps:", "    defaults:\n      run:\n        shell: bash || true\n    steps:"
        ),
        _CI_GOOD.replace(
            "      - run:", "      - run: echo PYTEST_ADDOPTS=-k_x >> $GITHUB_ENV\n      - run:"
        ),
        # only a comment mentions the command: no real step runs it
        _CI_GOOD.replace(
            "run: python -m pytest tests/ --no-header",
            "run: |\n          # pytest tests/\n          true",
        ),
    ):
        assert ci_required_check_violations(_doc(bad), _PYPROJECT_OK), bad
    # continuation lines are one command; a comment line above it is not a second one
    for good in (
        _CI_GOOD.replace("pytest tests/ --no-header", "pytest tests/ \\\n          --no-header"),
        _CI_GOOD.replace(
            "run: python -m pytest",
            "run: |\n          # the whole suite\n          python -m pytest",
        ),
        _CI_GOOD.replace("python -m pytest", "pytest"),
        _CI_GOOD.replace("python -m", "python3 -m"),
        _CI_GOOD.replace(
            "      - run:", "      - env:\n          GROQ_API_KEY: dummy\n        run:"
        ),
    ):
        assert not ci_required_check_violations(_doc(good), _PYPROJECT_OK), good
    narrowed = '[tool.pytest.ini_options]\naddopts = "--ignore=tests/test_workflow_policy.py"\n'
    assert ci_required_check_violations(_doc(_CI_GOOD), narrowed)

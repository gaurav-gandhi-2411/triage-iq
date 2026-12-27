"""Audit locked packages whose version carries a local build tag (torch==X+cpu) against OSV.

`pip-audit -r requirements.lock` looks versions up on PyPI, where `2.15.0+cpu` does not exist, so
it skips torch with a message and still exits 0. This drops the tag and audits the public version.
It assumes a CPU build shares the public version's advisories, and it cannot see an advisory that
has no PyPI version data.

It fails closed. Exit 0 needs a completed answer for every tagged pin AND proof that the lookup
still finds a known-vulnerable torch. An unreachable OSV is retried, then fails.
Exit codes: 0 clean, 1 advisory found, 2 could not verify.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

LOCK = Path(__file__).resolve().parents[1] / "requirements.lock"
REQUIRED = "torch"
# torch.load remote code execution, fixed in 2.6.0: if this is not reported, the audit is blind
CONTROL_PIN, CONTROL_ID = ("torch", "2.5.1"), "CVE-2025-32434"
# advisory ID (any alias) -> last day the ignore holds; justify each entry in DEPENDENCIES.md
IGNORED: dict[str, date] = {}
WAITS_S = (10, 30)  # pauses between the three tries

Pin = tuple[str, str]
Audit = Callable[[Pin], list[dict[str, Any]]]


class CannotVerifyError(RuntimeError):
    """The audit did not produce a trustworthy answer."""


def tagged_pins(lock_text: str) -> list[Pin]:
    """(name, public version) of every pin with a local build tag; torch must be among them."""
    found = re.findall(r"^([A-Za-z0-9._-]+)==([^\s+;]+)\+[^\s;]+", lock_text, flags=re.MULTILINE)
    if REQUIRED not in {name.lower() for name, _ in found}:
        raise CannotVerifyError(f"no '{REQUIRED}==<version>+<tag>' pin found in the lock")
    return found


def parse_report(stdout: str, pin: Pin) -> list[dict[str, Any]]:
    """The advisories pip-audit reported for exactly `pin`; anything else is not an answer."""
    try:
        deps = json.loads(stdout)["dependencies"]
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        raise CannotVerifyError(f"pip-audit gave no report for {pin[0]} {pin[1]}") from e
    if len(deps) != 1 or (deps[0].get("name"), deps[0].get("version")) != pin:
        raise CannotVerifyError(f"pip-audit did not audit {pin[0]} {pin[1]}: {deps}")
    if "vulns" not in deps[0]:
        raise CannotVerifyError(f"pip-audit skipped {pin[0]} {pin[1]}: {deps[0]}")
    return deps[0]["vulns"]


def run_pip_audit(pin: Pin) -> list[dict[str, Any]]:
    """One pip-audit lookup of `pin` in OSV, without resolving or installing anything."""
    with tempfile.TemporaryDirectory() as tmp:
        req = Path(tmp) / "pin.txt"
        req.write_text(f"{pin[0]}=={pin[1]}\n", encoding="utf-8")
        cmd = [sys.executable, "-m", "pip_audit", "-r", str(req), "--no-deps", "--disable-pip"]
        cmd += ["--vulnerability-service", "osv", "--format", "json", "--progress-spinner", "off"]
        try:
            r = subprocess.run(cmd, capture_output=True, text=True, timeout=60, check=False)
        except subprocess.TimeoutExpired as e:
            raise CannotVerifyError(f"pip-audit timed out on {pin[0]} {pin[1]}") from e
    try:
        return parse_report(r.stdout, pin)
    except CannotVerifyError as e:
        # pip-audit exits 1 both for findings and for errors, so the report decides, not the code
        last = r.stderr.strip().splitlines()[-1:] or ["no error output"]
        raise CannotVerifyError(f"{e} ({last[0][:300]})") from e


def with_retries(audit: Audit, pin: Pin, sleep: Callable[[float], None]) -> list[dict[str, Any]]:
    """Three tries with growing waits; the last failure is raised."""
    for n, wait in enumerate((*WAITS_S, None), start=1):
        try:
            return audit(pin)
        except CannotVerifyError as e:
            print(f"try {n} of {len(WAITS_S) + 1} failed: {e}")
            if wait is None:
                raise
            sleep(wait)
    raise AssertionError("unreachable")


def ids(vuln: dict[str, Any]) -> set[str]:
    return {vuln["id"], *vuln.get("aliases", [])}


def check(
    lock_text: str,
    audit: Audit = run_pip_audit,
    today: date | None = None,
    ignored: dict[str, date] | None = None,
    sleep: Callable[[float], None] = time.sleep,
) -> int:
    """Run the control, then every tagged pin; returns the exit code."""
    today = today or datetime.now(UTC).date()
    ignored = IGNORED if ignored is None else ignored
    bad = 0
    try:
        pins = tagged_pins(lock_text)
        control = with_retries(audit, CONTROL_PIN, sleep)
        if not any(CONTROL_ID in ids(v) for v in control):
            raise CannotVerifyError(
                f"self-check failed: {CONTROL_ID} was not reported for "
                f"{CONTROL_PIN[0]} {CONTROL_PIN[1]}, so a clean result means nothing"
            )
        print(f"self-check ok: {CONTROL_PIN[0]} {CONTROL_PIN[1]} reports {CONTROL_ID}")
        for pin in pins:
            vulns = with_retries(audit, pin, sleep)
            print(f"{pin[0]} {pin[1]}: {len(vulns)} advisories")
            for v in vulns:
                until = max((ignored[i] for i in ids(v) if i in ignored), default=None)
                if until is not None and today <= until:
                    print(f"  ignored until {until}: {v['id']}")
                    continue
                why = f"ignore expired {until}" if until else "not ignored"
                names = ", ".join(sorted(ids(v)))
                print(f"  FAIL {names} ({why}); fixed in {v.get('fix_versions') or 'no release'}")
                bad += 1
    except CannotVerifyError as e:
        print(f"FAIL could not verify: {e}")
        return 2
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(check(LOCK.read_text(encoding="utf-8")))

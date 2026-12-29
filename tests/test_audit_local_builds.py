"""The local-build audit must fail whenever it cannot prove the pinned torch was checked."""

from __future__ import annotations

import importlib.util
import json
from datetime import date
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("alb", _ROOT / "scripts" / "audit_local_builds.py")
alb = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(alb)

LOCK = "numpy==2.4.4\ntorch==2.15.0+cpu\n    # via sentence-transformers\n"
CONTROL = {"id": "PYSEC-2025-41", "aliases": [alb.CONTROL_ID], "fix_versions": ["2.6.0"]}
FOUND = {"id": "PYSEC-2027-1", "aliases": ["CVE-2027-1"], "fix_versions": []}
TODAY = date(2027, 1, 10)


def _check(vulns: list[dict], control: list[dict] | None = None, **kw) -> int:
    """check() with a stand-in lookup and no waiting."""

    def audit(pin: tuple[str, str]) -> list[dict]:
        return ([CONTROL] if control is None else control) if pin == alb.CONTROL_PIN else vulns

    return alb.check(LOCK, audit, today=TODAY, sleep=lambda _: None, **kw)


def test_clean_pin_passes() -> None:
    assert _check([]) == 0


def test_an_advisory_fails_and_is_named(capsys: pytest.CaptureFixture[str]) -> None:
    assert _check([FOUND]) == 1
    assert "CVE-2027-1" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("until", "code"), [(date(2027, 1, 10), 0), (date(2027, 1, 9), 1)], ids=["valid", "expired"]
)
def test_an_ignore_matches_any_alias_and_expires(until: date, code: int) -> None:
    assert _check([FOUND], ignored={"CVE-2027-1": until}) == code


def test_ignoring_one_advisory_does_not_hide_another() -> None:
    other = {"id": "PYSEC-2027-2", "aliases": [], "fix_versions": []}
    assert _check([FOUND, other], ignored={"CVE-2027-1": TODAY}) == 1


def test_a_lookup_that_misses_the_known_advisory_fails(capsys: pytest.CaptureFixture[str]) -> None:
    assert _check([], control=[]) == 2
    assert "self-check failed" in capsys.readouterr().out


def test_an_unreachable_osv_is_tried_three_times_then_fails() -> None:
    calls, waits = [], []

    def down(pin: tuple[str, str]) -> list[dict]:
        calls.append(pin)
        raise alb.CannotVerifyError("connection refused")

    assert alb.check(LOCK, down, today=TODAY, sleep=waits.append) == 2
    assert len(calls) == 3
    assert waits == [10, 30]


def test_a_short_outage_recovers() -> None:
    state = {"left": 2}

    def flaky(pin: tuple[str, str]) -> list[dict]:
        if state["left"]:
            state["left"] -= 1
            raise alb.CannotVerifyError("503")
        return [CONTROL] if pin == alb.CONTROL_PIN else []

    assert alb.check(LOCK, flaky, today=TODAY, sleep=lambda _: None) == 0


@pytest.mark.parametrize("lock", ["", "numpy==2.4.4\n", "torch==2.15.0\n", "torch>=2.15.0\n"])
def test_a_missing_or_changed_torch_pin_fails(lock: str) -> None:
    assert alb.check(lock, lambda _: [CONTROL], today=TODAY, sleep=lambda _: None) == 2


@pytest.mark.parametrize(
    "stdout",
    [
        "",
        "{}",
        json.dumps({"dependencies": []}),
        json.dumps({"dependencies": [{"name": "torch", "skip_reason": "not found"}]}),
        json.dumps({"dependencies": [{"name": "torch", "version": "2.15.0"}]}),
        json.dumps({"dependencies": [{"name": "torch", "version": "2.14.0", "vulns": []}]}),
    ],
    ids=["empty", "no-key", "no-dependency", "skipped", "no-vulns-field", "other-version"],
)
def test_anything_but_a_report_on_that_pin_is_not_an_answer(stdout: str) -> None:
    with pytest.raises(alb.CannotVerifyError):
        alb.parse_report(stdout, ("torch", "2.15.0"))


def test_the_committed_lock_has_a_pin_to_audit() -> None:
    lock = (_ROOT / "requirements.lock").read_text(encoding="utf-8")
    assert "torch" in dict(alb.tagged_pins(lock))

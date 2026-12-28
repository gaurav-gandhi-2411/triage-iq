"""scripts/k8s_constant_calibration.py follows the pre-registered CQR recipe (ADR-0074)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def _calibration_module():
    spec = importlib.util.spec_from_file_location(
        "k8s_constant_calibration", ROOT / "scripts" / "k8s_constant_calibration.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_calibrate_follows_the_cqr_recipe_on_a_deterministic_series() -> None:
    mod = _calibration_module()
    rng = np.random.default_rng(42)
    hours = np.exp(rng.normal(5.0, 1.5, 4000))  # chronological order = array order
    cal = mod.calibrate(hours)
    k = int(np.floor(len(hours) * 0.6))
    a, b = hours[:k], hours[k:]
    assert (cal["n_a"], cal["n_b"]) == (k, len(hours) - k)
    assert cal["q10_h"] == pytest.approx(np.quantile(a, 0.1))
    lo = np.log1p(cal["q10_h"]) - cal["q_log"]
    hi = np.log1p(cal["q90_h"]) + cal["q_log"]
    assert cal["lo_h"] == pytest.approx(np.expm1(lo)) and cal["hi_h"] == pytest.approx(np.expm1(hi))
    cov = np.mean((np.log1p(b) >= lo) & (np.log1p(b) <= hi))
    assert cov >= 0.8  # split-conformal: calibration-set coverage is at least 1 - alpha
    assert cal["lo_h"] < cal["hi_h"]

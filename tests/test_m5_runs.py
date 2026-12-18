"""Tests of helpers in tools/m5_runs.py (the experiment runner is not a package module)."""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

_PATH = Path(__file__).resolve().parents[1] / "tools" / "m5_runs.py"
_spec = importlib.util.spec_from_file_location("m5_runs", _PATH)
m5 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m5)


@pytest.mark.parametrize(
    "d, expected",
    [
        # docs/benchmarks.md, section 1.6 (BCJ 2019, Sec. 4.1, p. 15), computed by hand
        (2, [0.08, 0.40]),
        (3, [0.08, 0.24, 0.40]),
        (5, [0.08, 0.16, 0.24, 0.32, 0.40]),
        (10, [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60]),
    ],
)
def test_asym_sigma_table(d, expected):
    np.testing.assert_allclose(m5.asym_sigma(d), expected, rtol=0, atol=1e-15)


@pytest.mark.parametrize("d", [6, 20, 50, 100])
def test_asym_sigma_large_d(d):
    # sigma_i = 0.1 + i/(2d): from 0.1 + 1/(2d) to 0.6 in steps of 1/(2d)
    s = m5.asym_sigma(d)
    assert s.shape == (d,)
    assert s[0] == pytest.approx(0.1 + 1 / (2 * d), abs=1e-15)
    assert s[-1] == pytest.approx(0.6, abs=1e-15)
    np.testing.assert_allclose(np.diff(s), 1 / (2 * d), rtol=0, atol=1e-15)


def test_asym_sigma_jump_between_formulas():
    # largest volatility 0.40 for d <= 5 but 0.60 for d > 5 (benchmarks.md, 1.6)
    assert m5.asym_sigma(5)[-1] == pytest.approx(0.40)
    assert m5.asym_sigma(6)[-1] == pytest.approx(0.60)


def test_asym_sigma_needs_two_assets():
    with pytest.raises(ValueError):
        m5.asym_sigma(1)


def test_task_round_trip():
    # start markers store tasks as JSON lists; _task turns them back into the tuples
    assert m5._task(["A", [100, 3]]) == ("A", (100, 3))
    assert m5._task(["R", "put"]) == ("R", "put")


def test_chosen_basis_matches_notes():
    # notes M5.12: L3 in seeds 1, 4 at d = 50 and in seeds 1, 2 at d = 100, else (c)
    rows = [json.loads(x) for x in (_PATH.parents[1] / "results" / "m5_asym.jsonl").open()]
    pick = {(r["d"], r["seed"]): m5.chosen_basis(r) for r in rows}
    assert [pick[50, s] for s in range(1, 6)] == ["lsm_l3", "lsm_c", "lsm_c", "lsm_l3", "lsm_c"]
    assert [pick[100, s] for s in range(1, 6)] == ["lsm_l3", "lsm_l3", "lsm_c", "lsm_c", "lsm_c"]

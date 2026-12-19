"""Tests of tools/make_figures.py: data preparation against hand-computed values."""

import importlib.util
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("make_figures", ROOT / "tools" / "make_figures.py")
mf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(mf)

RESULTS = ROOT / "results"
needs_results = pytest.mark.skipif(
    not (RESULTS / "m5_asym_d2.jsonl").exists(), reason="M5 result files not present"
)


def test_summary_t_interval_by_hand():
    # values 1, 2, 3: mean 2, sd 1, se 1/sqrt(3); t(0.975, 2) = 4.302653 (table value)
    m, h, n = mf.summary([1.0, 2.0, 3.0])
    assert (m, n) == (2.0, 3)
    assert h == pytest.approx(4.302653 / math.sqrt(3), rel=1e-6)


def test_summary_needs_two_seeds():
    with pytest.raises(ValueError):
        mf.summary([1.0])


@needs_results
def test_figure_data_matches_notes():
    data = mf.figure_data(RESULTS)
    sym = data["dos_minus_lsm"]["sym"]
    asym = data["dos_minus_lsm"]["asym"]
    # docs/notes.md M5.9: DOS - (c) = -0.428 at d = 100 (price 83.584); M5.11: D2 - (c) = -0.151
    # at d = 20 (3 seeds); M5.12: D2 - L3 = -0.732 at d = 100 (price 302.765)
    assert sym["D1"][100][0] == pytest.approx(-0.428 / 83.584 * 100, abs=1e-3)
    assert sym["D2"][20][0] == pytest.approx(-0.151 / 51.668 * 100, abs=1e-3)
    assert sym["D2"][20][2] == 3 and set(sym["D2"]) == {10, 20, 50}
    # M5.14: D2 - (c) = +0.038 at d = 10 (3 seeds)
    assert sym["D2"][10][0] == pytest.approx(0.038 / 38.337 * 100, abs=1e-3)
    assert asym["D2"][100][0] == pytest.approx(-0.732 / 302.765 * 100, abs=1e-3)
    assert set(asym["D1"]) == set(asym["D2"]) == set(mf.DIMS)
    # M5.9: relative gap of LSM (c) at d = 100 is 0.08 %
    assert data["relative_gap"]["sym"]["LSM (c)"][100][0] == pytest.approx(0.079, abs=0.002)
    # M5.7: DOS 1000 steps - LSM (c) 10^6 = -0.082 at d = 10 (price 38.337)
    w = data["value_vs_cpu"][10]
    assert w["DOS 1000 steps"]["mean"] == pytest.approx(-0.082 / 38.337 * 100, abs=2e-3)
    assert w["LSM (c) 1000000"]["mean"] == 0.0


@needs_results
def test_plots_are_written(tmp_path):
    pytest.importorskip("matplotlib")
    written = mf.plot_all(mf.figure_data(RESULTS), tmp_path)
    names = sorted(p.name for p in written)
    assert names == sorted(
        f"{n}_{m}.svg" for n in ("dos_minus_lsm", "relative_gap", "value_vs_cpu")
        for m in ("light", "dark")
    )
    assert all(p.stat().st_size > 10_000 for p in written)

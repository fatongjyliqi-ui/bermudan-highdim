"""LSM and lower-bound tests.

Literature values: docs/benchmarks.md (the LS value 4.478 is the 50-date price).
Statistical tests use fixed seeds; training and evaluation paths always come from
different seeds (out-of-sample).
"""

import math
from functools import partial

import numpy as np
import pytest

from bermudan.closed_form import bermudan_2dates, bs_call, bs_put, max_call_2d
from bermudan.evaluate import StoppingRule, exercise_cashflows, lower_bound
from bermudan.lsm import (
    compact_basis,
    fit_lsm,
    polynomial_basis,
    sorted_polynomial_basis,
    sorted_sigma_basis,
)
from bermudan.models import simulate_gbm, stream
from bermudan.payoffs import max_call, put
from reference_values import bermudan_put_quadrature

# --------------------------------------------------------------------------- hand-computable

# Longstaff-Schwartz (2001), section 1, pp. 116-120: eight paths, K = 1.10, r = 6 %,
# exercise at t = 1, 2, 3, regression on (1, X, X^2) over in-the-money paths.
LS_PATHS = np.array(
    [
        [1.00, 1.09, 1.08, 1.34],
        [1.00, 1.16, 1.26, 1.54],
        [1.00, 1.22, 1.07, 1.03],
        [1.00, 0.93, 0.97, 0.92],
        [1.00, 1.11, 1.56, 1.52],
        [1.00, 0.76, 0.77, 0.90],
        [1.00, 0.92, 0.84, 1.01],
        [1.00, 0.88, 1.22, 1.34],
    ]
)[:, :, None]
LS_TIMES = np.array([0.0, 1.0, 2.0, 3.0])
LS_PUT = partial(put, k=1.10)


def test_longstaff_schwartz_worked_example():
    rule = fit_lsm(LS_PATHS, LS_TIMES, LS_PUT, 0.06, polynomial_basis(2))

    # Regression coefficients, p. 117 (t = 2) and p. 119 (t = 1). The paper regresses
    # cash flows discounted to the regression date, we discount to t = 0.
    beta2 = rule.coefficients[2] * math.exp(0.06 * 2)
    beta1 = rule.coefficients[1] * math.exp(0.06 * 1)
    np.testing.assert_allclose(beta2, [-1.070, 2.983, -1.813], atol=1.5e-3)
    np.testing.assert_allclose(beta1, [2.038, -3.335, 1.356], atol=1.5e-3)

    # Estimated continuation values at t = 1 for paths 1, 4, 6, 7, 8 (p. 119). The paper
    # evaluates the polynomial with the ROUNDED coefficients (e.g. 2.038 - 3.335 * 1.09
    # + 1.356 * 1.09^2 = 0.0139); the unrounded regression gives 0.0135, hence 6e-4.
    cont1 = rule.continuation_value(1, LS_PATHS[[0, 3, 5, 6, 7], 1, :]) * math.exp(0.06)
    np.testing.assert_allclose(cont1, [0.0139, 0.1092, 0.2866, 0.1175, 0.1533], atol=6e-4)

    # Stopping rule matrix and option cash flow matrix (pp. 119-120).
    cash, tau = exercise_cashflows(rule, LS_PATHS, LS_TIMES, LS_PUT, 0.06)
    np.testing.assert_array_equal(tau, [3, 3, 3, 1, 3, 1, 1, 1])
    undiscounted = cash * np.exp(0.06 * LS_TIMES[tau])
    np.testing.assert_allclose(undiscounted, [0, 0, 0.07, 0.17, 0, 0.34, 0.18, 0.22], atol=1e-12)

    # "a value of .1144 for the American put" (p. 120), in-sample by construction.
    assert rule.in_sample[0] == pytest.approx(0.1144, abs=5e-5)
    assert cash.mean() == pytest.approx(rule.in_sample[0], abs=1e-15)


def test_longstaff_schwartz_example_european_value():
    # One exercise date (t = 3): "the value of .0564 for the European put" (p. 120).
    paths, times = LS_PATHS[:, [0, 3], :], np.array([0.0, 3.0])
    rule = fit_lsm(paths, times, LS_PUT, 0.06, polynomial_basis(2))
    cash, _ = exercise_cashflows(rule, paths, times, LS_PUT, 0.06, start=1)
    assert cash.mean() == pytest.approx(0.0564, abs=5e-5)
    # With t = 0 as an exercise date the European-style rule is dominated by immediate
    # exercise: g_0 = 1.10 - 1.00 = 0.10 > 0.0564. The fit decides to stop at 0, and the
    # value of the rule is 0.10 exactly.
    assert rule.stop_at_zero
    assert lower_bound(rule, paths, times, LS_PUT, 0.06) == (pytest.approx(0.10, abs=1e-15), 0.0)
    # The three-date rule is worth 0.1144 > 0.10: no exercise at t = 0.
    full = fit_lsm(LS_PATHS, LS_TIMES, LS_PUT, 0.06, polynomial_basis(2))
    assert not full.stop_at_zero
    assert lower_bound(full, LS_PATHS, LS_TIMES, LS_PUT, 0.06)[0] == pytest.approx(0.1144, abs=5e-5)


class _StopBelow(StoppingRule):
    """Hand-made rule: stop as soon as the single asset is below a level."""

    def __init__(self, level: float, n_steps: int):
        self.level, self.n_steps = level, n_steps

    def should_stop(self, n, s):
        return s[:, 0] < self.level


def test_exercise_cashflows_hand_computed():
    paths = np.array([[1.0, 0.8, 0.7], [1.0, 1.2, 0.9], [1.0, 1.2, 1.3]])[:, :, None]
    times = np.array([0.0, 1.0, 2.0])
    rule = _StopBelow(1.0, 2)
    cash, tau = exercise_cashflows(rule, paths, times, LS_PUT, 0.06)
    np.testing.assert_array_equal(tau, [1, 2, 2])
    # path 1: (1.1 - 0.8) e^{-0.06}; path 2: (1.1 - 0.9) e^{-0.12}; path 3: forced stop, payoff 0
    np.testing.assert_allclose(cash, [0.3 * math.exp(-0.06), 0.2 * math.exp(-0.12), 0.0])
    mean, se = lower_bound(rule, paths, times, LS_PUT, 0.06)
    assert mean == pytest.approx(cash.mean())
    assert se == pytest.approx(cash.std(ddof=1) / math.sqrt(3))
    # following the rule from index 2 onwards ignores the earlier stop of path 1
    cash2, tau2 = exercise_cashflows(rule, paths, times, LS_PUT, 0.06, start=2)
    np.testing.assert_array_equal(tau2, [2, 2, 2])
    assert cash2[0] == pytest.approx(0.4 * math.exp(-0.12))


def test_rule_edge_indices_and_grid_validation():
    rule = fit_lsm(LS_PATHS, LS_TIMES, LS_PUT, 0.06, polynomial_basis(2))
    s = np.array([[0.9], [2.0]])
    np.testing.assert_array_equal(rule.should_stop(3, s), [True, True])  # last date
    np.testing.assert_array_equal(rule.should_stop(0, s), [False, False])  # fitted: continue
    np.testing.assert_array_equal(rule.should_stop(1, s), [True, False])  # out of the money
    with pytest.raises(ValueError):
        fit_lsm(LS_PATHS, LS_TIMES[1:], LS_PUT, 0.06, polynomial_basis(2))
    with pytest.raises(ValueError):
        lower_bound(rule, LS_PATHS, np.array([1.0, 2.0, 3.0, 4.0]), LS_PUT, 0.06)
    # non-increasing grids would be discounted silently wrong
    for bad in ([0.0, 2.0, 1.0, 3.0], [0.0, 1.0, 1.0, 3.0], [0.0, 1.0, np.nan, 3.0]):
        with pytest.raises(ValueError, match="strictly increasing"):
            fit_lsm(LS_PATHS, np.array(bad), LS_PUT, 0.06, polynomial_basis(2))
        with pytest.raises(ValueError, match="strictly increasing"):
            lower_bound(rule, LS_PATHS, np.array(bad), LS_PUT, 0.06)


def test_basis_shapes():
    s = np.random.default_rng(0).uniform(50, 150, size=(7, 5))
    g = max_call(s, 100.0)
    assert polynomial_basis(2, 100.0)(s, g).shape == (7, 21)  # binom(7, 2)
    assert polynomial_basis(3, 100.0)(s, g).shape == (7, 56)  # binom(8, 3)
    assert compact_basis(100.0)(s, g).shape == (7, 8)  # 1 + d + payoff + mean
    assert sorted_polynomial_basis(2, 3, 100.0)(s, g).shape == (7, 12)  # binom(5, 3) + 2
    np.testing.assert_allclose(compact_basis(100.0)(s, g)[:, 1], s.max(axis=1) / 100.0)


def test_sorted_sigma_basis_hand_computed():
    # Basis L3 as defined in lsm.py (asymmetric experiment). State (90, 120, 110),
    # K = 100, sigma = (0.1, 0.2, 0.3): x1 = 1.2 is asset 2 (v1 = 0.2), x2 = 1.1 is asset 3
    # (v2 = 0.3). Extra features v1, v2, v1 x1, v1 x2, v2 x1, v2 x2.
    sigma = np.array([0.1, 0.2, 0.3])
    s = np.array([[90.0, 120.0, 110.0], [100.0, 100.0, 90.0], [80.0, 70.0, 95.0]])
    g = max_call(s, 100.0)
    features = sorted_sigma_basis(sigma, 100.0)(s, g)
    assert features.shape == (3, 18)
    np.testing.assert_array_equal(features[:, :12], sorted_polynomial_basis(2, 3, 100.0)(s, g))
    np.testing.assert_allclose(features[0, 12:], [0.2, 0.3, 0.24, 0.22, 0.36, 0.33], rtol=1e-14)
    # tie between assets 1 and 2: the lower index counts as the largest
    np.testing.assert_allclose(features[1, 12:], [0.1, 0.2, 0.1, 0.1, 0.2, 0.2], rtol=1e-14)
    # out of the money: x1 = 0.95 (asset 3), x2 = 0.80 (asset 1)
    np.testing.assert_allclose(
        features[2, 12:], [0.3, 0.1, 0.285, 0.24, 0.095, 0.08], rtol=1e-14
    )
    # equal volatilities: the six functions add nothing to the span of the first twelve
    rng = np.random.default_rng(0)
    states = rng.uniform(60.0, 160.0, size=(500, 4))
    payoffs = max_call(states, 100.0)
    equal = sorted_sigma_basis(np.full(4, 0.2), 100.0)(states, payoffs)
    different = sorted_sigma_basis(np.array([0.1, 0.2, 0.3, 0.4]), 100.0)(states, payoffs)
    assert np.linalg.matrix_rank(equal) == np.linalg.matrix_rank(equal[:, :12]) == 12
    assert np.linalg.matrix_rank(different) == 18
    with pytest.raises(ValueError):
        sorted_sigma_basis(np.array([0.1, 0.2]), 100.0)(s, g)  # d = 3 states, 2 volatilities
    with pytest.raises(ValueError):
        sorted_sigma_basis(0.2, 100.0)


# --------------------------------------------------------------------------- statistical


def _fit_and_evaluate(s0, r, delta, sigma, d, times, payoff, basis, n_train, n_eval, seed):
    corr = np.eye(d)
    # one user seed, two roles: training and evaluation paths are independent streams
    train = simulate_gbm(s0, r, delta, sigma, corr, times, n_train, stream(seed, "train"))
    rule = fit_lsm(train, times, payoff, r, basis)
    evaluation = simulate_gbm(
        s0, r, delta, sigma, corr, times, n_eval, stream(seed, "evaluation")
    )
    mean, se = lower_bound(rule, evaluation, times, payoff, r)
    return rule, evaluation, mean, se


def test_american_put_longstaff_schwartz_table1():
    # Longstaff-Schwartz (2001), Table 1, p. 127: S = 36, sigma = 0.2, T = 1, 50 dates.
    # Finite differences 4.478; their LSM estimate 4.472 (0.010).
    # Our own reference for exactly this 50-date contract: backward induction by
    # quadrature, Richardson-extrapolated over two grids (error O(h^2), checked on four
    # grids: 4.48082, 4.47856, 4.47800, 4.47786) -> 4.4778, which rounds to 4.478.
    times, payoff = np.linspace(0.0, 1.0, 51), partial(put, k=40.0)
    coarse = bermudan_put_quadrature(36.0, 40.0, 0.06, 0.2, times[1:], 801, 1501)
    fine = bermudan_put_quadrature(36.0, 40.0, 0.06, 0.2, times[1:], 1601, 3001)
    reference = fine + (fine - coarse) / 3.0
    assert reference == pytest.approx(4.4778, abs=1e-4)
    assert abs(reference - 4.478) < 5e-4  # literature value, three decimals

    model = (36.0, 0.06, 0.0, 0.2, np.eye(1), times)
    train = simulate_gbm(*model, 100_000, stream(0, "train"))
    evaluation = simulate_gbm(*model, 400_000, stream(0, "evaluation"))
    cash = {}
    for degree in (2, 3):
        rule = fit_lsm(train, times, payoff, 0.06, polynomial_basis(degree, scale=40.0))
        mean, se = lower_bound(rule, evaluation, times, payoff, 0.06)
        cash[degree] = exercise_cashflows(rule, evaluation, times, payoff, 0.06)[0]
        assert se < 0.005
        assert mean - 3.0 * se <= reference  # a lower bound must not exceed the price
        assert mean > bs_put(36.0, 40.0, 0.06, 0.2, 1.0) + 0.5  # early-exercise premium 0.634
        if degree == 3:
            # acceptance criterion, tightened from +-0.02 to 3 se (0.014) around the
            # value of the contract that is actually simulated
            assert abs(mean - reference) < 3.0 * se
    # Degree 2 against degree 3 on the SAME evaluation paths: the paired difference has a
    # standard error of 0.0016 instead of 0.0066 for independent samples. Measured
    # +0.0047 (2.9 se): degree 3 is not worse, and the two differ by at most a cent.
    # (Before the review, +-0.02 around 4.478 accepted any value in a window of 8.6 se.)
    paired = cash[3] - cash[2]
    paired_se = paired.std(ddof=1) / math.sqrt(paired.size)
    assert paired_se < 0.002
    assert -3.0 * paired_se < paired.mean() < 0.010 + 3.0 * paired_se


@pytest.mark.parametrize(
    "s0,k,sigma,r,t1,t2",
    [
        (100.0, 100.0, 0.20, 0.05, 0.50, 0.75),  # thesis Beispiel 1: 5.2777
        (100.0, 105.0, 0.15, 0.02, 0.25, 0.50),  # thesis Beispiel 3: 6.6707
    ],
)
def test_two_exercise_dates_against_closed_form(s0, k, sigma, r, t1, t2):
    exact = bermudan_2dates(s0, k, r, sigma, t1, t2)
    times, payoff = np.array([0.0, t1, t2]), partial(put, k=k)
    _, _, mean, se = _fit_and_evaluate(
        s0, r, 0.0, sigma, 1, times, payoff, polynomial_basis(2, k), 50_000, 200_000, seed=2
    )
    assert abs(mean - exact) < 3.0 * se
    assert se < 0.02


def test_two_exercise_dates_critical_price():
    # The fitted rule at t1 must be a threshold rule close to S* = 91.60 (thesis, p. 35).
    times, payoff = np.array([0.0, 0.5, 0.75]), partial(put, k=100.0)
    rule, *_ = _fit_and_evaluate(
        100.0, 0.05, 0.0, 0.2, 1, times, payoff, polynomial_basis(2, 100.0), 50_000, 10, seed=2
    )
    grid = np.linspace(80.0, 100.0, 2001)[:, None]
    stop = rule.should_stop(1, grid)
    boundary = grid[stop].max()
    assert stop[grid[:, 0] <= boundary].all()  # exercise region is an interval below the boundary
    assert abs(boundary - 91.60) < 1.5


@pytest.mark.parametrize("d", [1, 2])
def test_single_exercise_date_is_european(d):
    k, r, delta, sigma, t = 100.0, 0.05, 0.1, 0.2, 3.0
    times, payoff = np.array([0.0, t]), partial(max_call, k=k)
    _, evaluation, mean, se = _fit_and_evaluate(
        100.0, r, delta, sigma, d, times, payoff, polynomial_basis(2, k), 1_000, 400_000, seed=3
    )
    plain = math.exp(-r * t) * payoff(evaluation[:, -1, :])
    assert mean == pytest.approx(plain.mean(), rel=1e-14)
    exact = (
        bs_call(100.0, k, r, sigma, t, delta)
        if d == 1
        else max_call_2d(100.0, 100.0, k, r, sigma, sigma, 0.0, t, delta, delta)
    )
    assert abs(mean - exact) < 3.0 * se


def test_call_without_dividends_is_never_exercised_early():
    # Without dividends early exercise of a call is sub-optimal: Bermudan = European.
    k, r, sigma = 100.0, 0.05, 0.2
    times = np.linspace(0.0, 3.0, 10)
    payoff = partial(max_call, k=k)  # d = 1: plain call
    rule, evaluation, mean, se = _fit_and_evaluate(
        100.0, r, 0.0, sigma, 1, times, payoff, polynomial_basis(2, k), 50_000, 200_000, seed=1
    )
    assert abs(mean - bs_call(100.0, k, r, sigma, 3.0)) < 3.0 * se
    # Paired comparison on the same paths: far sharper than the 3-se test above.
    cash, tau = exercise_cashflows(rule, evaluation, times, payoff, r)
    european = math.exp(-r * 3.0) * payoff(evaluation[:, -1, :])
    paired = cash - european
    assert paired.mean() <= 3.0 * paired.std(ddof=1) / math.sqrt(paired.size) + 1e-12
    assert (tau < 9).mean() < 0.01


# Symmetric max-call, K = 100, r = 5 %, delta = 10 %, sigma = 20 %, rho = 0, T = 3, 9 dates.
# reference: d = 2 binomial (Andersen-Broadie 2004, Table 2, p. 1230); d = 5 point estimate
# (Becker-Cheridito-Jentzen 2019, Table 1, p. 16). ci: Andersen-Broadie 95 % CI, Table 2.
MAX_CALL_REF = {2: (13.902, (13.892, 13.934)), 5: (26.159, (26.109, 26.292))}
# Upper end of what the PRICE can be: the lattice value for d = 2, the upper end of the
# Becker-Cheridito-Jentzen 95 % CI [26.138, 26.174] (Table 1, p. 16) for d = 5.
MAX_CALL_PRICE_MAX = {2: 13.902, 5: 26.174}
# Value (se) of each basis from 5 x 10^6 pooled evaluation paths, 200,000 training paths,
# measured with a prototype fit_lsm and reproduced in M5 (block R). OUR measurements,
# used as REGRESSION references: a change of the algorithm that moves a lower bound by
# more than noise must be noticed, in either direction. They are not literature values.
LSM_MEASURED = {
    ("poly2", 2): (13.853, 0.007),
    ("compact", 2): (13.692, 0.007),
    ("sorted", 2): (13.890, 0.007),
    ("poly2", 5): (25.926, 0.008),
    ("compact", 5): (25.871, 0.009),
    ("sorted", 5): (26.108, 0.009),
}
BASES = {
    "poly2": polynomial_basis(2, 100.0),
    "compact": compact_basis(100.0),
    "sorted": sorted_polynomial_basis(2, 3, 100.0),
}


# slow since 2026-11-24 (CI job time above 2 min): poly2 and compact for d = 5;
# all three bases for d = 2 and the sorted basis for d = 5 stay in CI
@pytest.mark.parametrize(
    "d,name",
    [
        (2, "poly2"),
        (2, "compact"),
        (2, "sorted"),
        pytest.param(5, "poly2", marks=pytest.mark.slow),
        pytest.param(5, "compact", marks=pytest.mark.slow),
        (5, "sorted"),
    ],
)
def test_max_call_lower_bound(d, name):
    _, (ci_low, _) = MAX_CALL_REF[d]
    times, payoff = np.linspace(0.0, 3.0, 10), partial(max_call, k=100.0)
    _, _, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.1, 0.2, d, times, payoff, BASES[name], 200_000, 1_000_000, seed=1
    )
    assert se < 0.022
    # validity: a lower bound stays below the PRICE (before the review this was compared
    # with the upper end of the Andersen-Broadie interval, 0.13 above the price for d = 5)
    assert mean - 3.0 * se <= MAX_CALL_PRICE_MAX[d]
    # accuracy, two-sided: within noise of the measured value of this basis. The window
    # is about +-0.06 (0.2-0.4 % of the price); before the review it was 1.7-4 % wide.
    measured, measured_se = LSM_MEASURED[(name, d)]
    assert abs(mean - measured) < 3.0 * math.hypot(se, measured_se)
    if name == "sorted":
        # Acceptance criterion "inside the literature interval": not below the lower end
        # of the Andersen-Broadie 95 % CI by more than noise.
        assert mean + 3.0 * se >= ci_low


def test_in_sample_estimate_is_not_a_lower_bound():
    # 300 training paths, 21 basis functions, d = 5: the in-sample estimate is far ABOVE
    # the price (upper end of the literature CI: 26.292) while the same rule is poor
    # out-of-sample. This is why only out-of-sample values are called lower bounds.
    times, payoff = np.linspace(0.0, 3.0, 10), partial(max_call, k=100.0)
    rule, _, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.1, 0.2, 5, times, payoff, BASES["poly2"], 300, 200_000, seed=1
    )
    assert rule.in_sample[0] > 26.292 + 0.5
    assert mean + 3.0 * se < 26.109

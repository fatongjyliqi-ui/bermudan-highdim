"""Dual upper bounds (Andersen-Broadie). Literature values: docs/benchmarks.md."""

import math
from functools import partial

import numpy as np
import pytest

from bermudan.closed_form import (
    bermudan_2dates,
    bs_call,
    bs_put,
    critical_price_2dates,
    max_call_2d,
)
from bermudan.dual import (
    MAX_STATES,
    confidence_interval,
    dual_estimate,
    duality_gap,
    fit_inner_bias,
    inner_bias_from_paths,
)
from bermudan.evaluate import StoppingRule, exercise_cashflows, lower_bound, upper_bound
from bermudan.lsm import fit_lsm, polynomial_basis, sorted_polynomial_basis
from bermudan.models import simulate_gbm, stream
from bermudan.payoffs import max_call, put
from reference_values import bermudan_put_quadrature


class _Threshold(StoppingRule):
    """Put rule: stop at index n >= 1 iff S <= levels[n]; constant decision ``stop0`` at 0."""

    def __init__(self, levels, stop0=False):
        self.levels = levels
        self.stop0 = stop0
        self.n_steps = len(levels) - 1

    def should_stop(self, n, s):
        if n == 0:
            return np.full(s.shape[0], self.stop0)
        return s[:, 0] <= self.levels[n]


PUT = dict(s0=100.0, delta=0.0, sigma=0.2, corr=np.eye(1))
PUT_PAYOFF = partial(put, k=100.0)


def test_quadrature_reference_reproduces_two_date_formula():
    exact = bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75)  # thesis: 5.2777
    assert bermudan_put_quadrature(100.0, 100.0, 0.05, 0.2, [0.5, 0.75]) == pytest.approx(
        exact, abs=2e-5
    )


def test_single_exercise_date_gives_european_price_and_zero_gap():
    times, payoff = np.array([0.0, 3.0]), partial(max_call, k=100.0)
    params = dict(s0=100.0, delta=0.1, sigma=0.2, corr=np.eye(1))
    rule = _Threshold([None, None])
    res = dual_estimate(rule, params, times, payoff, 0.05, 2_000, 200, seed=3)
    np.testing.assert_allclose(res.path_gaps, 0.0, atol=1e-12)
    # the inner simulation from the initial state is a plain European Monte Carlo
    exact = bs_call(100.0, 100.0, 0.05, 0.2, 3.0, 0.1)
    assert abs(res.lower_inner - exact) < 3.0 * res.lower_inner_se
    assert res.lower_inner_se < 0.05


def test_optimal_rule_gives_tight_upper_bound():
    # Two exercise dates, optimal threshold S* (thesis, 91.60): the dual bound equals the
    # price 5.2777 up to Monte Carlo error and the (small, positive) inner-simulation bias.
    exact = bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    s_star = critical_price_2dates(100.0, 0.05, 0.2, 0.5, 0.75)
    times = np.array([0.0, 0.5, 0.75])
    rule = _Threshold([None, s_star, None])
    paths = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, 1_000_000, seed=2)
    low, low_se = lower_bound(rule, paths, times, PUT_PAYOFF, 0.05)
    res = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 2_000, 1_000, seed=1)
    up, up_se = upper_bound(low, low_se, res.gap, res.gap_se)
    assert abs(low - exact) < 3.0 * low_se  # the optimal rule attains the price
    assert abs(up - exact) < 3.0 * up_se + 0.005  # 0.005: allowance for the inner-noise bias
    assert up_se < 0.01
    assert 0.0 <= res.gap < 0.01


def test_inner_simulation_bias_is_upward_and_decreases():
    # Same optimal rule: the true gap is 0, so the estimated gap is pure inner-noise bias.
    s_star = critical_price_2dates(100.0, 0.05, 0.2, 0.5, 0.75)
    times = np.array([0.0, 0.5, 0.75])
    rule = _Threshold([None, s_star, None])
    gaps = [
        dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 2_000, n_inner, seed=1).gap
        for n_inner in (20, 200, 2_000)
    ]
    assert gaps[0] > gaps[1] > gaps[2] > 0.0
    assert gaps[0] > 0.03
    assert gaps[2] < 0.005


@pytest.mark.parametrize(
    "levels",
    [
        [None, 0.0, 0.0, None],  # never exercise early: value of the European put
        [None, 97.0, 97.0, None],  # exercise far too early
        [None, 80.0, 99.0, None],  # too late, then too early
    ],
)
def test_suboptimal_rules_bracket_the_true_price(levels):
    # Three exercise dates; reference by quadrature. Whatever the rule, lower <= V <= upper.
    dates = [0.25, 0.5, 0.75]
    value = bermudan_put_quadrature(100.0, 100.0, 0.05, 0.2, dates)
    assert bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75) < value < 5.6

    times = np.array([0.0, *dates])
    rule = _Threshold(levels)
    paths = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, 400_000, seed=10)
    low, low_se = lower_bound(rule, paths, times, PUT_PAYOFF, 0.05)
    res = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 4_000, 500, seed=11)

    assert res.path_gaps.min() >= -1e-10  # every path gap is non-negative
    assert low + 3.0 * low_se < value  # these rules are clearly sub-optimal
    up, up_se = upper_bound(low, low_se, res.gap, res.gap_se)  # U = L + Delta
    assert up_se == pytest.approx(math.hypot(low_se, res.gap_se), rel=1e-14)
    assert up + 3.0 * up_se >= value  # ... and the dual bound is still valid
    assert abs(res.lower_inner - low) < 3.0 * math.hypot(res.lower_inner_se, low_se)
    if levels[1] == 0.0:
        assert abs(low - bs_put(100.0, 100.0, 0.05, 0.2, 0.75)) < 3.0 * low_se


def test_reproducible_and_interface():
    times = np.array([0.0, 0.5, 0.75])
    rule = _Threshold([None, 90.0, None])
    a = duality_gap(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, seed=5)
    b = duality_gap(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, seed=5)
    c = duality_gap(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, seed=6)
    assert a == b and a != c
    res = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, seed=5)
    assert a == (res.gap, res.gap_se)
    assert res.continuation.shape == (200, 2) and res.path_gaps.shape == (200,)
    # Convention (docs/interface.md): block size MAX_STATES = 2,000,000. With a single block
    # (max_states >= n_outer * n_inner = 10,000) the result does not depend on it ...
    assert MAX_STATES == 2_000_000
    for max_states in (10_000, 10_049, 10**9):
        same = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, 5, max_states=max_states)
        np.testing.assert_array_equal(same.path_gaps, res.path_gaps)
    # ... one state fewer splits the outer paths into two blocks and changes the numbers
    split = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, 5, max_states=9_999)
    assert not np.array_equal(split.path_gaps, res.path_gaps)
    # chunking the outer paths changes the order of the random draws but not the law
    res_small = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 200, 50, seed=5, max_states=500)
    assert abs(res_small.gap - a[0]) < 4.0 * math.hypot(res_small.gap_se, a[1])
    assert confidence_interval(1.0, 0.1, 2.0, 0.2, z=2.0) == (0.8, 2.4)


def test_rule_must_match_the_grid():
    # A rule fitted on 2 exercise dates must not be used on a grid with 3 (or 1), and a
    # rule without n_steps is rejected instead of being guessed.
    times = np.array([0.0, 0.5, 0.75])
    model = (100.0, 0.05, 0.0, 0.2, np.eye(1), times)
    lsm_rule = fit_lsm(
        simulate_gbm(*model, 2_000, stream(1, "train")), times, PUT_PAYOFF, 0.05,
        polynomial_basis(2, 100.0),
    )
    assert lsm_rule.n_steps == 2
    for wrong in (np.array([0.0, 0.25, 0.5, 0.75]), np.array([0.0, 0.75])):
        for rule in (lsm_rule, _Threshold([None, 90.0, None])):
            with pytest.raises(ValueError, match="n_steps"):
                dual_estimate(rule, PUT, wrong, PUT_PAYOFF, 0.05, 20, 5, seed=1)

    class _NoSteps(StoppingRule):
        def should_stop(self, n, s):
            return np.full(s.shape[0], n > 0)

    with pytest.raises(ValueError, match="n_steps"):
        dual_estimate(_NoSteps(), PUT, times, PUT_PAYOFF, 0.05, 20, 5, seed=1)
    # the matching grid still works
    assert duality_gap(lsm_rule, PUT, times, PUT_PAYOFF, 0.05, 20, 5, seed=1)[0] >= 0.0


def test_upper_bound_is_lower_plus_gap():
    # Hand-computed: U = 5.0 + 0.3, se = sqrt(0.03^2 + 0.04^2) = 0.05.
    up, up_se = upper_bound(5.0, 0.03, 0.3, 0.04)
    assert up == pytest.approx(5.3, rel=1e-15) and up_se == pytest.approx(0.05, rel=1e-14)
    assert upper_bound(5.0, 0.03, 0.0, 0.0) == (5.0, 0.03)
    with pytest.raises(ValueError):
        upper_bound(5.0, 0.03, -0.1, 0.04)  # a negative gap means a broken dual estimate


class _Erratic(StoppingRule):
    """A deliberately bad rule: stop iff the price falls into alternating bands."""

    n_steps = 4

    def should_stop(self, n, s):
        if n == 0:
            return np.zeros(s.shape[0], dtype=bool)
        return (np.floor(s[:, 0] / 3.0).astype(int) + n) % 2 == 0


@pytest.mark.parametrize("n_inner", [1, 3, 50])
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_gap_is_nonnegative_on_every_path(n_inner, seed):
    # Up to the rule's first stopping index the martingale telescopes to pi_tau = g_tau,
    # so max_n (g_n - pi_n) >= 0 on EVERY outer path, for any rule and any amount of
    # inner noise (n_inner = 1 is almost pure noise). Hence "lower <= upper" is an
    # identity for U = L + Delta, not a statistical statement.
    times = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    for rule in (_Erratic(), _Threshold([None, 97.0, 80.0, 99.0, None])):
        res = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, 500, n_inner, seed)
        assert res.path_gaps.min() >= -1e-10
        assert res.gap >= 0.0
        assert (res.path_gaps > 1e-6).mean() > 0.2  # and the gap is not trivially zero
        for low in (0.0, 4.2, 123.4):
            assert upper_bound(low, 0.01, res.gap, res.gap_se)[0] >= low


# Symmetric max-call benchmark; references as in tests/test_lsm.py.
MAX_CALL_REF = {2: 13.902, 5: 26.159}


@pytest.mark.parametrize("d", [2, 5])
# seeds 2 and 3 slow since 2026-11-24 (CI job time above 2 min): seed 1 stays in CI
@pytest.mark.parametrize(
    "seed", [1, pytest.param(2, marks=pytest.mark.slow), pytest.param(3, marks=pytest.mark.slow)]
)
def test_max_call_interval_contains_literature_value(d, seed):
    times, payoff = np.linspace(0.0, 3.0, 10), partial(max_call, k=100.0)
    params = dict(s0=100.0, delta=0.1, sigma=0.2, corr=np.eye(d))
    basis = sorted_polynomial_basis(2, 3, 100.0)
    # the SAME user seed everywhere: the roles keep the four streams apart
    model = (100.0, 0.05, 0.1, 0.2, np.eye(d), times)
    train = simulate_gbm(*model, 50_000, stream(seed, "train"))
    rule = fit_lsm(train, times, payoff, 0.05, basis)
    evaluation = simulate_gbm(*model, 1_000_000, stream(seed, "evaluation"))
    low, low_se = lower_bound(rule, evaluation, times, payoff, 0.05)
    res = dual_estimate(rule, params, times, payoff, 0.05, 500, 500, seed)

    assert res.path_gaps.min() >= -1e-10
    up, up_se = upper_bound(low, low_se, res.gap, res.gap_se)
    ci_low, ci_high = confidence_interval(low, low_se, up, up_se)
    assert ci_low <= MAX_CALL_REF[d] <= ci_high
    # With 10^6 evaluation paths the interval is at most 0.93 % of the price wide (with
    # smaller samples: 1.1-1.7 %), and each bound is checked on its own side of the reference.
    assert up_se < 0.03 and ci_high - ci_low < 0.01 * MAX_CALL_REF[d]
    assert low - 3.0 * low_se <= MAX_CALL_REF[d] <= up + 3.0 * up_se
    # Acceptance criterion: relative gap below 1 %. Measured 0.33-0.48 % over five seeds
    # (including the inner-noise bias of 500 inner paths); 0.6 % is a regression guard.
    assert res.gap / low < 0.006


# slow since 2026-11-24 (CI job time above 2 min): validity of the interval is
# checked in CI by test_max_call_interval_contains_literature_value (seed 1)
@pytest.mark.slow
def test_max_call_weak_basis_has_wider_but_valid_interval():
    # Degree-2 polynomials, d = 5: the interval still contains 26.159 but the gap is larger.
    times, payoff = np.linspace(0.0, 3.0, 10), partial(max_call, k=100.0)
    params = dict(s0=100.0, delta=0.1, sigma=0.2, corr=np.eye(5))
    model = (100.0, 0.05, 0.1, 0.2, np.eye(5), times)
    train = simulate_gbm(*model, 50_000, stream(1, "train"))
    rule = fit_lsm(train, times, payoff, 0.05, polynomial_basis(2, 100.0))
    evaluation = simulate_gbm(*model, 200_000, stream(1, "evaluation"))
    low, low_se = lower_bound(rule, evaluation, times, payoff, 0.05)
    res = dual_estimate(rule, params, times, payoff, 0.05, 500, 500, seed=1)
    up, up_se = upper_bound(low, low_se, res.gap, res.gap_se)
    ci_low, ci_high = confidence_interval(low, low_se, up, up_se)
    assert ci_low <= 26.159 <= ci_high
    assert res.gap / low > 0.005


# --------------------------------------------------------------------------- t = 0

TWO_DATES = np.array([0.0, 0.5, 0.75])


def _put_bounds(s0, levels, stop0, seed=4, n_outer=2_000, n_inner=500):
    params = dict(PUT, s0=s0)
    rule = _Threshold(levels, stop0)
    model = (s0, 0.05, 0.0, 0.2, np.eye(1), TWO_DATES)
    paths = simulate_gbm(*model, 400_000, stream(seed, "evaluation"))
    low, low_se = lower_bound(rule, paths, TWO_DATES, PUT_PAYOFF, 0.05)
    res = dual_estimate(rule, params, TWO_DATES, PUT_PAYOFF, 0.05, n_outer, n_inner, seed)
    return low, low_se, res, upper_bound(low, low_se, res.gap, res.gap_se)


def test_deep_in_the_money_put_is_exercised_at_time_zero():
    # Put, K = 100, s0 = 70, exercise dates 0, 0.5, 0.75. Immediate exercise pays 30;
    # waiting is worth 27.6136 (two-date closed form of the thesis, optimal rule), so the
    # price is 30 exactly.
    s_star = critical_price_2dates(100.0, 0.05, 0.2, 0.5, 0.75)
    waiting = bermudan_2dates(70.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    assert waiting == pytest.approx(27.6136, abs=1e-4) and waiting < 30.0
    # (a) the rule stops at 0: both bounds are 30
    low, low_se, res, (up, up_se) = _put_bounds(70.0, [None, s_star, None], stop0=True)
    assert (low, low_se) == (30.0, 0.0)
    assert res.exercise_value_0 == 30.0 and res.stop_at_zero
    assert abs(res.lower_inner - waiting) < 3.0 * res.lower_inner_se  # value of NOT stopping
    assert res.path_gaps.min() >= 0.0
    assert up == pytest.approx(30.0, abs=1e-3) and up_se < 1e-3  # the bounds meet at the price
    # (b) the SAME later rule with the wrong decision at 0: the lower bound is the value
    # of waiting, NOT max(g_0, .), and the dual charges the mistake: gap = g_0 - C_0 = 2.39
    low, low_se, res, (up, up_se) = _put_bounds(70.0, [None, s_star, None], stop0=False)
    assert not res.stop_at_zero and low_se > 0.0
    assert abs(low - waiting) < 3.0 * low_se
    assert res.path_gaps.min() >= 30.0 - waiting - 0.1  # every path pays for the decision
    assert res.gap == pytest.approx(30.0 - waiting, abs=0.05)
    assert up + 3.0 * up_se >= 30.0 and up < 30.1  # still a valid, tight upper bound


def test_time_zero_enters_the_dual_maximum():
    # s0 = 89: g_0 = 11. The rule "never exercise early" is worth the European put
    # (10.70) < g_0, the optimal later rule is worth more than g_0. Price = max(g_0, waiting).
    waiting = bermudan_2dates(89.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    european = bs_put(89.0, 100.0, 0.05, 0.2, 0.75)
    assert european < 11.0 < waiting
    low, low_se, res, (up, up_se) = _put_bounds(89.0, [None, 0.0, None], stop0=True)
    assert (low, low_se) == (11.0, 0.0)
    assert res.stop_at_zero and abs(res.lower_inner - european) < 3.0 * res.lower_inner_se
    assert res.path_gaps.min() >= 0.0
    assert up + 3.0 * up_se >= waiting  # valid for the contract WITH exercise at t = 0
    assert up < waiting + 0.3  # loose (poor rule, measured 11.40 vs 11.20) but bounded
    # the same European rule without stopping at 0: L = 10.70 and the SAME upper bound
    low2, low2_se, res2, (up2, up2_se) = _put_bounds(89.0, [None, 0.0, None], stop0=False)
    assert abs(low2 - european) < 3.0 * low2_se and low2 < 11.0
    assert abs(up2 - up) < 3.0 * math.hypot(up_se, up2_se)
    # optimal later rule: no exercise at t = 0, both bounds at the closed-form value
    s_star = critical_price_2dates(100.0, 0.05, 0.2, 0.5, 0.75)
    low, low_se, res, (up, up_se) = _put_bounds(89.0, [None, s_star, None], stop0=False)
    assert not res.stop_at_zero and low_se > 0.0
    assert abs(low - waiting) < 3.0 * low_se
    assert res.path_gaps.min() >= -1e-10
    assert abs(up - waiting) < 3.0 * up_se + 0.01  # 0.01: inner-noise bias allowance


def _boundary_at_zero():
    """s0 with K - s0 = value of waiting (two-date closed form): g_0 = C_0 = price."""
    lo, hi = 85.0, 92.0  # K - s - C_0(s) is decreasing in s; > 0 at 85, < 0 at 92
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if 100.0 - mid > bermudan_2dates(mid, 100.0, 0.05, 0.2, 0.5, 0.75):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def test_fitted_decision_at_time_zero():
    # The decision at t = 0 is part of the fitted rule: g_0 against the training estimate
    # of C_0. Closed form: C_0 = 27.61 (s0 = 70), 11.897 (s0 = 88), 5.28 (s0 = 100).
    basis = polynomial_basis(2, 100.0)
    for s0, expected in ((70.0, True), (88.0, True), (100.0, False)):
        model = (s0, 0.05, 0.0, 0.2, np.eye(1), TWO_DATES)
        rule = fit_lsm(
            simulate_gbm(*model, 400_000, stream(1, "train")), TWO_DATES, PUT_PAYOFF, 0.05, basis
        )
        # s0 = 88: g_0 = 12 is only 0.9 % above C_0; a biased comparison would continue
        assert rule.stop_at_zero is expected
        s = np.full((3, 1), s0)
        np.testing.assert_array_equal(rule.should_stop(0, s), [expected] * 3)
        evaluation = simulate_gbm(*model, 100_000, stream(1, "evaluation"))
        low, low_se = lower_bound(rule, evaluation, TWO_DATES, PUT_PAYOFF, 0.05)
        cash, tau = exercise_cashflows(rule, evaluation, TWO_DATES, PUT_PAYOFF, 0.05)
        if expected:
            assert (low, low_se) == (100.0 - s0, 0.0)
            assert (tau == 0).all() and (cash == 100.0 - s0).all()
        else:
            assert low_se > 0.0 and tau.min() >= 1 and low == pytest.approx(cash.mean())


def test_lower_bound_is_not_biased_high_at_the_exercise_boundary():
    # s0 on the exercise boundary at t = 0: g_0 = C_0 = price (11.65). Small training
    # sets, so the fitted decision at 0 differs from seed to seed. Whatever it is, the
    # out-of-sample lower bound is the value of a stopping rule and must not exceed the
    # price on average. The estimator max(g_0, L-hat) on evaluation paths does: every
    # single value is >= g_0 = price, with a mean about 0.4 standard errors above it.
    s0 = _boundary_at_zero()
    exact = 100.0 - s0
    assert exact == pytest.approx(bermudan_2dates(s0, 100.0, 0.05, 0.2, 0.5, 0.75), abs=1e-9)
    assert 11.0 < exact < 12.0
    model = (s0, 0.05, 0.0, 0.2, np.eye(1), TWO_DATES)
    basis = polynomial_basis(2, 100.0)
    lows, ses, stops = [], [], []
    for seed in range(20):
        rule = fit_lsm(
            simulate_gbm(*model, 2_000, stream(seed, "train")), TWO_DATES, PUT_PAYOFF, 0.05, basis
        )
        evaluation = simulate_gbm(*model, 20_000, stream(seed, "evaluation"))
        low, low_se = lower_bound(rule, evaluation, TWO_DATES, PUT_PAYOFF, 0.05)
        lows.append(low), ses.append(low_se), stops.append(rule.stop_at_zero)
    lows, stops = np.array(lows), np.array(stops)
    assert 3 <= stops.sum() <= 17  # both decisions occur: the case is really at the boundary
    assert (lows[stops] == exact).all()  # stopping at 0 pays exactly g_0, without noise
    assert (lows[~stops] < exact).sum() >= 3  # values BELOW the price occur (never with max)
    mean_se = lows.std(ddof=1) / math.sqrt(lows.size)
    assert lows.mean() <= exact + 2.0 * mean_se  # on average not above the exact value
    assert lows.mean() >= exact - 0.15  # ... and not far below it either


def test_lower_bound_requires_a_common_initial_state():
    paths = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), TWO_DATES, 10, seed=0)
    paths[3, 0, 0] = 99.0
    with pytest.raises(ValueError):
        lower_bound(_Threshold([None, 90.0, None]), paths, TWO_DATES, PUT_PAYOFF, 0.05)


# --------------------------------------------------------------------------- randomness


def test_inner_and_outer_randomness_are_independent(monkeypatch):
    # One exercise date, one inner path per outer path: the inner estimate of C_0 is the
    # discounted payoff of ONE fresh path. It must be uncorrelated with the payoff of its
    # outer path (|rho| < 4 / sqrt(n)); with a shared stream the two would be identical.
    times, n = np.array([0.0, 1.0]), 20_000
    rule = _Threshold([None, None])
    res = dual_estimate(rule, PUT, times, PUT_PAYOFF, 0.05, n, 1, seed=9)
    outer = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, n, stream(9, "outer"))
    g1 = math.exp(-0.05) * PUT_PAYOFF(outer[:, 1, :])
    inner = res.continuation[:, 0]
    assert abs(np.corrcoef(g1, inner)[0, 1]) < 4.0 / math.sqrt(n)
    assert abs(np.corrcoef(g1[1:], inner[:-1])[0, 1]) < 4.0 / math.sqrt(n)  # no shifted reuse
    assert abs(np.corrcoef(g1[:-1], inner[1:])[0, 1]) < 4.0 / math.sqrt(n)
    assert not np.intersect1d(g1[g1 > 0], inner[inner > 0]).size  # no common path at all
    # both are Monte Carlo estimates of the same European put
    exact = bs_put(100.0, 100.0, 0.05, 0.2, 1.0)
    assert abs(inner.mean() - exact) < 3.0 * inner.std(ddof=1) / math.sqrt(n)

    # Two dates, rule never stops early: C_1 of each outer path is the Black-Scholes value
    # at ITS state. This pins the outer paths to the "outer" stream of the seed ...
    times2 = np.array([0.0, 0.5, 1.0])
    res2 = dual_estimate(_Threshold([None, 0.0, None]), PUT, times2, PUT_PAYOFF, 0.05, 500, 400, 9)
    outer2 = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times2, 500, stream(9, "outer"))
    bs = np.array([math.exp(-0.025) * bs_put(s, 100.0, 0.05, 0.2, 0.5) for s in outer2[:, 1, 0]])
    assert np.corrcoef(bs, res2.continuation[:, 1])[0, 1] > 0.99
    # ... and not to the plain stream, which holds the first training paths of that seed
    plain = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times2, 500, 9)
    bs_plain = np.array(
        [math.exp(-0.025) * bs_put(s, 100.0, 0.05, 0.2, 0.5) for s in plain[:, 1, 0]]
    )
    assert abs(np.corrcoef(bs_plain, res2.continuation[:, 1])[0, 1]) < 0.2


class _MaxAbove(StoppingRule):
    """Max-call rule: stop when the largest asset exceeds a level."""

    def __init__(self, level, n_steps):
        self.level, self.n_steps = level, n_steps

    def should_stop(self, n, s):
        if n == 0:
            return np.zeros(s.shape[0], dtype=bool)
        return s.max(axis=1) > self.level


def test_inner_paths_respect_the_correlation():
    # Two assets with rho = 0.3 and different volatilities. All benchmark cases have
    # rho = 0, where a missing Cholesky factor in the inner simulation is invisible.
    corr = np.array([[1.0, 0.3], [0.3, 1.0]])
    sigma = np.array([0.2, 0.3])
    params = dict(s0=100.0, delta=0.1, sigma=sigma, corr=corr)
    payoff = partial(max_call, k=100.0)

    # (a) one exercise date: the inner simulation from s0 is a European Monte Carlo;
    # closed form (Stulz/Johnson) 15.1143 for rho = 0.3 against 15.9844 for rho = 0.
    exact = max_call_2d(100.0, 100.0, 100.0, 0.05, 0.2, 0.3, 0.3, 3.0, 0.1, 0.1)
    wrong = max_call_2d(100.0, 100.0, 100.0, 0.05, 0.2, 0.3, 0.0, 3.0, 0.1, 0.1)
    assert exact == pytest.approx(15.1143, abs=1e-4) and wrong - exact > 0.8
    res = dual_estimate(
        _MaxAbove(0.0, 1), params, np.array([0.0, 3.0]), payoff, 0.05, 2_000, 200, seed=1
    )
    assert abs(res.lower_inner - exact) < 3.0 * res.lower_inner_se
    assert res.lower_inner_se < 0.05  # so that rho = 0 would be more than 15 se away

    # (b) three dates: the inner estimate of the rule's value agrees with the lower bound
    # on correlated outer-style paths (measured 16.54 vs 16.55; rho = 0 gives 17.55)
    times = np.array([0.0, 1.0, 2.0, 3.0])
    rule = _MaxAbove(115.0, 3)
    evaluation = simulate_gbm(
        100.0, 0.05, 0.1, sigma, corr, times, 400_000, stream(1, "evaluation")
    )
    low, low_se = lower_bound(rule, evaluation, times, payoff, 0.05)
    res = dual_estimate(rule, params, times, payoff, 0.05, 2_000, 200, seed=1)
    assert abs(res.lower_inner - low) < 3.0 * math.hypot(res.lower_inner_se, low_se)
    assert math.hypot(res.lower_inner_se, low_se) < 0.06
    assert res.path_gaps.min() >= -1e-10


def test_inner_paths_use_each_assets_volatility():
    # Asymmetric benchmark volatilities for d = 2: sigma = (0.08, 0.40) (Becker et al.,
    # p. 15). All earlier dual tests have equal or similar volatilities.
    sigma = np.array([0.08, 0.40])
    params = dict(s0=100.0, delta=0.1, sigma=sigma, corr=np.eye(2))
    payoff = partial(max_call, k=100.0)
    # (a) one exercise date: inner estimate against Stulz, 16.7716 (1.5175 with sigma[0]
    # for both assets)
    exact = max_call_2d(100.0, 100.0, 100.0, 0.05, 0.08, 0.40, 0.0, 3.0, 0.1, 0.1)
    res = dual_estimate(
        _MaxAbove(0.0, 1), params, np.array([0.0, 3.0]), payoff, 0.05, 2_000, 200, seed=2
    )
    assert abs(res.lower_inner - exact) < 3.0 * res.lower_inner_se
    assert res.lower_inner_se < 0.1

    # (b) three dates, rule on the SECOND asset only: stop when it exceeds 130. With the
    # volatilities swapped between the assets the inner value changes (the max does not
    # care which asset is volatile, this rule does).
    class _SecondAbove(StoppingRule):
        n_steps = 3

        def should_stop(self, n, s):
            return (s[:, 1] > 130.0) & (n > 0)

    times = np.array([0.0, 1.0, 2.0, 3.0])
    model = (100.0, 0.05, 0.1, sigma, np.eye(2), times)
    evaluation = simulate_gbm(*model, 400_000, stream(2, "evaluation"))
    low, low_se = lower_bound(_SecondAbove(), evaluation, times, payoff, 0.05)
    swapped = simulate_gbm(
        100.0, 0.05, 0.1, sigma[::-1], np.eye(2), times, 400_000, stream(2, "evaluation")
    )
    low_swapped, _ = lower_bound(_SecondAbove(), swapped, times, payoff, 0.05)
    res = dual_estimate(_SecondAbove(), params, times, payoff, 0.05, 2_000, 200, seed=2)
    tolerance = 3.0 * math.hypot(res.lower_inner_se, low_se)
    assert abs(res.lower_inner - low) < tolerance
    assert abs(low_swapped - low) > 2.0 * tolerance  # the test can see a swap
    assert res.path_gaps.min() >= -1e-10


# --------------------------------------------------------------------------- inner bias


def test_fit_inner_bias_hand_computed():
    # Exact data gap = 0.1 + 20 / n: recovered for any covariance, residual 0.
    n = np.array([250.0, 1000.0, 4000.0])
    cov = np.array([[4.0, 1.0, 0.5], [1.0, 2.0, 0.3], [0.5, 0.3, 1.0]]) * 1e-4
    fit = fit_inner_bias(n, 0.1 + 20.0 / n, cov)
    assert fit.delta == pytest.approx(0.1, abs=1e-12) and fit.c == pytest.approx(20.0, rel=1e-10)
    assert fit.chi2 == pytest.approx(0.0, abs=1e-12) and fit.bias(1000) == pytest.approx(0.02)
    # Two points: exact solve. n = 100, 400, gaps 0.3, 0.15: c = 0.15 / 0.0075 = 20, delta = 0.1.
    two = fit_inner_bias([100, 400], [0.3, 0.15], np.eye(2))
    assert (two.delta, two.c) == (pytest.approx(0.1), pytest.approx(20.0))
    # Three points, identity covariance (ordinary least squares on x = 1/n):
    # x = (1, 1/2, 1/4), g = (3, 2, 2): Sxx = 7/24, Sxg = 5/12, so c = 10/7,
    # delta = 7/3 - (10/7)(7/12) = 3/2, residuals (1/14, -3/14, 1/7), chi2 = 1/14;
    # Var(c) = 1/Sxx = 24/7, Var(delta) = 1/3 + mean(x)^2 / Sxx = 1/3 + (49/144)(24/7) = 3/2.
    ols = fit_inner_bias([1, 2, 4], [3, 2, 2], np.eye(3))
    assert ols.c == pytest.approx(10 / 7, rel=1e-12) and ols.delta == pytest.approx(1.5)
    assert ols.chi2 == pytest.approx(1 / 14, rel=1e-12)
    np.testing.assert_allclose(np.diag(ols.cov), [1.5, 24 / 7], rtol=1e-12)
    with pytest.raises(ValueError):
        fit_inner_bias([100, 100], [0.3, 0.2], np.eye(2))


def test_inner_bias_from_paths_uses_the_path_covariance():
    rng = np.random.default_rng(0)
    common = rng.normal(size=500)  # the same outer paths: strongly correlated gaps
    paths = np.stack([0.1 + 20 / n + 0.05 * common + 0.01 * rng.normal(size=500)
                      for n in (250, 1000, 4000)])
    fit = inner_bias_from_paths([250, 1000, 4000], paths)
    direct = fit_inner_bias([250, 1000, 4000], paths.mean(axis=1), np.cov(paths) / 500)
    assert (fit.delta, fit.c, fit.chi2) == (direct.delta, direct.c, direct.chi2)
    # the common component cancels in c: its SE is far below that of an independent fit
    independent = fit_inner_bias(
        [250, 1000, 4000], paths.mean(axis=1), np.diag(paths.var(axis=1, ddof=1) / 500)
    )
    assert math.sqrt(fit.cov[1, 1]) < 0.3 * math.sqrt(independent.cov[1, 1])
    assert abs(fit.c - 20.0) < 3.0 * math.sqrt(fit.cov[1, 1])

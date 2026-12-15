"""Deep optimal stopping. Literature values: docs/benchmarks.md.

Fast tests use a reduced training budget. Tests marked ``slow`` use the training budget
of the paper and are run locally only (``pytest -m slow``).
"""

import math
from functools import partial

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from bermudan.closed_form import (  # noqa: E402
    bermudan_2dates,
    bs_call,
    critical_price_2dates,
    max_call_2d,
)
from bermudan.dos import DOSConfig, fit_dos, fit_dos_fresh, fit_dos_joint  # noqa: E402
from bermudan.dual import confidence_interval, dual_estimate  # noqa: E402
from bermudan.evaluate import exercise_cashflows, lower_bound, upper_bound  # noqa: E402
from bermudan.models import simulate_gbm, stream  # noqa: E402
from bermudan.payoffs import max_call, put  # noqa: E402

FAST = dict(steps=400, batch_size=2048, lr=0.01, seed=0)
MAX_CALL_TIMES = np.linspace(0.0, 3.0, 10)
MAX_CALL = partial(max_call, k=100.0)


def _fit_and_evaluate(s0, r, delta, sigma, d, times, payoff, config, n_train, n_eval, seed):
    corr = np.eye(d)
    # one user seed, two roles: training and evaluation paths are independent streams
    train = simulate_gbm(s0, r, delta, sigma, corr, times, n_train, stream(seed, "train"))
    rule = fit_dos(train, times, payoff, r, config)
    evaluation = simulate_gbm(s0, r, delta, sigma, corr, times, n_eval, stream(seed, "evaluation"))
    mean, se = lower_bound(rule, evaluation, times, payoff, r)
    return rule, evaluation, mean, se


def test_config_handling():
    assert DOSConfig.from_any(None) == DOSConfig()
    cfg = DOSConfig.from_any({"steps": 10, "lr_milestones": [0.5]})
    assert cfg.steps == 10 and cfg.lr_milestones == (0.5,)
    assert DOSConfig.from_any(cfg) is cfg
    with pytest.raises(ValueError):
        DOSConfig.from_any({"learning_rate": 0.1})


def test_architecture_follows_the_paper():
    # Sec. 4.1, p. 14: input (X, g(X)) in R^{d+1}, hidden width d + 40; one network per
    # exercise index 1..N-1; none at t = 0 and none at the last date.
    d = 3
    paths = simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(d), MAX_CALL_TIMES[:4], 512, seed=0)
    rule = fit_dos(paths, MAX_CALL_TIMES[:4], MAX_CALL, 0.05, dict(steps=2, batch_size=64))
    assert [net is not None for net in rule.nets] == [False, True, True, False]
    linear = [m for m in rule.nets[1].body if m.__class__.__name__ == "Linear"]
    assert [(m.in_features, m.out_features) for m in linear] == [(4, 43), (43, 43), (43, 1)]
    assert sum(m.__class__.__name__ == "BatchNorm1d" for m in rule.nets[1].body) == 2


def test_soft_and_hard_decisions_are_consistent():
    paths = simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(2), MAX_CALL_TIMES, 20_000, seed=0)
    rule = fit_dos(paths, MAX_CALL_TIMES, MAX_CALL, 0.05, dict(steps=50, batch_size=1024))
    s = simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(2), MAX_CALL_TIMES, 2_000, seed=1)[:, 5, :]
    prob = rule.stop_probability(5, s)
    assert np.all((prob > 0.0) & (prob < 1.0))
    expected = (prob >= 0.5) & (MAX_CALL(s) > 0.0)  # hard rule, in the money only
    np.testing.assert_array_equal(rule.should_stop(5, s), expected)
    assert rule.should_stop(9, s).all()  # last exercise date
    assert not rule.should_stop(0, s).any()  # fitted constant at n = 0: g_0 = 0, continue
    # stopping times are consistent: tau_n = n if stop at n, else tau_{n+1}
    full = simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(2), MAX_CALL_TIMES, 2_000, seed=2)
    _, tau1 = exercise_cashflows(rule, full, MAX_CALL_TIMES, MAX_CALL, 0.05, start=1)
    _, tau2 = exercise_cashflows(rule, full, MAX_CALL_TIMES, MAX_CALL, 0.05, start=2)
    stop1 = rule.should_stop(1, full[:, 1, :])
    np.testing.assert_array_equal(tau1, np.where(stop1, 1, tau2))


def test_reproducible_for_fixed_seed():
    paths = simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(2), MAX_CALL_TIMES[:4], 5_000, seed=0)
    cfg = dict(steps=30, batch_size=512, seed=3)
    a = fit_dos(paths, MAX_CALL_TIMES[:4], MAX_CALL, 0.05, cfg)
    b = fit_dos(paths, MAX_CALL_TIMES[:4], MAX_CALL, 0.05, cfg)
    s = paths[:, 2, :]
    np.testing.assert_array_equal(a.stop_probability(2, s), b.stop_probability(2, s))
    assert a.in_sample == b.in_sample


@pytest.mark.parametrize("d", [1, 2])
def test_single_exercise_date_is_european(d):
    k, r, delta, sigma, t = 100.0, 0.05, 0.1, 0.2, 3.0
    times = np.array([0.0, t])
    rule, evaluation, mean, se = _fit_and_evaluate(
        100.0, r, delta, sigma, d, times, MAX_CALL, FAST, 1_000, 400_000, seed=3
    )
    assert rule.nets == [None, None]  # nothing to train
    plain = math.exp(-r * t) * MAX_CALL(evaluation[:, -1, :])
    assert mean == pytest.approx(plain.mean(), rel=1e-14)
    exact = (
        bs_call(100.0, k, r, sigma, t, delta)
        if d == 1
        else max_call_2d(100.0, 100.0, k, r, sigma, sigma, 0.0, t, delta, delta)
    )
    assert abs(mean - exact) < 3.0 * se


def test_two_exercise_dates_against_closed_form():
    # Thesis Beispiel 1: exact price 5.2777, critical price S* = 91.60 (p. 35).
    exact = bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    times, payoff = np.array([0.0, 0.5, 0.75]), partial(put, k=100.0)
    rule, _, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.0, 0.2, 1, times, payoff, FAST, 100_000, 400_000, seed=2
    )
    assert abs(mean - exact) < 3.0 * se
    assert se < 0.015
    grid = np.linspace(80.0, 100.0, 2001)[:, None]
    stop = rule.should_stop(1, grid)
    boundary = grid[stop].max()
    assert stop[grid[:, 0] <= boundary].all()  # a threshold rule
    assert abs(boundary - 91.60) < 1.5


# slow since 2026-11-24 (CI job time above 2 min): the same property of the
# LSM rule is tested in CI (test_lsm.py)
@pytest.mark.slow
def test_call_without_dividends_is_not_exercised_early():
    rule, evaluation, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.0, 0.2, 1, MAX_CALL_TIMES, MAX_CALL, FAST, 50_000, 200_000, seed=1
    )
    assert abs(mean - bs_call(100.0, 100.0, 0.05, 0.2, 3.0)) < 3.0 * se
    _, tau = exercise_cashflows(rule, evaluation, MAX_CALL_TIMES, MAX_CALL, 0.05)
    assert (tau < 9).mean() < 0.01


def test_max_call_d2_reduced_budget():
    # Reference 13.902 (binomial; Andersen-Broadie 2004, Table 2, p. 1230), their 95 % CI
    # [13.892, 13.934]. With the reduced budget we only require a valid lower bound with
    # a sub-optimality gap below 1 % (regression threshold, set after measuring).
    _, _, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.1, 0.2, 2, MAX_CALL_TIMES, MAX_CALL, FAST, 100_000, 200_000, seed=1
    )
    assert se < 0.05
    assert mean - 3.0 * se <= 13.934
    assert mean >= 13.902 * 0.99


def test_fresh_path_training_two_exercise_dates():
    # Same closed-form check for the paper-style training with fresh paths per step.
    exact = bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    times, payoff = np.array([0.0, 0.5, 0.75]), partial(put, k=100.0)

    def simulate(n_paths, seed):
        return simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, n_paths, seed)

    rule = fit_dos_fresh(simulate, times, payoff, 0.05, FAST)
    assert math.isnan(rule.in_sample[0])  # no fixed training set, no in-sample value
    mean, se = lower_bound(rule, simulate(400_000, stream(0, "evaluation")), times, payoff, 0.05)
    assert abs(mean - exact) < 3.0 * se
    grid = np.linspace(80.0, 100.0, 2001)[:, None]
    assert abs(grid[rule.should_stop(1, grid)].max() - 91.60) < 1.5


# Put with a large r * t: K = 100, r = 20 %, sigma = 30 %, exercise at t = 1 and t = 2.
# Closed form (thesis formula): price 4.8391, critical price S* = 94.68. The discount
# factor between the two cash flows that the network compares is e^{-0.2} = 0.82, so an
# exercise value that is not discounted to t = 0 moves the boundary by several units.
# (With r * t = 0.025 as in the thesis example the same error stays inside the tolerance.)
HIGH_RATE = dict(r=0.2, sigma=0.3, times=np.array([0.0, 1.0, 2.0]), payoff=partial(put, k=100.0))


def _check_high_rate_rule(rule, evaluation):
    r, times, payoff = HIGH_RATE["r"], HIGH_RATE["times"], HIGH_RATE["payoff"]
    exact = bermudan_2dates(100.0, 100.0, r, 0.3, 1.0, 2.0)
    s_star = critical_price_2dates(100.0, r, 0.3, 1.0, 2.0)
    assert exact == pytest.approx(4.8391, abs=1e-4) and s_star == pytest.approx(94.68, abs=5e-3)
    mean, se = lower_bound(rule, evaluation, times, payoff, r)
    assert abs(mean - exact) < 3.0 * se and se < 0.015
    grid = np.linspace(80.0, 100.0, 2001)[:, None]
    assert abs(grid[rule.should_stop(1, grid)].max() - s_star) < 1.0


def test_discounting_with_large_rate_fixed_training_set():
    model = (100.0, 0.2, 0.0, 0.3, np.eye(1), HIGH_RATE["times"])
    train = simulate_gbm(*model, 100_000, stream(4, "train"))
    rule = fit_dos(train, HIGH_RATE["times"], HIGH_RATE["payoff"], 0.2, dict(FAST, seed=4))
    _check_high_rate_rule(rule, simulate_gbm(*model, 400_000, stream(4, "evaluation")))


def test_discounting_with_large_rate_fresh_paths():
    model = (100.0, 0.2, 0.0, 0.3, np.eye(1), HIGH_RATE["times"])
    seeds = []

    def simulate(n_paths, seed):
        seeds.append(seed)
        return simulate_gbm(*model, n_paths, seed)

    rule = fit_dos_fresh(simulate, HIGH_RATE["times"], HIGH_RATE["payoff"], 0.2, dict(FAST, seed=4))
    _check_high_rate_rule(rule, simulate_gbm(*model, 400_000, stream(4, "evaluation")))
    # every training batch comes from its own "train" stream of the seed (role id 0)
    keys = [s.spawn_key for s in seeds]
    assert all(s.entropy == 4 and key[0] == 0 for s, key in zip(seeds, keys, strict=True))
    assert len(set(keys)) == len(keys) >= FAST["steps"]


# slow since 2026-11-24 (CI job time above 2 min): the in-sample pitfall is
# tested in CI for LSM (test_in_sample_estimate_is_not_a_lower_bound)
@pytest.mark.slow
def test_fixed_training_set_overfits_in_sample():
    # Few paths, many steps: the in-sample value exceeds the price (reference 13.902,
    # upper end of the Andersen-Broadie CI 13.934) while the out-of-sample value does not.
    rule, _, mean, se = _fit_and_evaluate(
        100.0, 0.05, 0.1, 0.2, 2, MAX_CALL_TIMES, MAX_CALL, FAST, 2_000, 200_000, seed=1
    )
    assert rule.in_sample[0] > 13.934 + 0.2
    assert mean + 3.0 * se < 13.902


# --------------------------------------------------------------------------- slow, local only

# Becker-Cheridito-Jentzen (2019), Table 1, p. 16: point estimate, L-hat, 95 % CI.
BCJ = {
    2: (13.899, 13.895, (13.880, 13.910)),
    5: (26.159, 26.156, (26.138, 26.174)),
    10: (38.337, 38.321, (38.300, 38.367)),
}


@pytest.mark.slow
@pytest.mark.parametrize("d", [2, 5, 10])
def test_max_call_paper_budget(d):
    # Paper budget (3000 + d steps of 8192 FRESH paths per exercise date); 3-8 minutes
    # per dimension on a laptop CPU. Measured values: docs/notes.md (M4).
    point, bcj_lower, (_, bcj_high) = BCJ[d]
    params = dict(s0=100.0, delta=0.1, sigma=0.2, corr=np.eye(d))

    def simulate(n_paths, seed):
        return simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(d), MAX_CALL_TIMES, n_paths, seed)

    rule = fit_dos_fresh(simulate, MAX_CALL_TIMES, MAX_CALL, 0.05, dict(seed=0))
    # five independent evaluation samples of 10^6 paths, pooled (a single sample of
    # 10^6 paths has se 0.02, the same size as the effects we want to see)
    estimates = [
        lower_bound(
            rule, simulate(1_000_000, stream(0, "evaluation", j)), MAX_CALL_TIMES, MAX_CALL, 0.05
        )
        for j in range(5)
    ]
    low = float(np.mean([mean for mean, _ in estimates]))
    low_se = math.sqrt(sum(se**2 for _, se in estimates)) / len(estimates)
    res = dual_estimate(rule, params, MAX_CALL_TIMES, MAX_CALL, 0.05, 1_000, 1_000, seed=0)
    up, up_se = upper_bound(low, low_se, res.gap, res.gap_se)
    ci_low, ci_high = confidence_interval(low, low_se, up, up_se)
    assert ci_low <= point <= ci_high  # our interval contains the literature point estimate
    assert low - 3.0 * low_se <= bcj_high  # valid lower bound
    assert low >= bcj_lower * (1.0 - 0.005)  # within 0.5 % of the paper's lower bound
    assert res.gap / low < 0.01


def test_decision_at_time_zero_is_fitted():
    # Two-date put, C_0 = 27.61 for s0 = 70 (stop, g_0 = 30) and 5.28 for s0 = 100
    # (continue), closed form. Paper, Remark 6: a constant decision from simulated paths.
    times, payoff = np.array([0.0, 0.5, 0.75]), partial(put, k=100.0)
    for s0, expected in ((70.0, True), (100.0, False)):
        model = (s0, 0.05, 0.0, 0.2, np.eye(1), times)
        exact = bermudan_2dates(s0, 100.0, 0.05, 0.2, 0.5, 0.75)
        seeds = []

        def simulate(n_paths, seed, model=model, seeds=seeds):
            seeds.append(seed.spawn_key)
            return simulate_gbm(*model, n_paths, seed)

        cfg = dict(FAST, steps=100)
        rules = [
            fit_dos(simulate_gbm(*model, 50_000, stream(0, "train")), times, payoff, 0.05, cfg),
            fit_dos_fresh(simulate, times, payoff, 0.05, cfg),
            fit_dos_joint(simulate, times, payoff, 0.05, cfg),
        ]
        assert all(key[0] == 0 for key in seeds)  # training streams only, never evaluation
        evaluation = simulate_gbm(*model, 100_000, stream(0, "evaluation"))
        for rule in rules:
            assert rule.stop_at_zero is expected
            estimate, estimate_se = rule.continuation_at_zero
            assert abs(estimate - exact) < 4.0 * estimate_se + 0.05  # estimate of C_0
            low, low_se = lower_bound(rule, evaluation, times, payoff, 0.05)
            assert ((low, low_se) == (30.0, 0.0)) if expected else (low_se > 0.0)


# --------------------------------------------------------------------------- variants


# slow since 2026-11-24 (CI job time above 2 min): non-default options; the default
# is tested in CI on the same two-date put
@pytest.mark.slow
def test_variants_two_exercise_dates():
    # The options tested as hypotheses (docs/notes.md, M4: extra batch normalisation,
    # constant learning rate, joint training on shared batches) must solve the two-date
    # put as well: price 5.2777, boundary 91.60 (thesis, p. 35).
    exact = bermudan_2dates(100.0, 100.0, 0.05, 0.2, 0.5, 0.75)
    times, payoff = np.array([0.0, 0.5, 0.75]), partial(put, k=100.0)
    model = (100.0, 0.05, 0.0, 0.2, np.eye(1), times)

    def simulate(n_paths, seed):
        return simulate_gbm(*model, n_paths, seed)

    evaluation = simulate(400_000, stream(0, "evaluation"))
    grid = np.linspace(80.0, 100.0, 2001)[:, None]
    rules = {
        "bn_io": fit_dos_fresh(simulate, times, payoff, 0.05, dict(FAST, batch_norm_io=True)),
        "lr": fit_dos_fresh(
            simulate, times, payoff, 0.05, dict(FAST, lr=0.001, lr_milestones=(), steps=1500)
        ),
        "joint": fit_dos_joint(simulate, times, payoff, 0.05, FAST),
    }
    assert sum(m.__class__.__name__ == "BatchNorm1d" for m in rules["bn_io"].nets[1].body) == 4
    for name, rule in rules.items():
        mean, se = lower_bound(rule, evaluation, times, payoff, 0.05)
        assert abs(mean - exact) < 3.0 * se, name
        assert abs(grid[rule.should_stop(1, grid)].max() - 91.60) < 1.5, name


def test_joint_training_uses_one_batch_per_step():
    times = MAX_CALL_TIMES[:5]
    seeds = []

    def simulate(n_paths, seed):
        seeds.append((n_paths, seed.spawn_key))
        return simulate_gbm(100.0, 0.05, 0.1, 0.2, np.eye(2), times, n_paths, seed)

    rule = fit_dos_joint(simulate, times, MAX_CALL, 0.05, dict(steps=20, batch_size=256))
    assert [net is not None for net in rule.nets] == [False, True, True, True, False]
    training = [key for n_paths, key in seeds if n_paths == 256]
    assert training == [(0, 0, step) for step in range(20)]  # 20 simulations for 3 networks
    assert not any(net.training for net in rule.nets if net is not None)


def test_network_initialisation_uses_the_init_stream():
    # With zero training steps the networks are exactly their initialisation. It must be
    # the one seeded by the "init" role of the seed, for every training mode, and must
    # not depend on the training paths or coincide with the "train" role.
    from bermudan.dos import _StopNet, _torch_seed

    times, d, seed = MAX_CALL_TIMES[:3], 2, 11
    model = (100.0, 0.05, 0.1, 0.2, np.eye(d), times)

    def simulate(n_paths, s):
        return simulate_gbm(*model, n_paths, s)

    def first_weights(role):
        torch.manual_seed(_torch_seed(seed, role))
        reference = _StopNet(d + 1, d + 40, 2, True)
        return [p.detach().clone() for p in reference.body.parameters()]

    cfg = dict(steps=0, batch_size=64, seed=seed)
    rules = {
        "fixed": fit_dos(simulate(256, stream(seed, "train")), times, MAX_CALL, 0.05, cfg),
        "other paths": fit_dos(simulate(256, stream(99, "train")), times, MAX_CALL, 0.05, cfg),
        "fresh": fit_dos_fresh(simulate, times, MAX_CALL, 0.05, cfg),
        "joint": fit_dos_joint(simulate, times, MAX_CALL, 0.05, cfg),
    }
    expected, wrong = first_weights("init"), first_weights("train")
    assert not torch.equal(expected[0], wrong[0])
    for name, rule in rules.items():
        # the network of the last date before maturity is created first
        actual = list(rule.nets[1].body.parameters())
        for a, e in zip(actual, expected, strict=True):
            assert torch.equal(a.detach(), e), name
    assert _torch_seed(seed, "init") == int(
        stream(seed, "init").generate_state(1, np.uint64)[0] >> np.uint64(1)
    )

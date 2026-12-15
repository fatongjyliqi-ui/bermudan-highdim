"""Simulation tests. Statistical tests use fixed seeds and a 3-standard-error tolerance."""

import math

import numpy as np
import pytest

from bermudan.closed_form import bs_call, max_call_2d
from bermudan.models import STREAM_ROLES, simulate_gbm, stream
from bermudan.payoffs import max_call

N_PATHS = 400_000


def _mean_se(x: np.ndarray) -> tuple[float, float]:
    return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))


def test_shape_and_initial_value():
    times = np.linspace(0.0, 3.0, 10)
    paths = simulate_gbm([90.0, 100.0, 110.0], 0.05, 0.1, 0.2, np.eye(3), times, 7, seed=0)
    assert paths.shape == (7, 10, 3)
    assert paths.dtype == np.float64
    np.testing.assert_array_equal(paths[:, 0, :], np.tile([90.0, 100.0, 110.0], (7, 1)))
    assert np.all(paths > 0.0)


def test_reproducible_and_seed_dependent():
    args = (100.0, 0.05, 0.1, 0.2, np.eye(2), np.array([0.0, 1.0, 2.0]), 5)
    np.testing.assert_array_equal(simulate_gbm(*args, seed=1), simulate_gbm(*args, seed=1))
    assert not np.array_equal(simulate_gbm(*args, seed=1), simulate_gbm(*args, seed=2))


def test_random_number_convention():
    """Pins the shared convention: one normal draw of shape (n_paths, n_steps, d), z @ L.T."""
    s0, r, delta = np.array([100.0, 90.0]), 0.05, np.array([0.1, 0.0])
    sigma = np.array([0.2, 0.3])
    corr = np.array([[1.0, 0.5], [0.5, 1.0]])
    times = np.array([0.0, 0.5, 2.0])
    n_paths, seed = 4, 123

    z = np.random.default_rng(seed).standard_normal((n_paths, 2, 2))
    # Explicit Cholesky factor of [[1, rho], [rho, 1]]: W1 = Z1, W2 = rho Z1 + sqrt(1-rho^2) Z2.
    w = np.stack([z[..., 0], 0.5 * z[..., 0] + math.sqrt(0.75) * z[..., 1]], axis=-1)
    log_s = np.log(s0) * np.ones((n_paths, 2))
    expected = np.empty((n_paths, 3, 2))
    expected[:, 0] = s0
    for n, dt in enumerate(np.diff(times)):
        log_s = log_s + (r - delta - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * w[:, n]
        expected[:, n + 1] = np.exp(log_s)

    paths = simulate_gbm(s0, r, delta, sigma, corr, times, n_paths, seed)
    np.testing.assert_allclose(paths, expected, rtol=1e-13)


@pytest.mark.parametrize(
    "bad_times", [[0.5, 1.0], [0.0, 1.0, 1.0], [0.0, 2.0, 1.0], [[0.0, 1.0]]]
)
def test_invalid_time_grid(bad_times):
    with pytest.raises(ValueError):
        simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), bad_times, 10, seed=0)


def test_invalid_correlation():
    with pytest.raises(ValueError):
        simulate_gbm(100.0, 0.05, 0.0, 0.2, [[1.0, 0.5], [0.4, 1.0]], [0.0, 1.0], 10, seed=0)
    with pytest.raises(np.linalg.LinAlgError):
        simulate_gbm(100.0, 0.05, 0.0, 0.2, [[1.0, 1.0], [1.0, 1.0]], [0.0, 1.0], 10, seed=0)


def test_martingale_property():
    """e^{-(r - delta) t} S_t has mean s0 at every grid point, for every asset."""
    s0, r = np.array([90.0, 100.0, 110.0]), 0.05
    delta, sigma = np.array([0.1, 0.0, 0.03]), np.array([0.2, 0.3, 0.1])
    corr = np.array([[1.0, 0.3, -0.2], [0.3, 1.0, 0.5], [-0.2, 0.5, 1.0]])
    times = np.array([0.0, 0.25, 1.0, 3.0])
    paths = simulate_gbm(s0, r, delta, sigma, corr, times, N_PATHS, seed=11)
    for n in range(1, times.size):
        for i in range(3):
            mean, se = _mean_se(math.exp(-(r - delta[i]) * times[n]) * paths[:, n, i])
            assert abs(mean - s0[i]) < 3.0 * se


def test_log_return_moments_and_correlation():
    sigma = np.array([0.2, 0.3])
    corr = np.array([[1.0, -0.4], [-0.4, 1.0]])
    times = np.array([0.0, 0.5, 2.0])
    paths = simulate_gbm(100.0, 0.05, 0.1, sigma, corr, times, N_PATHS, seed=5)
    log_ret = np.log(paths[:, 2, :] / paths[:, 1, :])  # increment over dt = 1.5
    dt = 1.5
    np.testing.assert_allclose(log_ret.var(axis=0, ddof=1), sigma**2 * dt, rtol=0.01)
    # relative se of a sample variance is sqrt(2 / n) = 0.0022; se of the mean <= 0.3 sqrt(dt / n)
    mean_ref = (0.05 - 0.1 - 0.5 * sigma**2) * dt
    mean_tol = 3 * 0.3 * math.sqrt(dt / N_PATHS)
    np.testing.assert_allclose(log_ret.mean(axis=0), mean_ref, atol=mean_tol)
    # se of a sample correlation is about (1 - rho^2) / sqrt(n) = 0.0013
    assert abs(np.corrcoef(log_ret.T)[0, 1] - (-0.4)) < 3 * 0.84 / math.sqrt(N_PATHS)
    # increments over disjoint intervals are independent
    first = np.log(paths[:, 1, 0] / paths[:, 0, 0])
    assert abs(np.corrcoef(first, log_ret[:, 0])[0, 1]) < 3 / math.sqrt(N_PATHS)


def test_european_call_matches_black_scholes():
    s0, k, r, delta, sigma, t = 100.0, 100.0, 0.05, 0.1, 0.2, 3.0
    paths = simulate_gbm(s0, r, delta, sigma, np.eye(1), [0.0, 1.0, t], N_PATHS, seed=21)
    mean, se = _mean_se(math.exp(-r * t) * max_call(paths[:, -1, :], k))
    assert abs(mean - bs_call(s0, k, r, sigma, t, delta)) < 3.0 * se
    assert se < 0.05  # the test has power: a 1 % pricing error would be about 3 se


@pytest.mark.parametrize(
    "s0,sigma,rho,delta,t,seed",
    [
        ([100.0, 100.0], [0.2, 0.2], 0.0, [0.1, 0.1], 3.0, 31),  # benchmark set-up, European
        ([90.0, 110.0], [0.2, 0.3], 0.5, [0.1, 0.0], 1.0, 32),
    ],
)
def test_european_max_call_matches_stulz(s0, sigma, rho, delta, t, seed):
    k, r = 100.0, 0.05
    corr = np.array([[1.0, rho], [rho, 1.0]])
    paths = simulate_gbm(s0, r, delta, sigma, corr, [0.0, t], N_PATHS, seed)
    mean, se = _mean_se(math.exp(-r * t) * max_call(paths[:, -1, :], k))
    ref = max_call_2d(s0[0], s0[1], k, r, sigma[0], sigma[1], rho, t, delta[0], delta[1])
    assert abs(mean - ref) < 3.0 * se
    assert se < 0.05


def test_asymmetric_volatilities_match_stulz():
    # Volatilities of the asymmetric benchmark for d = 2 (Becker et al. 2019, p. 15):
    # sigma = (0.08, 0.40). European max-call, closed form (Stulz/Johnson) 16.7716; a
    # simulator that used sigma[0] for both assets would give 1.5175, sigma[1]: 30.2084.
    k, r, t = 100.0, 0.05, 3.0
    sigma = np.array([0.08, 0.40])
    ref = max_call_2d(100.0, 100.0, k, r, 0.08, 0.40, 0.0, t, 0.1, 0.1)
    assert ref == pytest.approx(16.7716, abs=1e-4)
    assert max_call_2d(100.0, 100.0, k, r, 0.08, 0.08, 0.0, t, 0.1, 0.1) == pytest.approx(
        1.5175, abs=1e-4
    )
    paths = simulate_gbm(100.0, r, 0.1, sigma, np.eye(2), [0.0, t], N_PATHS, stream(41, "train"))
    mean, se = _mean_se(math.exp(-r * t) * max_call(paths[:, -1, :], k))
    assert abs(mean - ref) < 3.0 * se and se < 0.07
    # each asset has ITS volatility (the price above is symmetric in the two assets)
    log_ret = np.log(paths[:, 1, :] / 100.0)
    np.testing.assert_allclose(log_ret.std(axis=0, ddof=1), sigma * math.sqrt(t), rtol=0.01)
    np.testing.assert_allclose(log_ret.mean(axis=0), (r - 0.1 - 0.5 * sigma**2) * t, atol=0.005)
    with pytest.raises(ValueError):
        simulate_gbm(100.0, r, 0.1, [0.08, 0.24, 0.40], np.eye(2), [0.0, t], 10, 1)


# --------------------------------------------------------------------------- random streams


def test_stream_roles_are_fixed():
    # Role ids are positions in this tuple; reordering would silently change every result.
    assert STREAM_ROLES == ("train", "evaluation", "outer", "inner", "init", "validation")
    assert stream(7, "validation", 2).spawn_key == (5, 2)  # added in v0.2, ids 0-4 unchanged
    s = stream(7, "outer", 3, 4)
    assert s.entropy == 7 and s.spawn_key == (2, 3, 4)
    for bad in (-1, 1.5, True, "7"):
        with pytest.raises(ValueError):
            stream(bad, "train")
    with pytest.raises(ValueError):
        stream(1, "testing")
    with pytest.raises(ValueError):
        stream(1, "train", -1)


def test_streams_do_not_collide():
    # Every (seed, role, index) and the plain stream default_rng(seed) must give a
    # different generator state. The keys below include the collisions that hand-made
    # schemes produce: seed + 1000 vs. another seed, [seed, 1] vs. role ids, an index
    # equal to a role id, and a role without index vs. index 0.
    keys = [(seed, ()) for seed in range(60)]
    keys += [(1000 + seed, ()) for seed in range(5)] + [(2000 + seed, ()) for seed in range(5)]
    for seed in list(range(60)) + [1000, 1001, 2000, 2**31, 2**63]:
        for role in STREAM_ROLES:
            keys.append((seed, (role,)))
            keys += [(seed, (role, j)) for j in range(6)]
            keys += [(seed, (role, n, step)) for n in range(1, 4) for step in (0, 1, 3000)]

    def sequence(seed, key):
        return stream(seed, *key) if key else np.random.SeedSequence(seed)

    states = {tuple(sequence(seed, key).generate_state(4, np.uint64)) for seed, key in keys}
    assert len(states) == len(keys) > 5000  # 256-bit states, pairwise distinct
    first = {
        np.random.default_rng(sequence(seed, key)).standard_normal(2).tobytes()
        for seed, key in keys
    }
    assert len(first) == len(keys)  # and so are the first normals drawn from them
    # the constructions the roles replace are different streams, not aliases
    plain = np.random.default_rng(5).standard_normal(4)
    for role in STREAM_ROLES:
        assert not np.array_equal(np.random.default_rng(stream(5, role)).standard_normal(4), plain)


def test_same_seed_gives_independent_paths_per_role():
    # Training, evaluation and outer paths of ONE user seed: no shared path, no
    # correlation of the driving normals beyond sampling noise (|rho| < 4 / sqrt(n)).
    times, n = np.array([0.0, 1.0]), 100_000
    logs = {
        role: np.log(simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, n, stream(3, role)))
        for role in ("train", "evaluation", "outer")
    }
    logs["plain"] = np.log(simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, n, 3))
    names = sorted(logs)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            x, y = logs[a][:, 1, 0], logs[b][:, 1, 0]
            assert not np.intersect1d(x, y).size  # not a single common path
            assert abs(np.corrcoef(x, y)[0, 1]) < 4.0 / math.sqrt(n)
            # a shifted copy (prefix reuse) would show up as correlation at some lag
            assert abs(np.corrcoef(x[1:], y[:-1])[0, 1]) < 4.0 / math.sqrt(n)
    # an int and the SeedSequence of the same int are the same stream (shared convention)
    again = simulate_gbm(100.0, 0.05, 0.0, 0.2, np.eye(1), times, 5, np.random.SeedSequence(3))
    np.testing.assert_array_equal(np.log(again), logs["plain"][:5])

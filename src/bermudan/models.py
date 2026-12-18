"""Exact simulation of a multi-dimensional Black-Scholes model.

Risk-neutral dynamics, i = 1, ..., d:

    S^i_t = s0_i * exp((r - delta_i - sigma_i^2 / 2) t + sigma_i W^i_t),

with Brownian motions W^i of constant instantaneous correlation corr[i, j].

Random-number convention (part of the interface in docs/interface.md):

1. ``rng = numpy.random.default_rng(seed)``
2. ``z = rng.standard_normal((n_paths, n_steps, d))`` in ONE call
3. ``w = z @ L.T`` with ``L = numpy.linalg.cholesky(corr)`` (lower triangular),
   i.e. the Cholesky factor acts on the last (asset) axis
4. log-increments ``(r - delta - sigma^2/2) dt_n + sigma sqrt(dt_n) w``,
   cumulative sum along the time axis, then ``s0 * exp(.)``

The stepping is exact in distribution: there is no time-discretization error.

Random streams
--------------
``seed`` may be an int or a ``numpy.random.SeedSequence``. A pricing run needs five
mutually independent sources of randomness: training paths, evaluation paths (lower
bound), outer paths and inner paths (dual), and the network initialization of DOS.
Deriving them by hand ("seed + 1000") works only as long as nobody passes the same
integer twice. A sixth source, validation paths,
is needed when several fitted rules compete: the choice between them is a training
decision and must not use the evaluation paths. ``stream(seed, role, *index)``
derives them from ONE user seed with fixed roles:

    stream(seed, role, *index) = SeedSequence(entropy=seed, spawn_key=(ROLE_ID, *index))

This is the construction behind ``SeedSequence.spawn``: different spawn keys give
different, statistically independent streams, and none of them equals the plain stream
``default_rng(seed)`` (spawn key ``()``). ``dual`` and ``dos`` use it internally, so
passing the same integer to training, evaluation and the dual never reuses paths.
"""

from __future__ import annotations

import numpy as np

__all__ = ["STREAM_ROLES", "simulate_gbm", "stream"]

#: Fixed roles of the random streams of one run. The position is the role id; never
#: reorder or remove entries (that would silently change every result), only append.
STREAM_ROLES = ("train", "evaluation", "outer", "inner", "init", "validation")


def stream(seed: int, role: str, *index: int) -> np.random.SeedSequence:
    """Seed sequence for ``role`` derived from the user seed; see the module docstring.

    ``role`` is one of ``STREAM_ROLES``: "train" (training paths or mini-batches),
    "evaluation" (lower-bound paths), "outer" and "inner" (dual), "init" (network
    initialization), "validation" (paths used to CHOOSE between fitted rules or
    configurations; a value on these paths is biased high for the chosen rule and must
    never be reported as a lower bound). ``index`` distinguishes several streams of one role, e.g.
    ``stream(seed, "evaluation", j)`` for the j-th evaluation sample or
    ``stream(seed, "train", n, step)`` for one training batch.
    """
    if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    if role not in STREAM_ROLES:
        raise ValueError(f"unknown role {role!r}; expected one of {STREAM_ROLES}")
    if any(isinstance(i, bool) or not isinstance(i, (int, np.integer)) or i < 0 for i in index):
        raise ValueError("stream indices must be non-negative integers")
    key = (STREAM_ROLES.index(role), *(int(i) for i in index))
    return np.random.SeedSequence(entropy=int(seed), spawn_key=key)


def _as_vector(x, d: int, name: str) -> np.ndarray:
    arr = np.asarray(x, dtype=float)
    if arr.ndim == 0:
        return np.full(d, float(arr))
    if arr.shape != (d,):
        raise ValueError(f"{name} must be a scalar or have shape ({d},), got {arr.shape}")
    return arr


def simulate_gbm(s0, r, delta, sigma, corr, times, n_paths, seed) -> np.ndarray:
    """Simulate correlated geometric Brownian motions on a given time grid.

    Parameters
    ----------
    s0, delta, sigma : float or array of shape (d,)
        Initial values, dividend yields, volatilities. A vector gives each asset its
        own value (asymmetric models); a scalar is used for all d assets.
    r : float
        Risk-free rate (continuously compounded).
    corr : array of shape (d, d)
        Correlation matrix of the driving Brownian motions. It defines d.
        Must be symmetric positive definite with unit diagonal.
    times : array of shape (n_steps + 1,)
        Strictly increasing time grid with ``times[0] == 0``.
    n_paths : int
    seed : int or numpy.random.SeedSequence
        Passed to ``numpy.random.default_rng``. Use ``stream(seed, role)`` to keep
        training, evaluation and dual paths apart.

    Returns
    -------
    ndarray of shape (n_paths, len(times), d), float64, with ``out[:, 0, :] == s0``.
    """
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or times.size == 0:
        raise ValueError("times must be a non-empty 1-d array")
    if times[0] != 0.0:
        raise ValueError("times[0] must be 0")
    dt = np.diff(times)
    if np.any(dt <= 0.0):
        raise ValueError("times must be strictly increasing")

    corr = np.atleast_2d(np.asarray(corr, dtype=float))
    if corr.ndim != 2 or corr.shape[0] != corr.shape[1]:
        raise ValueError("corr must be a square matrix")
    d = corr.shape[0]
    if not np.allclose(corr, corr.T, atol=1e-12) or not np.allclose(np.diag(corr), 1.0):
        raise ValueError("corr must be symmetric with unit diagonal")

    s0 = _as_vector(s0, d, "s0")
    delta = _as_vector(delta, d, "delta")
    sigma = _as_vector(sigma, d, "sigma")
    if np.any(s0 <= 0.0) or np.any(sigma < 0.0):
        raise ValueError("s0 must be positive and sigma non-negative")
    if n_paths <= 0:
        raise ValueError("n_paths must be positive")

    n_steps = dt.size
    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n_paths, n_steps, d))
    chol = np.linalg.cholesky(corr)  # raises LinAlgError if corr is not positive definite
    w = z @ chol.T

    drift = (r - delta - 0.5 * sigma**2)[None, None, :] * dt[None, :, None]
    diffusion = sigma[None, None, :] * np.sqrt(dt)[None, :, None] * w
    log_paths = np.cumsum(drift + diffusion, axis=1)

    paths = np.empty((n_paths, n_steps + 1, d))
    paths[:, 0, :] = s0
    paths[:, 1:, :] = s0 * np.exp(log_paths)
    return paths

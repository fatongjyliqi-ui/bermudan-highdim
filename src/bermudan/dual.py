"""Dual upper bounds by nested simulation (Andersen-Broadie 2004).

Conventions (grid, exercise index, discounting to t = 0): see ``evaluate.py``.
Derivations (martingale of the rule, G >= 0, exercise at t = 0, pooled C_0, inner
bias): see ``docs/notes.md``, M3.

Notation, all values discounted to t = 0, exercise indices n = 0..N (the decision
of the rule at n = 0 is a constant fixed at fitting time, ``rule.should_stop(0, s0)``):

    g_n   exercise value at index n
    L_n   value of following the stopping rule from index n onwards
          (L_n = g_n where the rule stops at n, L_N = g_N)
    C_n   E_n[L_{n+1}], n = 0..N-1, the value of continuing and following the rule

Martingale of the rule:  M_0 = 0,  M_n = M_{n-1} + L_n - C_{n-1}  (n = 1..N).

Duality (Rogers 2002; Haugh-Kogan 2004), with t = 0 an exercise date:

    V_0 <= U = E[ max_{0 <= n <= N} (g_n - M_n) ] = E[ max(g_0, max_{n >= 1} (g_n - M_n)) ].

With G = max_{n >= 1} (g_n - C_0 - M_n) >= 0, the per-path gap is
max(g_0 - C_0, G) if the rule continues at 0 and max(0, C_0 + G - g_0) if it stops;
both are >= 0 on every path. The dual takes NO decision at t = 0; it reads it from the
rule. C_0 is estimated ONCE, by the mean c0 over all n_outer x n_inner inner paths
started at t = 0.

This module returns Delta only. The upper bound U = L + Delta is formed in
``evaluate.upper_bound`` from the lower bound L of the same rule.

Randomness: outer paths come from ``simulate_gbm(..., stream(seed, "outer"))``, all
inner paths from ``numpy.random.default_rng(stream(seed, "inner"))`` (see
``models.stream``), so the dual never reuses training or evaluation paths.

Order of the inner draws (convention in docs/interface.md, needed for a reproducible gap):

1. ``block = max(1, MAX_STATES // n_inner)`` outer paths per block.
2. Loop over n = 0, ..., N - 1 (outermost), then over the blocks of consecutive outer
   paths in their order.
3. Within a block the inner states are ``numpy.repeat(states, n_inner, axis=0)``: the
   inner paths of outer path i occupy the contiguous rows i * n_inner, ..., and all
   start at the outer state at index n.
4. For m = n + 1, ..., N: ONE call ``rng.standard_normal((alive, d))``, where ``alive``
   is the number of inner paths of the block that have not stopped yet, in increasing
   row order; step ``x * exp(drift_m + vol_m * (z @ L.T))`` with L the lower Cholesky
   factor; then ask the rule at m (at m = N all stop) and drop the stopped rows before
   the next draw. The loop ends early when no row is alive (no further draw).

For n_outer * n_inner <= MAX_STATES there is a single block and the block size is
irrelevant; above it the result depends on MAX_STATES.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from bermudan.evaluate import Payoff, StoppingRule
from bermudan.models import _as_vector, simulate_gbm, stream

__all__ = [
    "MAX_STATES",
    "DualResult",
    "dual_estimate",
    "duality_gap",
    "confidence_interval",
    "InnerBiasFit",
    "fit_inner_bias",
    "inner_bias_from_paths",
]

#: Maximal number of inner states simulated in one block. Part of the random-number
#: convention (see "Order of the inner draws" above).
MAX_STATES = 2_000_000


@dataclass(frozen=True)
class DualResult:
    """Result of the nested simulation."""

    #: duality gap estimate U - max(g_0, C_0); every path contributes a value >= 0
    gap: float
    gap_se: float
    #: mean of the inner estimates of C_0, WITHOUT the comparison with g_0; a
    #: diagnostic only, not a lower bound
    lower_inner: float
    lower_inner_se: float
    #: per-path gap values, shape (n_outer,)
    path_gaps: np.ndarray
    #: inner estimates of C_n, shape (n_outer, N), column n = 0..N-1 (diagnostic)
    continuation: np.ndarray
    #: g_0 = payoff(s0) and the rule's decision at t = 0, ``rule.should_stop(0, s0)``
    exercise_value_0: float = 0.0
    stop_at_zero: bool = False


def dual_estimate(
    rule: StoppingRule,
    model_params: dict,
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    n_outer: int,
    n_inner: int,
    seed: int,
    max_states: int = MAX_STATES,
) -> DualResult:
    """Andersen-Broadie nested simulation for the stopping rule ``rule``.

    ``model_params`` is a dict with keys ``s0``, ``delta``, ``sigma``, ``corr``
    (as in ``simulate_gbm``). ``max_states`` bounds the number of inner states
    held in memory at once. For n_outer * n_inner > max_states it changes the order of
    the inner draws and hence the numbers; any value >= n_outer * n_inner gives bitwise
    the same result.

    Raises ValueError if ``rule.n_steps`` is missing or differs from ``len(times) - 1``.
    """
    times = np.asarray(times, dtype=float)
    n_steps = getattr(rule, "n_steps", None)

    # Validate input
    if times.ndim != 1 or n_steps != times.size - 1:
        raise ValueError(
            f"rule.n_steps = {n_steps} does not match the grid: len(times) - 1 = "
            f"{times.size - 1}"
        )

    corr = np.atleast_2d(np.asarray(model_params["corr"], dtype=float))
    d = corr.shape[0]
    s0 = model_params["s0"]
    delta = _as_vector(model_params["delta"], d, "delta")
    sigma = _as_vector(model_params["sigma"], d, "sigma")

    if n_outer < 2 or n_inner < 1:
        raise ValueError("need n_outer >= 2 and n_inner >= 1")

    # Outer paths and the inner random stream
    outer = simulate_gbm(s0, r, delta, sigma, corr, times, n_outer, stream(seed, "outer"))
    rng = np.random.default_rng(stream(seed, "inner"))

    # Exact log-normal step per interval, shapes (N, d)
    N = times.size - 1
    dt = np.diff(times)
    discount = np.exp(-r * times)
    cholesky_t = np.linalg.cholesky(corr).T
    drift = (r - delta - 0.5 * sigma**2)[None, :] * dt[:, None]
    vol = sigma[None, :] * np.sqrt(dt)[:, None]

    def continuation(n: int, states: np.ndarray) -> np.ndarray:
        """Inner estimate of C_n = E_n[L_{n+1}] for each row of ``states``."""
        num_states = states.shape[0]

        # Inner paths of state i are the rows i * n_inner, ..., (i + 1) * n_inner - 1
        inner_states = np.repeat(states, n_inner, axis=0)
        cashflows = np.zeros(num_states * n_inner)
        alive = np.arange(num_states * n_inner)

        for m in range(n + 1, N + 1):

            # One step for the rows that have not stopped yet
            z = rng.standard_normal((alive.size, d))
            inner_states = inner_states * np.exp(drift[m - 1] + vol[m - 1] * (z @ cholesky_t))

            if m == N:
                stop = np.ones(alive.size, dtype=bool)
            else:
                stop = np.asarray(rule.should_stop(m, inner_states), dtype=bool)

            cashflows[alive[stop]] = discount[m] * payoff(inner_states[stop])
            alive, inner_states = alive[~stop], inner_states[~stop]

            if alive.size == 0:
                break

        return cashflows.reshape(num_states, n_inner).mean(axis=1)

    # Inner estimates of C_n, block by block
    block_size = max(1, max_states // n_inner)
    continuation_values = np.empty((n_outer, N))  # column n = C_n, n = 0..N-1

    for n in range(N):

        for start in range(0, n_outer, block_size):
            continuation_values[start : start + block_size, n] = continuation(
                n, outer[start : start + block_size, n, :]
            )

    # Exercise values g_n and rule values L_n, column n - 1 for n = 1..N
    exercise_values = np.stack(
        [discount[n] * payoff(outer[:, n, :]) for n in range(1, N + 1)], axis=1
    )
    rule_values = exercise_values.copy()  # L_n = g_n where the rule stops (always at N)

    for n in range(1, N):
        stop = np.asarray(rule.should_stop(n, outer[:, n, :]), dtype=bool)
        rule_values[~stop, n - 1] = continuation_values[~stop, n]

    # Martingale M_n = sum_{j <= n} (L_j - C_{j-1}), n = 1..N
    martingale = np.cumsum(rule_values - continuation_values, axis=1)

    # G = max_{n >= 1} (g_n - C_0 - M_n); the per-path estimate of C_0 cancels exactly
    later_gaps = np.max(exercise_values - continuation_values[:, [0]] - martingale, axis=1)

    # Exercise at t = 0: pooled estimate of C_0, decision read from the rule
    g0 = float(np.asarray(payoff(outer[:1, 0, :]))[0])
    c0 = float(continuation_values[:, 0].mean())
    stop_at_zero = bool(np.asarray(rule.should_stop(0, outer[:1, 0, :]))[0])

    if stop_at_zero:
        path_gaps = np.maximum(0.0, c0 + later_gaps - g0)
    else:
        path_gaps = np.maximum(g0 - c0, later_gaps)

    def mean_se(x: np.ndarray) -> tuple[float, float]:
        return float(x.mean()), float(x.std(ddof=1) / math.sqrt(x.size))

    gap, gap_se = mean_se(path_gaps)
    lower_inner, lower_inner_se = mean_se(continuation_values[:, 0])

    return DualResult(
        gap,
        gap_se,
        lower_inner,
        lower_inner_se,
        path_gaps,
        continuation_values,
        g0,
        stop_at_zero,
    )


def duality_gap(
    rule: StoppingRule,
    model_params: dict,
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    n_outer: int,
    n_inner: int,
    seed: int,
) -> tuple[float, float]:
    """Duality gap Delta of ``rule``: (mean, standard error over the outer paths).

    Combine it with the lower bound of the same rule in ``evaluate.upper_bound``.
    """
    result = dual_estimate(rule, model_params, times, payoff, r, n_outer, n_inner, seed)
    return result.gap, result.gap_se


def confidence_interval(
    lower: float, lower_se: float, upper: float, upper_se: float, z: float = 1.959964
) -> tuple[float, float]:
    """Conservative interval [L - z se_L, U + z se_U] (Andersen-Broadie 2004, eq. (16))."""
    return lower - z * lower_se, upper + z * upper_se


@dataclass(frozen=True)
class InnerBiasFit:
    """Fit of gap(n) = delta + c / n over several numbers n of inner paths."""

    #: extrapolated gap for n -> infinity, and the coefficient of 1/n
    delta: float
    c: float
    #: covariance matrix of (delta, c), shape (2, 2)
    cov: np.ndarray
    #: generalized residual sum of squares; chi-square with len(n) - 2 degrees of freedom
    #: if the 1/n form holds (0 for two points)
    chi2: float

    def bias(self, n: float) -> float:
        """Estimated inner-simulation bias c / n of the gap at ``n`` inner paths."""
        return self.c / n


def fit_inner_bias(n_inner, gaps, cov) -> InnerBiasFit:
    """Generalized least squares for gap(n) = delta + c / n.

    ``gaps`` are estimated gaps at the numbers of inner paths ``n_inner`` (at least two
    distinct values), ``cov`` their covariance matrix. With X = [1, 1/n] and
    W = cov^-1: (delta, c) = (X'WX)^-1 X'W gaps, covariance (X'WX)^-1, chi2 = r'Wr with
    the residuals r.
    """
    n = np.asarray(n_inner, dtype=float)
    mean_gaps = np.asarray(gaps, dtype=float)
    cov = np.atleast_2d(np.asarray(cov, dtype=float))

    # Validate input
    if n.ndim != 1 or mean_gaps.shape != n.shape or cov.shape != (n.size, n.size):
        raise ValueError("need n_inner and gaps of shape (k,) and cov of shape (k, k)")

    if np.unique(n).size < 2 or np.any(n <= 0):
        raise ValueError("need at least two distinct positive values of n_inner")

    # Generalized least squares
    X = np.column_stack([np.ones_like(n), 1.0 / n])
    W = np.linalg.inv(cov)
    information = X.T @ W @ X
    beta_cov = np.linalg.inv(information)
    beta = beta_cov @ (X.T @ W @ mean_gaps)

    residuals = mean_gaps - X @ beta

    return InnerBiasFit(
        float(beta[0]),
        float(beta[1]),
        beta_cov,
        float(residuals @ W @ residuals),
    )


def inner_bias_from_paths(n_inner, path_gaps) -> InnerBiasFit:
    """``fit_inner_bias`` from per-path gaps on the SAME outer paths.

    ``path_gaps[i]`` is ``DualResult.path_gaps`` for ``n_inner[i]``, all with the same
    seed and hence the same outer paths, shape (n_outer,). ``cov`` is the sample
    covariance of the per-path gaps divided by n_outer.
    """
    gaps_by_n = np.asarray(path_gaps, dtype=float)

    if gaps_by_n.ndim != 2 or gaps_by_n.shape[0] != len(n_inner) or gaps_by_n.shape[1] < 2:
        raise ValueError("need path_gaps of shape (len(n_inner), n_outer) with n_outer >= 2")

    cov = np.cov(gaps_by_n) / gaps_by_n.shape[1]

    return fit_inner_bias(n_inner, gaps_by_n.mean(axis=1), cov)

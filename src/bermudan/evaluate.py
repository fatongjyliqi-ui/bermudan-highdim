"""Stopping rules and their Monte Carlo evaluation (lower bounds).

Conventions used everywhere in this package
-------------------------------------------
Time grid
    ``times`` has shape (N + 1,) with ``times[0] == 0``; ``paths`` has shape
    (m, N + 1, d). The exercise dates are ``times[0], ..., times[N]``:
    **t = 0 is an exercise date**, as in Andersen-Broadie (2004) and
    Becker-Cheridito-Jentzen (2019). All paths must start in the same state s0.

Exercise index
    ``n`` in ``StoppingRule.should_stop(n, s)`` refers to ``times[n]``,
    n = 0, ..., N. At n = N every rule stops. The initial state is deterministic,
    so the decision at n = 0 is a constant: ``should_stop(0, s0)`` is fixed WHEN
    THE RULE IS FITTED, from training data only (stop iff g_0 = payoff(s0) is at
    least the estimated value C_0 of following the rule from n = 1; Becker et
    al., Remark 6). Evaluation never re-decides: the lower bound is g_0 if the
    rule stops at 0 and the sample mean of its cash flows otherwise. There is no
    ``max(g_0, L)`` on evaluation paths; that estimator is biased high when
    g_0 is close to L. The dual uses the same decision (see ``dual.py``).

    For a contract WITHOUT exercise at t = 0 (Glasserman's grid, the two-date
    formula of the thesis) the results agree as long as g_0 does not exceed the
    continuation value; for a deep in-the-money option they do not.

Discounting
    Payoff functions return UNDISCOUNTED exercise values. All cash flows handled
    here and in ``lsm.py`` / ``dual.py`` are discounted to t = 0:
    ``g_n = exp(-r * times[n]) * payoff(S_n)``. Reported values are time-0 prices.

Bias
    For a rule that is independent of the evaluation paths, the sample mean of
    the cash flows is an unbiased estimate of the value of a sub-optimal
    stopping time and hence biased LOW for the option price. This is only true
    out-of-sample: the caller must pass paths that were not used to fit the rule.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

__all__ = [
    "StoppingRule",
    "exercise_cashflows",
    "initial_exercise_value",
    "lower_bound",
    "stops_at_zero",
    "upper_bound",
]

Payoff = Callable[[np.ndarray], np.ndarray]


class StoppingRule(ABC):
    """A Markovian stopping rule: stop at the first exercise index with ``should_stop`` True."""

    #: number of time steps N; the last exercise index
    n_steps: int

    @abstractmethod
    def should_stop(self, n: int, s: np.ndarray) -> np.ndarray:
        """Decision at exercise index ``n`` = 0..N for states ``s`` of shape (m, d).

        Returns a bool array of shape (m,). Must return all True for n = N. For n = 0
        it returns the constant decision fixed at fitting time (the same value in every
        entry); it is only ever asked for the initial state.
        """


def exercise_cashflows(
    rule: StoppingRule,
    paths: np.ndarray,
    times: np.ndarray,
    payoff: Payoff,
    r: float,
    start: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Follow ``rule`` from exercise index ``start`` (0..N) onwards along each path.

    With ``start = 0`` the rule's decision at t = 0 is applied: if it stops there, every
    path receives g_0 and ``tau`` is 0. Use ``start = 1`` for the value of continuing.

    Returns ``(cashflows, tau)``: the cash flow of each path discounted to t = 0,
    shape (m,), and the exercise index at which it was received, shape (m,).
    Exercise is enforced at the last index N regardless of the rule.
    """
    paths = np.asarray(paths, dtype=float)
    times = np.asarray(times, dtype=float)
    _check_grid(paths, times)
    n_last = times.size - 1
    if not 0 <= start <= n_last:
        raise ValueError(f"start must lie in 0..{n_last}")

    m = paths.shape[0]
    cashflows = np.zeros(m)
    tau = np.full(m, n_last, dtype=np.int64)
    alive = np.arange(m)
    for n in range(start, n_last + 1):
        states = paths[alive, n, :]
        if n == n_last:
            stop = np.ones(alive.size, dtype=bool)
        else:
            stop = np.asarray(rule.should_stop(n, states), dtype=bool)
        stopped = alive[stop]
        cashflows[stopped] = math.exp(-r * times[n]) * payoff(states[stop])
        tau[stopped] = n
        alive = alive[~stop]
        if alive.size == 0:
            break
    return cashflows, tau


def lower_bound(
    rule: StoppingRule, paths: np.ndarray, times: np.ndarray, payoff: Payoff, r: float
) -> tuple[float, float]:
    """Monte Carlo value of ``rule``, a lower bound for the price: (value, standard error).

    If the rule stops at t = 0 the value is g_0 = payoff(s0) exactly and the standard
    error is 0. Otherwise it is the sample mean of the time-0 cash flows of the rule
    followed from n = 1. In both cases the estimator is unbiased for the value of the
    rule, hence biased low for the price, provided ``paths`` are independent of the
    paths used to fit ``rule`` (including its decision at t = 0).
    """
    paths = np.asarray(paths, dtype=float)
    if paths.ndim == 3 and paths.shape[0] < 2:
        raise ValueError("need at least two paths for a standard error")
    if stops_at_zero(rule, paths):
        return initial_exercise_value(paths, payoff), 0.0
    cashflows, _ = exercise_cashflows(rule, paths, times, payoff, r, start=1)
    m = cashflows.size
    return float(cashflows.mean()), float(cashflows.std(ddof=1) / math.sqrt(m))


def stops_at_zero(rule: StoppingRule, paths: np.ndarray) -> bool:
    """The rule's constant decision at t = 0, asked for the common initial state."""
    start = np.asarray(paths)[:, 0, :]
    if not np.all(start == start[0]):
        raise ValueError("all paths must start in the same state s0")
    return bool(np.asarray(rule.should_stop(0, start[:1]))[0])


def initial_exercise_value(paths: np.ndarray, payoff: Payoff) -> float:
    """g_0 = payoff(s0), the value of exercising at t = 0 (no discounting at t = 0)."""
    start = np.asarray(paths)[:, 0, :]
    if not np.all(start == start[0]):
        raise ValueError("all paths must start in the same state s0")
    return float(np.asarray(payoff(start[:1]))[0])


def upper_bound(lower: float, lower_se: float, gap: float, gap_se: float) -> tuple[float, float]:
    """Upper bound U = L + Delta and its standard error sqrt(se_L^2 + se_Delta^2).

    ``lower, lower_se`` come from ``lower_bound`` and ``gap, gap_se`` from
    ``dual.duality_gap`` FOR THE SAME RULE. Since Delta >= 0 on every outer path,
    U >= L holds for every seed, not only in expectation.

    The standard error assumes that the evaluation paths behind ``lower`` and the
    nested simulation behind ``gap`` are independent. It measures Monte Carlo noise
    only; the upward bias of ``gap`` from the inner simulation is not part of it.
    """
    if gap < -1e-9:  # rounding can give -1e-15 when the gap is exactly zero
        raise ValueError("the duality gap is non-negative by construction; got a negative value")
    if lower_se < 0.0 or gap_se < 0.0:
        raise ValueError("standard errors must be non-negative")
    return lower + gap, math.hypot(lower_se, gap_se)


def _check_grid(paths: np.ndarray, times: np.ndarray) -> None:
    if paths.ndim != 3:
        raise ValueError("paths must have shape (m, N + 1, d)")
    if times.ndim != 1 or times.size != paths.shape[1]:
        raise ValueError("times must have shape (N + 1,) matching paths.shape[1]")
    if times.size < 2 or times[0] != 0.0:
        raise ValueError("times[0] must be 0 and at least one exercise date is required")
    if not np.all(np.diff(times) > 0.0):
        raise ValueError("times must be strictly increasing")

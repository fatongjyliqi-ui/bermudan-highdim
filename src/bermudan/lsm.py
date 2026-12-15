"""Least-squares Monte Carlo (Longstaff-Schwartz 2001).

Backward induction on simulated paths: at each exercise index n = N - 1, ..., 1
an estimate of the continuation value is obtained by least-squares regression
on basis functions of the state. Conventions (time grid, exercise index,
discounting to t = 0): see ``evaluate.py``.

Backward induction: ``fit_lsm`` and ``LSMRule.should_stop``. Their contracts are in the
docstrings; the tests in ``tests/test_lsm.py`` define the required behavior.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import combinations_with_replacement

import numpy as np

from bermudan.evaluate import Payoff, StoppingRule, _check_grid, initial_exercise_value

__all__ = [
    "polynomial_basis",
    "compact_basis",
    "sorted_polynomial_basis",
    "sorted_sigma_basis",
    "LSMRule",
    "fit_lsm",
]

#: A basis maps states (m, d) and their undiscounted payoffs (m,) to features (m, p).
Basis = Callable[[np.ndarray, np.ndarray], np.ndarray]


def polynomial_basis(degree: int = 2, scale: float = 1.0) -> Basis:
    """All monomials of total degree <= ``degree`` in the d assets, including the constant.

    States are divided by ``scale`` first (use the strike).
    Number of features: binom(d + degree, degree).
    """
    if degree < 0:
        raise ValueError("degree must be non-negative")

    def basis(s: np.ndarray, g: np.ndarray) -> np.ndarray:
        x = np.asarray(s, dtype=float) / scale
        m, d = x.shape

        # Constant, then the monomials of each total degree
        columns = [np.ones(m)]

        for total_degree in range(1, degree + 1):

            for assets in combinations_with_replacement(range(d), total_degree):
                columns.append(np.prod(x[:, assets], axis=1))

        return np.column_stack(columns)

    return basis


def compact_basis(scale: float = 1.0) -> Basis:
    """Constant, assets sorted in decreasing order, payoff and mean (all divided by ``scale``).

    Number of features: d + 3 for d >= 2; for d = 1 the mean is dropped (3 features).
    """

    def basis(s: np.ndarray, g: np.ndarray) -> np.ndarray:
        x = np.asarray(s, dtype=float) / scale
        m, d = x.shape

        # Constant, sorted assets, scaled payoff
        columns = [
            np.ones((m, 1)),
            -np.sort(-x, axis=1),
            (np.asarray(g) / scale)[:, None],
        ]

        # Mean (equal to the single asset for d = 1)
        if d >= 2:
            columns.append(x.mean(axis=1, keepdims=True))

        return np.hstack(columns)

    return basis


def sorted_polynomial_basis(top: int = 2, degree: int = 3, scale: float = 1.0) -> Basis:
    """Monomials of total degree <= ``degree`` in the ``top`` largest assets, plus payoff
    and payoff squared.

    Motivated by Andersen-Broadie (2004, p. 1230), who regress on the two largest assets.
    Number of features: binom(top + degree, degree) + 2, independent of d.
    """
    polynomial = polynomial_basis(degree, scale)

    def basis(s: np.ndarray, g: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)

        # Largest assets in decreasing order
        num_top = min(top, s.shape[1])
        largest = -np.sort(-s, axis=1)[:, :num_top]

        scaled_payoff = np.asarray(g) / scale

        return np.column_stack([
            polynomial(largest, g),
            scaled_payoff,
            scaled_payoff**2,
        ])

    return basis


def sorted_sigma_basis(sigma, scale: float = 1.0) -> Basis:
    """``sorted_polynomial_basis(2, 3, scale)`` plus six functions of the volatilities.

    Basis L3 of the asymmetric experiment. With x1 >= x2 the largest and second-largest
    asset (divided by ``scale``), v1 the volatility of the asset that is currently the
    largest and v2 that of the second largest (plain numbers; ties in the asset values
    are broken by the lower asset index), the features are the 12 functions of
    ``sorted_polynomial_basis(2, 3, scale)`` followed by

        v1, v2, v1 x1, v1 x2, v2 x1, v2 x2.

    18 functions for every d >= 2.
    """
    sigma = np.asarray(sigma, dtype=float)

    if sigma.ndim != 1 or sigma.size < 2:
        raise ValueError("sigma must be a vector with one volatility per asset, d >= 2")

    sorted_basis = sorted_polynomial_basis(2, 3, scale)

    def basis(s: np.ndarray, g: np.ndarray) -> np.ndarray:
        s = np.asarray(s, dtype=float)

        if s.shape[1] != sigma.size:
            raise ValueError("states and sigma disagree about the number of assets")

        # Indices of the two largest assets (stable: lower index first on ties)
        top_indices = np.argsort(-s, axis=1, kind="stable")[:, :2]

        x = np.take_along_axis(s, top_indices, axis=1) / scale
        v = sigma[top_indices]

        # Volatility features
        sigma_features = [v[:, 0], v[:, 1], v[:, 0] * x[:, 0], v[:, 0] * x[:, 1]]
        sigma_features += [v[:, 1] * x[:, 0], v[:, 1] * x[:, 1]]

        return np.column_stack([sorted_basis(s, g), *sigma_features])

    return basis


@dataclass
class LSMRule(StoppingRule):
    """Stopping rule defined by regression coefficients, one vector per exercise index."""

    times: np.ndarray
    payoff: Payoff
    r: float
    basis: Basis
    #: coefficients[n] for n = 1..N-1 (None: never stop at n); entries 0 and N are unused
    coefficients: list[np.ndarray | None]
    #: in-sample estimate (mean, se) from the training paths; NOT a lower bound
    in_sample: tuple[float, float] = field(default=(math.nan, math.nan))
    #: constant decision at t = 0, fixed by ``fit_lsm`` from the training paths:
    #: stop iff payoff(s0) >= in-sample mean of the cash flows (estimate of C_0)
    stop_at_zero: bool = False

    @property
    def n_steps(self) -> int:  # type: ignore[override]
        return len(self.times) - 1

    def continuation_value(self, n: int, s: np.ndarray) -> np.ndarray:
        """Fitted continuation value at index n, discounted to t = 0 (NaN where undefined)."""
        s = np.asarray(s, dtype=float)
        beta = self.coefficients[n] if 1 <= n < self.n_steps else None

        if beta is None:
            return np.full(s.shape[0], np.nan)

        return self.basis(s, self.payoff(s)) @ beta

    def should_stop(self, n: int, s: np.ndarray) -> np.ndarray:
        """Stopping decision at exercise index ``n`` = 0, ..., N for states ``s`` of shape (m, d).

        Returns a bool array of shape (m,). Contract:

        - n >= N: all True (exercise is forced at the last date);
        - n = 0: the constant ``self.stop_at_zero`` in every entry (fixed by ``fit_lsm``
          from training data; never re-decided on evaluation paths);
        - 1 <= n <= N - 1 with ``self.coefficients[n] is None``: all False;
        - otherwise: True where it is better to exercise than to continue, judged by
          the fitted continuation value (``continuation_value``, discounted to t = 0)
          against the exercise value discounted to t = 0. The rule must never stop
          where the payoff is zero (the regression only covers in-the-money states).

        Tests: ``test_rule_edge_indices_and_grid_validation`` (edge indices, out of the
        money), ``test_longstaff_schwartz_worked_example`` (stopping matrix, p. 119),
        ``test_two_exercise_dates_critical_price`` (threshold at S* = 91.60).
        """
        s = np.asarray(s, dtype=float)
        exercise = np.asarray(self.payoff(s), dtype=float)

        if n == 0:
            return np.full(s.shape[0], self.stop_at_zero, dtype=bool)

        if n >= self.n_steps:
            return np.ones(s.shape[0], dtype=bool)

        beta = self.coefficients[n]

        if beta is None:
            return np.zeros(s.shape[0], dtype=bool)

        continuation = self.continuation_value(n, s)

        discounted_exercise = exercise * np.exp(-self.r * self.times[n])

        return (exercise > 0) & (discounted_exercise >= continuation)


def fit_lsm(
    paths: np.ndarray, times: np.ndarray, payoff: Payoff, r: float, basis: Basis
) -> LSMRule:
    """Fit a Longstaff-Schwartz stopping rule on training paths.

    Parameters
    ----------
    paths : array (m, N + 1, d), training paths with ``paths[:, 0] == s0``
    times : array (N + 1,), ``times[0] == 0``; the rule decides at ``times[1:]``
    payoff : callable mapping states (m, d) to undiscounted payoffs (m,)
    r : risk-free rate
    basis : callable (states, payoffs) -> features, e.g. ``polynomial_basis(2, scale=k)``

    Returns
    -------
    LSMRule with

    - ``times, payoff, r, basis``: the arguments;
    - ``coefficients``: list of length N + 1; entry n (1 <= n <= N - 1) is the
      regression coefficient vector at index n for cash flows DISCOUNTED TO t = 0,
      or None if fewer in-the-money paths than basis functions were available at n
      (then the rule never stops at n); entries 0 and N are None;
    - ``in_sample``: (mean, se) of the training cash flows of the fitted rule followed
      from n = 1, discounted to t = 0 (NOT a lower bound);
    - ``stop_at_zero``: ``decide_at_zero(paths, payoff, in_sample mean)``.

    Raises ValueError for an invalid grid (use ``evaluate._check_grid``).
    Evaluate the rule with ``evaluate.lower_bound`` on INDEPENDENT paths.
    """
    paths = np.asarray(paths, dtype=float)
    times = np.asarray(times, dtype=float)

    # Validate input (shape of paths, length, start and monotonicity of times)
    _check_grid(paths, times)

    m, num_times, _ = paths.shape
    N = num_times - 1

    if m == 0:
        raise ValueError("At least one training path is required.")

    if not np.isfinite(r):
        raise ValueError("r must be finite")

    # Initialize coefficients
    coefficients: list[np.ndarray | None] = [None] * (N + 1)

    discount = np.exp(-r * times)

    # Calculate exercise values
    exercise_values = np.asarray([
        payoff(paths[:, n, :])
        for n in range(N + 1)
    ])

    if exercise_values.shape != (N + 1, m):
        raise ValueError("payoff must return an array of shape (m,)")

    # Initialize cash flows at maturity
    cashflows = exercise_values[N].copy()
    stopping_indices = np.full(m, N, dtype=int)

    # Backward induction
    for n in range(N - 1, 0, -1):

        current_payoff = exercise_values[n]

        # In-the-money paths only
        itm = current_payoff > 0
        itm_indices = np.flatnonzero(itm)

        if len(itm_indices) == 0:
            continue

        # Discount future cash flows to t = 0
        y = (
            cashflows[itm]
            * discount[stopping_indices[itm]]
        )

        # Basis functions
        X = np.asarray(
            basis(
                paths[itm, n, :],
                current_payoff[itm],
            ),
            dtype=float,
        )

        if X.ndim != 2:
            raise ValueError("basis must return a two-dimensional array")

        if len(itm_indices) < X.shape[1]:
            continue

        if not np.all(np.isfinite(X)) or not np.all(np.isfinite(y)):
            raise ValueError("Regression inputs must be finite")

        # Least-squares regression
        beta, *_ = np.linalg.lstsq(X, y, rcond=None)
        coefficients[n] = beta
        # should_stop evaluates the basis again on all paths; free X first so that two
        # feature matrices are never alive at once (matters for large bases, d = 100)
        del X

        # Apply the same stopping rule as LSMRule
        rule = LSMRule(
            times=times,
            payoff=payoff,
            r=r,
            basis=basis,
            coefficients=coefficients.copy(),
        )

        stop = rule.should_stop(n, paths[:, n, :])

        stopping_indices[stop] = n
        cashflows[stop] = current_payoff[stop]

    # Discount final cash flows to t = 0
    discounted_cashflows = (
        cashflows * discount[stopping_indices]
    )

    # In-sample estimate
    mean = float(np.mean(discounted_cashflows))

    se = (
        float(np.std(discounted_cashflows, ddof=1) / np.sqrt(m))
        if m > 1
        else math.nan
    )

    # Decision at t = 0
    stop_at_zero = decide_at_zero(paths, payoff, mean)

    return LSMRule(
        times=times,
        payoff=payoff,
        r=r,
        basis=basis,
        coefficients=coefficients,
        in_sample=(mean, se),
        stop_at_zero=stop_at_zero,
    )


def decide_at_zero(paths: np.ndarray, payoff: Payoff, continuation_estimate: float) -> bool:
    """Decision at t = 0 from training data: stop iff g_0 >= estimated C_0.

    ``continuation_estimate`` is the mean of the training cash flows of the rule followed
    from n = 1.
    """
    return bool(initial_exercise_value(paths, payoff) >= continuation_estimate)

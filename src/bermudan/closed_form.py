"""Closed-form prices in the Black-Scholes model (ground truth, level 1).

All functions take and return Python floats. Rates and dividend yields are
continuously compounded. Derivations and pitfalls: ``docs/notes.md`` (M1).
"""

from __future__ import annotations

import math

from scipy.special import ndtr, owens_t

__all__ = [
    "norm_cdf",
    "bvn_cdf",
    "bs_call",
    "bs_put",
    "max_call_2d",
    "critical_price_2dates",
    "bermudan_2dates",
]


def norm_cdf(x: float) -> float:
    """Standard normal distribution function, accurate in both tails (scipy ``ndtr``)."""
    return float(ndtr(x))


def bvn_cdf(h: float, k: float, rho: float) -> float:
    """Bivariate standard normal distribution function P(X <= h, Y <= k), corr(X, Y) = rho.

    Owen (1956), Ann. Math. Statist. 27(4), eq. (3.1) [UNVERIFIED: equation number]:

        Phi_2(h, k; rho) = (Phi(h) + Phi(k)) / 2 - T(h, a_h) - T(k, a_k) - beta,
        a_h = (k - rho h) / (h sqrt(1 - rho^2)),  a_k = (h - rho k) / (k sqrt(1 - rho^2)),
        beta = 0 if hk > 0 or (hk = 0 and h + k >= 0), 1/2 otherwise,

    with Owen's T function T(h, a). For h = 0 the term T(0, a_h) is its limit
    sign(k) / 4 (a_h -> sign(k) * inf, T(0, a) = arctan(a) / (2 pi)); h = k = 0 is
    Sheppard's formula 1/4 + arcsin(rho) / (2 pi). |rho| = 1 is the degenerate case
    Y = +-X. The expression is symmetric in (h, k), so bvn_cdf(h, k) == bvn_cdf(k, h)
    holds exactly in floating point.
    """
    if not -1.0 <= rho <= 1.0:
        raise ValueError(f"rho must lie in [-1, 1], got {rho}")
    if h == -math.inf or k == -math.inf:
        return 0.0
    if h == math.inf:
        return norm_cdf(k)
    if k == math.inf:
        return norm_cdf(h)
    if rho == 1.0:
        return norm_cdf(min(h, k))
    if rho == -1.0:
        return max(0.0, norm_cdf(h) + norm_cdf(k) - 1.0)
    if h == 0.0 and k == 0.0:
        return 0.25 + math.asin(rho) / (2.0 * math.pi)
    s = math.sqrt((1.0 - rho) * (1.0 + rho))

    def t_term(x: float, y: float) -> float:
        if x == 0.0:
            return math.copysign(0.25, y)
        return float(owens_t(x, (y - rho * x) / (x * s)))

    beta = 0.0 if h * k > 0.0 or (h * k == 0.0 and h + k >= 0.0) else 0.5
    return 0.5 * (norm_cdf(h) + norm_cdf(k)) - (t_term(h, k) + t_term(k, h)) - beta


def _d1_d2(s0: float, k: float, r: float, sigma: float, t: float, delta: float):
    vol = sigma * math.sqrt(t)
    d1 = (math.log(s0 / k) + (r - delta + 0.5 * sigma * sigma) * t) / vol
    return d1, d1 - vol


def bs_call(s0: float, k: float, r: float, sigma: float, t: float, delta: float = 0.0) -> float:
    """Black-Scholes price of a European call with continuous dividend yield."""
    _check_positive(s0=s0, k=k, sigma=sigma, t=t)
    d1, d2 = _d1_d2(s0, k, r, sigma, t, delta)
    return s0 * math.exp(-delta * t) * norm_cdf(d1) - k * math.exp(-r * t) * norm_cdf(d2)


def bs_put(s0: float, k: float, r: float, sigma: float, t: float, delta: float = 0.0) -> float:
    """Black-Scholes price of a European put with continuous dividend yield."""
    _check_positive(s0=s0, k=k, sigma=sigma, t=t)
    d1, d2 = _d1_d2(s0, k, r, sigma, t, delta)
    return k * math.exp(-r * t) * norm_cdf(-d2) - s0 * math.exp(-delta * t) * norm_cdf(-d1)


def max_call_2d(
    s1: float,
    s2: float,
    k: float,
    r: float,
    sigma1: float,
    sigma2: float,
    rho: float,
    t: float,
    delta1: float = 0.0,
    delta2: float = 0.0,
) -> float:
    """European call on the maximum of two assets, payoff (max(S1_T, S2_T) - k)^+.

    Stulz (1982) / Johnson (1987) formula with dividend yields:

        C = S1 e^{-delta1 T} M(y1, d; rho1) + S2 e^{-delta2 T} M(y2, -d + s sqrt(T); rho2)
            - K e^{-r T} [1 - M(-y1 + sigma1 sqrt(T), -y2 + sigma2 sqrt(T); rho)],

    where M is the bivariate normal cdf, s^2 = sigma1^2 + sigma2^2 - 2 rho sigma1 sigma2,
    y_i = [ln(S_i / K) + (r - delta_i + sigma_i^2 / 2) T] / (sigma_i sqrt(T)),
    d = [ln(S1 / S2) + (delta2 - delta1 + s^2 / 2) T] / (s sqrt(T)),
    rho1 = (sigma1 - rho sigma2) / s, rho2 = (sigma2 - rho sigma1) / s.
    """
    _check_positive(s1=s1, s2=s2, k=k, sigma1=sigma1, sigma2=sigma2, t=t)
    var = sigma1 * sigma1 + sigma2 * sigma2 - 2.0 * rho * sigma1 * sigma2
    if var <= 1e-14:
        raise ValueError(
            "sigma1 = sigma2 with rho = 1: the ratio S1/S2 is deterministic; "
            "the option reduces to a single-asset call"
        )
    s = math.sqrt(var)
    sqrt_t = math.sqrt(t)
    y1, y1m = _d1_d2(s1, k, r, sigma1, t, delta1)
    y2, y2m = _d1_d2(s2, k, r, sigma2, t, delta2)
    d = (math.log(s1 / s2) + (delta2 - delta1 + 0.5 * var) * t) / (s * sqrt_t)
    rho1 = min(max((sigma1 - rho * sigma2) / s, -1.0), 1.0)
    rho2 = min(max((sigma2 - rho * sigma1) / s, -1.0), 1.0)
    return (
        s1 * math.exp(-delta1 * t) * bvn_cdf(y1, d, rho1)
        + s2 * math.exp(-delta2 * t) * bvn_cdf(y2, -d + s * sqrt_t, rho2)
        - k * math.exp(-r * t) * (1.0 - bvn_cdf(-y1m, -y2m, rho))
    )


def critical_price_2dates(
    k: float, r: float, sigma: float, t1: float, t2: float, delta: float = 0.0
) -> float:
    """Critical stock price S* at t1 of a put exercisable at t1 < t2.

    S* is the unique root in (0, k) of f(x) = bs_put(x, k, r, sigma, t2 - t1) - (k - x):
    exercise at t1 iff S_{t1} <= S*. If immediate exercise is never optimal at t1
    (f > 0 on (0, k), which happens e.g. for r <= 0), the function returns 0.0.
    """
    _check_positive(k=k, sigma=sigma, t1=t1)
    if t2 <= t1:
        raise ValueError("need t1 < t2")
    tau = t2 - t1

    def f(x: float) -> float:
        return bs_put(x, k, r, sigma, tau, delta) - (k - x)

    lo, hi = k * 1e-12, k
    if f(lo) >= 0.0:
        return 0.0
    # f is continuous and strictly increasing on (0, k) with f(lo) < 0 < f(k): bisection.
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0.0:
            lo = mid
        else:
            hi = mid
        if hi - lo <= 1e-14 * k:
            break
    return 0.5 * (lo + hi)


def bermudan_2dates(
    s0: float, k: float, r: float, sigma: float, t1: float, t2: float, delta: float = 0.0
) -> float:
    """Time-0 price of a put that can be exercised at exactly two dates t1 < t2.

    Formula (6.30) of the bachelor thesis ("twice exercisable put"), which has the
    structure of the Geske-Johnson two-date formula:

        P = K e^{-r t1} Phi(-d2) - S0 e^{-delta t1} Phi(-d1)
          + K e^{-r t2} M(d2, -c2; -rho) - S0 e^{-delta t2} M(d1, -c1; -rho),

    with rho = sqrt(t1 / t2), d1, d2 the Black-Scholes quantities for "strike" S*
    and maturity t1, and c1, c2 those for strike K and maturity t2.

    The thesis treats delta = 0; the dividend terms are our extension (same
    derivation with the numeraire S_t e^{delta t}).
    """
    _check_positive(s0=s0, k=k, sigma=sigma, t1=t1)
    s_star = critical_price_2dates(k, r, sigma, t1, t2, delta)
    if s_star == 0.0:
        return bs_put(s0, k, r, sigma, t2, delta)
    rho = math.sqrt(t1 / t2)
    d1, d2 = _d1_d2(s0, s_star, r, sigma, t1, delta)
    c1, c2 = _d1_d2(s0, k, r, sigma, t2, delta)
    exercise_at_t1 = k * math.exp(-r * t1) * norm_cdf(-d2) - s0 * math.exp(
        -delta * t1
    ) * norm_cdf(-d1)
    hold_to_t2 = k * math.exp(-r * t2) * bvn_cdf(d2, -c2, -rho) - s0 * math.exp(
        -delta * t2
    ) * bvn_cdf(d1, -c1, -rho)
    return exercise_at_t1 + hold_to_t2


def _check_positive(**kwargs: float) -> None:
    for name, value in kwargs.items():
        if not value > 0.0:
            raise ValueError(f"{name} must be positive, got {value}")

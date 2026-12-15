"""Closed-form prices against literature values, hand-computed values and quadrature.

Literature values are documented in docs/benchmarks.md.
"""

import math

import numpy as np
import pytest

from bermudan.closed_form import (
    bermudan_2dates,
    bs_call,
    bs_put,
    bvn_cdf,
    critical_price_2dates,
    max_call_2d,
    norm_cdf,
)

_phi_vec = np.frompyfunc(norm_cdf, 1, 1)


def _phi(x: np.ndarray) -> np.ndarray:
    return _phi_vec(x).astype(float)


# --------------------------------------------------------------------------- normal cdfs


def test_norm_cdf_table_values():
    # Standard normal table: Phi(0) = 0.5, Phi(0.1) = 0.5398278, Phi(1.96) = 0.9750021.
    assert norm_cdf(0.0) == 0.5
    assert norm_cdf(0.1) == pytest.approx(0.5398278, abs=5e-8)
    assert norm_cdf(1.96) == pytest.approx(0.9750021, abs=5e-8)
    assert norm_cdf(-1.96) == pytest.approx(1.0 - 0.9750021, abs=5e-8)


@pytest.mark.parametrize("rho", [-0.999, -0.8, -0.3, 0.0, 0.5, 0.9, 0.999])
def test_bvn_cdf_orthant_probability(rho):
    # Sheppard's formula: P(X <= 0, Y <= 0) = 1/4 + asin(rho) / (2 pi).
    assert bvn_cdf(0.0, 0.0, rho) == pytest.approx(0.25 + math.asin(rho) / (2 * math.pi), abs=1e-10)


def test_bvn_cdf_hand_value():
    # rho = 1/2: asin(1/2) = pi/6, so the orthant probability is exactly 1/3.
    assert bvn_cdf(0.0, 0.0, 0.5) == pytest.approx(1.0 / 3.0, abs=1e-10)


@pytest.mark.parametrize("h,k", [(-1.3, 0.4), (0.7, 2.1), (2.5, -2.5)])
@pytest.mark.parametrize("rho", [-0.95, -0.4, 0.6, 0.95])
def test_bvn_cdf_identities(h, k, rho):
    # Independence, marginals, and P(X<=h, Y<=k) + P(X<=h, Y>k) = P(X<=h).
    assert bvn_cdf(h, k, 0.0) == pytest.approx(norm_cdf(h) * norm_cdf(k), abs=1e-15)
    assert bvn_cdf(h, 12.0, rho) == pytest.approx(norm_cdf(h), abs=1e-12)
    assert bvn_cdf(h, k, rho) + bvn_cdf(h, -k, -rho) == pytest.approx(norm_cdf(h), abs=1e-12)
    assert bvn_cdf(h, k, rho) == pytest.approx(bvn_cdf(k, h, rho), abs=1e-15)


def test_bvn_cdf_degenerate_correlation():
    assert bvn_cdf(0.3, -0.2, 1.0) == norm_cdf(-0.2)
    assert bvn_cdf(0.3, -0.2, -1.0) == pytest.approx(norm_cdf(0.3) + norm_cdf(-0.2) - 1.0)
    assert bvn_cdf(-0.3, -0.2, -1.0) == 0.0


def test_bvn_cdf_against_scipy():
    stats = pytest.importorskip("scipy.stats")
    for h, k, rho in [(0.5, -0.3, 0.7), (-1.0, -1.5, -0.6), (1.2, 0.8, 0.97), (0.1, 2.0, -0.9)]:
        ref = stats.multivariate_normal(mean=[0, 0], cov=[[1, rho], [rho, 1]]).cdf([h, k])
        assert bvn_cdf(h, k, rho) == pytest.approx(ref, abs=1e-6)


# --------------------------------------------------------------------------- Black-Scholes


@pytest.mark.parametrize(
    "s0,sigma,t,ref",
    [
        # Longstaff-Schwartz (2001), Table 1, p. 127, column "Closed form European".
        (36, 0.20, 1, 3.844),
        (36, 0.40, 2, 7.700),
        (40, 0.20, 1, 2.066),
        (44, 0.20, 1, 1.017),
        (44, 0.40, 2, 5.202),
    ],
)
def test_bs_put_longstaff_schwartz_table1(s0, sigma, t, ref):
    assert bs_put(s0, 40.0, 0.06, sigma, t) == pytest.approx(ref, abs=5.1e-4)


def test_bs_call_hand_computed_at_the_money_forward():
    # r = delta: forward = s0 = k, so d1 = -d2 = sigma sqrt(T) / 2 = 0.1 and
    # C = e^{-rT} s0 (2 Phi(0.1) - 1) = 100 * 0.9512294 * 0.0796557 = 7.57708.
    assert bs_call(100.0, 100.0, 0.05, 0.2, 1.0, delta=0.05) == pytest.approx(7.57708, abs=2e-5)


@pytest.mark.parametrize("delta", [0.0, 0.1])
def test_put_call_parity(delta):
    s0, k, r, sigma, t = 90.0, 100.0, 0.05, 0.2, 3.0
    lhs = bs_call(s0, k, r, sigma, t, delta) - bs_put(s0, k, r, sigma, t, delta)
    assert lhs == pytest.approx(s0 * math.exp(-delta * t) - k * math.exp(-r * t), abs=1e-12)


# --------------------------------------------------------------------------- max-call, d = 2


def _max_call_2d_quadrature(s1, s2, k, r, sig1, sig2, rho, t, del1, del2, n=1601, width=8.0):
    """Independent check: 2-d trapezoidal rule over two independent standard normals."""
    z = np.linspace(-width, width, n)
    h = z[1] - z[0]
    w = np.full(n, h)
    w[[0, -1]] = h / 2
    dens = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi) * w
    z1, z2 = z[:, None], z[None, :]
    x1 = s1 * np.exp((r - del1 - 0.5 * sig1**2) * t + sig1 * math.sqrt(t) * z1)
    x2 = s2 * np.exp(
        (r - del2 - 0.5 * sig2**2) * t
        + sig2 * math.sqrt(t) * (rho * z1 + math.sqrt(1 - rho**2) * z2)
    )
    payoff = np.maximum(np.maximum(x1, x2) - k, 0.0)
    return math.exp(-r * t) * float(dens @ payoff @ dens)


@pytest.mark.parametrize(
    "args",
    [
        # (s1, s2, k, r, sigma1, sigma2, rho, t, delta1, delta2)
        (100.0, 100.0, 100.0, 0.05, 0.2, 0.2, 0.0, 3.0, 0.1, 0.1),  # benchmark set-up
        (90.0, 110.0, 100.0, 0.05, 0.2, 0.3, 0.5, 1.0, 0.1, 0.0),
        (110.0, 95.0, 100.0, 0.03, 0.35, 0.15, -0.6, 2.0, 0.0, 0.04),
    ],
)
def test_max_call_2d_against_quadrature(args):
    assert max_call_2d(*args) == pytest.approx(_max_call_2d_quadrature(*args), abs=2e-3)


def test_max_call_2d_reduces_to_single_asset_call():
    # A worthless second asset never attains the maximum above the strike.
    args = dict(k=100.0, r=0.05, sigma1=0.2, sigma2=0.3, rho=0.3, t=2.0, delta1=0.02, delta2=0.0)
    ref = bs_call(100.0, 100.0, 0.05, 0.2, 2.0, delta=0.02)
    assert max_call_2d(100.0, 1e-6, **args) == pytest.approx(ref, abs=1e-9)


def test_max_call_2d_zero_strike_limit_is_margrabe():
    # K -> 0: E[e^{-rT} max(S1, S2)] = S2 e^{-delta2 T} + exchange option (Margrabe).
    s1, s2, r, sig1, sig2, rho, t, del1, del2 = 100.0, 95.0, 0.05, 0.2, 0.3, 0.4, 1.5, 0.03, 0.01
    s = math.sqrt(sig1**2 + sig2**2 - 2 * rho * sig1 * sig2)
    d = (math.log(s1 / s2) + (del2 - del1 + 0.5 * s**2) * t) / (s * math.sqrt(t))
    margrabe = s1 * math.exp(-del1 * t) * norm_cdf(d) - s2 * math.exp(-del2 * t) * norm_cdf(
        d - s * math.sqrt(t)
    )
    ref = s2 * math.exp(-del2 * t) + margrabe
    assert max_call_2d(s1, s2, 1e-9, r, sig1, sig2, rho, t, del1, del2) == pytest.approx(
        ref, abs=1e-7
    )


def test_max_call_2d_almost_perfect_correlation():
    # Identical assets with rho -> 1: max(S1, S2) -> S1.
    ref = bs_call(100.0, 100.0, 0.05, 0.2, 1.0, delta=0.1)
    val = max_call_2d(100.0, 100.0, 100.0, 0.05, 0.2, 0.2, 1.0 - 1e-9, 1.0, 0.1, 0.1)
    assert val == pytest.approx(ref, abs=1e-3)
    with pytest.raises(ValueError):
        max_call_2d(100.0, 100.0, 100.0, 0.05, 0.2, 0.2, 1.0, 1.0, 0.1, 0.1)


@pytest.mark.parametrize("s0,bermudan_ref", [(90.0, 8.075), (100.0, 13.902), (110.0, 21.345)])
def test_european_max_call_below_bermudan_lattice_value(s0, bermudan_ref):
    # Andersen-Broadie (2004), Table 2, p. 1230, column "Binomial" (lattice error 0.003).
    # The European price must lie below the Bermudan one and above the single-asset call.
    eur = max_call_2d(s0, s0, 100.0, 0.05, 0.2, 0.2, 0.0, 3.0, 0.1, 0.1)
    assert bs_call(s0, 100.0, 0.05, 0.2, 3.0, delta=0.1) < eur < bermudan_ref - 0.003


# --------------------------------------------------------------------------- two exercise dates


def _put_2dates_quadrature(s0, k, r, sigma, t1, t2, delta, n=40001, width=9.0):
    """Independent check: P = e^{-r t1} E[max((K - S_t1)^+, p_BS(S_t1, t2 - t1))], 1-d rule."""
    z = np.linspace(-width, width, n)
    h = z[1] - z[0]
    w = np.full(n, h)
    w[[0, -1]] = h / 2
    s = s0 * np.exp((r - delta - 0.5 * sigma**2) * t1 + sigma * math.sqrt(t1) * z)
    tau = t2 - t1
    vol = sigma * math.sqrt(tau)
    d1 = (np.log(s / k) + (r - delta + 0.5 * sigma**2) * tau) / vol
    cont = k * math.exp(-r * tau) * _phi(-(d1 - vol)) - s * math.exp(-delta * tau) * _phi(-d1)
    value = np.maximum(np.maximum(k - s, 0.0), cont)
    dens = np.exp(-0.5 * z**2) / math.sqrt(2 * math.pi)
    return math.exp(-r * t1) * float(np.sum(w * dens * value))


@pytest.mark.parametrize(
    "s0,k,sigma,r,t1,t2,s_star_ref,price_ref",
    [
        # Bachelor thesis, section 6.2, validation table p. 35 (Beispiel 1 and Beispiel 3).
        (100.0, 100.0, 0.20, 0.05, 0.50, 0.75, 91.60, 5.2777),
        (100.0, 105.0, 0.15, 0.02, 0.25, 0.50, 96.26, 6.6707),
    ],
)
def test_bermudan_2dates_thesis_values(s0, k, sigma, r, t1, t2, s_star_ref, price_ref):
    assert critical_price_2dates(k, r, sigma, t1, t2) == pytest.approx(s_star_ref, abs=5.1e-3)
    assert bermudan_2dates(s0, k, r, sigma, t1, t2) == pytest.approx(price_ref, abs=5.1e-5)


@pytest.mark.parametrize("delta", [0.0, 0.03, 0.08])
@pytest.mark.parametrize("s0", [80.0, 100.0, 115.0])
def test_bermudan_2dates_against_quadrature(s0, delta):
    args = (s0, 100.0, 0.05, 0.25, 0.4, 1.0)
    ref = _put_2dates_quadrature(*args, delta)
    assert bermudan_2dates(*args, delta=delta) == pytest.approx(ref, abs=1e-6)


def test_bermudan_2dates_bounds():
    # European(t2) <= twice exercisable <= K, and at least each single European put.
    s0, k, r, sigma, t1, t2 = 36.0, 40.0, 0.06, 0.2, 0.5, 1.0
    price = bermudan_2dates(s0, k, r, sigma, t1, t2)
    assert price >= max(bs_put(s0, k, r, sigma, t1), bs_put(s0, k, r, sigma, t2))
    # Upper reference: 50-date Bermudan put, finite differences, Longstaff-Schwartz
    # Table 1: 4.478 ({t1, t2} is a subset of the 50 dates; docs/benchmarks.md, section 4).
    assert price < 4.478


def test_bermudan_2dates_no_early_exercise_for_zero_rate():
    # r = 0: K - x < K - x e^{-delta tau} <= p_BS, so exercise at t1 is never optimal.
    s0, k, sigma, t1, t2 = 100.0, 100.0, 0.2, 0.5, 1.0
    assert critical_price_2dates(k, 0.0, sigma, t1, t2, delta=0.02) == 0.0
    assert bermudan_2dates(s0, k, 0.0, sigma, t1, t2, delta=0.02) == pytest.approx(
        bs_put(s0, k, 0.0, sigma, t2, delta=0.02)
    )

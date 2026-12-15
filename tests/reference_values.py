"""Deterministic reference values computed independently of the package under test."""

import math

import numpy as np

from bermudan.closed_form import norm_cdf

_phi = np.frompyfunc(norm_cdf, 1, 1)


def bermudan_put_quadrature(s0, k, r, sigma, dates, n_z=3201, n_s=6001):
    """Reference price of a put exercisable at ``dates`` by backward induction.

    Exercise is possible at ``dates`` only (not at t = 0). The value function is tabulated
    on a grid of ``n_s`` points in log S and integrated against the Gaussian transition
    density with the trapezoidal rule on ``n_z`` points. No dividends.
    """
    z = np.linspace(-8.0, 8.0, n_z)
    w = np.full(z.size, z[1] - z[0])
    w[[0, -1]] *= 0.5
    w = w * np.exp(-0.5 * z**2) / math.sqrt(2.0 * math.pi)
    log_s = np.linspace(math.log(k) - 3.0, math.log(k) + 3.0, n_s)
    s = np.exp(log_s)

    def expectation(value, start_log_s, dt):
        nxt = start_log_s[:, None] + (r - 0.5 * sigma**2) * dt + sigma * math.sqrt(dt) * z[None, :]
        return math.exp(-r * dt) * (np.interp(nxt, log_s, value) @ w)

    # at the second-to-last date the continuation value is the Black-Scholes put
    tau = dates[-1] - dates[-2]
    vol = sigma * math.sqrt(tau)
    d1 = (np.log(s / k) + (r + 0.5 * sigma**2) * tau) / vol
    cont = k * math.exp(-r * tau) * _phi(-(d1 - vol)).astype(float) - s * _phi(-d1).astype(float)
    value = np.maximum(np.maximum(k - s, 0.0), cont)
    for i in range(len(dates) - 2, 0, -1):
        cont = expectation(value, log_s, dates[i] - dates[i - 1])
        value = np.maximum(np.maximum(k - s, 0.0), cont)
    return float(expectation(value, np.array([math.log(s0)]), dates[0])[0])

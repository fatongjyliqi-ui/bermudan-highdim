"""Payoff functions.

All functions take states ``s`` of shape (..., d), reduce the last (asset) axis and
return an array of shape (...). Payoffs are UNDISCOUNTED exercise values; any
discounting is the responsibility of the caller (see ``evaluate.py``).
"""

from __future__ import annotations

import numpy as np

__all__ = ["max_call", "basket_put", "put"]


def max_call(s, k) -> np.ndarray:
    """Call on the maximum: (max_i s_i - k)^+."""
    s = np.asarray(s, dtype=float)
    return np.maximum(s.max(axis=-1) - k, 0.0)


def basket_put(s, k) -> np.ndarray:
    """Put on the equally weighted arithmetic basket: (k - (1/d) sum_i s_i)^+."""
    s = np.asarray(s, dtype=float)
    return np.maximum(k - s.mean(axis=-1), 0.0)


def put(s, k) -> np.ndarray:
    """Single-asset put: (k - s)^+. Requires d = 1, i.e. ``s.shape[-1] == 1``."""
    s = np.asarray(s, dtype=float)
    if s.shape[-1] != 1:
        raise ValueError(f"put requires a single asset (last axis of length 1), got {s.shape}")
    return np.maximum(k - s[..., 0], 0.0)

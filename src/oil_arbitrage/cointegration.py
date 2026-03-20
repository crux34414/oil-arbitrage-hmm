from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class CointegrationResult:
    intercept: float
    weights: np.ndarray
    spread: np.ndarray
    residual_std: float


def estimate_spread_ols(
    brent: np.ndarray,
    shanghai: np.ndarray,
    wti: np.ndarray,
    target: str = "brent",
) -> CointegrationResult:
    """Estimate a linear cointegration relation via OLS and return spread residuals.

    This is a practical implementation of Eq. (2.1)-style spread construction, where
    spread is a linear combination of futures prices.
    """
    b = np.asarray(brent, dtype=float)
    s = np.asarray(shanghai, dtype=float)
    w = np.asarray(wti, dtype=float)
    if not (len(b) == len(s) == len(w)):
        raise ValueError("Input price arrays must have the same length")
    if len(b) < 10:
        raise ValueError("Need at least 10 observations")

    if target.lower() == "brent":
        y = b
        x = np.column_stack([np.ones_like(b), s, w])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        intercept = -beta[0]
        weights = np.array([1.0, -beta[1], -beta[2]])
        spread = build_spread(b, s, w, intercept, weights)
    elif target.lower() == "wti":
        y = w
        x = np.column_stack([np.ones_like(w), b, s])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        intercept = -beta[0]
        weights = np.array([-beta[1], -beta[2], 1.0])
        spread = build_spread(b, s, w, intercept, weights)
    elif target.lower() == "shanghai":
        y = s
        x = np.column_stack([np.ones_like(s), b, w])
        beta, *_ = np.linalg.lstsq(x, y, rcond=None)
        intercept = -beta[0]
        weights = np.array([-beta[1], 1.0, -beta[2]])
        spread = build_spread(b, s, w, intercept, weights)
    else:
        raise ValueError("target must be one of: 'brent', 'shanghai', 'wti'")

    return CointegrationResult(
        intercept=float(intercept),
        weights=weights,
        spread=spread,
        residual_std=float(np.std(spread, ddof=1)),
    )


def build_spread(
    brent: np.ndarray,
    shanghai: np.ndarray,
    wti: np.ndarray,
    intercept: float,
    weights: np.ndarray,
) -> np.ndarray:
    """Compute spread S_t = lambda_0 + lambda_B*B_t + lambda_S*S_t + lambda_W*W_t."""
    b = np.asarray(brent, dtype=float)
    s = np.asarray(shanghai, dtype=float)
    w = np.asarray(wti, dtype=float)
    lam = np.asarray(weights, dtype=float)
    if lam.shape != (3,):
        raise ValueError("weights must be shape (3,)")
    return intercept + lam[0] * b + lam[1] * s + lam[2] * w


def normalize_prices(data: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
    """Z-score normalize each series for diagnostics/plotting convenience."""
    out: Dict[str, np.ndarray] = {}
    for k, v in data.items():
        arr = np.asarray(v, dtype=float)
        out[k] = (arr - np.mean(arr)) / (np.std(arr) + 1e-12)
    return out

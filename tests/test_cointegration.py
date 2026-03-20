from __future__ import annotations

import numpy as np

from oil_arbitrage import estimate_spread_ols


def test_cointegration_residual_spread_variance_small() -> None:
    rng = np.random.default_rng(2)
    n = 500
    base = np.cumsum(rng.standard_normal(n)) + 100
    s = 1.2 * base + 0.4 * rng.standard_normal(n)
    w = 0.8 * base + 0.4 * rng.standard_normal(n)
    spread_true = 0.2 * rng.standard_normal(n)
    b = 0.7 * s + 0.3 * w + 5.0 + spread_true

    out = estimate_spread_ols(b, s, w, target="brent")
    assert out.weights.shape == (3,)
    assert out.spread.shape == (n,)
    assert np.std(out.spread) < np.std(b)

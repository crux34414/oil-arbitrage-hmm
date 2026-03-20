from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

# Allow running directly from VS Code without manually setting PYTHONPATH.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from oil_arbitrage import ARHMM, ARHMMParams, estimate_spread_ols


def main() -> None:
    rng = np.random.default_rng(42)
    n = 1200

    # Build synthetic cointegrated price series.
    base = 70 + np.cumsum(0.02 + 0.5 * rng.standard_normal(n))
    noise_s = 0.7 * rng.standard_normal(n)
    noise_w = 0.6 * rng.standard_normal(n)
    shanghai = 1.15 * base + noise_s
    wti = 0.95 * base + noise_w

    # True spread dynamics from a 2-state AR-HMM.
    true = ARHMMParams(
        transition=np.array([[0.97, 0.03], [0.08, 0.92]]),
        pi=np.array([0.6, 0.4]),
        gamma=np.array([0.03, -0.02]),
        alpha=np.array([0.78, 0.93]),
        sigma=np.array([0.2, 0.5]),
    )
    sim = ARHMM(n_states=2, random_state=123)
    spread, states = sim.sample(n_steps=n, params=true, s0=0.0)

    # Inject spread into Brent to enforce cointegration structure.
    brent = 0.8 * shanghai + 0.2 * wti + spread + 10.0

    coint = estimate_spread_ols(brent, shanghai, wti, target="brent")
    model = ARHMM(n_states=2, random_state=7).fit(coint.spread, max_iter=100)
    probs = model.filter_probabilities(coint.spread)

    print("Estimated cointegration weights [B, S, W]:", coint.weights.round(4))
    print("Estimated cointegration intercept:", round(coint.intercept, 4))
    print("Estimated AR-HMM alpha:", model.params.alpha.round(4))
    print("Estimated AR-HMM gamma:", model.params.gamma.round(4))
    print("Estimated AR-HMM sigma:", model.params.sigma.round(4))
    print("Estimated transition matrix:\n", np.round(model.params.transition, 4))

    regime_hat = probs.argmax(axis=1)
    match = np.mean(regime_hat[1:] == states[1:])
    flipped = np.mean(1 - regime_hat[1:] == states[1:])
    print("Regime accuracy (best label permutation):", round(max(match, flipped), 4))


if __name__ == "__main__":
    main()

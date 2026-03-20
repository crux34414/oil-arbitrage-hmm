from __future__ import annotations

import numpy as np

from oil_arbitrage import ARHMM, ARHMMParams


def test_ar_hmm_fit_shapes_and_constraints() -> None:
    true = ARHMMParams(
        transition=np.array([[0.96, 0.04], [0.07, 0.93]]),
        pi=np.array([0.5, 0.5]),
        gamma=np.array([0.1, -0.1]),
        alpha=np.array([0.7, 0.95]),
        sigma=np.array([0.15, 0.45]),
    )
    gen = ARHMM(n_states=2, random_state=0)
    spread, _ = gen.sample(600, params=true)

    model = ARHMM(n_states=2, random_state=1).fit(spread, max_iter=80)
    p = model.params
    assert p is not None
    assert p.transition.shape == (2, 2)
    assert p.pi.shape == (2,)
    assert p.alpha.shape == (2,)
    assert p.gamma.shape == (2,)
    assert p.sigma.shape == (2,)
    assert np.allclose(p.transition.sum(axis=1), 1.0, atol=1e-6)
    assert np.all(p.sigma > 0)
    assert np.all(np.abs(p.alpha) < 1.0)

    probs = model.filter_probabilities(spread)
    assert probs.shape == (len(spread), 2)
    assert np.allclose(probs.sum(axis=1), 1.0, atol=1e-6)

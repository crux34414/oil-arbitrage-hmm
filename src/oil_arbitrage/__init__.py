"""Models inspired by 'A Hidden Markov Model for Statistical Arbitrage in International Crude Oil Futures Markets'."""

from .cointegration import estimate_spread_ols, build_spread
from .ar_hmm import ARHMM, ARHMMParams

__all__ = [
    "estimate_spread_ols",
    "build_spread",
    "ARHMM",
    "ARHMMParams",
]

# AR-HMM crude-oil spread modeling (paper implementation scaffold)

This repository implements the core modeling ideas from:
`A Hidden Markov Model for Statistical Arbitrage in International Crude Oil Futures Markets`.

## What is implemented

1. Cointegration spread construction (`src/oil_arbitrage/cointegration.py`)
- Practical Eq. (2.1)-style linear spread from Brent/Shanghai/WTI prices.
- OLS-based estimation of spread weights and intercept.

2. Regime-switching mean reversion (`src/oil_arbitrage/ar_hmm.py`)
- AR(1)-HMM corresponding to Eq. (2.2)-style dynamics:
  `S_t = gamma(X_{t-1}) + alpha(X_{t-1}) S_{t-1} + sigma(X_{t-1}) z_t`.
- EM (Baum-Welch-style) estimation for transition matrix and state-wise AR params.
- Filtered state probabilities and conditional one-step moments.

## Quick start

```bash
cd /Users/lilun/Documents/oil-arbitrage-hmm
PYTHONPATH=src python3 examples/run_synthetic_demo.py
```

## Tests

```bash
cd /Users/lilun/Documents/oil-arbitrage-hmm
PYTHONPATH=src python3 -m pytest -q
```

## Next extensions toward full paper replication

- Add Johansen cointegration test and rolling window estimation.
- Add online filter-based parameter updates in the exact notation used by the paper.
- Implement the paper's trading rules and out-of-sample backtest with transaction costs.

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class ARHMMParams:
    transition: np.ndarray
    pi: np.ndarray
    gamma: np.ndarray
    alpha: np.ndarray
    sigma: np.ndarray


class ARHMM:
    """AR(1) Hidden Markov Model for spread dynamics:

        S_t = gamma(X_{t-1}) + alpha(X_{t-1}) S_{t-1} + sigma(X_{t-1}) z_t.

    This captures the paper's Eq. (2.2)-style regime-switching mean reversion.
    """

    def __init__(self, n_states: int, random_state: Optional[int] = None) -> None:
        if n_states < 2:
            raise ValueError("n_states must be >= 2")
        self.n_states = n_states
        self.rng = np.random.default_rng(random_state)
        self.params: Optional[ARHMMParams] = None
        self.loglikelihood_: list[float] = []

    def _init_params(self, s: np.ndarray) -> ARHMMParams:
        n = self.n_states
        transition = np.full((n, n), 1.0 / n)
        transition = 0.9 * np.eye(n) + 0.1 * transition
        transition = transition / transition.sum(axis=1, keepdims=True)
        pi = np.full(n, 1.0 / n)

        q = np.quantile(s, np.linspace(0.1, 0.9, n))
        gamma = q.copy()
        alpha = np.linspace(0.8, 0.95, n)
        sigma = np.full(n, np.std(s) * 0.3 + 1e-4)
        return ARHMMParams(transition=transition, pi=pi, gamma=gamma, alpha=alpha, sigma=sigma)

    @staticmethod
    def _gaussian_pdf(x: np.ndarray, mean: np.ndarray, sigma: np.ndarray) -> np.ndarray:
        den = np.maximum(sigma[None, :], 1e-8)
        z = (x[:, None] - mean) / den
        return np.exp(-0.5 * z * z) / (np.sqrt(2.0 * np.pi) * den
        )

    def _forward_backward(self, y: np.ndarray, xlag: np.ndarray, p: ARHMMParams):
        n = self.n_states
        t_len = len(y)
        means = p.gamma[None, :] + xlag[:, None] * p.alpha[None, :]
        b = self._gaussian_pdf(y, means, p.sigma)
        b = np.maximum(b, 1e-300)

        alpha_f = np.zeros((t_len, n))
        c = np.zeros(t_len)
        alpha_f[0] = p.pi * b[0]
        c[0] = alpha_f[0].sum()
        alpha_f[0] /= c[0]
        for t in range(1, t_len):
            alpha_f[t] = (alpha_f[t - 1] @ p.transition) * b[t]
            c[t] = alpha_f[t].sum()
            alpha_f[t] /= c[t]

        beta = np.zeros((t_len, n))
        beta[-1] = 1.0
        for t in range(t_len - 2, -1, -1):
            beta[t] = (p.transition @ (b[t + 1] * beta[t + 1])) / c[t + 1]

        gamma_post = alpha_f * beta
        gamma_post /= gamma_post.sum(axis=1, keepdims=True)

        xi = np.zeros((t_len - 1, n, n))
        for t in range(t_len - 1):
            numer = alpha_f[t][:, None] * p.transition * (b[t + 1] * beta[t + 1])[None, :]
            den = np.sum(numer)
            xi[t] = numer / max(den, 1e-300)

        ll = np.sum(np.log(c))
        return gamma_post, xi, ll

    def fit(self, spread: np.ndarray, max_iter: int = 100, tol: float = 1e-5) -> "ARHMM":
        s = np.asarray(spread, dtype=float)
        if len(s) < 30:
            raise ValueError("Need at least 30 spread observations")

        y = s[1:]
        xlag = s[:-1]
        p = self._init_params(s)
        self.loglikelihood_ = []

        for _ in range(max_iter):
            gamma_post, xi, ll = self._forward_backward(y, xlag, p)
            self.loglikelihood_.append(float(ll))

            p.pi = gamma_post[0]
            p.transition = xi.sum(axis=0)
            p.transition /= p.transition.sum(axis=1, keepdims=True)

            for k in range(self.n_states):
                w = gamma_post[:, k]
                sw = np.sum(w) + 1e-12
                xbar = np.sum(w * xlag) / sw
                ybar = np.sum(w * y) / sw

                num = np.sum(w * (xlag - xbar) * (y - ybar))
                den = np.sum(w * (xlag - xbar) ** 2) + 1e-12
                alpha_k = num / den
                alpha_k = float(np.clip(alpha_k, -0.995, 0.995))
                gamma_k = ybar - alpha_k * xbar

                resid = y - (gamma_k + alpha_k * xlag)
                sigma_k = np.sqrt(np.sum(w * resid * resid) / sw)
                sigma_k = float(max(sigma_k, 1e-5))

                p.alpha[k] = alpha_k
                p.gamma[k] = gamma_k
                p.sigma[k] = sigma_k

            if len(self.loglikelihood_) > 1:
                if abs(self.loglikelihood_[-1] - self.loglikelihood_[-2]) < tol:
                    break

        self.params = p
        return self

    def filter_probabilities(self, spread: np.ndarray) -> np.ndarray:
        if self.params is None:
            raise RuntimeError("Model is not fitted")
        s = np.asarray(spread, dtype=float)
        y = s[1:]
        xlag = s[:-1]
        gamma_post, _, _ = self._forward_backward(y, xlag, self.params)
        first = self.params.pi[None, :]
        return np.vstack([first, gamma_post])

    def conditional_moments(self, spread_t: float, p_state: np.ndarray) -> tuple[float, float]:
        if self.params is None:
            raise RuntimeError("Model is not fitted")
        p = np.asarray(p_state, dtype=float)
        means = self.params.gamma + self.params.alpha * spread_t
        vars_ = self.params.sigma ** 2
        m = float(np.sum(p * means))
        second = float(np.sum(p * (vars_ + means**2)))
        v = max(second - m * m, 0.0)
        return m, v

    def sample(self, n_steps: int, params: Optional[ARHMMParams] = None, s0: float = 0.0):
        p = params or self.params
        if p is None:
            raise RuntimeError("Need fitted model or explicit params")

        states = np.zeros(n_steps, dtype=int)
        s = np.zeros(n_steps, dtype=float)
        s[0] = s0
        states[0] = self.rng.choice(self.n_states, p=p.pi)
        for t in range(1, n_steps):
            prev_state = states[t - 1]
            st = self.rng.choice(self.n_states, p=p.transition[prev_state])
            states[t] = st
            mean = p.gamma[st] + p.alpha[st] * s[t - 1]
            s[t] = mean + p.sigma[st] * self.rng.standard_normal()
        return s, states

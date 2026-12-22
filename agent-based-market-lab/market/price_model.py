"""
Synthetic price generator.

Implements the exact-solution discretization of Geometric Brownian Motion:

    S_{t+1} = S_t * exp[ (mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z_t ],  Z_t ~ N(0, 1)

See docs/THEORY_AND_GUIDE.md section A.5 for the full derivation and intuition.
"""

from dataclasses import dataclass
import numpy as np


@dataclass
class GBMParams:
    s0: float = 100.0        # initial price
    mu: float = 0.08         # annualized drift (e.g. 0.08 = 8%/year)
    sigma: float = 0.25      # annualized volatility (e.g. 0.25 = 25%/year)
    dt: float = 1.0 / 252    # time step as a fraction of a year (1 trading day)
    n_steps: int = 500       # number of ticks to simulate
    seed: int | None = None  # RNG seed for reproducibility


def simulate_gbm_path(params: GBMParams) -> np.ndarray:
    """
    Returns an array of length (n_steps + 1): prices[0] == s0.
    """
    rng = np.random.default_rng(params.seed)
    z = rng.standard_normal(params.n_steps)

    drift = (params.mu - 0.5 * params.sigma ** 2) * params.dt
    shock = params.sigma * np.sqrt(params.dt) * z

    log_returns = drift + shock
    log_prices = np.log(params.s0) + np.concatenate(([0.0], np.cumsum(log_returns)))
    return np.exp(log_prices)


def log_returns_from_prices(prices: np.ndarray) -> np.ndarray:
    return np.diff(np.log(prices))


def simple_returns_from_prices(prices: np.ndarray) -> np.ndarray:
    return prices[1:] / prices[:-1] - 1.0

"""
Theory-vs-simulation validation (docs/THEORY_AND_GUIDE.md section A.6).

Simulates many independent GBM paths and checks that the empirical annualized
mean and volatility of log returns converge to the theoretical mu and sigma.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
from market.price_model import GBMParams, simulate_gbm_path, log_returns_from_prices


def main():
    mu, sigma = 0.10, 0.20
    n_steps = 2000
    n_paths = 500
    dt = 1.0 / 252

    all_log_returns = []
    for i in range(n_paths):
        params = GBMParams(s0=100.0, mu=mu, sigma=sigma, dt=dt, n_steps=n_steps, seed=i)
        prices = simulate_gbm_path(params)
        all_log_returns.append(log_returns_from_prices(prices))

    all_log_returns = np.concatenate(all_log_returns)

    empirical_mean_annual = np.mean(all_log_returns) / dt
    empirical_vol_annual = np.std(all_log_returns, ddof=1) * np.sqrt(1 / dt)

    print("=== GBM Validation ===")
    print(f"Paths simulated:        {n_paths}")
    print(f"Steps per path:         {n_steps}")
    print(f"Theoretical mu:         {mu:.4f}   (note: mean *log* return drifts at mu - sigma^2/2)")
    print(f"Theoretical sigma:      {sigma:.4f}")
    print(f"Empirical annual vol:   {empirical_vol_annual:.4f}")
    print(f"Empirical mean(log r)*252 (raw): {empirical_mean_annual:.4f}")
    print(f"Expected mean(log r)*252 (mu - sigma^2/2): {mu - 0.5 * sigma ** 2:.4f}")

    vol_diff = abs(empirical_vol_annual - sigma)
    mean_diff = abs(empirical_mean_annual - (mu - 0.5 * sigma ** 2))

    print()
    if vol_diff < 0.02 and mean_diff < 0.02:
        print("PASS: empirical statistics are close to theoretical values.")
    else:
        print("WARNING: empirical statistics deviate more than expected — "
              "check price_model.py against docs/THEORY_AND_GUIDE.md section A.5.")


if __name__ == "__main__":
    main()

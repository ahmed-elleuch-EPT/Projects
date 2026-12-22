"""
Milestone 0:

    Price generator (GBM) -> Random trading agent -> Portfolio accounting -> Report

No order book yet, no matching engine yet — the agent trades directly at the
simulated market price each tick. This is intentional (see docs/THEORY_AND_GUIDE.md,
section B.1): the goal here is to validate the price + portfolio layer in isolation
before adding order-book complexity in later phases.
"""

import argparse
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from market.price_model import GBMParams, simulate_gbm_path
from portfolio.portfolio import Portfolio
from agents.random_agent import RandomAgent, RandomAgentParams


def run(seed: int, n_steps: int, mu: float, sigma: float, initial_cash: float):
    # 1. Generate the market
    price_params = GBMParams(s0=100.0, mu=mu, sigma=sigma, dt=1 / 252,
                              n_steps=n_steps, seed=seed)
    prices = simulate_gbm_path(price_params)

    # 2. Create the trader and its portfolio
    agent = RandomAgent(RandomAgentParams(lot_size=10.0, seed=seed + 1))
    portfolio = Portfolio(cash=initial_cash, transaction_cost_rate=0.0005)

    # 3. Run the tick loop: agent observes price, decides, trades, portfolio updates
    for t, price in enumerate(prices):
        action = agent.decide()
        if action == "BUY":
            portfolio.buy(agent.params.lot_size, price, t)
        elif action == "SELL":
            portfolio.sell(agent.params.lot_size, price, t)
        portfolio.record(price)

    return prices, portfolio


def report(prices, portfolio: Portfolio, out_dir: str):
    os.makedirs(out_dir, exist_ok=True)

    # --- CSV of the price path + portfolio value ---
    df = pd.DataFrame({
        "t": np.arange(len(prices)),
        "price": prices,
        "portfolio_value": [portfolio.cash + 0] + portfolio.value_history[: len(prices) - 1]
        if len(portfolio.value_history) >= len(prices) - 1 else
        [None] * len(prices),
    })
    # value_history has one entry per tick (recorded after each trade decision)
    vh = portfolio.value_history
    df["portfolio_value"] = [np.nan] * (len(prices) - len(vh)) + vh
    df.to_csv(os.path.join(out_dir, "price_path.csv"), index=False)

    # --- Console performance report ---
    print("=== v0 Simulation Report ===")
    print(f"Ticks simulated:        {len(prices) - 1}")
    print(f"Start price:            {prices[0]:.2f}")
    print(f"End price:              {prices[-1]:.2f}")
    print(f"Start portfolio value:  {portfolio.value_history[0]:.2f}")
    print(f"End portfolio value:    {portfolio.value_history[-1]:.2f}")
    print(f"Total return:           {portfolio.total_return() * 100:.2f}%")
    print(f"Annualized volatility:  {portfolio.volatility() * 100:.2f}%")
    print(f"Sharpe ratio:           {portfolio.sharpe_ratio():.2f}")
    print(f"Max drawdown:           {portfolio.max_drawdown() * 100:.2f}%")
    print(f"Number of trades:       {len(portfolio.trade_log)}")
    print(f"Final cash:             {portfolio.cash:.2f}")
    print(f"Final position (shares):{portfolio.position:.2f}")

    # --- Chart: price path + portfolio value, two panels ---
    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
    axes[0].plot(prices, color="tab:blue")
    axes[0].set_title("Simulated Market Price (GBM)")
    axes[0].set_ylabel("Price")

    axes[1].plot(portfolio.value_history, color="tab:orange")
    axes[1].set_title("Random Trader — Portfolio Value")
    axes[1].set_xlabel("Tick")
    axes[1].set_ylabel("Portfolio Value")

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "v0_summary.png")
    plt.savefig(fig_path, dpi=120)
    print(f"\nSaved: {os.path.join(out_dir, 'price_path.csv')}")
    print(f"Saved: {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Run the v0 quant market lab milestone.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n-steps", type=int, default=500)
    parser.add_argument("--mu", type=float, default=0.08)
    parser.add_argument("--sigma", type=float, default=0.25)
    parser.add_argument("--cash", type=float, default=100_000.0)
    parser.add_argument("--out-dir", type=str,
                         default=os.path.join(os.path.dirname(__file__), "..", "outputs"))
    args = parser.parse_args()

    prices, portfolio = run(args.seed, args.n_steps, args.mu, args.sigma, args.cash)
    report(prices, portfolio, args.out_dir)


if __name__ == "__main__":
    main()

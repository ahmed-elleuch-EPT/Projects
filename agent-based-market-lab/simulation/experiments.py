"""
Controlled experiments (spec Phase 8).

A single simulation run is a noisy sample of one possible market history.
To answer the project's research questions properly, every configuration
must be run across many seeds, and we compare *distributions* of outcomes,
not single numbers. This script implements that pattern and runs three of
the originally-specified experiments:

  Experiment A - Liquidity: does the number of market makers affect spread
                 and volatility? (RQ2)
  Experiment C - Herding: does increasing the proportion of momentum traders
                 in the population increase volatility? (RQ3)
                 NOTE: this is v2 of Experiment C. The first attempt (see
                 the full explanatory report) was confounded: momentum share
                 was varied by reallocating a FIXED pool of 10 agents, so
                 the random/mean-reversion counts fell as momentum share
                 rose. This version instead holds n_random and n_meanrev
                 FIXED and adds momentum agents on top, so momentum count is
                 the only thing that changes.
  Experiment D - Informed trader: does an agent with private access to the
                 fundamental value improve price discovery, and does it hurt
                 market-maker profitability (adverse selection)? (RQ1, RQ2)

Run directly:
    python simulation/experiments.py
"""

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from simulation.run_v1 import run


def annualized_volatility_from_prices(prices: list[float], periods_per_year: int = 252) -> float:
    prices = np.array(prices)
    if len(prices) < 3:
        return np.nan
    log_returns = np.diff(np.log(prices))
    return float(np.std(log_returns, ddof=1) * np.sqrt(periods_per_year))


def run_one_config(seed: int, n_steps: int, n_random: int, n_momentum: int,
                    n_meanrev: int, n_marketmakers: int, cash: float = 100_000.0,
                    n_informed: int = 0) -> dict:
    tick_price_series, portfolios, agent_type, market_stats, trade_log, fundamental_values = run(
        seed, n_steps, n_random, n_momentum, n_meanrev, n_marketmakers, cash,
        n_informed=n_informed)

    market_df = pd.DataFrame(market_stats)
    vol = annualized_volatility_from_prices(tick_price_series)
    avg_spread = market_df["spread"].dropna().mean() if len(market_df["spread"].dropna()) else np.nan
    tracking_rmse = float(np.sqrt(np.mean(
        (np.array(tick_price_series) - np.array(fundamental_values)) ** 2)))

    # average Sharpe by agent type, for this single run
    rows = []
    for tid, p in portfolios.items():
        rows.append({"agent_type": agent_type[tid], "sharpe": p.sharpe_ratio()})
    perf = pd.DataFrame(rows)
    sharpe_by_type = perf.groupby("agent_type")["sharpe"].mean().to_dict()

    return {
        "seed": seed,
        "n_trades": len(trade_log),
        "avg_spread": avg_spread,
        "annualized_volatility": vol,
        "tracking_rmse": tracking_rmse,
        "end_price": tick_price_series[-1],
        **{f"sharpe_{k}": v for k, v in sharpe_by_type.items()},
    }


def run_multi_seed(config: dict, seeds: list[int]) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        result = run_one_config(seed=seed, **config)
        rows.append(result)
    return pd.DataFrame(rows)


# ============================================================
# Experiment A -- Liquidity: effect of market-maker count
# ============================================================

def experiment_liquidity(n_seeds: int = 15, n_steps: int = 300, out_dir: str = "outputs"):
    mm_counts = [1, 3, 6]
    seeds = list(range(1000, 1000 + n_seeds))

    summary_rows = []
    all_runs = {}

    for mm_count in mm_counts:
        config = dict(n_steps=n_steps, n_random=5, n_momentum=3, n_meanrev=3,
                       n_marketmakers=mm_count)
        df = run_multi_seed(config, seeds)
        all_runs[mm_count] = df
        summary_rows.append({
            "market_makers": mm_count,
            "avg_spread_mean": df["avg_spread"].mean(),
            "avg_spread_std": df["avg_spread"].std(),
            "volatility_mean": df["annualized_volatility"].mean(),
            "volatility_std": df["annualized_volatility"].std(),
            "n_trades_mean": df["n_trades"].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "experiment_A_liquidity_summary.csv"), index=False)

    print("=== Experiment A: Liquidity (market-maker count) ===")
    print(f"{n_seeds} seeds per configuration, {n_steps} ticks each")
    print(summary.to_string(index=False))
    print()

    # chart: spread and volatility vs market maker count, with error bars (std across seeds)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].errorbar(summary["market_makers"], summary["avg_spread_mean"],
                      yerr=summary["avg_spread_std"], marker="o", capsize=4, color="tab:red")
    axes[0].set_title("Avg. Spread vs. Market-Maker Count")
    axes[0].set_xlabel("Number of market makers")
    axes[0].set_ylabel("Average spread ($)")
    axes[0].set_xticks(mm_counts)

    axes[1].errorbar(summary["market_makers"], summary["volatility_mean"],
                      yerr=summary["volatility_std"], marker="o", capsize=4, color="tab:blue")
    axes[1].set_title("Annualized Volatility vs. Market-Maker Count")
    axes[1].set_xlabel("Number of market makers")
    axes[1].set_ylabel("Annualized volatility")
    axes[1].set_xticks(mm_counts)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "experiment_A_liquidity.png")
    plt.savefig(fig_path, dpi=120)
    print(f"Saved: {fig_path}\n")

    return summary, all_runs


# ============================================================
# Experiment C -- Herding: effect of momentum-trader proportion
#
# v2 of this experiment. The original version (see the full explanatory
# report) reallocated a FIXED pool of 10 agents as momentum share rose,
# which meant the random-agent count fell from 4 to 1 across the sweep --
# confounding "more herding" with "less uninformed noise trading." This
# version holds n_random and n_meanrev FIXED and adds momentum agents on
# top, so momentum count is the only thing that changes between runs.
# ============================================================

def experiment_herding(n_seeds: int = 15, n_steps: int = 300, out_dir: str = "outputs"):
    n_random_fixed = 3
    n_meanrev_fixed = 3
    momentum_counts = [0, 2, 4, 7]
    seeds = list(range(2000, 2000 + n_seeds))

    summary_rows = []
    all_runs = {}

    for n_momentum in momentum_counts:
        config = dict(n_steps=n_steps, n_random=n_random_fixed, n_momentum=n_momentum,
                       n_meanrev=n_meanrev_fixed, n_marketmakers=2)
        df = run_multi_seed(config, seeds)
        all_runs[n_momentum] = df
        total_agents = n_random_fixed + n_momentum + n_meanrev_fixed + 2
        summary_rows.append({
            "n_momentum": n_momentum,
            "momentum_share_of_directional": n_momentum / (n_random_fixed + n_momentum + n_meanrev_fixed),
            "total_agents": total_agents,
            "volatility_mean": df["annualized_volatility"].mean(),
            "volatility_std": df["annualized_volatility"].std(),
            "avg_spread_mean": df["avg_spread"].mean(),
            "n_trades_mean": df["n_trades"].mean(),
        })

    summary = pd.DataFrame(summary_rows)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "experiment_C_herding_summary.csv"), index=False)

    print("=== Experiment C (v2): Herding (momentum-trader count, isolated) ===")
    print(f"{n_seeds} seeds per configuration, {n_steps} ticks each, "
          f"n_random={n_random_fixed} and n_meanrev={n_meanrev_fixed} held FIXED + 2 market makers")
    print(summary.to_string(index=False))
    print()

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.errorbar(summary["n_momentum"], summary["volatility_mean"],
                yerr=summary["volatility_std"], marker="o", capsize=4, color="tab:purple")
    ax.set_title("Annualized Volatility vs. Momentum-Trader Count\n(random/mean-reversion counts held fixed)")
    ax.set_xlabel("Number of momentum agents added (n_random=3, n_meanrev=3 fixed)")
    ax.set_ylabel("Annualized volatility")
    ax.set_xticks(momentum_counts)
    plt.tight_layout()
    fig_path = os.path.join(out_dir, "experiment_C_herding.png")
    plt.savefig(fig_path, dpi=120)
    print(f"Saved: {fig_path}\n")

    return summary, all_runs


# ============================================================
# Experiment D -- Informed trader: price discovery and adverse selection
# ============================================================

def experiment_informed(n_seeds: int = 15, n_steps: int = 300, out_dir: str = "outputs"):
    informed_counts = [0, 1, 3]
    seeds = list(range(3000, 3000 + n_seeds))

    summary_rows = []
    all_runs = {}

    for n_informed in informed_counts:
        config = dict(n_steps=n_steps, n_random=5, n_momentum=3, n_meanrev=3,
                       n_marketmakers=2, n_informed=n_informed)
        df = run_multi_seed(config, seeds)
        all_runs[n_informed] = df
        row = {
            "n_informed": n_informed,
            "tracking_rmse_mean": df["tracking_rmse"].mean(),
            "tracking_rmse_std": df["tracking_rmse"].std(),
            "avg_spread_mean": df["avg_spread"].mean(),
            "marketmaker_sharpe_mean": df["sharpe_marketmaker"].mean() if "sharpe_marketmaker" in df else np.nan,
            "n_trades_mean": df["n_trades"].mean(),
        }
        if "sharpe_informed" in df:
            row["informed_sharpe_mean"] = df["sharpe_informed"].mean()
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    os.makedirs(out_dir, exist_ok=True)
    summary.to_csv(os.path.join(out_dir, "experiment_D_informed_summary.csv"), index=False)

    print("=== Experiment D: Informed Trader (price discovery & adverse selection) ===")
    print(f"{n_seeds} seeds per configuration, {n_steps} ticks each, "
          f"5 random + 3 momentum + 3 meanrev + 2 market makers, informed count varied")
    print(summary.to_string(index=False))
    print()

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    axes[0].errorbar(summary["n_informed"], summary["tracking_rmse_mean"],
                      yerr=summary["tracking_rmse_std"], marker="o", capsize=4, color="tab:green")
    axes[0].set_title("Price-vs-Fundamental RMSE\nvs. Informed Trader Count")
    axes[0].set_xlabel("Number of informed traders")
    axes[0].set_ylabel("RMSE (lower = better price discovery)")
    axes[0].set_xticks(informed_counts)

    axes[1].plot(summary["n_informed"], summary["marketmaker_sharpe_mean"],
                 marker="o", color="tab:red", label="Market maker Sharpe")
    axes[1].set_title("Market-Maker Sharpe\nvs. Informed Trader Count")
    axes[1].set_xlabel("Number of informed traders")
    axes[1].set_ylabel("Average Sharpe ratio")
    axes[1].set_xticks(informed_counts)

    plt.tight_layout()
    fig_path = os.path.join(out_dir, "experiment_D_informed.png")
    plt.savefig(fig_path, dpi=120)
    print(f"Saved: {fig_path}\n")

    return summary, all_runs


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "..", "outputs")
    experiment_liquidity(out_dir=out_dir)
    experiment_herding(out_dir=out_dir)
    experiment_informed(out_dir=out_dir)


if __name__ == "__main__":
    main()

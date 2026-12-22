# Agent-based market lab: a simulated limit order book

An artificial stock market in Python. The price is not given: it emerges from heterogeneous trading agents sending orders to a limit order book with a price-time priority matching engine. The lab then runs controlled multi-seed experiments on liquidity, herding and informed trading.

## What is in it

- **Order book and matching engine** (`orderbook/`): limit and market orders, price-time priority, partial fills and cancellations.
- **Agents** (`agents/`): market maker, momentum, mean-reversion, random and informed traders, all built on one base class.
- **Price model** (`market/`): geometric Brownian motion for the exogenous version (v0) and the fundamental value.
- **Portfolios** (`portfolio/`): cash, positions and performance (return, Sharpe, maximum drawdown) for each agent.
- **Validation** (`simulation/validate_*.py`): the price model reproduces its theoretical volatility and drift, and the order book passes four matching checks.
- **Experiments** (`simulation/experiments.py`): each configuration is run on 15 random seeds, and the distributions of outcomes are compared rather than single runs.

## Results

**Validation.** Annual volatility of the simulated price: 0.1998 against 0.20 in theory. All four order-book checks pass.

**Liquidity (more market makers).** Going from 1 to 6 market makers narrows the average spread from 0.37 to 0.27, cuts volatility by about 30% and doubles the number of trades.

| Market makers | Average spread | Volatility | Trades |
| --: | --: | --: | --: |
| 1 | 0.369 | 0.031 | 966 |
| 3 | 0.360 | 0.030 | 2,023 |
| 6 | 0.272 | 0.022 | 2,042 |

**Informed trading.** Adding 3 informed traders brings prices closer to the fundamental value (tracking error down from 16.1 to 10.3), while the market makers' Sharpe ratio falls from 1.43 to −0.75. This is adverse selection: the market makers lose to better-informed traders.

**Herding.** Adding momentum traders, with the other agents held fixed, raises volatility only slightly (0.031 to 0.033), within one standard deviation across seeds. The first version of this experiment changed several agent counts at once. It was redesigned so that only the number of momentum traders changes.

![Informed trading](outputs/experiment_D_informed.png)

## Run it

From this folder:

```bash
pip install -r requirements.txt
python -m simulation.validate_price_model
python -m simulation.validate_order_book
python -m simulation.run_v0          # exogenous price, one agent
python -m simulation.run_v1          # emergent price, several agent types
python -m simulation.experiments     # multi-seed experiments A, C and D
```

Results and figures are written to `outputs/`. The theory behind the model (returns, volatility, geometric Brownian motion, order books) is explained in [docs/THEORY_AND_GUIDE.md](docs/THEORY_AND_GUIDE.md).

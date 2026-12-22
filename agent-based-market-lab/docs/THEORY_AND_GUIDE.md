# Quant Market Lab — Version 0
### Theoretical Foundations + Implementation Guide

This document is the starting point of the project described in the specification.
It does two things:

1. **Part A — Theory**: explains, at a conceptual level, the math you need before writing
   any simulation code, and connects each concept directly to a piece of the system.
2. **Part B — Implementation Guide**: walks through building the actual Milestone-0
   system (`Price → Trader → Order → Portfolio`) that ships alongside this document,
   and how to extend it toward the full 10-phase architecture.

Nothing here requires historical market data. The market is generated, not downloaded.

---

## PART A — THEORY

### A.1 Why theory before code

A market simulator is only useful if you can trust the numbers it produces. If you don't
understand what a return, a volatility, or a drift term *means*, you can't tell whether a
weird result is a real phenomenon (e.g. "momentum traders cause bubbles") or a bug. Theory
here is not decoration — it's the validation layer for everything you build later (see A.6
and the Validation Strategy in the main spec, section 7).

### A.2 Returns

Two return definitions matter, and they behave differently:

- **Simple return**: `R_t = (P_t - P_{t-1}) / P_{t-1}`
  Easy to interpret ("the price went up 2%"), but doesn't add cleanly across time.
- **Log return**: `r_t = ln(P_t / P_{t-1})`
  Adds across time (`r_1 + r_2 = ln(P_2/P_0)`), and is the natural output of the
  price model used below. Almost all of the internal math in the simulator (volatility,
  Sharpe ratio, drift estimation) will use log returns; simple returns are mostly for
  reporting P&L in dollars.

### A.3 Mean, variance, volatility

Given a series of log returns `r_1 ... r_n`:

- **Mean return** `μ̂ = (1/n) Σ r_t` — the average per-period growth rate.
- **Variance** `σ̂² = (1/(n-1)) Σ (r_t - μ̂)²` — dispersion of returns around the mean.
- **Volatility** `σ̂ = sqrt(σ̂²)` — the standard deviation of returns; the market's
  "temperature." Higher volatility = larger, less predictable price swings.

Volatility is normally reported *annualized*: if returns are daily, multiply the
per-period volatility by `sqrt(252)` (252 trading days/year). This lets you compare a
simulation running in "ticks" to real-world intuition about annual volatility (e.g. 20%
per year is a fairly ordinary stock).

### A.4 Correlation and covariance (needed once you get to multi-asset / multi-agent analysis)

`Cov(X, Y) = E[(X - E[X])(Y - E[Y])]`, and correlation is covariance rescaled to
`[-1, 1]`. In this project these show up when you: (a) compare two traders' P&L streams,
(b) extend to multiple correlated assets in Phase 10, or (c) check whether two market
regimes produce statistically different volatility (a t-test/F-test on variances).

### A.5 The stochastic price model (Geometric Brownian Motion)

The canonical continuous-time model for a price is:

```
dS_t = μ S_t dt + σ S_t dW_t
```

Conceptually:

- `μ S_t dt` — a deterministic "drift" term: on average, the price grows at rate `μ` per
  unit time.
- `σ S_t dW_t` — a random "shock" term: `dW_t` is Brownian motion (think: the limit of a
  random walk with independent Gaussian increments), scaled by volatility `σ`.
- The `S_t` multiplying both terms makes moves *proportional* to price, so a $1 stock and
  a $1,000 stock with the same `μ, σ` behave the same in percentage terms.

You don't need to solve the stochastic differential equation by hand. Its exact solution,
which is what you'll actually implement, is:

```
S_{t+1} = S_t · exp[(μ - σ²/2) Δt + σ √Δt · Z_t],   Z_t ~ N(0, 1)
```

Read this as: **"next price = current price times a random log-return draw."** The
`-σ²/2` term is a technical correction (Itô's correction) so that the *expected* price
still grows at rate `μ`, even though the log-price and the price itself grow at slightly
different average rates.

This equation is exactly what `market/price_model.py` in this v0 implements.

### A.6 Validation: theory vs. simulation

Because there's no "ground truth" data set to compare against, the check is internal:
if you simulate GBM with `μ = 0.10` and `σ = 0.20` over many independent paths, the
*empirical* mean and standard deviation of the simulated log returns should converge to
`μ` and `σ` as the number of steps/paths grows (law of large numbers). This v0 includes a
small validation script (`simulation/validate_price_model.py`) that does exactly this —
run it whenever you change the price model and confirm the numbers still line up. This is
your regression test for "is the market still physically sensible."

### A.7 Portfolio accounting

For a single trader holding `q` shares with cash `C` when price is `P`:

```
Portfolio value:  V_t = C_t + q_t · P_t
```

Buying `Δq` shares at price `P` with a transaction cost rate `c`:

```
cost      = Δq · P · (1 + c)      (cost is negative cash flow)
C_{t+1}   = C_t - cost
q_{t+1}   = q_t + Δq
```

Selling is the mirror image (cash increases, position decreases, cost still eats into
proceeds). Every trade must satisfy `C_t ≥ cost` (no unfunded buying) and, if you disallow
shorting, `q_t ≥ Δq` when selling. These invariants are exactly what the unit tests in
`portfolio/` should check — "portfolios reconcile" (see spec section 11) is a hard
requirement, not a nice-to-have.

### A.8 Performance and risk metrics (used from Phase 9 onward, but defined now)

- **Total return**: `R = (V_T - V_0) / V_0`
- **Sharpe ratio**: `Sharpe = (E[R] - R_f) / σ(R)` — return per unit of risk taken,
  relative to a risk-free rate `R_f` (often 0 in a synthetic lab).
- **Maximum drawdown**: `MDD = max_t [ (Peak_t - V_t) / Peak_t ]` — the worst
  peak-to-trough loss over the run; a measure of pain, not just volatility.

These three numbers are already implemented in `portfolio/portfolio.py` in this v0 so
that even the very first experiment produces a real performance report, not just a price
chart.

### A.9 Market microstructure concepts (needed starting Phase 4–5, previewed here)

- **Order**: an instruction to trade — *market* (execute now, at whatever price is
  available) vs. *limit* (execute only at a specified price or better, otherwise rest in
  the book).
- **Order book**: two sorted lists — bids (buy limit orders, highest price first) and
  asks (sell limit orders, lowest price first). The gap between the best bid and best ask
  is the **spread**, a direct measure of liquidity cost.
- **Price-time priority**: at a given price level, the order that arrived first executes
  first. This is the fairness rule almost all real exchanges use, and it's what makes the
  matching engine deterministic and testable.
- **Matching**: when a new order's price crosses the best opposing price, a trade is
  generated for `min(order_qty, resting_qty)`, and any leftover quantity either rests in
  the book (limit) or is discarded/rejected (market order with no remaining liquidity).

None of this is implemented yet in v0 — v0 deliberately trades at the "current simulated
price" with no book, so you can validate the price/portfolio layer in isolation first.
Phase 4–5 in the main spec is where the order book gets built; do it once v0 is solid.

---

## PART B — IMPLEMENTATION GUIDE

### B.1 What "v0" means here

v0 is the minimum slice that proves the whole pipe works end to end:

```
Price generator (GBM) → Random trading agent → Portfolio accounting → Performance report
```

No order book, no matching engine, no multiple agent types yet — those come next. The
point of v0 is to have a small, fully-tested, fully-understood core before adding
complexity, per the spec's "build incrementally" rule (section 6).

### B.2 What ships with this document

```
quant_market_lab_v0/
├── docs/
│   └── THEORY_AND_GUIDE.md        ← this file
├── market/
│   └── price_model.py             ← GBM path generator
├── portfolio/
│   └── portfolio.py               ← cash/position/P&L/Sharpe/drawdown accounting
├── agents/
│   └── random_agent.py            ← baseline random buy/sell/hold trader
├── simulation/
│   ├── run_v0.py                  ← wires everything together, produces CSV + chart
│   └── validate_price_model.py    ← theory-vs-simulation sanity check (A.6)
├── outputs/                       ← generated CSVs / charts land here when you run it
└── requirements.txt
```

Everything is plain Python + NumPy/Pandas/Matplotlib — no framework, no database yet
(SQLite comes later, once you're logging many experiments and want to query them, per
spec section 8).

### B.3 How to run it

```bash
cd quant_market_lab_v0
pip install -r requirements.txt

# 1. Confirm the price model is theoretically sound
python simulation/validate_price_model.py

# 2. Run the actual v0 milestone: price -> trader -> portfolio -> report
python simulation/run_v0.py
```

`run_v0.py` will print a performance report (final value, return, volatility, Sharpe,
max drawdown) and write `outputs/price_path.csv` and `outputs/v0_summary.png`.

### B.4 Reading the code as a checklist

Use these three files as your "did I actually implement the theory correctly" checklist:

1. **`price_model.py`** should match A.5 exactly: exponent of `(μ - σ²/2)Δt + σ√Δt·Z`.
   If you perturb `σ` and the output volatility doesn't move the way you'd expect,
   something is wrong here — check with `validate_price_model.py` first.
2. **`portfolio.py`** should never let cash go negative or shares go negative (unless you
   explicitly enable shorting), and `value == cash + position * price` must hold after
   every single trade. This is the "portfolios reconcile" success criterion from spec
   section 11.
3. **`random_agent.py`** should be dumb on purpose. It exists as the *baseline* every
   future, smarter agent (momentum, mean-reversion, market maker, informed trader) will be
   compared against. Resist the urge to make it clever.

### B.5 The next 4 steps after v0 (mapping onto the main spec's phases)

| Step | What to add | Spec phase |
|------|-------------|------------|
| v1 | A second agent type (momentum) and a way to compare two agents' Sharpe/drawdown on the *same* price path (shared random seed) | Phase 6 (partial) |
| v2 | Replace "trade at current price" with real `Order` objects (market/limit) and a matching function against a single best bid/ask, still no full book | Phase 4 |
| v3 | Full limit order book with price-time priority, partial fills, cancellations | Phase 5 |
| v4 | Multiple agents submitting orders into the same book each tick; price now *emerges* from matching instead of being exogenously generated | Phase 7 |

Only after v4 works should you move to the controlled experiments in spec section 8
(liquidity levels, market-maker counts, herding, informed traders, transaction costs) —
those experiments require a real order book to be meaningful, since "liquidity" and
"spread" aren't defined without one.

### B.6 Reproducibility rule (non-negotiable from the start)

Every run must accept a `seed` parameter and pass it through to every source of
randomness (`numpy.random.default_rng(seed)`), so identical `(seed, params, agents)`
always produce identical output. This is checked in v0 already — see `run_v0.py`'s
`--seed` argument — and must be preserved as complexity is added. Without this,
"comparing experiments" (spec section 8) is not scientifically valid.

### B.7 Suggested immediate next actions

1. Run v0 as-is, confirm the printed Sharpe/drawdown/return numbers look sane for
   `μ=0.08, σ=0.25` over 500 ticks.
2. Change `σ` to `0.05` and `0.50` and re-run — confirm volatility and drawdown move in
   the expected direction. This is your first "experiment," in miniature.
3. Only then start on v1 (second agent type) from the table above.

"""
Portfolio / accounting engine.

Tracks cash, position, trade history, and derives performance & risk metrics.
See docs/THEORY_AND_GUIDE.md sections A.7 and A.8.
"""

from dataclasses import dataclass, field
import numpy as np


class InsufficientFundsError(Exception):
    pass


class InsufficientSharesError(Exception):
    pass


@dataclass
class Portfolio:
    cash: float
    position: float = 0.0
    transaction_cost_rate: float = 0.0005  # 5 bps per trade, tweak in experiments
    allow_shorting: bool = False

    trade_log: list = field(default_factory=list)
    value_history: list = field(default_factory=list)

    def value(self, price: float) -> float:
        return self.cash + self.position * price

    def buy(self, qty: float, price: float, t: int):
        if qty <= 0:
            return
        cost = qty * price * (1 + self.transaction_cost_rate)
        if cost > self.cash + 1e-9:
            # Can't afford it: clip to what's affordable instead of crashing the sim.
            qty = self.cash / (price * (1 + self.transaction_cost_rate))
            cost = qty * price * (1 + self.transaction_cost_rate)
            if qty <= 0:
                return
        self.cash -= cost
        self.position += qty
        self.trade_log.append(dict(t=t, side="BUY", qty=qty, price=price, cost=cost))

    def sell(self, qty: float, price: float, t: int):
        if qty <= 0:
            return
        if not self.allow_shorting and qty > self.position + 1e-9:
            qty = max(self.position, 0.0)
            if qty <= 0:
                return
        proceeds = qty * price * (1 - self.transaction_cost_rate)
        self.cash += proceeds
        self.position -= qty
        self.trade_log.append(dict(t=t, side="SELL", qty=qty, price=price, proceeds=proceeds))

    def record(self, price: float):
        self.value_history.append(self.value(price))

    # ---- performance & risk metrics (A.8) ----

    def total_return(self) -> float:
        v = np.array(self.value_history)
        if len(v) < 2 or v[0] == 0:
            return 0.0
        return (v[-1] - v[0]) / v[0]

    def volatility(self, periods_per_year: int = 252) -> float:
        v = np.array(self.value_history)
        if len(v) < 3:
            return 0.0
        r = np.diff(v) / v[:-1]
        return float(np.std(r, ddof=1) * np.sqrt(periods_per_year))

    def sharpe_ratio(self, risk_free_rate: float = 0.0, periods_per_year: int = 252) -> float:
        v = np.array(self.value_history)
        if len(v) < 3:
            return 0.0
        r = np.diff(v) / v[:-1]
        excess = r - risk_free_rate / periods_per_year
        std = np.std(excess, ddof=1)
        if std == 0:
            return 0.0
        return float(np.mean(excess) / std * np.sqrt(periods_per_year))

    def max_drawdown(self) -> float:
        v = np.array(self.value_history)
        if len(v) < 2:
            return 0.0
        peak = np.maximum.accumulate(v)
        drawdown = (peak - v) / peak
        return float(np.max(drawdown))

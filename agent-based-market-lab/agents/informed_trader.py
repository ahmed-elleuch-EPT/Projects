"""
Informed trader (spec Phase 6, Agent 5).

Unlike every other agent, the informed trader has access to a private
signal: the true "fundamental value" process the market is (unknowingly)
trying to discover. It does not see the order book any differently from
anyone else -- it simply knows something the rest of the market does not.

This agent exists to let the project study price discovery and adverse
selection (RQ1, RQ2): does the market's traded price converge closer to the
fundamental value when an informed trader is present? Does the market
maker's profitability suffer as a result (the classic "informed trader
picks off stale quotes" effect)?

The fundamental value series is generated exogenously (reusing the v0 GBM
price generator, see market/price_model.py) and handed directly to this
agent at construction -- it is NOT placed in the shared `context` dict that
other agents read, so other agents genuinely cannot see it.
"""

from dataclasses import dataclass
import numpy as np

from agents.base_agent import BaseAgent
from orderbook.order import Order


@dataclass
class InformedTraderParams:
    lot_size: float = 10.0
    threshold: float = 0.5   # minimum $ mispricing before acting (avoids noise-chasing)


class InformedTrader(BaseAgent):
    def __init__(self, trader_id: str, fundamental_values: np.ndarray,
                 params: InformedTraderParams):
        super().__init__(trader_id)
        self.fundamental_values = fundamental_values
        self.params = params

    def generate_orders(self, context: dict) -> list[Order]:
        t = context["tick"]
        last_price = context["last_price"]
        if last_price is None or t >= len(self.fundamental_values):
            return []

        fair_value = self.fundamental_values[t]
        mispricing = fair_value - last_price   # positive => market is too cheap

        if abs(mispricing) < self.params.threshold:
            return []

        side = "BUY" if mispricing > 0 else "SELL"
        return [Order(trader_id=self.trader_id, side=side, order_type="MARKET",
                       qty=self.params.lot_size)]

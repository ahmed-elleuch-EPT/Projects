"""
Random trader — the baseline agent (spec Phase 6, Agent 1).

Deliberately dumb: each tick, flips a biased coin to buy, sell, or hold a fixed
lot size using a MARKET order. Exists so that every smarter agent has
something trivial to beat.

NOTE: kept for backwards compatibility with v0 (run_v0.py uses .decide()).
For the order-book simulation (run_v1.py), see RandomOrderAgent below, which
implements the BaseAgent interface and emits real Order objects.
"""

from dataclasses import dataclass
import numpy as np

from agents.base_agent import BaseAgent
from orderbook.order import Order


@dataclass
class RandomAgentParams:
    lot_size: float = 10.0
    p_buy: float = 0.34
    p_sell: float = 0.34
    # remaining probability mass (1 - p_buy - p_sell) is "hold"
    seed: int | None = None


class RandomAgent:
    """v0-style agent: returns a decision string, no order object."""

    def __init__(self, params: RandomAgentParams):
        self.params = params
        self.rng = np.random.default_rng(params.seed)

    def decide(self) -> str:
        """Returns 'BUY', 'SELL', or 'HOLD'."""
        u = self.rng.random()
        if u < self.params.p_buy:
            return "BUY"
        elif u < self.params.p_buy + self.params.p_sell:
            return "SELL"
        return "HOLD"


class RandomOrderAgent(BaseAgent):
    """v1-style agent: submits real MARKET orders into the order book."""

    def __init__(self, trader_id: str, params: RandomAgentParams):
        super().__init__(trader_id)
        self.params = params
        self.rng = np.random.default_rng(params.seed)

    def generate_orders(self, context: dict) -> list[Order]:
        u = self.rng.random()
        if u < self.params.p_buy:
            side = "BUY"
        elif u < self.params.p_buy + self.params.p_sell:
            side = "SELL"
        else:
            return []
        return [Order(trader_id=self.trader_id, side=side, order_type="MARKET",
                       qty=self.params.lot_size)]

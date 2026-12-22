"""
Mean-reversion trader (spec Phase 6, Agent 3).

Computes a z-score of the current price relative to its recent rolling
mean/std. If price is unusually high (z > threshold), bet on reversion down
(SELL); if unusually low (z < -threshold), bet on reversion up (BUY).
"""

from dataclasses import dataclass
import numpy as np

from agents.base_agent import BaseAgent
from orderbook.order import Order


@dataclass
class MeanReversionAgentParams:
    lookback: int = 20
    z_threshold: float = 1.5
    lot_size: float = 10.0


class MeanReversionAgent(BaseAgent):
    def __init__(self, trader_id: str, params: MeanReversionAgentParams):
        super().__init__(trader_id)
        self.params = params

    def generate_orders(self, context: dict) -> list[Order]:
        history = context["price_history"]
        n = self.params.lookback
        if len(history) < n:
            return []

        window = np.array(history[-n:])
        mean, std = window.mean(), window.std()
        if std < 1e-9:
            return []

        z = (history[-1] - mean) / std

        if z > self.params.z_threshold:
            side = "SELL"
        elif z < -self.params.z_threshold:
            side = "BUY"
        else:
            return []

        return [Order(trader_id=self.trader_id, side=side, order_type="MARKET",
                       qty=self.params.lot_size)]

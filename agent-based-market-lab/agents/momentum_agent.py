"""
Momentum trader (spec Phase 6, Agent 2).

Looks at the recent return over a lookback window. If the market has been
trending up, buy (bet the trend continues); if trending down, sell.
Uses MARKET orders -> takes liquidity rather than providing it.
"""

from dataclasses import dataclass

from agents.base_agent import BaseAgent
from orderbook.order import Order


@dataclass
class MomentumAgentParams:
    lookback: int = 10
    threshold: float = 0.002   # minimum |return| over lookback to act on (0.2%)
    lot_size: float = 10.0


class MomentumAgent(BaseAgent):
    def __init__(self, trader_id: str, params: MomentumAgentParams):
        super().__init__(trader_id)
        self.params = params

    def generate_orders(self, context: dict) -> list[Order]:
        history = context["price_history"]
        n = self.params.lookback
        if len(history) <= n:
            return []

        ret = history[-1] / history[-1 - n] - 1.0

        if ret > self.params.threshold:
            side = "BUY"
        elif ret < -self.params.threshold:
            side = "SELL"
        else:
            return []

        return [Order(trader_id=self.trader_id, side=side, order_type="MARKET",
                       qty=self.params.lot_size)]

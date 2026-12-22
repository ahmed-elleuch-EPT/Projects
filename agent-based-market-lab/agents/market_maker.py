"""
Market maker (spec Phase 6, Agent 4).

Unlike the other agents, the market maker provides liquidity rather than
taking it: each tick it posts a fresh LIMIT bid and LIMIT ask around a
reference price, attempting to profit from the spread. Its own resting
orders from the previous tick are cancelled first (the simulation loop does
this for every agent before calling generate_orders, so stale quotes never
pile up).

Reference price priority: last traded price, else current book mid, else a
configured fallback (used only to bootstrap the very first tick, before any
trades or quotes exist).
"""

from dataclasses import dataclass

from agents.base_agent import BaseAgent
from orderbook.order import Order


@dataclass
class MarketMakerParams:
    half_spread_bps: float = 20.0   # 20 bps = 0.20% on each side
    quote_size: float = 20.0
    fallback_price: float = 100.0


class MarketMaker(BaseAgent):
    def __init__(self, trader_id: str, params: MarketMakerParams):
        super().__init__(trader_id)
        self.params = params

    def generate_orders(self, context: dict) -> list[Order]:
        ref = context["last_price"] or context["mid_price"] or self.params.fallback_price
        half_spread = ref * (self.params.half_spread_bps / 10_000.0)

        bid_price = round(ref - half_spread, 2)
        ask_price = round(ref + half_spread, 2)

        return [
            Order(trader_id=self.trader_id, side="BUY", order_type="LIMIT",
                  price=bid_price, qty=self.params.quote_size),
            Order(trader_id=self.trader_id, side="SELL", order_type="LIMIT",
                  price=ask_price, qty=self.params.quote_size),
        ]

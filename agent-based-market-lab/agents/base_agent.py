"""
Base agent interface (spec Phase 6).

Every agent implements generate_orders(context) -> list[Order]. Agents do NOT
touch portfolios or the book directly -- they only propose orders; the
simulation loop is responsible for submitting them to the matching engine and
applying resulting trades to portfolios. This keeps agents pure/testable.

`context` is a dict built fresh each tick by the simulation loop with keys:
    tick            : int
    last_price      : float | None   (price of the most recent trade, or a
                                       fallback reference price if no trades yet)
    best_bid        : float | None
    best_ask        : float | None
    mid_price       : float | None
    price_history   : list[float]    (trade prices so far, oldest first)
"""

from abc import ABC, abstractmethod
from orderbook.order import Order


class BaseAgent(ABC):
    def __init__(self, trader_id: str):
        self.trader_id = trader_id

    @abstractmethod
    def generate_orders(self, context: dict) -> list[Order]:
        ...

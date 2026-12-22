"""
Order representation (spec Phase 4).

An order is just data -- it doesn't know how to match itself. Matching logic
lives in matching_engine.py; storage/priority logic lives in order_book.py.
"""

from dataclasses import dataclass, field
from itertools import count

_id_counter = count(1)


def next_order_id() -> int:
    return next(_id_counter)


@dataclass
class Order:
    trader_id: str
    side: str          # "BUY" or "SELL"
    order_type: str    # "MARKET" or "LIMIT"
    qty: float
    price: float | None = None   # None for MARKET orders
    order_id: int = field(default_factory=next_order_id)
    timestamp: int = 0
    filled_qty: float = 0.0
    status: str = "OPEN"   # OPEN, PARTIAL, FILLED, CANCELLED

    @property
    def remaining_qty(self) -> float:
        return self.qty - self.filled_qty

    def __post_init__(self):
        if self.side not in ("BUY", "SELL"):
            raise ValueError(f"Invalid side: {self.side}")
        if self.order_type not in ("MARKET", "LIMIT"):
            raise ValueError(f"Invalid order_type: {self.order_type}")
        if self.order_type == "LIMIT" and self.price is None:
            raise ValueError("LIMIT orders require a price")


@dataclass
class Trade:
    trade_id: int
    buy_order_id: int
    sell_order_id: int
    buy_trader: str
    sell_trader: str
    price: float
    qty: float
    timestamp: int


_trade_id_counter = count(1)


def next_trade_id() -> int:
    return next(_trade_id_counter)

"""
Limit order book (spec Phase 5).

Maintains resting LIMIT orders on two sides:
  - bids: buy orders,  best = HIGHEST price
  - asks: sell orders, best = LOWEST price

Within a price level, orders are stored in a FIFO deque -> price-time priority:
the order that arrived first at a given price is filled first.
"""

from collections import deque, defaultdict
from .order import Order


class OrderBook:
    def __init__(self):
        self.bids: dict[float, deque[Order]] = defaultdict(deque)
        self.asks: dict[float, deque[Order]] = defaultdict(deque)
        # order_id -> (side, price) for O(1) cancellation lookup
        self._location: dict[int, tuple[str, float]] = {}

    # ---- book state ----

    def best_bid(self) -> float | None:
        levels = [p for p, q in self.bids.items() if q]
        return max(levels) if levels else None

    def best_ask(self) -> float | None:
        levels = [p for p, q in self.asks.items() if q]
        return min(levels) if levels else None

    def mid_price(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is not None and ba is not None:
            return (bb + ba) / 2
        return bb if bb is not None else ba

    def spread(self) -> float | None:
        bb, ba = self.best_bid(), self.best_ask()
        if bb is not None and ba is not None:
            return ba - bb
        return None

    def depth_snapshot(self, levels: int = 5) -> dict:
        bid_levels = sorted(
            ((p, sum(o.remaining_qty for o in q)) for p, q in self.bids.items() if q),
            key=lambda x: -x[0],
        )[:levels]
        ask_levels = sorted(
            ((p, sum(o.remaining_qty for o in q)) for p, q in self.asks.items() if q),
            key=lambda x: x[0],
        )[:levels]
        return {"bids": bid_levels, "asks": ask_levels}

    # ---- book mutation (used internally by the matching engine) ----

    def _rest(self, order: Order):
        book = self.bids if order.side == "BUY" else self.asks
        book[order.price].append(order)
        self._location[order.order_id] = (order.side, order.price)

    def cancel(self, order_id: int) -> bool:
        loc = self._location.pop(order_id, None)
        if loc is None:
            return False
        side, price = loc
        book = self.bids if side == "BUY" else self.asks
        q = book.get(price)
        if not q:
            return False
        for o in list(q):
            if o.order_id == order_id:
                o.status = "CANCELLED"
                q.remove(o)
                return True
        return False

    def cancel_all_for_trader(self, trader_id: str):
        for order_id, (side, price) in list(self._location.items()):
            book = self.bids if side == "BUY" else self.asks
            q = book.get(price)
            if not q:
                continue
            for o in list(q):
                if o.order_id == order_id and o.trader_id == trader_id:
                    o.status = "CANCELLED"
                    q.remove(o)
                    del self._location[order_id]

    def _pop_filled(self, order: Order):
        """Remove a fully-filled resting order from its book location."""
        self._location.pop(order.order_id, None)

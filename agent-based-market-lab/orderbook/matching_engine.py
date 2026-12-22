"""
Matching engine (spec Phase 5).

Takes an incoming order and an OrderBook, walks the opposing side in
price-time priority, generates Trade records, and either rests the
unfilled remainder (LIMIT orders) or drops it (MARKET orders with
insufficient liquidity).
"""

from .order import Order, Trade, next_trade_id
from .order_book import OrderBook


class MatchingEngine:
    def submit(self, order: Order, book: OrderBook, timestamp: int) -> list[Trade]:
        order.timestamp = timestamp
        if order.side == "BUY":
            trades = self._match_buy(order, book, timestamp)
        else:
            trades = self._match_sell(order, book, timestamp)

        # Update status
        if order.remaining_qty <= 1e-9:
            order.status = "FILLED"
        elif order.filled_qty > 0:
            order.status = "PARTIAL"
        else:
            order.status = "OPEN"

        # Rest unfilled LIMIT orders; MARKET orders never rest (unfilled = lost)
        if order.order_type == "LIMIT" and order.remaining_qty > 1e-9 \
                and order.status != "CANCELLED":
            book._rest(order)

        return trades

    def _match_buy(self, order: Order, book: OrderBook, ts: int) -> list[Trade]:
        trades = []
        while order.remaining_qty > 1e-9:
            best_ask = book.best_ask()
            if best_ask is None:
                break
            if order.order_type == "LIMIT" and order.price < best_ask:
                break  # doesn't cross -> rest the remainder
            resting_q = book.asks[best_ask]
            if not resting_q:
                break
            resting = resting_q[0]
            fill_qty = min(order.remaining_qty, resting.remaining_qty)

            trade = Trade(
                trade_id=next_trade_id(),
                buy_order_id=order.order_id,
                sell_order_id=resting.order_id,
                buy_trader=order.trader_id,
                sell_trader=resting.trader_id,
                price=best_ask,       # resting order sets the trade price
                qty=fill_qty,
                timestamp=ts,
            )
            trades.append(trade)

            order.filled_qty += fill_qty
            resting.filled_qty += fill_qty

            if resting.remaining_qty <= 1e-9:
                resting.status = "FILLED"
                resting_q.popleft()
                book._pop_filled(resting)
            else:
                resting.status = "PARTIAL"

        return trades

    def _match_sell(self, order: Order, book: OrderBook, ts: int) -> list[Trade]:
        trades = []
        while order.remaining_qty > 1e-9:
            best_bid = book.best_bid()
            if best_bid is None:
                break
            if order.order_type == "LIMIT" and order.price > best_bid:
                break
            resting_q = book.bids[best_bid]
            if not resting_q:
                break
            resting = resting_q[0]
            fill_qty = min(order.remaining_qty, resting.remaining_qty)

            trade = Trade(
                trade_id=next_trade_id(),
                buy_order_id=resting.order_id,
                sell_order_id=order.order_id,
                buy_trader=resting.trader_id,
                sell_trader=order.trader_id,
                price=best_bid,
                qty=fill_qty,
                timestamp=ts,
            )
            trades.append(trade)

            order.filled_qty += fill_qty
            resting.filled_qty += fill_qty

            if resting.remaining_qty <= 1e-9:
                resting.status = "FILLED"
                resting_q.popleft()
                book._pop_filled(resting)
            else:
                resting.status = "PARTIAL"

        return trades

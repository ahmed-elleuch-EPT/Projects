"""
Order book / matching engine correctness checks.

Not a full pytest suite (that belongs in tests/ once the project grows) --
this is a quick, readable script you can run any time you touch
orderbook/*.py, to confirm the core guarantees still hold:

  1. Price-time priority: at the same price, first-in order fills first.
  2. Partial fills: a large incoming order can consume multiple resting
     orders and leave a partially-filled remainder.
  3. Non-crossing limit orders rest in the book instead of executing.
  4. Cancellation actually removes an order from the book.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from orderbook.order import Order
from orderbook.order_book import OrderBook
from orderbook.matching_engine import MatchingEngine


def check(name, condition):
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}")
    return condition


def main():
    all_passed = True
    engine = MatchingEngine()

    # --- 1. price-time priority ---
    book = OrderBook()
    o1 = Order(trader_id="seller_A", side="SELL", order_type="LIMIT", price=100.0, qty=10)
    o2 = Order(trader_id="seller_B", side="SELL", order_type="LIMIT", price=100.0, qty=10)
    engine.submit(o1, book, timestamp=0)
    engine.submit(o2, book, timestamp=1)  # same price, arrived second

    buy = Order(trader_id="buyer_A", side="BUY", order_type="MARKET", qty=10)
    trades = engine.submit(buy, book, timestamp=2)
    all_passed &= check(
        "Price-time priority: first resting order fills first",
        len(trades) == 1 and trades[0].sell_trader == "seller_A",
    )

    # --- 2. partial fill across multiple resting orders ---
    book2 = OrderBook()
    engine.submit(Order(trader_id="s1", side="SELL", order_type="LIMIT", price=101.0, qty=5),
                  book2, timestamp=0)
    engine.submit(Order(trader_id="s2", side="SELL", order_type="LIMIT", price=101.0, qty=5),
                  book2, timestamp=1)
    big_buy = Order(trader_id="big_buyer", side="BUY", order_type="MARKET", qty=8)
    trades2 = engine.submit(big_buy, book2, timestamp=2)
    total_filled = sum(t.qty for t in trades2)
    remaining_ask_qty = sum(o.remaining_qty for o in book2.asks[101.0])
    all_passed &= check(
        "Partial fill: 8-qty buy consumes 5 (s1) + 3 (s2), leaves 2 resting",
        total_filled == 8 and abs(remaining_ask_qty - 2.0) < 1e-9,
    )

    # --- 3. non-crossing limit order rests instead of executing ---
    book3 = OrderBook()
    engine.submit(Order(trader_id="s3", side="SELL", order_type="LIMIT", price=105.0, qty=10),
                  book3, timestamp=0)
    passive_buy = Order(trader_id="b3", side="BUY", order_type="LIMIT", price=100.0, qty=10)
    trades3 = engine.submit(passive_buy, book3, timestamp=1)
    all_passed &= check(
        "Non-crossing limit order rests with zero trades",
        len(trades3) == 0 and book3.best_bid() == 100.0,
    )

    # --- 4. cancellation removes the order ---
    book4 = OrderBook()
    resting = Order(trader_id="s4", side="SELL", order_type="LIMIT", price=110.0, qty=10)
    engine.submit(resting, book4, timestamp=0)
    cancelled = book4.cancel(resting.order_id)
    all_passed &= check(
        "Cancellation removes the order from the book",
        cancelled and book4.best_ask() is None,
    )

    print()
    print("ALL CHECKS PASSED" if all_passed else "SOME CHECKS FAILED")


if __name__ == "__main__":
    main()

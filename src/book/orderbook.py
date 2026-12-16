"""A small L2 (market-by-price) order book on a sorted dict: price -> total quantity at that price.

* apply():   a depth diff sets the new total at a price; 0 removes the level.
* prune():   keeps the `max_depth` levels nearest the touch. The diff stream never says when far
             levels vanish, so pruning clears stale "ghost" levels.
* uncross(): if best bid >= best ask, the side that was not just updated is treated as stale at the
             crossing prices and removed."""
from __future__ import annotations

from itertools import islice

from sortedcontainers import SortedDict


class L2Book:
    def __init__(self, max_depth: int | None = 1000):
        self.bids: SortedDict = SortedDict()  # ascending; best bid is the LAST key
        self.asks: SortedDict = SortedDict()  # ascending; best ask is the FIRST key
        self.max_depth = max_depth
        self.last_update_id: int | None = None

    # ----- state changes -----
    def clear(self) -> None:
        self.bids.clear()
        self.asks.clear()
        self.last_update_id = None

    def load_snapshot(self, bid_px, bid_qty, ask_px, ask_qty, last_update_id: int) -> None:
        self.clear()
        for p, q in zip(bid_px, bid_qty):
            if q > 0:
                self.bids[float(p)] = float(q)
        for p, q in zip(ask_px, ask_qty):
            if q > 0:
                self.asks[float(p)] = float(q)
        self.last_update_id = int(last_update_id)
        self.prune()

    def apply(self, is_bid: bool, price: float, qty: float) -> None:
        side = self.bids if is_bid else self.asks
        if qty <= 0.0:
            side.pop(price, None)
        else:
            side[price] = qty

    def prune(self) -> int:
        """Drop levels beyond max_depth from the touch. Returns levels removed."""
        if not self.max_depth:
            return 0
        removed = 0
        while len(self.bids) > self.max_depth:
            self.bids.popitem(0)    # lowest bid = furthest from touch
            removed += 1
        while len(self.asks) > self.max_depth:
            self.asks.popitem(-1)   # highest ask = furthest from touch
            removed += 1
        return removed

    def uncross(self, bid_touched: bool, ask_touched: bool) -> tuple[int, bool]:
        """Resolve a crossed book. Returns (levels_removed, unresolved)."""
        if not self.is_crossed():
            return 0, False
        removed = 0
        if bid_touched and not ask_touched:
            bb = self.bids.peekitem(-1)[0]
            while self.asks and self.asks.peekitem(0)[0] <= bb:
                self.asks.popitem(0)
                removed += 1
        elif ask_touched and not bid_touched:
            ba = self.asks.peekitem(0)[0]
            while self.bids and self.bids.peekitem(-1)[0] >= ba:
                self.bids.popitem(-1)
                removed += 1
        else:
            return 0, True  # ambiguous: both or neither side updated
        return removed, False

    # ----- queries -----
    def is_crossed(self) -> bool:
        return bool(self.bids) and bool(self.asks) and self.bids.peekitem(-1)[0] >= self.asks.peekitem(0)[0]

    def best_bid(self) -> tuple[float, float]:
        return self.bids.peekitem(-1) if self.bids else (float("nan"), 0.0)

    def best_ask(self) -> tuple[float, float]:
        return self.asks.peekitem(0) if self.asks else (float("nan"), 0.0)

    def top(self, n: int = 10) -> tuple[list[tuple[float, float]], list[tuple[float, float]]]:
        """Top n levels per side, best first."""
        bids = [(p, self.bids[p]) for p in islice(reversed(self.bids), n)]
        asks = [(p, self.asks[p]) for p in islice(self.asks, n)]
        return bids, asks

    def depth(self, n: int = 5) -> tuple[float, float]:
        """Total quantity over the top n levels of each side."""
        bq = sum(self.bids[p] for p in islice(reversed(self.bids), n))
        aq = sum(self.asks[p] for p in islice(self.asks, n))
        return bq, aq

    def __repr__(self) -> str:
        bids, asks = self.top(5)
        return f"L2Book(bids={bids}, asks={asks}, luid={self.last_update_id})"

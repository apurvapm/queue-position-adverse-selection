from src.book.orderbook import L2Book


def make_book(max_depth=None):
    b = L2Book(max_depth=max_depth)
    b.load_snapshot([100.0, 99.0, 98.0], [1.0, 2.0, 3.0], [101.0, 102.0, 103.0], [1.5, 2.5, 3.5], last_update_id=10)
    return b


def test_snapshot_and_best():
    b = make_book()
    assert b.best_bid() == (100.0, 1.0)
    assert b.best_ask() == (101.0, 1.5)
    bids, asks = b.top(2)
    assert bids == [(100.0, 1.0), (99.0, 2.0)]
    assert asks == [(101.0, 1.5), (102.0, 2.5)]
    assert b.depth(2) == (3.0, 4.0)


def test_apply_sets_total_and_zero_removes():
    b = make_book()
    b.apply(True, 100.0, 4.0)          # new total, not a delta
    assert b.best_bid() == (100.0, 4.0)
    b.apply(True, 100.0, 0.0)          # remove level
    assert b.best_bid() == (99.0, 2.0)
    b.apply(False, 100.5, 0.7)         # new better ask
    assert b.best_ask() == (100.5, 0.7)


def test_prune_keeps_levels_nearest_touch():
    b = make_book(max_depth=2)
    assert list(b.bids.keys()) == [99.0, 100.0]
    assert list(b.asks.keys()) == [101.0, 102.0]
    b.apply(True, 97.0, 1.0)
    assert b.prune() == 1
    assert 97.0 not in b.bids


def test_uncross_removes_stale_opposite_side():
    b = make_book()
    b.apply(True, 102.0, 1.0)          # aggressive new bid above two asks -> those asks are stale
    assert b.is_crossed()
    removed, unresolved = b.uncross(bid_touched=True, ask_touched=False)
    assert (removed, unresolved) == (2, False)
    assert b.best_ask() == (103.0, 3.5)
    assert not b.is_crossed()


def test_uncross_ambiguous_is_reported():
    b = make_book()
    b.apply(True, 102.0, 1.0)
    b.apply(False, 101.5, 1.0)
    assert b.uncross(True, True) == (0, True)

from datetime import date

import numpy as np
import polars as pl

from src.models import nonlinear as N


def test_trees_find_an_interaction_the_linear_model_cannot():
    # the move is up when queue_imb and ofi_1s have the same sign: a pure interaction (XOR-like)
    rng = np.random.default_rng(0)
    parts = []
    for k, d in enumerate((date(2025, 1, 1), date(2025, 2, 1), date(2025, 3, 1))):
        n = 4000
        cols = {f: rng.normal(size=n) for f in N.PLUS}
        y = np.where(np.sign(cols["queue_imb"]) == np.sign(cols["ofi_1s"]), 1.0, -1.0)
        parts.append(pl.DataFrame({**cols, "dmid_1s": y, "ts": np.arange(n) * 1000, "day": [d] * n}))
    wf = N.walk_forward(pl.concat(parts), 1_000, verbose=False)
    assert wf.height == 2
    assert (wf["auc_logistic"] < 0.6).all()
    assert (wf["auc_gbt"] > 0.95).all() and (wf["auc_gbt_plus"] > 0.95).all()


def test_order_value_label():
    from src.models.order_ev import label
    df = pl.DataFrame({"t0": [0, 1000, 2000], "price": [100.0, 100.0, 100.0],
                       "fill_ms_pess": [1_000.0, None, 9_000.0],          # filled at 1 s / never / at 9 s
                       "mo_5s_pess": [3.0, None, 7.0]})
    out = label(df, "pess", window_s=5, markout_s=5, fee_bps=0.0)
    assert out["filled"].to_list() == [True, False, False]
    assert out["value"].to_list() == [3.0, 0.0, 0.0]       # a fill after the 5 s window counts as cancelled

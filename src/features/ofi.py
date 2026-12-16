"""Order-flow imbalance (OFI), Cont, Kukanov & Stoikov (2014).

For consecutive top-of-book states n-1 -> n:

    e_n =  1{Pb_n >= Pb_{n-1}} * qb_n  -  1{Pb_n <= Pb_{n-1}} * qb_{n-1}
         - 1{Pa_n <= Pa_{n-1}} * qa_n  +  1{Pa_n >= Pa_{n-1}} * qa_{n-1}

Positive e_n = net buying pressure at the touch (bid grew / ask shrank).
"""
from __future__ import annotations

import polars as pl


def ofi_expr(bid: str = "best_bid", bq: str = "bid_qty", ask: str = "best_ask", aq: str = "ask_qty") -> pl.Expr:
    pb, pb0 = pl.col(bid), pl.col(bid).shift(1)
    qb, qb0 = pl.col(bq), pl.col(bq).shift(1)
    pa, pa0 = pl.col(ask), pl.col(ask).shift(1)
    qa, qa0 = pl.col(aq), pl.col(aq).shift(1)
    e = (
        pl.when(pb >= pb0).then(qb).otherwise(0.0)
        - pl.when(pb <= pb0).then(qb0).otherwise(0.0)
        - pl.when(pa <= pa0).then(qa).otherwise(0.0)
        + pl.when(pa >= pa0).then(qa0).otherwise(0.0)
    )
    return e.fill_null(0.0).alias("ofi")

# LOB Intelligence: can passive market making on BTCUSDT make money?

Can you make money by posting small limit orders on the Binance BTCUSDT perpetual and collecting the spread?
I tried to find out. I rebuilt the order book from raw exchange data for 24 days and replayed it with
0.001 BTC orders, then tested every idea on days the models had never seen.

## Summary

At the back of the queue, it loses money, even with zero fees. A resting order at the back of the queue
gets filled when the whole price level is swept, and sweeps usually keep going.

- Real makers lose about 49 ticks ($0.10 each) per fill, 5 s after the fill. Every simulated strategy,
  model filter and exit rule I tested also loses on unseen days.
- The only positive cases need queue priority: orders that are first in line, either because they
  created a new best price or because the agent is idealised to have nobody ahead. That is a question of
  speed, and a better signal can't buy it.
- Some things are predictable: the direction of the next second (AUC 0.88), and whether a fill reverses
  within 1-5 s (AUC 0.74-0.85). Both fail to pay, because the misses are much larger than the 1-tick wins.
- OKX and Binance spot lead Binance futures by a few hundred milliseconds. The lead is worth a few ticks,
  far below the ~400-tick taker fee.

All results are walk-forward (trained on earlier days, tested on later ones) on 24 Tardis free days,
2025-01-01 to 2026-12-01, unless a section says otherwise.

## Data and infrastructure

Everything runs on an order book rebuilt message by message from raw exchange data.

- **Data:** Tardis.dev free first-of-month days for Binance USD-M BTCUSDT (L2 depth diffs, trades,
  snapshots), 24 days. The feed sends an update about every 52 ms until mid-2026 and every 26 ms after.
  Trades from Binance spot, Bybit, OKX and Coinbase were added for the lead-lag test.
- **Book reconstruction:** start from a snapshot, apply diffs, prune deep levels. Checked against later
  snapshots and against trades: 97-99% of trades agree with the rebuilt book. A "book valid" flag marks
  stretches where the recorder lagged.
- **Fast replay:** a numba version on a dense price grid replays a day in 30 s to 3 min on a laptop,
  50-100 times faster than the first Python version, with identical output.
- **Queue simulation:** shadow orders of 0.001 BTC, kept outside the book, with the size ahead of them
  tracked. L2 data hides where cancels happen, so four rules bound it: pess (cancels behind us), mix,
  prop and opt (cancels ahead of us). On LOBSTER equity data with full order IDs, pess had the smallest
  error on deep queues, so it is the default.
- **Level history:** for every real trade, a backward replay of its price level gives the window in
  which the filled maker order must have been placed (pess and opt bounds).
- **Backtest:** event-driven agents with 20 ms latency, a 0.005 BTC position limit, requoting, and PnL at
  0, 1 and 2 bps maker fee. No rebate is assumed.

## Prediction baselines

The book predicts the next second well and the next 30 seconds only slightly, so any edge is short-lived.

| Horizon | Direction hit rate | AUC |
|---|---|---|
| 1 s | 0.806 | 0.880 |
| 5 s | 0.687 | 0.745 |
| 30 s | 0.572 | 0.598 |

Features: queue imbalance, depth imbalance over 5 levels, order-flow imbalance over 1 s and 5 s, trade
imbalance, microprice deviation and spread. Order-flow imbalance is scaled by the median touch size of
the past hour, so every feature uses only the past. Gradient-boosted trees match the linear model at 1 s
(AUC 0.854 vs 0.856 on one fold) and add nothing at 30 s.

## Fills, markouts and the backtest

Resting at the touch gets filled often and loses on almost every fill. Filters cut the number of fills;
the loss per fill stays the same.

- **Fills study:** a shadow order at the best price every second, resting up to 60 s, 2.77M usable
  orders. 75% filled under pess (85% under opt). Average markout after the fill: -27 ticks at 100 ms,
  -53 at 1 s, -75 at 60 s. Negative in every imbalance bucket.
- **Backtest v1** (24 agents: queue rule x latency x imbalance filter): 0 of 24 agents positive on any
  day at zero fee.
- **Backtest v2** (72 agents, adding a walk-forward direction signal with out-of-sample correlation 0.25
  and a sweep classifier with AUC 0.82): 0 of 72 positive on any day. The best agent lost 16.9 USDT/day
  at 0.001 BTC (-90 ticks per fill), against -344/day for quoting all the time.

Queue priority bounds (walk-forward totals over 23 test days, zero fee, pess):

| Agent's queue position | Total PnL (USDT) | Days positive |
|---|---|---|
| Back of queue (realistic) | -405 | 0 |
| First in every new price level | -455 | 0 |
| Nobody ever ahead (idealised) | +337 | 19 of 23 |

Only the idealised agent makes money, +0.67 ticks per fill, and a 1 bp fee (about 83 ticks per fill)
wipes it out on every day.

## Real makers' fills

The makers on the other side of real trades lose too, so the loss comes from the market itself and the
simulation only reproduces it. Eight days (2025-01, 04, 07, 10 and 2026-01, 04, 07, 09), a 30% sample of
7.36M trade prints, markout 5 s after the fill.

- **Overall:** 37.5% of fills are good, -49 ticks per fill. Losses are about twice the size of wins
  (on Jan 1, +60 vs -115 for small takers).
- **Who hit the order:** small takers (<0.01 BTC) cost -13 ticks per BTC, takers of 5 BTC or more -73.
  Single-level hits cost -26 per fill, against about -77 when 2-4 levels were cleared.
- **How the order was placed** (pess placement window, found for 93% of prints):

| Placement | Ticks per BTC | Share good |
|---|---|---|
| Created a new best price | -44 | 43% |
| Joined the best price | -66 | 40% |
| 1 tick behind the best | -84 | 25% |
| 5+ BTC already ahead | -212 | - |

- **Waiting time:** filled within 1 s of placing -38 per BTC, 10-60 s -74, over 10 min -123.
- **Model on conditions at placement** (gradient-boosted trees, walk-forward over 7 test days): it finds
  the bad conditions well (its worst 20% lose 44-92 ticks per fill), and its best 20% still lose 31-43 on
  every day.

## Simulated queue positions and the order-value model

A model can find good moments to quote, but only for queue positions a new order can't choose. Orders
were started at every book update on 4 days (2025-04-01, 2025-10-01, 2026-01-01, 2026-07-01), at 0, 10,
25, 50 and 100% of the queue ahead, and cancelled after 5 s. Value = markout at 5 s if filled, else 0.

| Start position | Filled within 5 s | Value per order (ticks) |
|---|---|---|
| Front (0%) | 94.5% | -4.9 |
| 10% back | 54% | -20.9 |
| 50% back | 41% | -24.1 |
| Back (100%) | 38% | -24.6 |

- **All positions:** linear, gradient-boosted trees and a small neural net all made +14 to +23 ticks per
  order in their top 1-5% on all 3 test days. The average queue position of those picks was 0.00-0.04:
  the models learned "be at the front".
- **Back of the queue only** (what a new order gets): correlation about 0.20, but the top 1%, 5% and 20%
  lost money on all 3 test days under both pess and opt (-1 to -10 ticks per order, against -9 to -29 on
  average).

## Round trips, reversals and larger moves

Measured as sell price minus buy price, every exit rule loses, because the round trip is already lost at
the entry fill. Back-of-queue entries on 2026-01-01, about 97,000 round trips, zero fees:

| Exit rule | Mean per round trip (ticks) | Winners |
|---|---|---|
| Sell at the best opposite price, market exit after 1 s | -44 | 1% |
| Same, wait up to 120 s | -139 | 49% |
| Any wait, 10-tick stop | about -15 | 0-6% |
| Hold until +1 tick fills, no limit | -248 | 96% |

- **Hold until filled:** 96% eventually sell at +1 tick (median wait 74 s), and the 4% that stay
  underwater for the rest of the day lose about 6,600 ticks each. A model for those failures reached a
  test AUC of 0.535. Stops cap the tail and shrink the average loss, which stays negative.
- **Short reversals are predictable** (price trades back through entry + 1 tick, real maker fills): AUC
  0.82 within 1 s and 0.77 within 5 s over 24 days, against 0.61 within 30 min. Features over minutes to
  an hour add nothing.
- **Predicting reversals still loses:** the model's top 1% reverse 80% of the time within 5 s and lose
  53 ticks per round trip, because the misses grow with the confidence (-180 to -278 ticks). High
  reversal odds mark volatile moments, and that is where the misses are large.
- **Larger moves are close to a coin flip from the book:** direction AUC 0.64-0.82 at 10 s, 0.54-0.59 at
  1 min and about 0.52 at 5 and 30 min. Move-size correlation is near zero beyond 10 s.

## Other exchanges

OKX and Binance spot move slightly before Binance futures. The lead is worth a few ticks and leaves every
result above unchanged. All prices are on one clock (Tardis receive time), sampled every 100 ms.

| Venue | Corr. of its last 100 ms move with futures' next 100 ms (24 days) |
|---|---|
| OKX perpetual | 0.29 |
| Binance spot | 0.28 |
| Bybit | 0.21 |
| Binance futures itself | 0.19 |
| Coinbase | 0.14 |

- Adding the other venues raises the direction AUC 100 ms ahead from 0.900 to 0.910, and the size
  correlation from 0.20 to 0.26.
- The 1% of moments with the largest predicted moves 5 s ahead moved 73 ticks the predicted way on
  average (about 0.8 bp), against a taker fee of about 400 ticks (4-5 bps).
- For maker fills, venue features raise the reversal AUC by at most 0.011. Round trips stay at about
  -15 to -22 ticks with a 50-tick stop.
- Binance futures' own score is inflated by bid-ask bounce in the last trade price. This affects only its
  own row, and what the other venues add is measured on top of it.

## 24-day check

On all 24 days (walk-forward, 23 test days) the reversal and lead-lag results hold. The signals are
stable, and every trade built from them loses on every day.

| Test (24 days) | Result |
|---|---|
| Reversal within 1 s (940,386 real maker fills) | AUC 0.82 (0.79-0.89 on every test day); the model's top 20% reverse 48% of the time vs 18% overall |
| Reversal within 5 s / 30 min | AUC 0.77 / 0.61; minute-scale features add nothing |
| Round trip, hold up to 30 min | -108 ticks overall, -62 for the model's top 20%; negative on all 24 days |
| Round trip with a 50-tick stop | -23 to -31 ticks on every day; about -17 for the model's top 20% |
| Lead: last 100 ms move vs futures' next 100 ms | OKX 0.29, Binance spot 0.28, Bybit 0.21, futures itself 0.19, Coinbase 0.14 |
| Futures direction 100 ms ahead, own vs + other venues | AUC 0.900 vs 0.910; size correlation 0.20 vs 0.26 |
| Top 1% predicted moves, 5 s ahead | 73 ticks realised (about 0.8 bp), below the several-bp cost of crossing the spread at retail fees |

## Conclusions

Queue position decides whether passive market making on BTCUSDT pays, far more than prediction does.
A participant at the back of the queue gets filled in sweeps, and every signal I built from this book,
from longer windows and from other venues leaves those fills negative.

To make money you would need:

1. Queue priority: low-latency infrastructure to be first at new price levels. Even the idealised
   version earns only +0.67 ticks per fill.
2. A maker rebate or a VIP fee tier. At retail fees a 1 bp maker fee alone costs about 83 ticks per fill.
3. Information from outside this order book that predicts moves larger than a few ticks.

## Limits

- L2 data hides individual orders, so queue position and cancels are modelled with pess/opt bounds.
- Fills of 0.001 BTC are assumed to have no market impact.
- Some days have stretches where the recorded book lagged; orders in those stretches are dropped.
- The round-trip exit-rule tests use one day. The reversal and lead-lag results are confirmed on all 24
  days.

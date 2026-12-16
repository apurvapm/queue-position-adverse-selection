"""Compiled core of the market-making backtest.

Many agents run side by side on one replay of the book, each with its own parameters, orders,
position and cash. Agents are invisible to each other and to the book (0.001 BTC is too small to matter).

Per book message (same event order as the queue simulator):
  1. trades up to this message, against the old book; orders whose latency has passed join or leave first;
  2. cross check: the other side moved onto our price -> filled;
  3. level changes at our prices -> cancels ahead of us (queue rule);
  4. apply the message to the book;
  5. each agent decides its quotes on the new book; sends and cancels take effect `latency_ms` later.

Queue rules: ahead -= alpha * cancelled * ahead / level (pess 0, mix 0.1, prop 1); opt = every cancel is ahead of us."""
from __future__ import annotations

import numpy as np
from numba import njit

from src.fast import kernels as K

# agent int params (A) and float params (AF)
A_RULE, A_LAT, A_OFFSET, A_FRONT = 0, 1, 2, 3   # A_OFFSET: quote this many ticks behind the touch
A_P = 4
# A_FRONT, idealised queue priority (an upper bound):
FRONT_NONE, FRONT_NEW, FRONT_ALL = 0, 1, 2
#   FRONT_NEW: first in every new touch level (best bid up / best ask down), at once, nobody ahead.
#              Joining an existing level still puts us at the back.
#   FRONT_ALL: nobody is ever ahead of our orders.
AF_ALPHA, AF_MINIMB, AF_MAXPOS, AF_SIZE, AF_SIGC, AF_SWEEP = 0, 1, 2, 3, 4, 5
AF_P = 6
# agent float state (AS)
S_POS, S_CASH, S_VOL, S_NOTIONAL, S_MAXABS = 0, 1, 2, 3, 4
AS_SIZE = 5
# agent int state (AC): counters
C_SENT, C_CANCEL, C_REJECT, C_FILLS = 0, 1, 2, 3
AC_SIZE = 4
# order slots: 4 per agent (per side: one working, one being cancelled)
NSLOT = 4
OFF, PENDING, LIVE = 0, 1, 2
NEVER = 1 << 62
RULE_OPT = 3
KIND_QUEUE, KIND_THROUGH, KIND_CROSS = 1, 2, 3
# global int state G
G_K, G_NF, G_ON, G_SIG, G_PBB, G_PBA = 0, 1, 2, 3, 4, 5   # G_PBB/PBA: touch at the last decision
G_SIZE = 6


@njit(cache=True)
def _record(a, t, is_bid, px, q, kind, G, AS, AC, f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick):
    n = G[G_NF]
    if n < f_t.shape[0]:
        f_agent[n] = a
        f_t[n] = t
        f_bid[n] = is_bid
        f_px[n] = px
        f_qty[n] = q
        f_kind[n] = kind
    G[G_NF] += 1
    p = (px + base) * tick
    if is_bid:
        AS[a, S_POS] += q
        AS[a, S_CASH] -= p * q
    else:
        AS[a, S_POS] -= q
        AS[a, S_CASH] += p * q
    AS[a, S_VOL] += q
    AS[a, S_NOTIONAL] += p * q
    if abs(AS[a, S_POS]) > AS[a, S_MAXABS]:
        AS[a, S_MAXABS] = abs(AS[a, S_POS])
    AC[a, C_FILLS] += 1


@njit(cache=True)
def _remove(o, o_on, o_bid, o_px, cnt_b, cnt_a):
    if o_on[o] == LIVE:
        if o_bid[o]:
            cnt_b[o_px[o]] -= 1
        else:
            cnt_a[o_px[o]] -= 1
    o_on[o] = OFF


@njit(cache=True)
def _fill_rest(o, t, kind, G, AS, AC, o_on, o_bid, o_px, o_rem, cnt_b, cnt_a,
               f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick):
    a = o // NSLOT
    _record(a, t, o_bid[o], o_px[o], o_rem[o], kind, G, AS, AC, f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
    o_rem[o] = 0.0
    _remove(o, o_on, o_bid, o_px, cnt_b, cnt_a)


@njit(cache=True)
def _timers(t, bq, aq, S, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_ahead, o_L, cnt_b, cnt_a):
    """Orders whose send time + latency <= t arrive at the back of the queue, or get cancelled."""
    n = bq.shape[0]
    for o in range(o_on.shape[0]):
        st = o_on[o]
        if st == PENDING and o_tarr[o] <= t:
            if o_tcan[o] <= o_tarr[o]:
                o_on[o] = OFF                     # cancelled before it arrived
                continue
            p = o_px[o]
            if p < 0 or p >= n:
                o_on[o] = OFF
                continue
            # post-only: an order that would trade on arrival is rejected
            if o_bid[o]:
                if S[K.NA] > 0 and p >= S[K.BA]:
                    o_on[o] = OFF
                    AC[o // NSLOT, C_REJECT] += 1
                    continue
                q = bq[p]
                cnt_b[p] += 1
            else:
                if S[K.NB] > 0 and p <= S[K.BB]:
                    o_on[o] = OFF
                    AC[o // NSLOT, C_REJECT] += 1
                    continue
                q = aq[p]
                cnt_a[p] += 1
            # o_L < 0 marks an order with queue priority (A_FRONT)
            o_ahead[o] = 0.0 if o_L[o] < 0 else q
            o_L[o] = q
            o_on[o] = LIVE
            st = LIVE
        if st == LIVE and o_tcan[o] <= t:
            _remove(o, o_on, o_bid, o_px, cnt_b, cnt_a)


@njit(cache=True)
def _trade(k, tr_ts, tr_px, tr_qty, tr_sell, G, AS, AC, o_on, o_bid, o_px, o_ahead, o_rem, o_L, cnt_b, cnt_a,
           f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick):
    t, px, v, sell = tr_ts[k], tr_px[k], tr_qty[k], tr_sell[k]
    for o in range(o_on.shape[0]):
        if o_on[o] != LIVE:
            continue
        b = o_bid[o]
        if b != sell:
            continue                              # sells hit bids, buys lift asks
        p = o_px[o]
        if (sell and p > px) or ((not sell) and p < px):
            _fill_rest(o, t, KIND_THROUGH, G, AS, AC, o_on, o_bid, o_px, o_rem, cnt_b, cnt_a,
                       f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
        elif p == px:
            o_L[o] = max(0.0, o_L[o] - v)
            if v <= o_ahead[o]:
                o_ahead[o] -= v
            else:
                q = min(o_rem[o], v - o_ahead[o])
                o_ahead[o] = 0.0
                a = o // NSLOT
                _record(a, t, b, p, q, KIND_QUEUE, G, AS, AC, f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
                o_rem[o] -= q
                if o_rem[o] <= 1e-12:
                    o_rem[o] = 0.0
                    _remove(o, o_on, o_bid, o_px, cnt_b, cnt_a)


@njit(cache=True)
def _level(is_bid, p, q, A, AF, o_on, o_bid, o_px, o_ahead, o_L):
    for o in range(o_on.shape[0]):
        if o_on[o] != LIVE or o_bid[o] != is_bid or o_px[o] != p:
            continue
        L = o_L[o]
        c = L - q
        if c > 0:
            a = o // NSLOT
            if A[a, A_RULE] == RULE_OPT:
                o_ahead[o] -= min(o_ahead[o], c)
            elif L > 0:
                o_ahead[o] -= AF[a, AF_ALPHA] * c * o_ahead[o] / L
        if o_ahead[o] > q:
            o_ahead[o] = q
        o_L[o] = q


@njit(cache=True)
def _send(a, side_bid, px, t, A, AF, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_rem, o_L, first):
    """first = queue priority (A_FRONT): arrives at once, nobody ahead."""
    s0 = a * NSLOT + (0 if side_bid else 2)
    for o in range(s0, s0 + 2):
        if o_on[o] == OFF:
            o_on[o] = PENDING
            o_bid[o] = side_bid
            o_px[o] = px
            o_tarr[o] = t if first else t + A[a, A_LAT]
            o_L[o] = -1.0 if first else 0.0
            o_tcan[o] = NEVER
            o_rem[o] = AF[a, AF_SIZE]
            AC[a, C_SENT] += 1
            return


@njit(cache=True)
def _decide(t, z, rd, ru, bq, aq, S, G, A, AF, AS, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_rem, o_L):
    """z = model signal (predicted next-second mid move in training-std units; + = up).
    rd / ru = sweep risk: P(down / up sweep in the next second) / its usual rate."""
    ok = S[K.NB] > 0 and S[K.NA] > 0 and S[K.BB] < S[K.BA]
    bb, ba = S[K.BB], S[K.BA]
    imb = 0.0
    if ok:
        qb, qa = bq[bb], aq[ba]
        imb = (qb - qa) / (qb + qa)
    # did a new price level just form at the touch?
    new_b = ok and G[G_PBB] > 0 and bb > G[G_PBB]
    new_a = ok and G[G_PBA] > 0 and ba < G[G_PBA]
    if ok:
        G[G_PBB] = bb
        G[G_PBA] = ba
    for a in range(A.shape[0]):
        pos = AS[a, S_POS]
        lim = AF[a, AF_MAXPOS] - 1e-12
        off = A[a, A_OFFSET]
        c = AF[a, AF_SIGC]
        smax = AF[a, AF_SWEEP]
        for side in range(2):
            is_bid = side == 0
            own = imb if is_bid else -imb
            sig_ok = (z >= c) if is_bid else (-z >= c)  # bid only if the model expects no fall
            # sweep filter: skip the bid when a down sweep is smax x as likely as usual (and mirror)
            sig_ok = sig_ok and ((rd <= smax) if is_bid else (ru <= smax))
            # filters block only orders that ADD to the position; the reducing side is always quoted
            reduces = (pos < -1e-12) if is_bid else (pos > 1e-12)
            want = ok and ((own >= AF[a, AF_MINIMB] and sig_ok) or reduces) and \
                ((pos < lim) if is_bid else (pos > -lim))
            target = (bb - off) if is_bid else (ba + off)
            s0 = a * NSLOT + (0 if is_bid else 2)
            cur = -1
            for o in range(s0, s0 + 2):
                if o_on[o] != OFF and o_tcan[o] == NEVER:
                    cur = o
            if want:
                if cur >= 0:
                    p = o_px[cur]
                    # keep the order (and its queue place) while it sits between the touch and the target
                    if (is_bid and bb - off <= p <= bb) or ((not is_bid) and ba <= p <= ba + off):
                        continue
                    o_tcan[cur] = t + A[a, A_LAT]
                    AC[a, C_CANCEL] += 1
                fm = A[a, A_FRONT]
                first = fm == FRONT_ALL or (fm == FRONT_NEW and off == 0 and (new_b if is_bid else new_a))
                _send(a, is_bid, target, t, A, AF, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_rem, o_L, first)
            elif cur >= 0:
                o_tcan[cur] = t + A[a, A_LAT]
                AC[a, C_CANCEL] += 1


@njit(cache=True)
def bt_resync(bq, aq, o_on, o_bid, o_px, o_ahead, o_L):
    for o in range(o_on.shape[0]):
        if o_on[o] == LIVE:
            q = bq[o_px[o]] if o_bid[o] else aq[o_px[o]]
            if o_ahead[o] > q:
                o_ahead[o] = q
            o_L[o] = q


@njit(cache=True)
def cancel_all(o_on, o_bid, o_px, cnt_b, cnt_a):
    for o in range(o_on.shape[0]):
        _remove(o, o_on, o_bid, o_px, cnt_b, cnt_a)


@njit(cache=True)
def run_bt(m_start, m_end, luid, ts, local, is_bid, pidx, qty,
           bq, aq, bkb, bka, S, start_ms, end_ms, max_depth,
           Q, tick, tol, far, base, tr_ts, tr_px, tr_qty, tr_sell, bad_ts, pend_t, pend_p, pend_sell,
           G, A, AF, AS, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_ahead, o_rem, o_L, cnt_b, cnt_a,
           f_agent, f_t, f_bid, f_px, f_qty, f_kind, sig_ts, sig_z, sig_rd, sig_ru):
    n = bq.shape[0]
    ntr = tr_ts.shape[0]
    for g in range(m_start.shape[0]):
        s, e = m_start[g], m_end[g]
        m_luid = luid[s]
        if S[K.LUID] >= 0 and m_luid <= S[K.LUID]:
            continue
        t_hook = ts[e - 1] if S[K.HAS_PREV] == 0 else max(ts[e - 1], S[K.PREV_TS])
        # ---- events before this message, against the old book ----
        K._check_pending(S, Q, bad_ts, pend_t, pend_p, pend_sell, tick, tol, far, base)
        while G[G_K] < ntr and tr_ts[G[G_K]] <= t_hook:
            k = G[G_K]
            _timers(tr_ts[k], bq, aq, S, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_ahead, o_L, cnt_b, cnt_a)
            if S[K.NB] > 0 and S[K.NA] > 0:  # stale-book check
                p = (tr_px[k] + base) * tick
                bbf = round((S[K.BB] + base) * tick, 8)
                baf = round((S[K.BA] + base) * tick, 8)
                if K._is_bad(p, tr_sell[k], bbf, baf, tick, tol, far):
                    Q[K.Q_NCAND] += 1
                    m = Q[K.Q_NPEND]
                    if m < pend_t.shape[0]:
                        pend_t[m] = tr_ts[k]
                        pend_p[m] = p
                        pend_sell[m] = tr_sell[k]
                        Q[K.Q_NPEND] += 1
                    else:
                        K._add_bad(Q, bad_ts, tr_ts[k])
            if G[G_ON] != 0:
                _trade(k, tr_ts, tr_px, tr_qty, tr_sell, G, AS, AC, o_on, o_bid, o_px, o_ahead, o_rem, o_L,
                       cnt_b, cnt_a, f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
            G[G_K] += 1
        _timers(t_hook, bq, aq, S, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_ahead, o_L, cnt_b, cnt_a)
        for o in range(o_on.shape[0]):                # the other side moved onto our price
            if o_on[o] == LIVE:
                if o_bid[o] and S[K.NA] > 0 and o_px[o] >= S[K.BA]:
                    _fill_rest(o, t_hook, KIND_CROSS, G, AS, AC, o_on, o_bid, o_px, o_rem, cnt_b, cnt_a,
                               f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
                elif (not o_bid[o]) and S[K.NB] > 0 and o_px[o] <= S[K.BB]:
                    _fill_rest(o, t_hook, KIND_CROSS, G, AS, AC, o_on, o_bid, o_px, o_rem, cnt_b, cnt_a,
                               f_agent, f_t, f_bid, f_px, f_qty, f_kind, base, tick)
        for i in range(s, e):                         # level changes at our prices
            p = pidx[i]
            if 0 <= p < n:
                if is_bid[i]:
                    if cnt_b[p] > 0:
                        _level(True, p, qty[i], A, AF, o_on, o_bid, o_px, o_ahead, o_L)
                elif cnt_a[p] > 0:
                    _level(False, p, qty[i], A, AF, o_on, o_bid, o_px, o_ahead, o_L)
        Q[K.Q_LAST_T] = t_hook
        # ---- apply the message (as in src.fast.kernels.run_messages) ----
        bid_touched = False
        ask_touched = False
        for i in range(s, e):
            p = pidx[i]
            if p < 0 or p >= n:
                S[K.OFF_GRID] += 1
                continue
            if is_bid[i]:
                K._set_bid(bq, bkb, S, p, qty[i])
                bid_touched = True
            else:
                K._set_ask(aq, bka, S, p, qty[i])
                ask_touched = True
        S[K.LUID] = m_luid
        if S[K.NB] > 0 and S[K.NA] > 0 and S[K.BB] >= S[K.BA]:
            if bid_touched and not ask_touched:
                bbi = S[K.BB]
                while S[K.NA] > 0 and S[K.BA] <= bbi:
                    K._set_ask(aq, bka, S, S[K.BA], 0.0)
                    S[K.UNCROSS_REMOVED] += 1
            elif ask_touched and not bid_touched:
                bai = S[K.BA]
                while S[K.NB] > 0 and S[K.BB] >= bai:
                    K._set_bid(bq, bkb, S, S[K.BB], 0.0)
                    S[K.UNCROSS_REMOVED] += 1
            else:
                S[K.UNRESOLVED] += 1
        S[K.PRUNED] += K.book_prune(bq, aq, bkb, bka, S, max_depth)
        S[K.MESSAGES] += 1
        t = ts[e - 1]
        if S[K.HAS_PREV] != 0:
            t = max(t, S[K.PREV_TS])
        S[K.PREV_TS] = t
        S[K.HAS_PREV] = 1
        S[K.PREV_LOCAL] = local[e - 1]
        # ---- strategy decisions on the new book ----
        if start_ms <= t <= end_ms:
            G[G_ON] = 1
            ns = sig_ts.shape[0]
            while G[G_SIG] + 1 < ns and sig_ts[G[G_SIG] + 1] <= t:
                G[G_SIG] += 1
            z = 0.0
            rd = 1.0
            ru = 1.0
            if ns > 0 and sig_ts[G[G_SIG]] <= t:
                z = sig_z[G[G_SIG]]
                rd = sig_rd[G[G_SIG]]
                ru = sig_ru[G[G_SIG]]
            _decide(t, z, rd, ru, bq, aq, S, G, A, AF, AS, AC, o_on, o_bid, o_px, o_tarr, o_tcan, o_rem, o_L)
        elif t > end_ms and G[G_ON] != 0:
            cancel_all(o_on, o_bid, o_px, cnt_b, cnt_a)
            G[G_ON] = 0

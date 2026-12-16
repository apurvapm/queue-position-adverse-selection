"""numba versions of the book replay (Replayer + L2Book) and the queue simulator (QueueSim).

Same rules step for step, with different data structures:
  * the book is two dense arrays indexed by price in ticks (0 = no level), plus the best and worst
    level index per side;
  * the queue simulator keeps its orders in flat arrays indexed by order id.
All state lives in small numpy arrays (S = ints, F = floats), so it survives between calls: the driver
(src.fast.replay) feeds one hour at a time and does the rare snapshot checks itself."""
from __future__ import annotations

import numpy as np
from numba import njit

# ---- int state S ----
NB, NA, BB, BA, WB, WA = 0, 1, 2, 3, 4, 5           # level counts, best/worst indices
LUID = 6                                              # last applied update id (-1 = none)
PREV_TS, HAS_PREV, PREV_LOCAL = 7, 8, 9
MSGS_ACC, HAS_PENDING = 10, 11
MESSAGES, WARMUP, PRUNED, UNCROSS_REMOVED, UNRESOLVED = 12, 13, 14, 15, 16
GAPS_1S, MAXGAP, HAS_MAXGAP = 17, 18, 19
N_OUT, N_GAPS, OFF_GRID = 20, 21, 22
P_TS, P_LUID, P_CROSSED, P_NMSG = 23, 24, 25, 26     # pending row (ints)
S_SIZE = 27
# ---- float state F ----
OFI_ACC = 0
TOP = 1                                               # 1..4: prev top (bid px, bid q, ask px, ask q)
P_BB, P_BQ, P_BA, P_AQ, P_BD, P_AD, P_OFI = 5, 6, 7, 8, 9, 10, 11
F_SIZE = 12

# ---- queue simulator int state Q ----
Q_HEAD, Q_TAIL, Q_NEXT, Q_K, Q_LAST_T, Q_NBAD, Q_ON = 0, 1, 2, 3, 4, 5, 6
Q_START, Q_END, Q_ENTRY, Q_HORIZON = 7, 8, 9, 10
Q_NPEND, Q_NCAND, Q_CONFIRM = 11, 12, 13             # wrong-side trades waiting / seen; confirm window
Q_NFRAC = 14                                          # >0: place one order per queue position QF[1..NFRAC]
Q_SIZE = 15
BLK = 8                                               # block = 256 ticks, for skipping empty space
NR = 4                                                # pess, mix, prop, opt
KIND_QUEUE, KIND_THROUGH, KIND_CROSS = 1, 2, 3


# ===== book =====
@njit(cache=True)
def book_clear(bq, aq, bkb, bka, S):
    if S[NB] > 0:
        for i in range(S[WB], S[BB] + 1):
            bq[i] = 0.0
        for b in range(S[WB] >> BLK, (S[BB] >> BLK) + 1):
            bkb[b] = 0
    if S[NA] > 0:
        for i in range(S[BA], S[WA] + 1):
            aq[i] = 0.0
        for b in range(S[BA] >> BLK, (S[WA] >> BLK) + 1):
            bka[b] = 0
    n = bq.shape[0]
    S[NB] = 0
    S[NA] = 0
    S[BB] = -1
    S[WB] = n
    S[BA] = n
    S[WA] = -1


@njit(cache=True)
def _scan_down(q, bk, j):
    """Highest index <= j with q > 0 (one must exist). Skips empty 256-tick blocks, so far pruned levels
    cost no long walks."""
    while q[j] <= 0.0:
        if bk[j >> BLK] == 0:
            j = ((j >> BLK) << BLK) - 1
        else:
            j -= 1
    return j


@njit(cache=True)
def _scan_up(q, bk, j):
    """Lowest index >= j with q > 0 (one must exist)."""
    while q[j] <= 0.0:
        if bk[j >> BLK] == 0:
            j = ((j >> BLK) + 1) << BLK
        else:
            j += 1
    return j


@njit(cache=True)
def _set_bid(bq, bk, S, i, q):
    old = bq[i]
    if q <= 0.0:
        if old > 0.0:
            bq[i] = 0.0
            bk[i >> BLK] -= 1
            S[NB] -= 1
            if S[NB] == 0:
                S[BB] = -1
                S[WB] = bq.shape[0]
            else:
                if i == S[BB]:
                    S[BB] = _scan_down(bq, bk, i - 1)
                if i == S[WB]:
                    S[WB] = _scan_up(bq, bk, i + 1)
    else:
        if old <= 0.0:
            bk[i >> BLK] += 1
            S[NB] += 1
            if i > S[BB]:
                S[BB] = i
            if i < S[WB]:
                S[WB] = i
        bq[i] = q


@njit(cache=True)
def _set_ask(aq, bk, S, i, q):
    old = aq[i]
    if q <= 0.0:
        if old > 0.0:
            aq[i] = 0.0
            bk[i >> BLK] -= 1
            S[NA] -= 1
            if S[NA] == 0:
                S[BA] = aq.shape[0]
                S[WA] = -1
            else:
                if i == S[BA]:
                    S[BA] = _scan_up(aq, bk, i + 1)
                if i == S[WA]:
                    S[WA] = _scan_down(aq, bk, i - 1)
    else:
        if old <= 0.0:
            bk[i >> BLK] += 1
            S[NA] += 1
            if i < S[BA]:
                S[BA] = i
            if i > S[WA]:
                S[WA] = i
        aq[i] = q


@njit(cache=True)
def book_prune(bq, aq, bkb, bka, S, max_depth):
    removed = 0
    if max_depth <= 0:
        return 0
    while S[NB] > max_depth:
        _set_bid(bq, bkb, S, S[WB], 0.0)
        removed += 1
    while S[NA] > max_depth:
        _set_ask(aq, bka, S, S[WA], 0.0)
        removed += 1
    return removed


@njit(cache=True)
def book_load(bq, aq, bkb, bka, S, bid_idx, bid_q, ask_idx, ask_q, luid, max_depth):
    book_clear(bq, aq, bkb, bka, S)
    n = bq.shape[0]
    for k in range(bid_idx.shape[0]):
        i = bid_idx[k]
        if bid_q[k] > 0.0 and 0 <= i < n:
            _set_bid(bq, bkb, S, i, bid_q[k])
    for k in range(ask_idx.shape[0]):
        i = ask_idx[k]
        if ask_q[k] > 0.0 and 0 <= i < n:
            _set_ask(aq, bka, S, i, ask_q[k])
    S[LUID] = luid
    book_prune(bq, aq, bkb, bka, S, max_depth)


@njit(cache=True)
def book_top(bq, aq, S, n, out_bi, out_bq, out_ai, out_aq):
    """Top n levels per side, best first. Returns (n_bids, n_asks)."""
    nb = 0
    if S[NB] > 0:
        i = S[BB]
        while nb < n and i >= S[WB]:
            if bq[i] > 0.0:
                out_bi[nb] = i
                out_bq[nb] = bq[i]
                nb += 1
            i -= 1
    na = 0
    if S[NA] > 0:
        i = S[BA]
        while na < n and i <= S[WA]:
            if aq[i] > 0.0:
                out_ai[na] = i
                out_aq[na] = aq[i]
                na += 1
            i += 1
    return nb, na


@njit(cache=True)
def _sum_levels(q, start, stop, step, n, compensated):
    """Sum of the first n non-empty levels from start toward stop. compensated=True matches Python >= 3.12's
    float sum() (Neumaier) bit for bit."""
    s = 0.0
    c = 0.0
    k = 0
    i = start
    while k < n and i != stop:
        x = q[i]
        if x > 0.0:
            t = s + x
            if compensated:
                if abs(s) >= abs(x):
                    c += (s - t) + x
                else:
                    c += (x - t) + s
            s = t
            k += 1
        i += step
    if compensated and c != 0.0 and np.isfinite(c):
        s += c
    return s


@njit(cache=True)
def _depth(bq, aq, S, n, compensated):
    b = _sum_levels(bq, S[BB], S[WB] - 1, -1, n, compensated) if S[NB] > 0 else 0.0
    a = _sum_levels(aq, S[BA], S[WA] + 1, 1, n, compensated) if S[NA] > 0 else 0.0
    return b, a


@njit(cache=True)
def _ofi_step(pb0, qb0, pa0, qa0, pb, qb, pa, qa):
    e = 0.0
    if pb >= pb0:
        e += qb
    if pb <= pb0:
        e -= qb0
    if pa <= pa0:
        e -= qa
    if pa >= pa0:
        e += qa0
    return e


@njit(cache=True)
def _top4(bq, aq, S):
    """best bid tick, qty, best ask tick, qty as floats; NaN tick / 0 qty for an empty side."""
    if S[NB] > 0:
        pb, qb = float(S[BB]), bq[S[BB]]
    else:
        pb, qb = np.nan, 0.0
    if S[NA] > 0:
        pa, qa = float(S[BA]), aq[S[BA]]
    else:
        pa, qa = np.nan, 0.0
    return pb, qb, pa, qa


# ===== queue simulator (mirrors src.fills.simulator.QueueSim) =====
@njit(cache=True)
def _fill_all(o, t, kind, o_fill, o_kind, o_rem, o_ahead):
    for r in range(NR):
        if o_fill[o, r] < 0:
            o_fill[o, r] = t
            o_kind[o, r] = kind
            o_rem[o, r] = 0.0
            o_ahead[o, r] = 0.0


@njit(cache=True)
def _expire(t, Q, o_t0, o_tend, o_bid, o_px, cnt_b, cnt_a):
    h = Q[Q_HORIZON]
    while Q[Q_HEAD] < Q[Q_TAIL] and o_t0[Q[Q_HEAD]] + h < t:
        o = Q[Q_HEAD]
        o_tend[o] = o_t0[o] + h
        if o_bid[o]:
            cnt_b[o_px[o]] -= 1
        else:
            cnt_a[o_px[o]] -= 1
        Q[Q_HEAD] += 1


@njit(cache=True)
def _place(t, bq, aq, S, Q, QF, o_bid, o_px, o_t0, o_level0, o_spread, o_opp, o_ahead, o_rem,
           cnt_b, cnt_a, L_b, L_a):
    """Places shadow orders at the best bid and ask: one per side at the back of the queue (ahead = level size).
    With Q[Q_NFRAC] = k > 0: k orders per side, order j starting with ahead = QF[1 + j] * level size
    (0 = front). Stored as bid frac 0..k-1, then ask frac 0..k-1."""
    if S[NB] == 0 or S[NA] == 0:
        return
    bb, ba = S[BB], S[BA]
    qb, qa = bq[bb], aq[ba]
    if not (qb > 0.0 and qa > 0.0) or bb >= ba:
        return
    nf = Q[Q_NFRAC]
    per = nf if nf > 0 else 1
    if Q[Q_TAIL] + 2 * per > o_bid.shape[0]:
        return
    spread = ba - bb
    for side in range(2):
        is_bid = side == 0
        px = bb if is_bid else ba
        q = qb if is_bid else qa
        for j in range(per):
            o = Q[Q_TAIL]
            frac = QF[1 + j] if nf > 0 else 1.0
            o_bid[o] = is_bid
            o_px[o] = px
            o_t0[o] = t
            o_level0[o] = q
            o_spread[o] = spread
            o_opp[o] = qa if is_bid else qb
            for r in range(NR):
                o_ahead[o, r] = frac * q
                o_rem[o, r] = QF[0]
            if is_bid:
                if cnt_b[px] == 0:
                    L_b[px] = q
                cnt_b[px] += 1
            else:
                if cnt_a[px] == 0:
                    L_a[px] = q
                cnt_a[px] += 1
            Q[Q_TAIL] += 1


@njit(cache=True)
def _add_bad(Q, bad_ts, t):
    if Q[Q_NBAD] < bad_ts.shape[0]:
        bad_ts[Q[Q_NBAD]] = t
    Q[Q_NBAD] += 1


@njit(cache=True)
def _is_bad(p, sell, bbf, baf, tick, tol, far):
    """src.data.book_valid.is_bad_trade, same float arithmetic."""
    if sell and p > baf + tol * tick:
        return True
    if (not sell) and p < bbf - tol * tick:
        return True
    return p < bbf - far * tick or p > baf + far * tick


@njit(cache=True)
def _check_pending(S, Q, bad_ts, pend_t, pend_p, pend_sell, tick, tol, far, base):
    """QueueSim._check_pending: the book has been in this state since Q[Q_LAST_T]."""
    n = Q[Q_NPEND]
    if n == 0:
        return
    has_book = S[NB] > 0 and S[NA] > 0
    bbf = round((S[BB] + base) * tick, 8) if has_book else 0.0
    baf = round((S[BA] + base) * tick, 8) if has_book else 0.0
    j = 0
    for i in range(n):
        if Q[Q_LAST_T] - pend_t[i] > Q[Q_CONFIRM]:
            _add_bad(Q, bad_ts, pend_t[i])
        elif has_book and not _is_bad(pend_p[i], pend_sell[i], bbf, baf, tick, tol, far):
            pass
        else:
            pend_t[j] = pend_t[i]
            pend_p[j] = pend_p[i]
            pend_sell[j] = pend_sell[i]
            j += 1
    Q[Q_NPEND] = j


@njit(cache=True)
def confirm_pending(Q, bad_ts, pend_t):
    for i in range(Q[Q_NPEND]):
        _add_bad(Q, bad_ts, pend_t[i])
    Q[Q_NPEND] = 0


@njit(cache=True)
def _trade(k, bq, aq, S, Q, tr_ts, tr_px, tr_qty, tr_sell, bad_ts, pend_t, pend_p, pend_sell,
           tick, tol, far, base, o_bid, o_px, o_ahead, o_rem, o_fill, o_kind, cnt_b, cnt_a, L_b, L_a):
    t, px, v, sell = tr_ts[k], tr_px[k], tr_qty[k], tr_sell[k]
    if S[NB] > 0 and S[NA] > 0:
        # same float arithmetic as src.data.book_valid.is_bad_trade
        p = (px + base) * tick              # QueueSim passes px * TICK unrounded
        bbf = round((S[BB] + base) * tick, 8)
        baf = round((S[BA] + base) * tick, 8)
        bad = False
        if sell and p > baf + tol * tick:
            bad = True
        if (not sell) and p < bbf - tol * tick:
            bad = True
        if p < bbf - far * tick or p > baf + far * tick:
            bad = True
        if bad:
            Q[Q_NCAND] += 1
            n = Q[Q_NPEND]
            if n < pend_t.shape[0]:
                pend_t[n] = t
                pend_p[n] = p
                pend_sell[n] = sell
                Q[Q_NPEND] += 1
            else:                           # no room to wait: count it straight away
                _add_bad(Q, bad_ts, t)
    for o in range(Q[Q_HEAD], Q[Q_TAIL]):
        if sell and o_bid[o] and o_px[o] > px:
            _fill_all(o, t, KIND_THROUGH, o_fill, o_kind, o_rem, o_ahead)
        elif (not sell) and (not o_bid[o]) and o_px[o] < px:
            _fill_all(o, t, KIND_THROUGH, o_fill, o_kind, o_rem, o_ahead)
    if px < 0 or px >= cnt_b.shape[0]:
        return
    if sell:
        if cnt_b[px] <= 0:
            return
        L_b[px] = max(0.0, L_b[px] - v)
    else:
        if cnt_a[px] <= 0:
            return
        L_a[px] = max(0.0, L_a[px] - v)
    for o in range(Q[Q_HEAD], Q[Q_TAIL]):
        if o_bid[o] != sell or o_px[o] != px:
            continue
        for r in range(NR):
            if o_fill[o, r] >= 0:
                continue
            if v <= o_ahead[o, r]:
                o_ahead[o, r] -= v
            else:
                o_rem[o, r] -= v - o_ahead[o, r]
                o_ahead[o, r] = 0.0
                if o_rem[o, r] <= 1e-12:
                    o_fill[o, r] = t
                    o_kind[o, r] = KIND_QUEUE
                    o_rem[o, r] = 0.0


@njit(cache=True)
def _level_update(is_bid, px, q, Q, alpha, o_bid, o_px, o_ahead, L_b, L_a):
    L = L_b[px] if is_bid else L_a[px]
    c = L - q
    for o in range(Q[Q_HEAD], Q[Q_TAIL]):
        if o_bid[o] != is_bid or o_px[o] != px:
            continue
        if c > 0:
            if L > 0:
                for r in range(NR - 1):
                    o_ahead[o, r] -= alpha[r] * c * o_ahead[o, r] / L
            o_ahead[o, NR - 1] -= min(o_ahead[o, NR - 1], c)
        for r in range(NR):
            if o_ahead[o, r] > q:
                o_ahead[o, r] = q
    if is_bid:
        L_b[px] = q
    else:
        L_a[px] = q


@njit(cache=True)
def sim_resync(bq, aq, Q, o_bid, o_px, o_ahead, cnt_b, cnt_a, L_b, L_a):
    for o in range(Q[Q_HEAD], Q[Q_TAIL]):
        px = o_px[o]
        if o_bid[o]:
            q = bq[px]
            L_b[px] = q
        else:
            q = aq[px]
            L_a[px] = q
        for r in range(NR):
            if o_ahead[o, r] > q:
                o_ahead[o, r] = q


# ===== main loop over messages =====
@njit(cache=True)
def run_messages(m_start, m_end, luid, ts, local, is_bid, pidx, qty,
                 bq, aq, bkb, bka, S, F, start_ms, end_ms, max_depth, levels, sample_ms, gap_ms, compensated,
                 o_ts, o_luid, o_bb, o_bq, o_ba, o_aq, o_bd, o_ad, o_crossed, o_ofi, o_nmsg,
                 gap_t, gap_v,
                 # queue simulator (Q[Q_ON] == 0 -> off)
                 Q, QF, alpha, tick, tol, far, base, tr_ts, tr_px, tr_qty, tr_sell, bad_ts,
                 pend_t, pend_p, pend_sell,
                 so_bid, so_px, so_t0, so_tend, so_level0, so_spread, so_opp,
                 so_ahead, so_rem, so_fill, so_kind, cnt_b, cnt_a, L_b, L_a):
    """Processes messages [m_start[g], m_end[g]) in order. Rows go to the o_* arrays from S[N_OUT];
    gaps over gap_ms go to gap_t/gap_v from S[N_GAPS]."""
    n = bq.shape[0]
    for g in range(m_start.shape[0]):
        s, e = m_start[g], m_end[g]
        m_luid = luid[s]
        if S[LUID] >= 0 and m_luid <= S[LUID]:
            continue
        # ---- queue simulator: sees the book before this message ----
        if Q[Q_ON] != 0:
            _check_pending(S, Q, bad_ts, pend_t, pend_p, pend_sell, tick, tol, far, base)
            t_hook = ts[e - 1] if S[HAS_PREV] == 0 else max(ts[e - 1], S[PREV_TS])
            if t_hook >= Q[Q_NEXT]:
                if Q[Q_START] <= Q[Q_NEXT] <= Q[Q_END]:
                    _place(max(Q[Q_LAST_T], Q[Q_START]), bq, aq, S, Q, QF, so_bid, so_px, so_t0,
                           so_level0, so_spread, so_opp, so_ahead, so_rem, cnt_b, cnt_a, L_b, L_a)
                Q[Q_NEXT] = (t_hook // Q[Q_ENTRY] + 1) * Q[Q_ENTRY]
            ntr = tr_ts.shape[0]
            while Q[Q_K] < ntr and tr_ts[Q[Q_K]] <= t_hook:
                _expire(tr_ts[Q[Q_K]], Q, so_t0, so_tend, so_bid, so_px, cnt_b, cnt_a)
                _trade(Q[Q_K], bq, aq, S, Q, tr_ts, tr_px, tr_qty, tr_sell, bad_ts, pend_t, pend_p, pend_sell,
                       tick, tol, far, base,
                       so_bid, so_px, so_ahead, so_rem, so_fill, so_kind, cnt_b, cnt_a, L_b, L_a)
                Q[Q_K] += 1
            _expire(t_hook, Q, so_t0, so_tend, so_bid, so_px, cnt_b, cnt_a)
            if S[NA] > 0:
                a = S[BA]
                for o in range(Q[Q_HEAD], Q[Q_TAIL]):
                    if so_bid[o] and so_px[o] >= a:
                        _fill_all(o, t_hook, KIND_CROSS, so_fill, so_kind, so_rem, so_ahead)
            if S[NB] > 0:
                b0 = S[BB]
                for o in range(Q[Q_HEAD], Q[Q_TAIL]):
                    if (not so_bid[o]) and so_px[o] <= b0:
                        _fill_all(o, t_hook, KIND_CROSS, so_fill, so_kind, so_rem, so_ahead)
            if Q[Q_HEAD] < Q[Q_TAIL]:
                for i in range(s, e):
                    p = pidx[i]
                    if 0 <= p < n:
                        if is_bid[i]:
                            if cnt_b[p] > 0:
                                _level_update(True, p, qty[i], Q, alpha, so_bid, so_px, so_ahead, L_b, L_a)
                        else:
                            if cnt_a[p] > 0:
                                _level_update(False, p, qty[i], Q, alpha, so_bid, so_px, so_ahead, L_b, L_a)
            Q[Q_LAST_T] = t_hook
        # ---- apply the message ----
        bid_touched = False
        ask_touched = False
        for i in range(s, e):
            p = pidx[i]
            if p < 0 or p >= n:
                S[OFF_GRID] += 1
                continue
            if is_bid[i]:
                _set_bid(bq, bkb, S, p, qty[i])
                bid_touched = True
            else:
                _set_ask(aq, bka, S, p, qty[i])
                ask_touched = True
        S[LUID] = m_luid
        # uncross
        if S[NB] > 0 and S[NA] > 0 and S[BB] >= S[BA]:
            if bid_touched and not ask_touched:
                bbi = S[BB]
                while S[NA] > 0 and S[BA] <= bbi:
                    _set_ask(aq, bka, S, S[BA], 0.0)
                    S[UNCROSS_REMOVED] += 1
            elif ask_touched and not bid_touched:
                bai = S[BA]
                while S[NB] > 0 and S[BB] >= bai:
                    _set_bid(bq, bkb, S, S[BB], 0.0)
                    S[UNCROSS_REMOVED] += 1
            else:
                S[UNRESOLVED] += 1
        S[PRUNED] += book_prune(bq, aq, bkb, bka, S, max_depth)
        S[MESSAGES] += 1

        t = ts[e - 1]
        if S[HAS_PREV] != 0:
            gap = t - S[PREV_TS]
            if gap > gap_ms:
                k = S[N_GAPS]
                if k < gap_t.shape[0]:
                    gap_t[k] = t
                    gap_v[k] = gap
                S[N_GAPS] += 1
            if gap > 1000:
                S[GAPS_1S] += 1
            if S[HAS_MAXGAP] == 0 or gap > S[MAXGAP]:
                S[MAXGAP] = gap
                S[HAS_MAXGAP] = 1
            t = max(t, S[PREV_TS])
        S[PREV_TS] = t
        S[HAS_PREV] = 1
        S[PREV_LOCAL] = local[e - 1]

        pb, qb, pa, qa = _top4(bq, aq, S)
        F[OFI_ACC] += _ofi_step(F[TOP], F[TOP + 1], F[TOP + 2], F[TOP + 3], pb, qb, pa, qa)
        F[TOP], F[TOP + 1], F[TOP + 2], F[TOP + 3] = pb, qb, pa, qa
        S[MSGS_ACC] += 1
        if t < start_ms:
            S[WARMUP] += 1
            F[OFI_ACC] = 0.0
            S[MSGS_ACC] = 0
            continue

        same = sample_ms > 0 and S[HAS_PENDING] != 0 and t // sample_ms == S[P_TS] // sample_ms
        if (not same) and S[HAS_PENDING] != 0:
            k = S[N_OUT]
            o_ts[k] = S[P_TS]
            o_luid[k] = S[P_LUID]
            o_bb[k] = F[P_BB]
            o_bq[k] = F[P_BQ]
            o_ba[k] = F[P_BA]
            o_aq[k] = F[P_AQ]
            o_bd[k] = F[P_BD]
            o_ad[k] = F[P_AD]
            o_crossed[k] = S[P_CROSSED] != 0
            o_ofi[k] = F[P_OFI]
            o_nmsg[k] = S[P_NMSG]
            S[N_OUT] += 1
            F[OFI_ACC] -= F[P_OFI]
            S[MSGS_ACC] -= S[P_NMSG]
        bd, ad = _depth(bq, aq, S, levels, compensated)
        S[HAS_PENDING] = 1
        S[P_TS] = t
        S[P_LUID] = m_luid
        F[P_BB], F[P_BQ], F[P_BA], F[P_AQ] = pb, qb, pa, qa
        F[P_BD], F[P_AD] = bd, ad
        S[P_CROSSED] = 1 if (S[NB] > 0 and S[NA] > 0 and S[BB] >= S[BA]) else 0
        F[P_OFI] = F[OFI_ACC]
        S[P_NMSG] = S[MSGS_ACC]

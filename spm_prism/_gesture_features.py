# Derived from SPM Rating (Copyright (c) 2026 Ist1na), MIT License.
"""Canonical 77D note and release event representation."""
from __future__ import annotations

import numpy as np
from numba import njit

from ._clock import loads as star_loads


@njit(cache=True)
def strikes(t,l,flip):
    n=len(t)
    z=np.zeros((n,4))
    for mid in (-1,1):
        side=np.empty(n,np.int64)
        for i in range(n):
            h=mid if l[i]==3 else (1 if l[i]>3 else -1)
            side[i]=-h if flip and l[i]%2 else h
        size=np.zeros(n)
        for i in range(n):
            j=i
            while j>0 and t[i]-t[j-1]<75:j-=1
            while j<n and t[j]-t[i]<75:
                if side[i]==side[j]:
                    d=(t[j]-t[i])/17.
                    size[i]+=np.exp(-d*d)
                j+=1
        for i in range(n):
            z[i,0]+=.5*np.log(size[i])
            j=i
            while j>0 and t[i]-t[j-1]<600:j-=1
            a=1.;b=1.;rate=0.
            while j<n and t[j]-t[i]<600:
                if side[i]==side[j] and i!=j:
                    d=abs(t[j]-t[i])
                    cut=(1.-(d/600.)**4)**2
                    u=(1.-np.exp(-(d/32.)**2))*cut/size[j]
                    r=u/(1.+(d/145.)**3)
                    if j<i:a*=1.-r
                    else:b*=1.-r
                    rate+=u*np.exp(-d/210.)
                j+=1
            z[i,1]+=.5*(1.-a)
            z[i,2]+=.5*(1.-b)
            z[i,3]+=.5*np.log1p(rate)
    return z


def physical(a):
    t,l,h,e=a[:4];l=l.astype(np.int64)
    assert np.all(np.diff(t)>=0) and l.min()>=0 and l.max()<=6
    jack=np.zeros(len(t))
    for lane in np.unique(l):
        j=np.flatnonzero(l==lane)
        jack[j[1:]]=1/(1+(np.diff(t[j])/170.)**3)
    hold=np.searchsorted(t[h],t)-np.searchsorted(np.sort(e[h]),t,side='right')
    return np.c_[jack,np.log1p(np.maximum(0,hold)),strikes(t,l,False),strikes(t,l,True)]


RAW_DIM = 22


PRIM_DIM = 19


def canonical_with_map(t, l, h, e, od):
    """Reflect only if ordered(6-l) < ordered(l), returning canonical tuple + note permutation.

    For palindromic charts where ordered(l) == ordered(6-l), picks original ordering so indices
    stay deterministic while all kinematic features remain palindromically identical.
    """
    t = np.asarray(t, np.float64)
    l = np.asarray(l, np.int64)
    h = np.asarray(h, np.bool_)
    e = np.asarray(e, np.float64)
    od = float(od)

    ix_orig = np.lexsort((e, h, l, t))
    t0, l0, h0, e0 = t[ix_orig], l[ix_orig], h[ix_orig], e[ix_orig]

    l_ref = 6 - l
    ix_ref = np.lexsort((e, h, l_ref, t))
    t1, l1, h1, e1 = t[ix_ref], l_ref[ix_ref], h[ix_ref], e[ix_ref]

    k0 = (l0.tobytes(), h0.tobytes(), e0.tobytes())
    k1 = (l1.tobytes(), h1.tobytes(), e1.tobytes())
    if k1 < k0:
        return (t1, l1, h1, e1, od), ix_ref
    return (t0, l0, h0, e0, od), ix_orig


@njit(cache=True)
def _extract_raw_stream(ts, cs, rel, ends, dur_evt, od, mid):
    """Compute 22D mirror/embed-invariant raw event features for fixed center hand mid in {-1, +1}."""
    n = len(ts)
    X = np.zeros((n, RAW_DIM), np.float64)
    side = np.where(cs == 3, mid, np.sign(cs - 3))
    norm_od = od / 10.0

    # Active LN counter arrays (only onset indices with dur_evt > 0)
    # Also compute smooth prev/next same-lane, same-hand, cross-hand lags & jumps
    last_lane_t = np.full(7, -1e9, np.float64)
    last_side_t = np.full(2, -1e9, np.float64)
    last_side_c = np.full(2, -1.0, np.float64)

    for i in range(n):
        ti = ts[i]
        ci = cs[i]
        si = 0 if side[i] < 0 else 1
        oi = 1 - si
        is_rel = 1.0 if rel[i] else 0.0
        is_ln = 1.0 if (not rel[i] and dur_evt[i] > 0.0) else 0.0

        X[i, 0] = is_ln
        X[i, 1] = is_rel
        X[i, 2] = np.log1p(max(0.0, dur_evt[i]) / 100.0)
        X[i, 3] = norm_od
        X[i, 4] = abs(ci - 3.0) / 3.0
        X[i, 5] = 1.0 if ci == 3 else 0.0

        dt_lane_p = ti - last_lane_t[ci] if last_lane_t[ci] > -1e8 else 2400.0
        dt_side_p = ti - last_side_t[si] if last_side_t[si] > -1e8 else 2400.0
        dt_other_p = ti - last_side_t[oi] if last_side_t[oi] > -1e8 else 2400.0

        dt_lane_p = min(max(dt_lane_p, 0.0), 2400.0)
        dt_side_p = min(max(dt_side_p, 0.0), 2400.0)
        dt_other_p = min(max(dt_other_p, 0.0), 2400.0)

        X[i, 6] = np.log1p(dt_lane_p / 50.0)
        X[i, 7] = 1.0 / (1.0 + (dt_lane_p / 120.0) ** 2)
        X[i, 8] = np.log1p(dt_side_p / 50.0)
        X[i, 9] = 1.0 / (1.0 + (dt_side_p / 120.0) ** 2)
        X[i, 10] = 1.0 / (1.0 + (dt_other_p / 120.0) ** 2)
        if last_side_c[si] >= 0.0:
            X[i, 11] = abs(ci - last_side_c[si]) / 6.0

        last_lane_t[ci] = ti
        last_side_t[si] = ti
        last_side_c[si] = float(ci)

    next_lane_t = np.full(7, 1e9, np.float64)
    next_side_t = np.full(2, 1e9, np.float64)
    next_side_c = np.full(2, -1.0, np.float64)
    for i in range(n - 1, -1, -1):
        ti = ts[i]
        ci = cs[i]
        si = 0 if side[i] < 0 else 1
        oi = 1 - si

        dt_lane_f = next_lane_t[ci] - ti if next_lane_t[ci] < 1e8 else 2400.0
        dt_side_f = next_side_t[si] - ti if next_side_t[si] < 1e8 else 2400.0
        dt_other_f = next_side_t[oi] - ti if next_side_t[oi] < 1e8 else 2400.0

        dt_lane_f = min(max(dt_lane_f, 0.0), 2400.0)
        dt_side_f = min(max(dt_side_f, 0.0), 2400.0)
        dt_other_f = min(max(dt_other_f, 0.0), 2400.0)

        X[i, 12] = np.log1p(dt_lane_f / 50.0)
        X[i, 13] = 1.0 / (1.0 + (dt_lane_f / 120.0) ** 2)
        X[i, 14] = np.log1p(dt_side_f / 50.0)
        X[i, 15] = 1.0 / (1.0 + (dt_side_f / 120.0) ** 2)
        X[i, 16] = 1.0 / (1.0 + (dt_other_f / 120.0) ** 2)
        if next_side_c[si] >= 0.0:
            X[i, 17] = abs(next_side_c[si] - ci) / 6.0

        next_lane_t[ci] = ti
        next_side_t[si] = ti
        next_side_c[si] = float(ci)

    # Local simultaneous densities (18ms chord, 80ms burst same-hand & cross-hand) and active holds
    for i in range(n):
        ti = ts[i]
        si = side[i]
        j = i
        while j > 0 and ti - ts[j - 1] < 250.0:
            j -= 1
        sh_chord = 0.0
        xh_chord = 0.0
        while j < n and ts[j] - ti < 250.0:
            if j != i:
                d = abs(ts[j] - ti)
                w = np.exp(-((d / 18.0) ** 2))
                w_wide = np.exp(-((d / 85.0) ** 2))
                if side[j] == si:
                    sh_chord += w
                    if ts[j] < ti:
                        X[i, 18] += w_wide
                else:
                    xh_chord += w
            j += 1
        X[i, 18] = np.log1p(X[i, 18])
        X[i, 19] = sh_chord
        X[i, 20] = xh_chord

    # Smooth active LN holding count on same hand (excluding self) and cross hand
    for j in range(n):
        if rel[j] or ends[j] <= ts[j]:
            continue
        i = j
        while i > 0 and ts[i - 1] > ts[j] - 400.0:
            i -= 1
        while i < n and ts[i] < ends[j] + 400.0:
            if cs[i] != cs[j] and side[i] == side[j]:
                a = 1.0 / (1.0 + np.exp(min(40.0, (ts[j] - ts[i]) / 12.0))) - 1.0 / (1.0 + np.exp(min(40.0, (ends[j] - ts[i]) / 12.0)))
                X[i, 21] += max(0.0, a)
            i += 1
    return X


def extract_events(t, l, h, e, od):
    """Return canonical event-stream tensors aligned back to original note/tail indices.

    Returns dict with:
      raw: float32 (N_evt, 22)
      prim: float32 (N_evt, 19)
      evt_t: float64 (N_evt,) ms timestamps
      is_rel: bool (N_evt,)
      head_evt: int32 (N_notes,) index in evt stream for original note order
      tail_evt: int32 (N_ln,) index in evt stream for original LN-tail order
    """
    t = np.asarray(t, np.float64)
    l = np.asarray(l, np.int64)
    h = np.asarray(h, np.bool_)
    e = np.asarray(e, np.float64)
    od = float(od)

    # Retain the map back to the input onset order.
    (tc, cc, hc, ec, odc), ix_canon = canonical_with_map(t, l, h, e, od)
    n_notes = len(tc)
    ln_pos = np.flatnonzero(hc)
    n_ln = len(ln_pos)

    # Chronological event merge of onsets (id 0..n_notes-1) and releases (id n_notes..n_notes+n_ln-1)
    all_t = np.r_[tc, ec[hc]]
    all_c = np.r_[cc, cc[hc]].astype(np.int64)
    all_end = np.r_[np.where(hc, ec, -1e6), ec[hc]]
    all_dur = np.r_[np.where(hc, np.maximum(0.0, ec - tc), 0.0), np.where(np.ones(n_ln, bool), np.maximum(0.0, ec[hc] - tc[hc]), 0.0)]
    all_rel = np.r_[np.zeros(n_notes, np.bool_), np.ones(n_ln, np.bool_)]

    evt_order = np.lexsort((all_c, all_rel, all_t))
    ts = all_t[evt_order]
    cs = all_c[evt_order]
    rel = all_rel[evt_order]
    ends = all_end[evt_order]
    durs = all_dur[evt_order]

    # Map original array positions -> canonical note index -> event stream index
    inv_evt = np.empty(len(evt_order), np.int32)
    inv_evt[evt_order] = np.arange(len(evt_order), dtype=np.int32)

    orig_to_canon = np.empty(n_notes, np.int32)
    orig_to_canon[ix_canon] = np.arange(n_notes, dtype=np.int32)
    head_evt = inv_evt[orig_to_canon].astype(np.int32)

    # Original tail order: indices np.flatnonzero(h)
    orig_ln_idx = np.flatnonzero(h)
    canon_to_tail_pos = np.full(n_notes, -1, np.int32)
    canon_to_tail_pos[ln_pos] = np.arange(n_ln, dtype=np.int32)
    tail_evt = inv_evt[n_notes + canon_to_tail_pos[orig_to_canon[orig_ln_idx]]].astype(np.int32)
    assert np.all(tail_evt >= 0) if n_ln else True

    # Raw 22D (symmetrized over center hand mid in {-1, +1} if any col==3)
    if np.any(cs == 3):
        raw = 0.5 * (
            _extract_raw_stream(ts, cs, rel, ends, durs, odc, -1)
            + _extract_raw_stream(ts, cs, rel, ends, durs, odc, 1)
        )
        loads_feat = 0.5 * (
            star_loads(ts, cs, rel, ends, -1) + star_loads(ts, cs, rel, ends, 1)
        )
    else:
        raw = _extract_raw_stream(ts, cs, rel, ends, durs, odc, 1)
        loads_feat = star_loads(ts, cs, rel, ends, 1)
    loads_feat = np.log1p(np.maximum(0.0, loads_feat))

    # Additional 6D r12c onset physical primitives mapped onto canonical onsets (0 on releases)
    phys6_onset = physical((tc, cc, hc, ec))[:, :6]
    phys6_evt = np.zeros((len(ts), 6), np.float64)
    phys6_evt[inv_evt[:n_notes]] = phys6_onset
    prim = np.c_[loads_feat, phys6_evt]

    assert np.isfinite(raw).all() and np.isfinite(prim).all()
    return dict(
        raw=raw.astype(np.float32),
        prim=prim.astype(np.float32),
        evt_t=ts.astype(np.float64),
        is_rel=rel.astype(np.bool_),
        head_evt=head_evt,
        tail_evt=tail_evt,
        dur_sec=float(max(1.0, (ts[-1] - ts[0]) * 1e-3)),
        n_notes=int(n_notes),
        n_ln=int(n_ln),
        od=odc,
    )


STAMINA_DIM = 16


@njit(cache=True)
def _stamina_dir(ts: np.ndarray, cs: np.ndarray, rel: np.ndarray, ends: np.ndarray, mid: int, reverse: bool):
    n = len(ts)
    out = np.zeros((n, STAMINA_DIM), np.float64)
    side = np.where(cs == 3, mid, np.sign(cs - 3))
    taus = np.array([300.0, 1500.0, 6000.0, 25000.0])
    alphas = np.array([0.28, 0.14, 0.06, 0.025])

    # Precompute active same-hand LN holding load at each event i (symmetric in time)
    active_hold = np.zeros(n, np.float64)
    for j in range(n):
        if rel[j] or ends[j] <= ts[j]:
            continue
        i = j
        while i > 0 and ts[i - 1] > ts[j] - 400.0:
            i -= 1
        while i < n and ts[i] < ends[j] + 400.0:
            if cs[i] != cs[j] and side[i] == side[j]:
                a = 1.0 / (1.0 + np.exp(min(40.0, (ts[j] - ts[i]) / 12.0))) - 1.0 / (1.0 + np.exp(min(40.0, (ends[j] - ts[i]) / 12.0)))
                active_hold[i] += max(0.0, a)
            i += 1

    f_lane = np.zeros((7, 4), np.float64)
    f_hand = np.zeros((2, 4), np.float64)
    f_glob = np.zeros(4, np.float64)

    last_lane_t = np.full(7, -1e9, np.float64)
    last_hand_t = np.full(2, -1e9, np.float64)
    last_glob_t = -1e9
    t_max = ts[-1] if n > 0 else 0.0

    for step in range(n):
        idx = (n - 1 - step) if reverse else step
        ti = (t_max - ts[idx]) if reverse else ts[idx]
        ci = cs[idx]
        si = 0 if side[idx] < 0 else 1

        # Replenish each reservoir independently since its last update
        if last_lane_t[ci] > -1e8:
            dt_l = max(0.0, ti - last_lane_t[ci])
            for k in range(4):
                f_lane[ci, k] *= np.exp(-dt_l / taus[k])
        if last_hand_t[si] > -1e8:
            dt_h = max(0.0, ti - last_hand_t[si])
            for k in range(4):
                f_hand[si, k] *= np.exp(-dt_h / taus[k])
        if last_glob_t > -1e8:
            dt_g = max(0.0, ti - last_glob_t)
            for k in range(4):
                f_glob[k] *= np.exp(-dt_g / taus[k])

        # Record pre-event fatigue state + amplified effective effort
        effort = (0.55 if rel[idx] else 1.0) * (1.0 + 0.35 * min(active_hold[idx], 3.0))
        for k in range(4):
            fl = f_lane[ci, k]
            fh = f_hand[si, k]
            fg = f_glob[k]
            out[idx, k] = fl
            out[idx, 4 + k] = fh
            out[idx, 8 + k] = fg
            out[idx, 12 + k] = effort * (1.0 + 0.6 * fl + 0.6 * fh + 0.4 * fg)

        # Bounded depletion update after event
        for k in range(4):
            ak = alphas[k]
            f_lane[ci, k] += ak * (1.0 - f_lane[ci, k]) * effort
            f_hand[si, k] += ak * (1.0 - f_hand[si, k]) * 0.65 * effort
            f_glob[k] += ak * (1.0 - f_glob[k]) * 0.45 * effort

        last_lane_t[ci] = ti
        last_hand_t[si] = ti
        last_glob_t = ti

    return out


def extract_stamina_events(t, l, h, e, od, mode: str = "causal") -> np.ndarray:
    """Compute canonical 16D stamina states aligned with bb_v0_data.extract_events stream."""
    if mode not in ("causal", "reversed", "symmetric"):
        raise ValueError(f"Unknown stamina mode: {mode}")
    (tc, cc, hc, ec, _), _ = canonical_with_map(t, l, h, e, od)
    n_notes = len(tc)
    all_t = np.r_[tc, ec[hc]]
    all_c = np.r_[cc, cc[hc]].astype(np.int64)
    all_end = np.r_[np.where(hc, ec, -1e6), ec[hc]]
    all_rel = np.r_[np.zeros(n_notes, np.bool_), np.ones(int(hc.sum()), np.bool_)]
    evt_order = np.lexsort((all_c, all_rel, all_t))
    ts = all_t[evt_order]
    cs = all_c[evt_order]
    rel = all_rel[evt_order]
    ends = all_end[evt_order]

    def run_mode(rev: bool):
        if np.any(cs == 3):
            return 0.5 * (_stamina_dir(ts, cs, rel, ends, -1, rev) + _stamina_dir(ts, cs, rel, ends, 1, rev))
        return _stamina_dir(ts, cs, rel, ends, 1, rev)

    if mode == "causal":
        res = run_mode(False)
    elif mode == "reversed":
        res = run_mode(True)
    else:
        res = 0.5 * (run_mode(False) + run_mode(True))
    return res.astype(np.float32)


GESTURE_DIM = 20


@njit(cache=True)
def _popcount7(m: int) -> int:
    cnt = 0
    x = m
    while x > 0:
        cnt += x & 1
        x >>= 1
    return cnt


@njit(cache=True)
def _gesture_stream(ts: np.ndarray, cs: np.ndarray, rel: np.ndarray, ends: np.ndarray, mid: int) -> np.ndarray:
    """Compute permutation-invariant 20D gesture-transition features for fixed center hand mid in {-1, +1}."""
    n = len(ts)
    out = np.zeros((n, GESTURE_DIM), np.float64)
    if n == 0:
        return out

    side = np.where(cs == 3, mid, np.sign(cs - 3))
    left_mask = 15 if mid < 0 else 7      # lanes 0,1,2,3 (0b0001111) vs 0,1,2 (0b0000111)
    right_mask = 127 - left_mask         # lanes 4,5,6 (0b1110000) vs 3,4,5,6 (0b1111000)

    # Group chronological events into <= 2ms simultaneous action sets
    set_idx = np.zeros(n, np.int64)
    cur = 0
    anchor = ts[0]
    for i in range(1, n):
        if ts[i] - anchor > 2.0:
            cur += 1
            anchor = ts[i]
        set_idx[i] = cur
    S = cur + 1

    set_sum_t = np.zeros(S, np.float64)
    set_cnt = np.zeros(S, np.float64)
    M_on = np.zeros(S, np.int64)
    for i in range(n):
        s = set_idx[i]
        set_sum_t[s] += ts[i]
        set_cnt[s] += 1.0
        if not rel[i]:
            M_on[s] |= (1 << int(cs[i]))
    t_set = np.empty(S, np.float64)
    for s in range(S):
        t_set[s] = set_sum_t[s] / max(set_cnt[s], 1.0)

    # Active LN hold mask per set H_s (strictly held across t_set[s] +/- 2ms)
    H_s = np.zeros(S, np.int64)
    for j in range(n):
        if not rel[j] and ends[j] > ts[j] + 4.0:
            t0 = ts[j] + 2.0
            t1 = ends[j] - 2.0
            # binary search first set >= t0
            lo = 0
            hi = S
            while lo < hi:
                m_i = (lo + hi) >> 1
                if t_set[m_i] <= t0:
                    lo = m_i + 1
                else:
                    hi = m_i
            bit = 1 << int(cs[j])
            while lo < S and t_set[lo] < t1:
                H_s[lo] |= bit
                lo += 1

    # Onset-only set sequence + per-hand onset-set sequences
    on_sets = np.empty(S, np.int64)
    on_pos = np.full(S, -1, np.int64)
    n_on_sets = 0
    hand_sets_0 = np.empty(S, np.int64)
    hand_sets_1 = np.empty(S, np.int64)
    hand_pos = np.full((S, 2), -1, np.int64)
    n_h0 = 0
    n_h1 = 0

    for s in range(S):
        mo = M_on[s]
        if mo != 0:
            on_pos[s] = n_on_sets
            on_sets[n_on_sets] = s
            n_on_sets += 1
            if (mo & left_mask) != 0:
                hand_pos[s, 0] = n_h0
                hand_sets_0[n_h0] = s
                n_h0 += 1
            if (mo & right_mask) != 0:
                hand_pos[s, 1] = n_h1
                hand_sets_1[n_h1] = s
                n_h1 += 1

    # Per-lane previous onset timestamp BEFORE each set s (invariant to intra-set order)
    last_lane_t = np.full(7, -1e9, np.float64)
    prev_lane_t_at_set = np.full((S, 7), -1e9, np.float64)
    for s in range(S):
        for c in range(7):
            prev_lane_t_at_set[s, c] = last_lane_t[c]
        mo = M_on[s]
        if mo != 0:
            for c in range(7):
                if (mo & (1 << c)) != 0:
                    last_lane_t[c] = t_set[s]

    for i in range(n):
        s = set_idx[i]
        ci = int(cs[i])
        si = 0 if side[i] < 0 else 1
        h_mask = left_mask if si == 0 else right_mask
        o_mask = right_mask if si == 0 else left_mask

        # Set-level global previous onset gap (even on releases)
        # Find previous onset set index strictly before s (or if s is onset, on_pos[s] - 1)
        dt_set_prev = 2400.0
        cross_alt_prev = 0.0
        p_on = on_pos[s]
        if p_on > 0:
            sp = on_sets[p_on - 1]
            dt_set_prev = min(2400.0, max(0.0, t_set[s] - t_set[sp]))
            if not rel[i] and (M_on[sp] & h_mask) == 0 and (M_on[sp] & o_mask) != 0:
                cross_alt_prev = 1.0
        elif p_on < 0 and n_on_sets > 0:
            # Find last onset set before s
            lo = 0
            hi = n_on_sets
            while lo < hi:
                mi = (lo + hi) >> 1
                if on_sets[mi] < s:
                    lo = mi + 1
                else:
                    hi = mi
            if lo > 0:
                dt_set_prev = min(2400.0, max(0.0, t_set[s] - t_set[on_sets[lo - 1]]))

        # Active holds on the same hand (strictly excludes self lane if self is also marked)
        hold_same = _popcount7((H_s[s] & h_mask) & (~(1 << ci)))
        out[i, 4] = np.log1p(dt_set_prev / 50.0)
        out[i, 5] = 1.0 / (1.0 + (dt_set_prev / 120.0) ** 2)
        out[i, 16] = float(hold_same) / 4.0

        # Same-hand onset-set kinematics
        dt_h_prev = 2400.0
        dt_h_next = 2400.0
        h_sets = hand_sets_0 if si == 0 else hand_sets_1
        n_hs = n_h0 if si == 0 else n_h1
        ph = hand_pos[s, si]

        if not rel[i]:
            mo = M_on[s]
            g_sz = float(_popcount7(mo))
            mh = mo & h_mask
            mo_other = mo & o_mask
            h_sz = float(_popcount7(mh))
            o_sz = float(_popcount7(mo_other))

            out[i, 0] = np.log1p(g_sz)
            out[i, 1] = h_sz / 4.0
            out[i, 2] = o_sz / 4.0
            out[i, 3] = 1.0 if (h_sz > 0.0 and o_sz > 0.0) else 0.0
            out[i, 6] = 1.0 / max(g_sz, 1.0)
            out[i, 12] = cross_alt_prev

            # Minimum finger recovery time over all fingers in M_s(hand)
            min_recov = 2400.0
            for c in range(7):
                if (mh & (1 << c)) != 0:
                    pt = prev_lane_t_at_set[s, c]
                    if pt > -1e8:
                        rec = min(2400.0, max(0.0, t_set[s] - pt))
                        if rec < min_recov:
                            min_recov = rec
            out[i, 15] = np.log1p(min_recov / 50.0)

            if ph > 0:
                sp_h = h_sets[ph - 1]
                dt_h_prev = min(2400.0, max(0.0, t_set[s] - t_set[sp_h]))
                mh_p = M_on[sp_h] & h_mask
                ov_p = float(_popcount7(mh & mh_p)) / max(h_sz, 1.0)
                out[i, 9] = ov_p
                out[i, 10] = ov_p * np.exp(-dt_h_prev / 140.0)
                out[i, 11] = (1.0 - ov_p) * np.exp(-dt_h_prev / 250.0)

                # Repeat rate over last <= 8 same-hand gestures
                start_k = max(0, ph - 8)
                matches = 0
                for k_i in range(start_k, ph):
                    if (M_on[h_sets[k_i]] & h_mask) == mh:
                        matches += 1
                out[i, 14] = float(matches) / float(ph - start_k)
            else:
                out[i, 11] = 0.0

            if ph >= 2:
                sp2_h = h_sets[ph - 2]
                mh_p2 = M_on[sp2_h] & h_mask
                denom2 = max(h_sz + float(_popcount7(mh_p2)), 1.0)
                out[i, 13] = float(_popcount7(mh ^ mh_p2)) / denom2

            if ph >= 0 and ph + 1 < n_hs:
                sn_h = h_sets[ph + 1]
                dt_h_next = min(2400.0, max(0.0, t_set[sn_h] - t_set[s]))
                mh_n = M_on[sn_h] & h_mask
                ov_n = float(_popcount7(mh & mh_n)) / max(h_sz, 1.0)
                out[i, 18] = ov_n * np.exp(-dt_h_next / 140.0)
                out[i, 19] = (1.0 - ov_n) * np.exp(-dt_h_next / 250.0)

            out[i, 7] = np.log1p(dt_h_prev / 50.0)
            out[i, 8] = 1.0 / (1.0 + (dt_h_prev / 120.0) ** 2)
            out[i, 17] = np.log1p(dt_h_next / 50.0)
        else:
            # Release event: preserve timing context cleanly with onset-shape channels = 0
            pt = prev_lane_t_at_set[s, ci]
            rec_r = min(2400.0, max(0.0, t_set[s] - pt)) if pt > -1e8 else 2400.0
            out[i, 15] = np.log1p(rec_r / 50.0)
            out[i, 7] = np.log1p(dt_set_prev / 50.0)
            out[i, 8] = 1.0 / (1.0 + (dt_set_prev / 120.0) ** 2)
            out[i, 17] = np.log1p(2400.0 / 50.0)

    return out


def extract_gesture_events(t, l, h, e, od) -> np.ndarray:
    """Compute canonical 20D gesture-transition features aligned with bb_v0_data.extract_events."""
    t = np.asarray(t, np.float64)
    l = np.asarray(l, np.int64)
    h = np.asarray(h, np.bool_)
    e = np.asarray(e, np.float64)
    (tc, cc, hc, ec, _), _ = canonical_with_map(t, l, h, e, float(od))
    n_notes = len(tc)
    all_t = np.r_[tc, ec[hc]]
    all_c = np.r_[cc, cc[hc]].astype(np.int64)
    all_end = np.r_[np.where(hc, ec, -1e6), ec[hc]]
    all_rel = np.r_[np.zeros(n_notes, np.bool_), np.ones(int(hc.sum()), np.bool_)]
    evt_order = np.lexsort((all_c, all_rel, all_t))
    ts = all_t[evt_order]
    cs = all_c[evt_order]
    rel = all_rel[evt_order]
    ends = all_end[evt_order]

    if np.any(cs == 3):
        res = 0.5 * (_gesture_stream(ts, cs, rel, ends, -1) + _gesture_stream(ts, cs, rel, ends, 1))
    else:
        res = _gesture_stream(ts, cs, rel, ends, 1)
    assert np.isfinite(res).all()
    return res.astype(np.float32)

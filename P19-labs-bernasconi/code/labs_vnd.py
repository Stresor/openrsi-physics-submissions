#!/usr/bin/env python3
"""Own-search LABS optimizer v6: VND = 1-flip + exact full 2-flip + BLOCK-flip
+ sampled 3-flip, inside an ILS loop. Wave 4 move classes (new vs wave 3).

New move classes
----------------
1. Block flip: flip a contiguous segment [a,b). Exact delta in O(n*|B|):
   for lag k the crossing pairs (exactly one endpoint in B) give
       dC_k = -2*A_k,  A_k = sum_{crossing j} s_j*s_{j+k},
       dE   = sum_k [4*A_k^2 - 4*C_k*A_k] = sum_k 4*A_k*(A_k - C_k).
   Crossing ranges:
     type1 (j in B, j+k outside): j in [max(a,b-k), min(b-1,n-1-k)]
     type2 (j outside, j+k in B): j in [max(0,a-k), min(a-1,b-1-k)]
2. 3-flip: three positions flipped together. Exact delta in O(n):
   for each lag k, with F={i<j<l},
       P_k = sum_{m in F, m+k<n} s_m s_{m+k}
       S_k = sum_{m in F, m-k>=0} s_{m-k} s_m
       R_k = pairs inside F at distance k (j-i, l-j, l-i)
       dC_k = -2*(P_k + S_k - 2*R_k);  dE = sum_k [2*C_k*dC_k + dC_k^2]
   (Reduces to the known single-flip formula for |F|=1.)

The ILS wrapper keeps wave-3 random-flip kicks and adds block-flip kicks
(flip a random segment, then re-descend) as a different perturbation class.

All deltas are exact int64. Selftest (--selftest) verifies every delta and
every apply against a brute-force reference on random small cases.

Own implementation; Physics Commons problem 19.

Usage:
  python labs_vnd.py --selftest
  python labs_vnd.py --length 455 --seed 501 --seconds 5400 --outdir results --tag v501
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from labs_ils import apply_flip, energy_bits, kick_apply
from labs_full2 import d1_scan, best2flip, full2_descend


# ---------------------------------------------------------------- deltas ----
@njit(cache=True)
def block_delta(s, C, n, a, b):
    """Exact dE for flipping block [a, b). No mutation."""
    dE = 0
    for k in range(1, n):
        A = 0
        # type 1: j in B, j+k outside (must be >= b)
        lo = a
        if b - k > lo:
            lo = b - k
        hi = b - 1
        if n - 1 - k < hi:
            hi = n - 1 - k
        for j in range(lo, hi + 1):
            A += s[j] * s[j + k]
        # type 2: j outside (< a), j+k in B
        lo2 = a - k
        if lo2 < 0:
            lo2 = 0
        hi2 = a - 1
        if b - 1 - k < hi2:
            hi2 = b - 1 - k
        for j in range(lo2, hi2 + 1):
            A += s[j] * s[j + k]
        ck = C[k - 1]
        dE += 4 * A * (A - ck)
    return dE


@njit(cache=True)
def triple_delta(s, C, n, i, j, l):
    """Exact dE for flipping positions i<j<l together. No mutation."""
    dE = 0
    for k in range(1, n):
        P = 0
        if i + k < n:
            P += s[i] * s[i + k]
        if j + k < n:
            P += s[j] * s[j + k]
        if l + k < n:
            P += s[l] * s[l + k]
        S = 0
        if i - k >= 0:
            S += s[i - k] * s[i]
        if j - k >= 0:
            S += s[j - k] * s[j]
        if l - k >= 0:
            S += s[l - k] * s[l]
        R = 0
        if j - i == k:
            R += s[i] * s[j]
        if l - j == k:
            R += s[j] * s[l]
        if l - i == k:
            R += s[i] * s[l]
        dC = -2 * (P + S - 2 * R)
        ck = C[k - 1]
        dE += 2 * ck * dC + dC * dC
    return dE


# ---------------------------------------------------------------- applies ----
@njit(cache=True)
def apply_block(s, C, M, rs2, a, b, n):
    """Flip block [a, b) in place, updating s, C, M, rs2. Returns exact dE."""
    dE = 0
    for k in range(1, n):
        A = 0
        lo = a
        if b - k > lo:
            lo = b - k
        hi = b - 1
        if n - 1 - k < hi:
            hi = n - 1 - k
        for j in range(lo, hi + 1):
            A += s[j] * s[j + k]
        lo2 = a - k
        if lo2 < 0:
            lo2 = 0
        hi2 = a - 1
        if b - 1 - k < hi2:
            hi2 = b - 1 - k
        for j in range(lo2, hi2 + 1):
            A += s[j] * s[j + k]
        ck = C[k - 1]
        C[k - 1] = ck - 2 * A
        dE += C[k - 1] * C[k - 1] - ck * ck
    # flip spins; update M rows and rs2 incrementally (exact even when two
    # flipped spins hit the same M entry: sequential deltas compose correctly)
    for i in range(a, b):
        si = s[i]
        s[i] = -si
        q = 4 * si * si
        for k in range(1, n):
            if i + k < n:
                r = i + k
                old = M[r, k - 1]
                M[r, k - 1] = old - 2 * si
                rs2[r] += -4 * si * old + q
            if i - k >= 0:
                r = i - k
                old = M[r, k - 1]
                M[r, k - 1] = old - 2 * si
                rs2[r] += -4 * si * old + q
    return dE


# ---------------------------------------------------------------- polish ----
def polish(s, C, M, rs2, E, n, rng, nblock=150, ntriple=1500, bmax=60,
           max_pass=200):
    """Best-improvement descent over sampled block flips and 3-flips.
    Exact deltas only; stops when no sampled move improves."""
    for _ in range(max_pass):
        best_d = 0
        best = None
        for _ in range(nblock):
            L = int(rng.integers(3, bmax + 1))
            a = int(rng.integers(0, n - L + 1))
            d = block_delta(s, C, n, a, a + L)
            if d < best_d:
                best_d = d
                best = (0, a, a + L)
        for _ in range(ntriple):
            pick = rng.choice(n, size=3, replace=False)
            i, j, l = sorted(int(v) for v in pick)
            d = triple_delta(s, C, n, i, j, l)
            if d < best_d:
                best_d = d
                best = (1, i, j, l)
        if best is None:
            break
        if best[0] == 0:
            _, a, b = best
            E += apply_block(s, C, M, rs2, a, b, n)
        else:
            _, i, j, l = best
            E += apply_flip(s, C, M, rs2, i, n)
            E += apply_flip(s, C, M, rs2, j, n)
            E += apply_flip(s, C, M, rs2, l, n)
    return E


def vnd_descend(s, C, M, rs2, E, n, rng, d1):
    """Full 2-flip descent + block/3-flip polish, alternating."""
    while True:
        E = full2_descend(s, C, M, rs2, E, n, d1)
        E2 = polish(s, C, M, rs2, E, n, rng)
        if E2 >= E:
            return E
        E = E2


# ---------------------------------------------------------------- ILS loop ---
def build_state(s, n):
    C = np.zeros(n - 1, dtype=np.int64)
    M = np.zeros((n, n - 1), dtype=np.int64)
    rs2 = np.zeros(n, dtype=np.int64)
    for i in range(n):
        for kk in range(1, n):
            v = 0
            if i - kk >= 0:
                v += s[i - kk]
            if i + kk < n:
                v += s[i + kk]
            M[i, kk - 1] = v
        rs2[i] = int(np.dot(M[i], M[i]))
    for kk in range(1, n):
        C[kk - 1] = int(np.dot(s[: n - kk], s[kk:]))
    E = int(np.dot(C, C))
    return C, M, rs2, E


def run_vnd(n, seed, seconds, outdir, tag, kick_lo=4, kick_hi=25,
            revert_thr=200, big_kick_after=300, init_bits=None,
            bmax=60, nblock=150, ntriple=1500):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    if init_bits is not None:
        assert len(init_bits) == n and set(init_bits) <= {'0', '1'}
        s = np.fromiter((1 if c == '1' else -1 for c in init_bits),
                        dtype=np.int64, count=n)
    else:
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
    C, M, rs2, E = build_state(s, n)
    if init_bits is not None:
        bits0 = ''.join('1' if v > 0 else '0' for v in s)
        assert E == energy_bits(bits0), (E, energy_bits(bits0))
    d1 = np.zeros(n, dtype=np.int64)

    # initial descent with the new move classes included
    E = vnd_descend(s, C, M, rs2, E, n, rng, d1)
    bits = ''.join('1' if v > 0 else '0' for v in s)
    assert E == energy_bits(bits), (E, energy_bits(bits))
    bestE = E
    best_s = s.copy()
    curE = E
    with open(prog_file, 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} start E={bestE} '
                f'F={n * n / (2 * bestE):.5f}\n')
    rec = {'length': n, 'bits': bits, 'energy': int(bestE), 'seed': seed,
           'tag': tag, 't': time.time(), 'it': 0}
    tmp = best_file.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec))
    os.replace(tmp, best_file)

    state = (seed * 2654435761 + 12345) & 0x7FFFFFFFFFFFFFFF
    if state == 0:
        state = 987654321
    t0 = time.time()
    it = 0
    no_improve = 0
    while time.time() - t0 < seconds:
        it += 1
        if no_improve > big_kick_after:
            mode = 2  # big block kick
            k = int(rng.integers(40, 120))
            no_improve = 0
        else:
            mode = int(rng.integers(0, 3))  # 0/1 random flips, 2 block kick
            k = int(rng.integers(kick_lo, kick_hi + 1))
        saved = s.copy()
        savedC = C.copy()
        savedM = M.copy()
        savedrs = rs2.copy()
        savedE = E
        if mode == 2:
            L = min(k, n // 2)
            a = int(rng.integers(0, n - L + 1))
            E += apply_block(s, C, M, rs2, a, a + L, n)
        else:
            E, state = kick_apply(s, C, M, rs2, E, n, state,
                                  mode % 2, k)
        E = vnd_descend(s, C, M, rs2, E, n, rng, d1)
        if E < curE:
            curE = E
        elif E > curE + revert_thr:
            s[:] = saved
            C[:] = savedC
            M[:] = savedM
            rs2[:] = savedrs
            E = savedE
        if E < bestE:
            bestE = E
            best_s = s.copy()
            no_improve = 0
            bits = ''.join('1' if v > 0 else '0' for v in best_s)
            rec = {'length': n, 'bits': bits, 'energy': int(bestE),
                   'seed': seed, 'tag': tag, 't': time.time(), 'it': it}
            tmp = best_file.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, best_file)
            with open(prog_file, 'a') as f:
                f.write(f'{time.strftime("%H:%M:%S")} it={it} E={bestE} '
                        f'F={n * n / (2 * bestE):.5f}\n')
        else:
            no_improve += 1
    return int(bestE), best_s


# --------------------------------------------------------------- selftest ---
def selftest():
    rng = np.random.default_rng(12345)
    for trial in range(300):
        n = int(rng.integers(15, 70))
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
        C, M, rs2, E = build_state(s, n)
        bits = ''.join('1' if v > 0 else '0' for v in s)
        assert E == energy_bits(bits)

        def ref_energy(sv):
            cc = np.zeros(n - 1, dtype=np.int64)
            for k in range(1, n):
                cc[k - 1] = int(np.dot(sv[: n - k], sv[k:]))
            return int(np.dot(cc, cc))

        # block deltas + applies
        for _ in range(15):
            L = int(rng.integers(1, min(12, n) + 1))
            a = int(rng.integers(0, n - L + 1))
            d = block_delta(s, C, n, a, a + L)
            s2 = s.copy()
            s2[a:a + L] *= -1
            assert ref_energy(s2) - E == d, ('block_delta', trial, a, L)
            s3, C3, M3, rs3 = s.copy(), C.copy(), M.copy(), rs2.copy()
            d3 = apply_block(s3, C3, M3, rs3, a, a + L, n)
            assert d3 == d
            _, _, _, E3 = build_state(s3, n)
            assert E3 == E + d
            cc, mm, rr, _ = build_state(s3, n)
            assert np.array_equal(cc, C3) and np.array_equal(mm, M3) \
                and np.array_equal(rr, rs3), ('apply_block state', trial)
        # triple deltas + applies
        for _ in range(15):
            i, j, l = sorted(int(v) for v in rng.choice(n, 3, replace=False))
            d = triple_delta(s, C, n, i, j, l)
            s2 = s.copy()
            s2[[i, j, l]] *= -1
            assert ref_energy(s2) - E == d, ('triple_delta', trial, i, j, l)
            s3, C3, M3, rs3 = s.copy(), C.copy(), M.copy(), rs2.copy()
            d3 = 0
            for p in (i, j, l):
                d3 += apply_flip(s3, C3, M3, rs3, p, n)
            assert d3 == d, ('triple apply', trial)
        # 1-flip delta consistency between block_delta and apply_flip
        i = int(rng.integers(0, n))
        d = block_delta(s, C, n, i, i + 1)
        s3, C3, M3, rs3 = s.copy(), C.copy(), M.copy(), rs2.copy()
        d3 = apply_flip(s3, C3, M3, rs3, i, n)
        assert d == d3, ('1-flip consistency', trial, i)
        assert energy_bits(''.join('1' if v > 0 else '0' for v in s3)) \
            == E + d3
    print('selftest OK: block/3-flip deltas and applies are exact')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--length', type=int)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--kick-lo', type=int, default=4)
    ap.add_argument('--kick-hi', type=int, default=25)
    ap.add_argument('--revert', type=int, default=200)
    ap.add_argument('--bmax', type=int, default=60)
    ap.add_argument('--nblock', type=int, default=150)
    ap.add_argument('--ntriple', type=int, default=1500)
    ap.add_argument('--init', default=None)
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    assert a.length is not None
    init_bits = None
    if a.init:
        init_bits = json.load(open(a.init))['bits']
    e, s = run_vnd(a.length, a.seed, a.seconds, a.outdir, a.tag,
                   kick_lo=a.kick_lo, kick_hi=a.kick_hi, revert_thr=a.revert,
                   init_bits=init_bits, bmax=a.bmax, nblock=a.nblock,
                   ntriple=a.ntriple)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""Own-search LABS optimizer v7: dual-step style, OWN implementation.

Method basis: prose of arXiv:2409.07222 (dual-step optimization; method
prose only — no answer tables, no strings, nothing seeded from them).

Step 1 analogue — skew-symmetric restricted-class search (odd n = 2k+1):
    s[k+i] = (-1)^i * s[k-i],  i = 1..k
which forces C_m = 0 for every ODD lag m, so E = sum over even lags only.
Search space = first k+1 spins; the rest follow by the mirror rule. A
skew-preserving 1-flip flips positions j and 2k-j together (center k alone).
Exact combined delta for flipping two positions p, q at once:
    dE = d1[p] + d1[q] + 8*s_p*s_q*G[p,q] + extra(p,q)
with G[p,q] = <M_p, M_q> and extra the single-lag cross term (same closed
form used by labs_full2.best2flip for arbitrary pairs).

Step 2 analogue — priority-queue refinement over the UNRESTRICTED space:
best-first search on 1-flip children with a seen-hash set, plus rotations of
new bests pushed back into the queue (rotations have similar energy but are
unreachable by flips under the aperiodic metric).

Selftest (--selftest) verifies: odd lags vanish under the mirror rule,
skew_flip_delta is exact vs brute force, skew descent preserves symmetry,
PQ child energies are exact.

Own implementation; Physics Commons problem 19.

Usage:
  python labs_dual.py --selftest
  python labs_dual.py --mode skew  --length 455 --seed 601 --seconds 32400 --outdir results --tag d601
  python labs_dual.py --mode pq    --length 455 --seed 606 --seconds 32400 --outdir results --tag d606 --init results/best_455_k704.json
"""
import argparse
import hashlib
import heapq
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from labs_ils import apply_flip, energy_bits
from labs_full2 import d1_scan, best2flip, full2_descend


# ---------------------------------------------------------- skew helpers ---
def skew_full(free, n):
    """Expand free spins f[0..k] (positions 0..k) to the full skew sequence.
    Rule (0-indexed, n=2k+1): s[k+i] = (-1)^i * s[k-i]."""
    k = (n - 1) // 2
    assert len(free) == k + 1
    s = np.empty(n, dtype=np.int64)
    s[: k + 1] = free[: k + 1]
    for i in range(1, k + 1):
        s[k + i] = ((-1) ** i) * free[k - i]
    return s


@njit(cache=True)
def skew_flip_delta(s, C, M, rs2, d1, j, m, n):
    """Exact dE for flipping positions j and m (j != m) simultaneously.
    Same closed form as the full 2-flip delta, evaluated for one pair."""
    k0 = abs(j - m) - 1
    G = 0
    for kk in range(n - 1):
        G += M[j, kk] * M[m, kk]
    Cdiag = C[k0]
    Mp = M[j, k0]
    Mm = M[m, k0]
    ss = s[j] * s[m]
    dp = -2 * s[j]
    dm = -2 * s[m]
    extra = 4 * ss * (2 * Cdiag + 2 * (dp * Mp + dm * Mm) + 4 * ss)
    return d1[j] + d1[m] + 8 * ss * G + extra


@njit(cache=True)
def build_state(s, n):
    """Full state (C, M, rs2, E) from spins; jitted for PQ throughput."""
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
        acc = 0
        for kk in range(n - 1):
            acc += M[i, kk] * M[i, kk]
        rs2[i] = acc
    for kk in range(1, n):
        acc = 0
        for i in range(n - kk):
            acc += s[i] * s[i + kk]
        C[kk - 1] = acc
    E = 0
    for kk in range(n - 1):
        E += C[kk] * C[kk]
    return C, M, rs2, E


def bits_of(s):
    return ''.join('1' if v > 0 else '0' for v in s)


def check_skew(s, n):
    """Verify the mirror rule and that all odd lags vanish."""
    k = (n - 1) // 2
    for i in range(1, k + 1):
        assert s[k + i] == ((-1) ** i) * s[k - i], 'mirror rule broken'
    C = np.array([int(np.dot(s[: n - m], s[m:])) for m in range(1, n)])
    for m in range(1, n, 2):
        assert C[m - 1] == 0, f'odd lag {m} nonzero'
    return C


# ------------------------------------------------------- skew space ILS ----
def skew_descend(s, C, M, rs2, E, n, d1):
    """Best-improvement descent over skew-preserving 1-flips."""
    k = (n - 1) // 2
    while True:
        bestd = 0
        bestj = -1
        for j in range(k + 1):
            if j == k:
                d = int(d1[k])
            else:
                d = int(skew_flip_delta(s, C, M, rs2, d1, j, 2 * k - j, n))
            if d < bestd:
                bestd = d
                bestj = j
        if bestj < 0:
            return E
        if bestj == k:
            E += apply_flip(s, C, M, rs2, k, n)
        else:
            m = 2 * k - bestj
            E += apply_flip(s, C, M, rs2, bestj, n)
            E += apply_flip(s, C, M, rs2, m, n)
        d1_scan(s, C, M, rs2, n, d1)


def run_skew(n, seed, seconds, outdir, tag, kick_pairs=2, kick_trips=3,
             revert_thr=300, init_free=None):
    assert n % 2 == 1
    k = (n - 1) // 2
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    if init_free is not None:
        free = np.array(init_free, dtype=np.int64)
    else:
        free = (rng.integers(0, 2, size=k + 1) * 2 - 1).astype(np.int64)
    s = skew_full(free, n)
    check_skew(s, n)
    C, M, rs2, E = build_state(s, n)
    d1 = np.zeros(n, dtype=np.int64)
    d1_scan(s, C, M, rs2, n, d1)

    E = skew_descend(s, C, M, rs2, E, n, d1)
    check_skew(s, n)
    bits = bits_of(s)
    assert E == energy_bits(bits), (E, energy_bits(bits))
    bestE = E
    best_s = s.copy()
    curE = E
    with open(prog_file, 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} start E={bestE} '
                f'F={n * n / (2 * bestE):.5f}\n')
    tmp = best_file.with_suffix('.tmp')
    tmp.write_text(json.dumps({'length': n, 'bits': bits, 'energy': int(E),
                               'seed': seed, 'tag': tag, 't': time.time(),
                               'it': 0}))
    os.replace(tmp, best_file)

    t0 = time.time()
    it = 0
    no_improve = 0
    while time.time() - t0 < seconds:
        it += 1
        saved = s.copy()
        savedC = C.copy()
        savedM = M.copy()
        savedrs = rs2.copy()
        savedE = E
        # kick: skew-preserving random multi-flips
        if rng.random() < 0.15 and no_improve > 200:
            nk = int(rng.integers(6, 20))
        else:
            nk = kick_pairs
        for _ in range(nk):
            j = int(rng.integers(0, k + 1))
            if j == k:
                E += apply_flip(s, C, M, rs2, k, n)
            else:
                m = 2 * k - j
                E += apply_flip(s, C, M, rs2, j, n)
                E += apply_flip(s, C, M, rs2, m, n)
        if rng.random() < 0.3:
            for _ in range(kick_trips):
                j = int(rng.integers(0, k + 1))
                if j == k:
                    E += apply_flip(s, C, M, rs2, k, n)
                else:
                    m = 2 * k - j
                    E += apply_flip(s, C, M, rs2, j, n)
                    E += apply_flip(s, C, M, rs2, m, n)
        E = skew_descend(s, C, M, rs2, E, n, d1)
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
            bits = bits_of(best_s)
            tmp = best_file.with_suffix('.tmp')
            tmp.write_text(json.dumps({'length': n, 'bits': bits,
                                       'energy': int(bestE), 'seed': seed,
                                       'tag': tag, 't': time.time(),
                                       'it': it}))
            os.replace(tmp, best_file)
            with open(prog_file, 'a') as f:
                f.write(f'{time.strftime("%H:%M:%S")} it={it} E={bestE} '
                        f'F={n * n / (2 * bestE):.5f}\n')
        else:
            no_improve += 1
    return int(bestE), best_s


# ------------------------------------------------- priority queue refine ---
def _h(b):
    return hashlib.blake2b(b, digest_size=16).digest()


def run_pq(n, seed, seconds, outdir, tag, init_bits, tu_mult=1500, tr=6,
           pq_cap=400_000, seen_cap=15_000_000):
    """Memory-capped PQ refinement. Wave-5 incident: the unbounded seen set
    grew to tens of GB (455 children per pop, ~100 pops/s) and OOM-killed the
    whole box, so seen is cleared at seen_cap and the heap trimmed at pq_cap."""
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    s = np.fromiter((1 if c == '1' else -1 for c in init_bits),
                    dtype=np.int64, count=n)
    C, M, rs2, E = build_state(s, n)
    bits = bits_of(s)
    assert E == energy_bits(bits)
    bestE = E
    best_s = s.copy()
    with open(prog_file, 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} start E={bestE} '
                f'F={n * n / (2 * bestE):.5f}\n')
    tmp = best_file.with_suffix('.tmp')
    tmp.write_text(json.dumps({'length': n, 'bits': bits, 'energy': int(E),
                               'seed': seed, 'tag': tag, 't': time.time(),
                               'it': 0}))
    os.replace(tmp, best_file)

    tu = tu_mult * n
    pq = []
    seen = set()
    root = _h(init_bits.encode())
    seen.add(root)
    heapq.heappush(pq, (E, init_bits))
    pops = 0
    since_imp = 0
    d1 = np.zeros(n, dtype=np.int64)
    t0 = time.time()
    while pq and since_imp < tu and time.time() - t0 < seconds:
        e_cur, cur = heapq.heappop(pq)
        pops += 1
        since_imp += 1
        # rebuild state for the popped sequence
        sc = np.fromiter((1 if c == '1' else -1 for c in cur),
                         dtype=np.int64, count=n)
        Cc, Mc, rsc, Ec = build_state(sc, n)
        assert Ec == e_cur
        d1_scan(sc, Cc, Mc, rsc, n, d1)
        for i in range(n):
            child = cur[:i] + ('0' if cur[i] == '1' else '1') + cur[i + 1:]
            h = _h(child.encode())
            if h in seen:
                continue
            if len(seen) >= seen_cap:
                seen.clear()  # bounded memory; mild re-exploration accepted
                seen.add(root)
            seen.add(h)
            ce = e_cur + int(d1[i])
            heapq.heappush(pq, (ce, child))
            if ce < bestE:
                bestE = ce
                since_imp = 0
                sb = np.fromiter((1 if c == '1' else -1 for c in child),
                                 dtype=np.int64, count=n)
                assert ce == energy_bits(child)
                best_s = sb.copy()
                tmp = best_file.with_suffix('.tmp')
                tmp.write_text(json.dumps({'length': n, 'bits': child,
                                           'energy': int(ce), 'seed': seed,
                                           'tag': tag, 't': time.time(),
                                           'it': pops}))
                os.replace(tmp, best_file)
                with open(prog_file, 'a') as f:
                    f.write(f'{time.strftime("%H:%M:%S")} pops={pops} '
                            f'E={ce} F={n * n / (2 * ce):.5f}\n')
                # rotations of the new best (similar energy, flip-unreachable)
                arr = list(child)
                for r in range(1, tr + 1):
                    for rot in (arr[-r:] + arr[:-r], arr[r:] + arr[:r]):
                        rb = ''.join(rot)
                        h = _h(rb.encode())
                        if h not in seen:
                            seen.add(h)
                            re_ = energy_bits(rb)
                            heapq.heappush(pq, (re_, rb))
        if len(pq) > pq_cap:
            # trim: keep the best half, drop seen-marked ones lazily
            keep = sorted(pq)[: pq_cap // 2]
            pq = keep
            heapq.heapify(pq)
    return int(bestE), best_s


# --------------------------------------------------------------- selftest ---
def selftest():
    rng = np.random.default_rng(777)
    for trial in range(120):
        k = int(rng.integers(8, 30))
        n = 2 * k + 1
        free = (rng.integers(0, 2, size=k + 1) * 2 - 1).astype(np.int64)
        s = skew_full(free, n)
        check_skew(s, n)  # mirror rule + all odd lags zero
        C, M, rs2, E = build_state(s, n)
        bits = bits_of(s)
        assert E == energy_bits(bits)
        d1 = np.zeros(n, dtype=np.int64)
        d1_scan(s, C, M, rs2, n, d1)
        # skew_flip_delta exactness for random skew pairs
        for _ in range(8):
            j = int(rng.integers(0, k))
            m = 2 * k - j
            d = int(skew_flip_delta(s, C, M, rs2, d1, j, m, n))
            s2 = s.copy()
            s2[j] *= -1
            s2[m] *= -1
            check_skew(s2, n)
            _, _, _, E2 = build_state(s2, n)
            assert E2 - E == d, ('skew_flip_delta', trial, j, m)
        # center flip is skew-preserving and d1-exact
        d = int(d1[k])
        s2 = s.copy()
        s2[k] *= -1
        check_skew(s2, n)
        _, _, _, E2 = build_state(s2, n)
        assert E2 - E == d
        # skew descent keeps symmetry and energy exact
        s3, C3, M3, rs3 = s.copy(), C.copy(), M.copy(), rs2.copy()
        d13 = np.zeros(n, dtype=np.int64)
        d1_scan(s3, C3, M3, rs3, n, d13)
        E3 = skew_descend(s3, C3, M3, rs3, E, n, d13)
        check_skew(s3, n)
        assert E3 == energy_bits(bits_of(s3))
        # PQ child energies exact for a small case
        if trial < 5:
            ss = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
            b0 = bits_of(ss)
            _, _, _, E0 = build_state(ss, n)
            assert E0 == energy_bits(b0)
            for i in range(n):
                child = b0[:i] + ('0' if b0[i] == '1' else '1') + b0[i + 1:]
                sc = ss.copy()
                sc[i] *= -1
                _, _, _, Ec = build_state(sc, n)
                assert Ec == energy_bits(child)
    print('selftest OK: skew rule, skew deltas, descent, PQ energies exact')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--mode', choices=['skew', 'pq'], default='skew')
    ap.add_argument('--length', type=int)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--revert', type=int, default=300)
    ap.add_argument('--tu-mult', type=int, default=1500)
    ap.add_argument('--init', default=None)
    a = ap.parse_args()
    if a.selftest:
        selftest()
        return
    assert a.length is not None
    if a.mode == 'skew':
        init_free = None
        if a.init:
            init_bits = json.load(open(a.init))['bits']
            k = (a.length - 1) // 2
            init_free = [1 if c == '1' else -1 for c in init_bits[: k + 1]]
        e, s = run_skew(a.length, a.seed, a.seconds, a.outdir, a.tag,
                        revert_thr=a.revert, init_free=init_free)
    else:
        assert a.init
        init_bits = json.load(open(a.init))['bits']
        e, s = run_pq(a.length, a.seed, a.seconds, a.outdir, a.tag,
                      init_bits, tu_mult=a.tu_mult)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
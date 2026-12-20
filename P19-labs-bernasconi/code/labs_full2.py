#!/usr/bin/env python3
"""Own-search LABS optimizer v5: ILS with the EXACT full 2-flip neighborhood.

For positions p,q the 2-flip energy delta has the closed form
    dE(p,q) = d1[p] + d1[q] + 8*s_p*s_q*G[p,q],
    G[p,q]  = sum_k M[p,k]*M[q,k]   (Gram matrix of M's rows)
so the whole O(n^2) pair scan = d1 (numba) + one float64 BLAS Gram + one
rank-1 correction. M entries are in {-2,0,2} and |G| <= 4*(n-1), so the
float64 Gram is exact for int64 conversion. This strictly strengthens the
top-T candidate 2-flip used in labs_ils.py.

Own implementation; Physics Commons problem 19.

Usage:
  python labs_full2.py --length 455 --seed 401 --seconds 5400 --outdir results --tag f401
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from labs_ils import apply_flip, energy_bits, kick_apply, TOP_T


@njit(cache=True)
def d1_scan(s, C, M, rs2, n, d1):
    """Fill d1[i] with 1-flip deltas; return (best_i, best_delta)."""
    bestd = 0
    besti = -1
    for i in range(n):
        si = s[i]
        dot = 0
        for k in range(n - 1):
            dot += M[i, k] * C[k]
        d = -4 * si * dot + 4 * rs2[i]
        d1[i] = d
        if d < bestd:
            bestd = d
            besti = i
    return besti, bestd


def best2flip(s, d1, M, C, n):
    """Exact best 2-flip over ALL pairs. Returns (p, q, delta).

    delta(p,q) = d1[p] + d1[q] + 8*s_p*s_q*G[p,q] + extra(p,q)
    where G = Gram of M's rows, and extra accounts for the single lag
    k0=|p-q| where the product term s_p*s_q is touched by BOTH flips
    (its delta carries the cross term dval_p*dval_q = 4*s_p*s_q).
    """
    Mf = M.astype(np.float64)
    G = (Mf @ Mf.T).astype(np.int64)          # exact: entries |.|<=4*(n-1)
    idx = np.arange(n)
    IDX = np.maximum(np.abs(np.subtract.outer(idx, idx)) - 1, 0)  # lag |p-q|-1
    Cdiag = C[IDX]
    Mpq = M[idx[:, None], IDX]                # Mpq[p,q] = M[p, |p-q|-1]
    ss = np.outer(s, s)
    dvp = -2 * s
    extra = 4 * ss * (2 * Cdiag
                      + 2 * (dvp[:, None] * Mpq + dvp[None, :] * Mpq.T)
                      + 4 * ss)
    D = d1[:, None] + d1[None, :] + 8 * ss * G + extra
    np.fill_diagonal(D, 0)
    idxmin = int(np.argmin(D))
    p, q = np.unravel_index(idxmin, (n, n))
    return int(p), int(q), int(D[p, q])


def full2_descend(s, C, M, rs2, E, n, d1):
    """Best-improvement descent over 1-flips AND full 2-flips."""
    while True:
        besti, bestd = d1_scan(s, C, M, rs2, n, d1)
        p, q, d2 = best2flip(s, d1, M, C, n)
        if bestd < 0 and bestd <= d2:
            E += apply_flip(s, C, M, rs2, besti, n)
        elif d2 < 0:
            dp = apply_flip(s, C, M, rs2, p, n)
            dq = apply_flip(s, C, M, rs2, q, n)
            E += dp + dq
        else:
            break
    return E


def run_full2(n, seed, seconds, outdir, tag, kick_lo=4, kick_hi=25,
              revert_thr=200, big_kick_after=300, init_bits=None):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    if init_bits is not None:
        assert len(init_bits) == n and set(init_bits) <= {'0', '1'}
        s = np.fromiter((1 if c == '1' else -1 for c in init_bits),
                        dtype=np.int64, count=n)
        assert energy_bits(init_bits) == energy_bits(
            ''.join('1' if v > 0 else '0' for v in s))
    else:
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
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

    d1 = np.zeros(n, dtype=np.int64)

    E = full2_descend(s, C, M, rs2, E, n, d1)
    bits = ''.join('1' if v > 0 else '0' for v in s)
    assert E == energy_bits(bits), (E, energy_bits(bits))
    bestE = E
    best_s = s.copy()
    curE = E

    state = (seed * 2654435761 + 12345) & 0x7FFFFFFFFFFFFFFF
    if state == 0:
        state = 987654321
    t0 = time.time()
    it = 0
    no_improve = 0
    while time.time() - t0 < seconds:
        it += 1
        if no_improve > big_kick_after:
            mode = 1
            k = int(rng.integers(30, 80))
            no_improve = 0
        else:
            mode = int(rng.integers(0, 2))
            k = int(rng.integers(kick_lo, kick_hi + 1))
        saved = s.copy()
        savedC = C.copy()
        savedM = M.copy()
        savedrs = rs2.copy()
        savedE = E
        E, state = kick_apply(s, C, M, rs2, E, n, state, mode, k)
        E = full2_descend(s, C, M, rs2, E, n, d1)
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--kick-lo', type=int, default=4)
    ap.add_argument('--kick-hi', type=int, default=25)
    ap.add_argument('--revert', type=int, default=200)
    ap.add_argument('--init', default=None,
                    help='path to own best_*.json to intensify from')
    a = ap.parse_args()
    init_bits = None
    if a.init:
        init_bits = json.load(open(a.init))['bits']
    e, s = run_full2(a.length, a.seed, a.seconds, a.outdir, a.tag,
                     kick_lo=a.kick_lo, kick_hi=a.kick_hi,
                     revert_thr=a.revert, init_bits=init_bits)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
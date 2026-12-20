#!/usr/bin/env python3
"""Own-search LABS optimizer v4: jitted iterated local search.

Best-improvement 1-flip descent + exact best 2-flip over top-T candidates,
wrapped in basin-hopping cycles (random/block kicks, accept-on-improvement).
Own implementation; Physics Commons problem 19.

Usage:
  python labs_ils.py --length 455 --seed 61 --seconds 3600 --outdir results --tag i61
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

TOP_T = 48


def energy_bits(bits):
    n = len(bits)
    x = int(bits, 2)
    total = 0
    for k in range(1, n):
        mask = (1 << (n - k)) - 1
        corr = n - k - 2 * ((x ^ (x >> k)) & mask).bit_count()
        total += corr * corr
    return total


@njit(cache=True)
def _xs64(state):
    state ^= (state << 13)
    state ^= (state >> 7)
    state ^= (state << 17)
    return state


@njit(cache=True)
def apply_flip(s, C, M, rs2, i, n):
    """Flip position i; update C, M, rs2 exactly. Returns delta E."""
    dval = -2 * s[i]
    d = 0
    for k in range(n - 1):
        d += 2 * C[k] * dval * M[i, k] + dval * M[i, k] * dval * M[i, k]
    # NOTE: exact delta = sum_k [2 C_k dk + dk^2], dk = dval*M[i,k]
    dval2 = dval * dval
    for k in range(n - 1):
        C[k] += dval * M[i, k]
    for lag in range(1, n):
        r = i - lag
        if r >= 0:
            old = M[r, lag - 1]
            rs2[r] += 2 * old * dval + dval2
            M[r, lag - 1] = old + dval
        r2 = i + lag
        if r2 < n:
            old = M[r2, lag - 1]
            rs2[r2] += 2 * old * dval + dval2
            M[r2, lag - 1] = old + dval
    s[i] += dval
    return d


@njit(cache=True)
def descend(s, C, M, rs2, E, n, T, d1, pos, Dk, used):
    """Best-improvement 1-flip + candidate 2-flip descent. Returns new E."""
    while True:
        # --- all 1-flip deltas; apply best if improving ---
        besti = -1
        bestd = 0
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
        if bestd < 0:
            dval = -2 * s[besti]
            for k in range(n - 1):
                C[k] += dval * M[besti, k]
            dval2 = dval * dval
            for lag in range(1, n):
                r = besti - lag
                if r >= 0:
                    old = M[r, lag - 1]
                    rs2[r] += 2 * old * dval + dval2
                    M[r, lag - 1] = old + dval
                r2 = besti + lag
                if r2 < n:
                    old = M[r2, lag - 1]
                    rs2[r2] += 2 * old * dval + dval2
                    M[r2, lag - 1] = old + dval
            s[besti] += dval
            E += bestd
            continue
        # --- select top-T positions by 1-flip delta ---
        for i in range(n):
            used[i] = 0
        tcount = 0
        for t in range(T):
            bestv = 0
            bi = -1
            for i in range(n):
                if used[i] == 0 and d1[i] < bestv:
                    bestv = d1[i]
                    bi = i
            if bi < 0:
                break
            used[bi] = 1
            pos[tcount] = bi
            tcount += 1
        if tcount < 2:
            break
        # --- exact best 2-flip among candidates ---
        for t in range(tcount):
            p = pos[t]
            sp = s[p]
            for k in range(n - 1):
                Dk[t, k] = -2 * sp * M[p, k]
        bestd2 = 0
        bA = -1
        bB = -1
        for a in range(tcount):
            pa = pos[a]
            spa = s[pa]
            for b in range(a + 1, tcount):
                pb = pos[b]
                spb = s[pb]
                dot = 0
                for k in range(n - 1):
                    dot += Dk[a, k] * Dk[b, k]
                q = 4 * spa * spb
                lag = pa - pb
                if lag < 0:
                    lag = -lag
                Cd = C[lag - 1]
                dia = Dk[a, lag - 1]
                dbb = Dk[b, lag - 1]
                d2 = d1[pa] + d1[pb] + 2 * q * dot + q * (2 * Cd + 2 * (dia + dbb) + q)
                if d2 < bestd2:
                    bestd2 = d2
                    bA = a
                    bB = b
        if bestd2 < 0:
            # apply both flips sequentially (exact)
            dval = -2 * s[pos[bA]]
            for k in range(n - 1):
                C[k] += dval * M[pos[bA], k]
            dval2 = dval * dval
            for lag in range(1, n):
                r = pos[bA] - lag
                if r >= 0:
                    old = M[r, lag - 1]
                    rs2[r] += 2 * old * dval + dval2
                    M[r, lag - 1] = old + dval
                r2 = pos[bA] + lag
                if r2 < n:
                    old = M[r2, lag - 1]
                    rs2[r2] += 2 * old * dval + dval2
                    M[r2, lag - 1] = old + dval
            s[pos[bA]] += dval
            dval = -2 * s[pos[bB]]
            for k in range(n - 1):
                C[k] += dval * M[pos[bB], k]
            dval2 = dval * dval
            for lag in range(1, n):
                r = pos[bB] - lag
                if r >= 0:
                    old = M[r, lag - 1]
                    rs2[r] += 2 * old * dval + dval2
                    M[r, lag - 1] = old + dval
                r2 = pos[bB] + lag
                if r2 < n:
                    old = M[r2, lag - 1]
                    rs2[r2] += 2 * old * dval + dval2
                    M[r2, lag - 1] = old + dval
            s[pos[bB]] += dval
            E += bestd2
            continue
        break
    return E


@njit(cache=True)
def kick_apply(s, C, M, rs2, E, n, state, mode, k):
    """Apply k random flips or one block flip via exact incremental flips."""
    if mode == 0:
        for t in range(k):
            state = _xs64(state)
            i = (state >> 32) % n
            E += apply_flip(s, C, M, rs2, i, n)
    else:
        state = _xs64(state)
        L = 5 + (state >> 32) % 40
        state = _xs64(state)
        start = (state >> 32) % (n - L + 1)
        for i in range(start, start + L):
            E += apply_flip(s, C, M, rs2, i, n)
    return E, state


def run_ils(n, seed, seconds, outdir, tag, T=TOP_T, kick_lo=4, kick_hi=25,
            revert_thr=200, big_kick_after=300, init_bits=None):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    if init_bits is not None:
        # Intensification: start from an OWN previous best result.
        assert len(init_bits) == n and set(init_bits) <= {'0', '1'}
        s = np.fromiter((1 if c == '1' else -1 for c in init_bits),
                        dtype=np.int64, count=n)
        e0 = energy_bits(init_bits)
        assert e0 == energy_bits(''.join('1' if v > 0 else '0' for v in s))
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
    pos = np.zeros(T, dtype=np.int64)
    Dk = np.zeros((T, n - 1), dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)

    E = descend(s, C, M, rs2, E, n, T, d1, pos, Dk, used)
    assert E == energy_bits(''.join('1' if v > 0 else '0' for v in s))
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
        E = descend(s, C, M, rs2, E, n, T, d1, pos, Dk, used)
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
    ap.add_argument('--T', type=int, default=TOP_T)
    ap.add_argument('--kick-lo', type=int, default=4)
    ap.add_argument('--kick-hi', type=int, default=25)
    ap.add_argument('--revert', type=int, default=200)
    ap.add_argument('--init', default=None,
                    help='path to own best_*.json to intensify from')
    a = ap.parse_args()
    init_bits = None
    if a.init:
        import json as _json
        init_bits = _json.load(open(a.init))['bits']
    e, s = run_ils(a.length, a.seed, a.seconds, a.outdir, a.tag,
                   T=a.T, kick_lo=a.kick_lo, kick_hi=a.kick_hi,
                   revert_thr=a.revert, init_bits=init_bits)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
#!/usr/bin/env python3
"""Own-search LABS optimizer v1: large-neighborhood segment re-optimization.

Instead of 1-flip/2-flip moves (which plateaued), this engine picks a
contiguous segment of L bits and finds its EXACT optimal configuration
(all 2^L possibilities) via Gray-code enumeration with exact incremental
correlation updates, keeping the rest of the sequence fixed. The move is
self-restoring: if no better configuration exists, the original is put back.

Wrapped in a basin-hopping loop: stall -> revert to best -> random kick.

Own implementation; Physics Commons problem 19.

Usage:
  python labs_lns.py --length 455 --seed 901 --seconds 2700 --outdir results --tag l901 --L 16
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from labs_ils import apply_flip, descend, energy_bits, TOP_T


def gray_flip_positions(L):
    """flip_pos[i] = bit index that changes between Gray code i-1 and i."""
    arr = np.zeros(1 << L, dtype=np.int64)
    for i in range(1, 1 << L):
        g = i ^ (i >> 1)
        gp = (i - 1) ^ ((i - 1) >> 1)
        arr[i] = (g ^ gp).bit_length() - 1
    return arr


@njit(cache=True)
def _lowbit(m):
    b = 0
    while (m >> b) & 1 == 0:
        b += 1
    return b


@njit(cache=True)
def lns_move(s, C, M, rs2, E, n, a, L, flip_pos):
    """Exhaustively optimize segment [a, a+L). Returns (E, improved).

    Self-restoring: enumerates all 2^L configurations in Gray-code order
    (one exact flip per step), tracks the best, then restores the original
    and re-applies the best only if it strictly improves E.
    """
    twoL = 1 << L
    bestE = E
    best_mask = 0
    cur_mask = 0
    for i in range(1, twoL):
        fp = flip_pos[i]
        cur_mask ^= (1 << fp)
        E += apply_flip(s, C, M, rs2, a + fp, n)
        if E < bestE:
            bestE = E
            best_mask = cur_mask
    # restore original segment configuration
    m = cur_mask
    while m != 0:
        b = _lowbit(m)
        m ^= (1 << b)
        E += apply_flip(s, C, M, rs2, a + b, n)
    # apply best configuration if it improved
    if bestE < E:
        m = best_mask
        while m != 0:
            b = _lowbit(m)
            m ^= (1 << b)
            E += apply_flip(s, C, M, rs2, a + b, n)
        return E, 1
    return E, 0


def init_state(n, seed):
    rng = np.random.default_rng(seed)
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
    return s, C, M, rs2, E


def run_lns(n, seed, seconds, outdir, tag, L=16, segs_per_pass=8,
            stall_passes=40, kick_lo=4, kick_hi=25, init_bits=None):
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    s, C, M, rs2, E = init_state(n, seed)
    if init_bits is not None:
        # Intensification: start from an OWN previous best result.
        assert len(init_bits) == n and set(init_bits) <= {'0', '1'}
        s = np.fromiter((1 if c == '1' else -1 for c in init_bits),
                        dtype=np.int64, count=n)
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
        assert E == energy_bits(init_bits)
    d1 = np.zeros(n, dtype=np.int64)
    pos = np.zeros(TOP_T, dtype=np.int64)
    Dk = np.zeros((TOP_T, n - 1), dtype=np.int64)
    used = np.zeros(n, dtype=np.int64)
    flip_pos = gray_flip_positions(L)

    E = descend(s, C, M, rs2, E, n, TOP_T, d1, pos, Dk, used)
    bits = ''.join('1' if v > 0 else '0' for v in s)
    assert E == energy_bits(bits), (E, energy_bits(bits))
    bestE = E
    best_s = s.copy()
    saved = s.copy()
    savedC = C.copy()
    savedM = M.copy()
    savedrs = rs2.copy()

    rng = np.random.default_rng(seed + 7777)
    t0 = time.time()
    it = 0
    stall = 0
    while time.time() - t0 < seconds:
        it += 1
        for _ in range(segs_per_pass):
            a = int(rng.integers(0, n - L + 1))
            E, imp = lns_move(s, C, M, rs2, E, n, a, L, flip_pos)
        if it % 4 == 1:
            E = descend(s, C, M, rs2, E, n, TOP_T, d1, pos, Dk, used)
        bits = ''.join('1' if v > 0 else '0' for v in s)
        assert E == energy_bits(bits), (E, energy_bits(bits), it)
        if E < bestE:
            bestE = E
            best_s = s.copy()
            saved[:] = s
            savedC[:] = C
            savedM[:] = M
            savedrs[:] = rs2
            stall = 0
            rec = {'length': n, 'bits': bits, 'energy': int(bestE),
                   'seed': seed, 'tag': tag, 't': time.time(), 'it': it}
            tmp = best_file.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, best_file)
            with open(prog_file, 'a') as f:
                f.write(f'{time.strftime("%H:%M:%S")} it={it} E={bestE} '
                        f'F={n * n / (2 * bestE):.5f}\n')
        else:
            stall += 1
        if stall >= stall_passes:
            stall = 0
            s[:] = saved
            C[:] = savedC
            M[:] = savedM
            rs2[:] = savedrs
            E = bestE
            k = int(rng.integers(kick_lo, kick_hi + 1))
            for _ in range(k):
                i = int(rng.integers(0, n))
                E += apply_flip(s, C, M, rs2, i, n)
    return int(bestE), best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--L', type=int, default=16)
    ap.add_argument('--segs', type=int, default=8)
    ap.add_argument('--stall', type=int, default=40)
    ap.add_argument('--kick-lo', type=int, default=4)
    ap.add_argument('--kick-hi', type=int, default=25)
    ap.add_argument('--init', default=None,
                    help='path to own best_*.json to intensify from')
    a = ap.parse_args()
    init_bits = None
    if a.init:
        init_bits = json.load(open(a.init))['bits']
    e, s = run_lns(a.length, a.seed, a.seconds, a.outdir, a.tag,
                   L=a.L, segs_per_pass=a.segs, stall_passes=a.stall,
                   kick_lo=a.kick_lo, kick_hi=a.kick_hi,
                   init_bits=init_bits)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
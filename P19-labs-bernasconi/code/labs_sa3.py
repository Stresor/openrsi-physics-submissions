#!/usr/bin/env python3
"""Own-search LABS optimizer v6: single-chain simulated annealing, melted schedule.

Earlier SA/PT attempts used T<=100, but a random flip changes E by ~thousands,
so uphill acceptance needs T in the thousands. This version anneals from T0 (melt)
down to T1 (refine) on a geometric schedule, tracking the best-ever state.
Own implementation; Physics Commons problem 19.

Usage:
  python labs_sa3.py --length 455 --seed 501 --seconds 300 --outdir results --tag s501 --T0 5000 --T1 60
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit

from labs_ils import energy_bits


@njit(cache=True)
def _xs64(state):
    state ^= (state << 13)
    state ^= (state >> 7)
    state ^= (state << 17)
    return state


@njit(cache=True)
def sa_chunk(s, C, M, rs2, E, n, T0, T1, total_moves, chunk, move_start,
             seed, bestE, best_s):
    """Run one chunk of SA. Returns (E, move_end). Schedule is geometric in the
    absolute move index so chunks concatenate into one continuous anneal."""
    state = seed & 0x7FFFFFFFFFFFFFFF
    if state == 0:
        state = 987654321
    log_ratio = np.log(T1 / T0) / total_moves
    for m in range(chunk):
        idx = move_start + m
        T = T0 * np.exp(log_ratio * idx)
        state = _xs64(state)
        i = (state >> 32) % n
        si = s[i]
        dot = 0
        for k in range(n - 1):
            dot += M[i, k] * C[k]
        d = -4 * si * dot + 4 * rs2[i]
        if d <= 0:
            acc = True
        else:
            state = _xs64(state)
            u = (state >> 11) * (1.0 / 9007199254740992.0)
            acc = u < np.exp(-d / T)
        if acc:
            dval = -2 * si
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
            E += d
            if E < bestE[0]:
                bestE[0] = E
                for x in range(n):
                    best_s[x] = s[x]
    return E, move_start + chunk


def build(s):
    n = len(s)
    M = np.zeros((n, n - 1), dtype=np.int64)
    for k in range(1, n):
        M[k:, k - 1] = s[: n - k]
        M[: n - k, k - 1] += s[k:]
    rs2 = (M * M).sum(axis=1)
    C = np.empty(n - 1, dtype=np.int64)
    for k in range(1, n):
        C[k - 1] = int(np.dot(s[: n - k], s[k:]))
    return C, M, rs2


def run_sa(n, seed, seconds, outdir, tag, T0=5000.0, T1=60.0, rate=2.0e6):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
    C, M, rs2 = build(s)
    E = int(np.dot(C, C))
    bestE = np.array([E], dtype=np.int64)
    best_s = s.copy()

    total_moves = int(seconds * rate)
    chunk = 20_000_000
    move_start = 0
    seed_state = (seed * 2654435761 + 77777) & 0x7FFFFFFFFFFFFFFF
    t0 = time.time()
    while time.time() - t0 < seconds and move_start < total_moves:
        E, move_start = sa_chunk(s, C, M, rs2, E, n, T0, T1, total_moves,
                                 chunk, move_start, seed_state, bestE, best_s)
        bits = ''.join('1' if v > 0 else '0' for v in best_s)
        rec = {'length': n, 'bits': bits, 'energy': int(bestE[0]), 'seed': seed,
               'tag': tag, 't': time.time(), 'moves': move_start}
        tmp = best_file.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, best_file)
        with open(prog_file, 'a') as f:
            f.write(f'{time.strftime("%H:%M:%S")} moves={move_start} E={int(bestE[0])} '
                    f'F={n * n / (2 * bestE[0]):.5f}\n')
    return int(bestE[0]), best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=300)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--T0', type=float, default=5000.0)
    ap.add_argument('--T1', type=float, default=60.0)
    ap.add_argument('--rate', type=float, default=2.0e6)
    a = ap.parse_args()
    e, s = run_sa(a.length, a.seed, a.seconds, a.outdir, a.tag, T0=a.T0, T1=a.T1,
                  rate=a.rate)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
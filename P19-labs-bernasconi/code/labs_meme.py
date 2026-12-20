#!/usr/bin/env python3
"""Own-search LABS optimizer v5: memetic algorithm (population + recombination).

Symmetry-aware crossover (negation/reversal are energy-preserving), mutation,
and best-improvement local search. Independent islands per worker (seeded).
Own implementation; Physics Commons problem 19.

Usage:
  python labs_meme.py --length 455 --seed 301 --seconds 1800 --outdir results --tag m301
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np

from labs_ils import descend, energy_bits, TOP_T


def energy_bits_local(bits):
    return energy_bits(bits)


def build(s):
    """Vectorized build of C, M, rs2 from a +-1 sequence."""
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


def optimize(s, n, T, bufs):
    """Local-search a sequence to a 1-flip + top-T 2-flip local optimum."""
    s = s.copy()
    C, M, rs2 = build(s)
    E = int(np.dot(C, C))
    d1, pos, Dk, used = bufs
    E = descend(s, C, M, rs2, E, n, T, d1, pos, Dk, used)
    return E, s


def crossover(A, B, rng, n):
    # Apply energy-preserving symmetries to B to boost diversity.
    r = rng.integers(0, 3)
    if r == 1:
        B = -B
    elif r == 2:
        B = B[::-1].copy()
    c = rng.integers(0, 2)
    if c == 0:  # one-point
        k = int(rng.integers(1, n))
        return np.concatenate([A[:k], B[k:]])
    else:  # two-point
        k1 = int(rng.integers(0, n - 1))
        k2 = int(rng.integers(k1 + 1, n))
        return np.concatenate([A[:k1], B[k1:k2], A[k2:]])


def mutate(s, rng, n, k, seg_p=0.0):
    s = s.copy()
    if seg_p > 0.0 and rng.random() < seg_p:
        # Segment move class (escapes flip-only local optima): negate a segment
        # or reverse it. Length scales with n.
        if rng.random() < 0.5:
            i = int(rng.integers(0, n))
            L = int(rng.integers(4, max(5, n // 4)))
            j = min(n, i + L)
            s[i:j] = -s[i:j]
        else:
            i = int(rng.integers(0, n))
            L = int(rng.integers(4, max(5, n // 8)))
            j = min(n, i + L)
            s[i:j] = s[i:j][::-1]
        return s
    idx = rng.choice(n, size=k, replace=False)
    s[idx] = -s[idx]
    return s


def tournament(pop_f, rng, size=3):
    idx = rng.choice(len(pop_f), size=size, replace=False)
    return int(idx[np.argmin([pop_f[i] for i in idx])])


def run_meme(n, seed, seconds, outdir, tag, P=32, T=TOP_T, mut_lo=3, mut_hi=15,
             seg_p=0.0):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    bufs = (np.zeros(n, dtype=np.int64), np.zeros(T, dtype=np.int64),
            np.zeros((T, n - 1), dtype=np.int64), np.zeros(n, dtype=np.int64))

    # --- initialize population with diverse local optima ---
    pop = []
    fits = []
    attempts = 0
    while len(pop) < P and attempts < P * 40:
        attempts += 1
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
        E, s = optimize(s, n, T, bufs)
        if all(np.count_nonzero(s != p) > 0.06 * n for p in pop):
            pop.append(s)
            fits.append(E)
    if len(pop) < P:  # fill without diversity constraint
        while len(pop) < P:
            s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
            E, s = optimize(s, n, T, bufs)
            pop.append(s)
            fits.append(E)

    fits = np.array(fits, dtype=np.int64)
    bi = int(np.argmin(fits))
    bestE = int(fits[bi])
    best_s = pop[bi].copy()
    bits = ''.join('1' if v > 0 else '0' for v in best_s)
    rec = {'length': n, 'bits': bits, 'energy': bestE, 'seed': seed,
           'tag': tag, 't': time.time(), 'it': 0}
    best_file.write_text(json.dumps(rec))
    with open(prog_file, 'a') as f:
        f.write(f'{time.strftime("%H:%M:%S")} init E={bestE} '
                f'F={n * n / (2 * bestE):.5f}\n')

    t0 = time.time()
    it = 0
    while time.time() - t0 < seconds:
        it += 1
        a = tournament(fits, rng)
        b = tournament(fits, rng)
        while b == a:
            b = tournament(fits, rng)
        child = crossover(pop[a], pop[b], rng, n)
        child = mutate(child, rng, n, int(rng.integers(mut_lo, mut_hi + 1)),
                       seg_p=seg_p)
        Ec, cs = optimize(child, n, T, bufs)
        # replace worst individual if offspring improves it
        w = int(np.argmax(fits))
        if Ec < fits[w]:
            pop[w] = cs
            fits[w] = Ec
        if Ec < bestE:
            bestE = int(Ec)
            best_s = cs.copy()
            bits = ''.join('1' if v > 0 else '0' for v in best_s)
            rec = {'length': n, 'bits': bits, 'energy': bestE, 'seed': seed,
                   'tag': tag, 't': time.time(), 'it': it}
            tmp = best_file.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, best_file)
            with open(prog_file, 'a') as f:
                f.write(f'{time.strftime("%H:%M:%S")} it={it} E={bestE} '
                        f'F={n * n / (2 * bestE):.5f}\n')
    return bestE, best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--P', type=int, default=32)
    ap.add_argument('--T', type=int, default=TOP_T)
    ap.add_argument('--seg-p', type=float, default=0.0)
    a = ap.parse_args()
    e, s = run_meme(a.length, a.seed, a.seconds, a.outdir, a.tag, P=a.P, T=a.T,
                    seg_p=a.seg_p)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
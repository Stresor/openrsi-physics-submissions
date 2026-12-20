#!/usr/bin/env python3
"""Correctness tests for labs_full2.py + Gram benchmark + polish of own bests."""
import json
import time
from pathlib import Path

import numpy as np

from labs_ils import energy_bits
from labs_full2 import d1_scan, best2flip, full2_descend


def build(s):
    n = len(s)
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
    return C, M, rs2


def bits_to_s(bits):
    return np.fromiter((1 if c == '1' else -1 for c in bits),
                       dtype=np.int64, count=len(bits))


def s_to_bits(s):
    return ''.join('1' if v > 0 else '0' for v in s)


def test_delta_formula(n=60, trials=200, seed=7):
    rng = np.random.default_rng(seed)
    for t in range(trials):
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
        C, M, rs2 = build(s)
        E0 = int(np.dot(C, C))
        assert E0 == energy_bits(s_to_bits(s))
        Mf = M.astype(np.float64)
        G = (Mf @ Mf.T).astype(np.int64)
        for _ in range(5):
            p, q = rng.choice(n, size=2, replace=False)
            p, q = int(p), int(q)
            # compute d1 on the fly
            di_p = -4 * int(s[p]) * int(np.dot(M[p], C)) + 4 * int(rs2[p])
            di_q = -4 * int(s[q]) * int(np.dot(M[q], C)) + 4 * int(rs2[q])
            pred = di_p + di_q + 8 * int(s[p]) * int(s[q]) * int(G[p, q])
            # overlap correction at lag k0=|p-q| (both flips touch term s_p*s_q)
            k0 = abs(p - q)
            i0 = k0 - 1
            dlt = 4 * int(s[p]) * int(s[q])
            dclin = -2 * int(s[p]) * int(M[p, i0]) - 2 * int(s[q]) * int(M[q, i0])
            pred += dlt * (2 * int(C[i0]) + 2 * dclin + dlt)
            s2 = s.copy()
            s2[p] = -s2[p]
            s2[q] = -s2[q]
            E1 = energy_bits(s_to_bits(s2))
            assert E1 - E0 == pred, (t, p, q, E1 - E0, pred)
    print(f'delta formula: OK ({trials} states x 5 pairs)')


def test_descent_optimal(n=60, trials=20, seed=11):
    rng = np.random.default_rng(seed)
    for t in range(trials):
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
        C, M, rs2 = build(s)
        E = int(np.dot(C, C))
        d1 = np.zeros(n, dtype=np.int64)
        E = full2_descend(s, C, M, rs2, E, n, d1)
        bits = s_to_bits(s)
        assert E == energy_bits(bits), (t, E, energy_bits(bits))
        # verify optimality: no improving 1-flip, no improving 2-flip
        d1b, bestd = d1_scan(s, C, M, rs2, n, d1)
        assert bestd >= 0, (t, bestd)
        p, q, d2 = best2flip(s, d1, M, C, n)
        assert d2 >= 0, (t, p, q, d2)
    print(f'full2 descent optimality: OK ({trials} states)')


def bench_gram(n=455, reps=5):
    rng = np.random.default_rng(3)
    s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
    C, M, rs2 = build(s)
    Mf = M.astype(np.float64)
    t0 = time.time()
    for _ in range(reps):
        G = Mf @ Mf.T
    dt = (time.time() - t0) / reps
    print(f'Gram {n}x{n-1}: {dt * 1000:.1f} ms  (threads env: '
          f'OPENBLAS={__import__("os").environ.get("OPENBLAS_NUM_THREADS", "?")})')


def polish(path):
    rec = json.load(open(path))
    n = rec['length']
    s = bits_to_s(rec['bits'])
    C, M, rs2 = build(s)
    E = int(np.dot(C, C))
    assert E == rec['energy'] == energy_bits(rec['bits'])
    d1 = np.zeros(n, dtype=np.int64)
    t0 = time.time()
    E2 = full2_descend(s, C, M, rs2, E, n, d1)
    dt = time.time() - t0
    bits2 = s_to_bits(s)
    assert E2 == energy_bits(bits2)
    p, q, d2 = best2flip(s, d1, M, C, n)
    print(f'{path}: E {E} -> {E2}  ({dt:.1f}s, best 2-flip delta={d2})')
    if E2 < E:
        out = Path('results') / Path(path).name
        rec2 = dict(rec)
        rec2.update({'energy': E2, 'bits': bits2, 't': time.time()})
        out.write_text(json.dumps(rec2))
        print(f'  IMPROVED -> wrote {out}')


if __name__ == '__main__':
    test_delta_formula()
    test_descent_optimal()
    bench_gram()
    polish('results/best_455_k704.json')
    polish('results/best_493_c493_5.json')
#!/usr/bin/env python3
"""Own-search LABS optimizer v3: parallel tempering (jitted, 30 replicas).

Minimizes E = sum_k C_k^2 for s in {-1,+1}^n (Physics Commons problem 19).
Own implementation. Replicas at a geometric temperature ladder perform
Metropolis walks with exact single- and pair-flip moves; configurations are
swapped between adjacent temperatures every round; the global best is tracked
and re-seeded into cold replicas.

Usage:
  python labs_pt.py --length 455 --seed 31 --seconds 3600 --outdir results --tag pt1
"""
import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
from numba import njit, prange

R_DEFAULT = 30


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
def delta1(s, C, M, rowsum2, i, n):
    si = s[i]
    dot = 0
    for k in range(n - 1):
        dot += M[i, k] * C[k]
    return -4 * si * dot + 4 * rowsum2[i]


@njit(cache=True)
def apply_flip(s, C, M, rowsum2, i, n):
    dval = -2 * s[i]
    for k in range(n - 1):
        C[k] += dval * M[i, k]
    dval2 = dval * dval
    for lag in range(1, n):
        r = i - lag
        if r >= 0:
            old = M[r, lag - 1]
            rowsum2[r] += 2 * old * dval + dval2
            M[r, lag - 1] = old + dval
        r2 = i + lag
        if r2 < n:
            old = M[r2, lag - 1]
            rowsum2[r2] += 2 * old * dval + dval2
            M[r2, lag - 1] = old + dval
    s[i] += dval


@njit(cache=True)
def delta2(s, C, M, rowsum2, i, j, n):
    """Exact energy change for flipping positions i<j simultaneously."""
    d1i = delta1(s, C, M, rowsum2, i, n)
    d1j = delta1(s, C, M, rowsum2, j, n)
    q = 4 * s[i] * s[j]
    # sum_k d_i,k d_j,k = 4 s_i s_j * (M[i] . M[j])
    dot = 0
    for k in range(n - 1):
        dot += M[i, k] * M[j, k]
    d = i - j  # negative; |i-j| = j - i
    lag = j - i
    Cd = C[lag - 1]
    di = -2 * s[i] * M[i, lag - 1]
    dj = -2 * s[j] * M[j, lag - 1]
    return d1i + d1j + 2 * q * dot + q * (2 * Cd + 2 * (di + dj) + q)


@njit(cache=True)
def pt_round(S, Cm, Mm, rs2, Es, temps, rngs, n, R, moves_per_rep, p2,
             bestE, best_s):
    """One PT round: moves_per_rep Metropolis moves per replica, then swaps."""
    # --- moves (parallel over replicas) ---
    for r in prange(R):
        s = S[r]
        C = Cm[r]
        M = Mm[r]
        rs2l = rs2[r]
        E = Es[r]
        T = temps[r]
        state = rngs[r]
        invT = 1.0 / T
        for m in range(moves_per_rep):
            state ^= (state << 13)
            state ^= (state >> 7)
            state ^= (state << 17)
            u = (state >> 11) * (1.0 / 9007199254740992.0)
            if u < p2:
                i = (state >> 32) % n
                state ^= (state << 13)
                state ^= (state >> 7)
                state ^= (state << 17)
                j = (state >> 32) % n
                if i == j:
                    continue
                if i > j:
                    t = i
                    i = j
                    j = t
                d = delta2(s, C, M, rs2l, i, j, n)
                if d <= 0:
                    apply_flip(s, C, M, rs2l, i, n)
                    apply_flip(s, C, M, rs2l, j, n)
                    E += d
                else:
                    state ^= (state << 13)
                    state ^= (state >> 7)
                    state ^= (state << 17)
                    u2 = (state >> 11) * (1.0 / 9007199254740992.0)
                    if u2 < np.exp(-d * invT):
                        apply_flip(s, C, M, rs2l, i, n)
                        apply_flip(s, C, M, rs2l, j, n)
                        E += d
            else:
                i = (state >> 32) % n
                d = delta1(s, C, M, rs2l, i, n)
                if d <= 0:
                    apply_flip(s, C, M, rs2l, i, n)
                    E += d
                else:
                    state ^= (state << 13)
                    state ^= (state >> 7)
                    state ^= (state << 17)
                    u2 = (state >> 11) * (1.0 / 9007199254740992.0)
                    if u2 < np.exp(-d * invT):
                        apply_flip(s, C, M, rs2l, i, n)
                        E += d
            rngs[r] = state
        Es[r] = E
        if E < bestE[0]:
            bestE[0] = E
            for x in range(n):
                best_s[x] = s[x]
    # --- swaps between adjacent temperatures (sequential, cheap) ---
    for r in range(R - 1):
        # index 0 = hottest ... R-1 = coldest; accept with min(1, exp((bB-bA)(EB-EA)))
        dE = Es[r + 1] - Es[r]
        if dE == 0:
            continue
        dBeta = (1.0 / temps[r + 1]) - (1.0 / temps[r])  # beta_cold - beta_hot > 0
        w = np.exp(dBeta * dE)
        if w > 1.0:
            w = 1.0
        # random draw
        st = rngs[0]
        st ^= (st << 13)
        st ^= (st >> 7)
        st ^= (st << 17)
        rngs[0] = st
        u = (st >> 11) * (1.0 / 9007199254740992.0)
        if u < w:
            for x in range(n):
                tmp = S[r, x]
                S[r, x] = S[r + 1, x]
                S[r + 1, x] = tmp
            for x in range(n - 1):
                tmp = Cm[r, x]
                Cm[r, x] = Cm[r + 1, x]
                Cm[r + 1, x] = tmp
            for x in range(n):
                tmp = rs2[r, x]
                rs2[r, x] = rs2[r + 1, x]
                rs2[r + 1, x] = tmp
            tmpE = Es[r]
            Es[r] = Es[r + 1]
            Es[r + 1] = tmpE
            # M matrices: rebuild r+1's M into r? cheaper: swap via copy
            Mtmp = Mm[r].copy()
            Mm[r][:] = Mm[r + 1]
            Mm[r + 1][:] = Mtmp
    return


def run_pt(n, seed, seconds, outdir, tag, R=R_DEFAULT, tmax=100.0, tmin=0.1,
           moves_per_rep=3000, p2=0.2):
    rng = np.random.default_rng(seed)
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    best_file = out / f'best_{n}_{tag}.json'
    prog_file = out / f'progress_{n}_{tag}.log'

    S = np.zeros((R, n), dtype=np.int64)
    Cm = np.zeros((R, n - 1), dtype=np.int64)
    Mm = np.zeros((R, n, n - 1), dtype=np.int64)
    rs2 = np.zeros((R, n), dtype=np.int64)
    Es = np.zeros(R, dtype=np.int64)
    temps = np.zeros(R)
    for r in range(R):
        f = r / (R - 1)
        temps[r] = tmax * (tmin / tmax) ** f  # index 0 = hottest
    rngs = np.zeros(R, dtype=np.int64)
    for r in range(R):
        s = (rng.integers(0, 2, size=n) * 2 - 1).astype(np.int64)
        S[r] = s
        # build M and C
        for i in range(n):
            for k in range(1, n):
                v = 0
                if i - k >= 0:
                    v += s[i - k]
                if i + k < n:
                    v += s[i + k]
                Mm[r, i, k - 1] = v
            rs2[r, i] = int(np.dot(Mm[r, i], Mm[r, i]))
        for k in range(1, n):
            Cm[r, k - 1] = int(np.dot(s[: n - k], s[k:]))
        Es[r] = int(np.dot(Cm[r], Cm[r]))
        st = (seed * 1000003 + r * 7919 + 17) & 0x7FFFFFFFFFFFFFFF
        rngs[r] = st if st != 0 else 12345

    bestE = np.array([int(Es.min())], dtype=np.int64)
    best_s = S[int(np.argmin(Es))].copy()

    t0 = time.time()
    rounds = 0
    while time.time() - t0 < seconds:
        rounds += 1
        pt_round(S, Cm, Mm, rs2, Es, temps, rngs, n, R, moves_per_rep, p2,
                 bestE, best_s)
        # occasional re-seed: copy global best into the coldest replica
        if rounds % 200 == 0:
            cold = R - 1
            S[cold] = best_s
            for i in range(n):
                for k in range(1, n):
                    v = 0
                    if i - k >= 0:
                        v += best_s[i - k]
                    if i + k < n:
                        v += best_s[i + k]
                    Mm[cold, i, k - 1] = v
                rs2[cold, i] = int(np.dot(Mm[cold, i], Mm[cold, i]))
            for k in range(1, n):
                Cm[cold, k - 1] = int(np.dot(best_s[: n - k], best_s[k:]))
            Es[cold] = int(np.dot(Cm[cold], Cm[cold]))
        if rounds % 50 == 0:
            bits = ''.join('1' if v > 0 else '0' for v in best_s)
            rec = {'length': n, 'bits': bits, 'energy': int(bestE[0]),
                   'seed': seed, 'tag': tag, 't': time.time(), 'rounds': rounds}
            tmp = best_file.with_suffix('.tmp')
            tmp.write_text(json.dumps(rec))
            os.replace(tmp, best_file)
            with open(prog_file, 'a') as f:
                f.write(f'{time.strftime("%H:%M:%S")} rounds={rounds} E={int(bestE[0])} '
                        f'F={n * n / (2 * bestE[0]):.5f} Es={sorted(Es.tolist())[:5]}\n')
    return int(bestE[0]), best_s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--length', type=int, required=True)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--seconds', type=int, default=600)
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--tag', default='a')
    ap.add_argument('--R', type=int, default=R_DEFAULT)
    ap.add_argument('--tmax', type=float, default=100.0)
    ap.add_argument('--tmin', type=float, default=0.1)
    ap.add_argument('--moves', type=int, default=3000)
    ap.add_argument('--p2', type=float, default=0.2)
    a = ap.parse_args()
    e, s = run_pt(a.length, a.seed, a.seconds, a.outdir, a.tag, R=a.R,
                  tmax=a.tmax, tmin=a.tmin, moves_per_rep=a.moves, p2=a.p2)
    print(json.dumps({'length': a.length, 'seed': a.seed, 'best_energy': e,
                      'bits': ''.join('1' if v > 0 else '0' for v in s)}))


if __name__ == '__main__':
    main()
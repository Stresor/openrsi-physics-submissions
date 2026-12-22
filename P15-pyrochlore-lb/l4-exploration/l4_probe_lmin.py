"""Empirical probe: can a crown extension beat lambda_min(crown) = -0.5496?

For each survivor shape we build the 4 extended placements, the identity system
A c = rhs, a feasible point c0 = (crown optimal couplings on crown pairs, 0 on
new pairs), and the kernel ascent direction u = P_ker(g_crown ext by 0)
(same construction as the death test).  Then we evaluate lambda_min(h(c0 + t u))
for a grid of t (both signs) with sparse ED in the physical S^z sector.

Variational prediction: lambda_min(h_ext) <= lambda_min(h_crown) + lambda_min(H_ee)
<= -0.5496, so we expect NO improvement.  If the probe finds lambda_min > -0.5496
by a meaningful margin, extensions are alive and deserve full Kelley optimisation.
"""
import json
import time
import itertools
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh

import crown as C
from l4_ext import (CROWN_PL, CROWN, placement_lifts, build_lattice,
                    identity_system)
from l4_dead_test import crown_orbit_couplings, crown_gs_checks

# pairs of an n-site cluster, sorted
PAIRS_ALL = list(itertools.combinations(range(24), 2))  # superset; slice later


def popcount_n(n):
    """Vectorised popcount of 0..2^n-1."""
    x = np.arange(1 << n, dtype=np.uint32)
    x = x - ((x >> 1) & np.uint32(0x55555555))
    x = (x & np.uint32(0x33333333)) + ((x >> 2) & np.uint32(0x33333333))
    x = (x + (x >> 4)) & np.uint32(0x0F0F0F0F)
    return ((x * np.uint32(0x01010101)) >> np.uint32(24)).astype(np.int64)


def ed_lmin(n, pairs, coup, m_up, tol=1e-11, seed=0):
    """lambda_min of H = sum_c c_ab S_a.S_b in the S^z sector, + ground state."""
    pc = popcount_n(n)
    states = np.nonzero(pc == m_up)[0].astype(np.int64)
    dim = len(states)
    idx_arr = np.full(1 << n, -1, dtype=np.int64)
    idx_arr[states] = np.arange(dim)
    diag = np.zeros(dim)
    rows = [np.arange(dim)]
    cols = [np.arange(dim)]
    vals = [diag]
    for (a, b), c in zip(pairs, coup):
        if c == 0.0:
            continue
        up_a = (states >> a) & 1
        up_b = (states >> b) & 1
        sa = up_a.astype(np.float64) - 0.5
        sb = up_b.astype(np.float64) - 0.5
        diag += c * sa * sb
        opp = up_a != up_b
        if opp.any():
            src = np.nonzero(opp)[0]
            s2 = states[src] ^ (np.int64(1) << a) ^ (np.int64(1) << b)
            rows.append(idx_arr[s2])
            cols.append(src)
            vals.append(np.full(src.shape, 0.5 * c))
    H = csr_matrix((np.concatenate(vals),
                    (np.concatenate(rows), np.concatenate(cols))),
                   shape=(dim, dim))
    v0 = np.random.default_rng(seed).standard_normal(dim)
    lam = float(np.real(eigsh(H, k=1, which="SA", tol=tol, v0=v0)[0][0]))
    return lam


def shape_setup(extra, lifts):
    """Build 4 extended placements + identity system pieces for one shape."""
    n = 18 + len(extra)
    places = []
    for i in range(4):
        if i == 0:
            pl = tuple(CROWN_PL[0]) + tuple(extra)
        else:
            Mx, t = lifts[i - 1][0]
            ext = [tuple(int(x) for x in (Mx @ np.array(p)) + np.array(t))
                   for p in extra]
            pl = tuple(CROWN_PL[i]) + tuple(ext)
        places.append(pl)
    M, rhs, keys, colmap = identity_system(places, n, len(extra))
    return n, M, rhs, colmap


def main():
    import pyro as P  # noqa: F401  (ensures lattice module loaded consistently)
    np.seterr(all="ignore")
    coup_orb, Kd, orbit_of = crown_orbit_couplings()
    D = 2 * 10 ** 9
    # per-pair crown couplings from the secured submission
    c_pair = {}
    for (a, b), K in Kd.items():
        c_pair[(a, b)] = K / D

    # crown ground state + subgradient (n=18, dense l3_ed)
    lam18, psi18, sz, stot2, g18, _ = crown_gs_checks(coup_orb)
    print(f"crown lambda_min = {lam18:.10f}  <S_tot^2> = {stot2:.3e}  "
          f"max|<Sz>| = {np.abs(sz).max():.2e}", flush=True)

    # cross-check sparse ED against dense l3_ed on the crown itself
    pairs18 = list(itertools.combinations(range(18), 2))
    c18 = np.zeros(len(pairs18))
    for i, ab in enumerate(pairs18):
        c18[i] = c_pair.get(ab, 0.0)
    lam18_sp = ed_lmin(18, pairs18, c18, 9, seed=3)
    print(f"sparse-ED cross-check (n=18): {lam18_sp:.10f}  "
          f"(dense: {lam18:.10f}, diff {abs(lam18_sp-lam18):.1e})", flush=True)

    lifts = placement_lifts()

    # pick shapes: top projection by n from the death test results
    res = json.load(open("l4_deadtest.json"))
    picks = []
    for n_want in (19, 20, 21):
        cand = [r for r in res if r["n"] == n_want]
        cand.sort(key=lambda r: -r["proj_norm"])
        if cand:
            picks.append(cand[0])
    print(f"picked shapes: {[(p['fam'], p['n'], round(p['proj_norm'],3)) for p in picks]}",
          flush=True)

    t_grid = [0.0, 0.002, 0.005, 0.01, 0.02, 0.05]
    out = []
    for p in picks:
        n = p["n"]
        extra = [tuple(x) for x in p["extra"]]
        n, M, rhs, colmap = shape_setup(extra, lifts)
        rank = int(np.linalg.matrix_rank(M))
        U, S, Vt = np.linalg.svd(M)
        Nbas = Vt[rank:]                      # nullity x ncols, rows orthonormal
        ncols = M.shape[1]
        # feasible point c0
        c0 = np.zeros(ncols)
        for (a, b), c in c_pair.items():
            c0[colmap[(a, b)]] = c
        resid = np.abs(M @ c0 - rhs).max()
        # ascent direction u in coupling space
        gext = np.zeros(ncols)
        for (a, b), val in g18.items():
            gext[colmap[(a, b)]] = val
        w = Nbas @ gext                       # kernel coords
        u = Nbas.T @ w                        # coupling-space direction
        nu = np.linalg.norm(u)
        print(f"\n=== {p['fam']} n={n} dim~{1<<n} rank={rank} "
              f"nullity={ncols-rank} resid={resid:.1e} |u|={nu:.4f} ===",
              flush=True)
        pairs = list(itertools.combinations(range(n), 2))
        m_up = (n + 1) // 2
        rows = []
        for sgn in (+1, -1):
            for t in t_grid:
                c = c0 + sgn * t * u
                lam = ed_lmin(n, pairs, c, m_up, seed=1)
                rows.append((sgn, t, lam))
                print(f"  sgn={sgn:+d} t={t:.3f}  lambda_min = {lam:.9f}",
                      flush=True)
        best = max(r[2] for r in rows)
        print(f"  best over grid: {best:.9f}   (crown = {lam18:.9f})", flush=True)
        out.append({"fam": p["fam"], "n": n, "extra": p["extra"],
                    "nullity": ncols - rank, "best_lmin": best,
                    "grid": rows})
    json.dump(out, open("l4_probe_lmin.json", "w"))
    print("\nsaved l4_probe_lmin.json")


if __name__ == "__main__":
    main()
"""First-order 'death test' for crown extensions.

At the point c* = (crown optimal couplings on crown pairs, 0 on new pairs),
lambda_min is concave over the affine feasible space F = {c : A_ext c = rhs}.
If the crown subgradient g (extended by zeros to all C(n,2) pairs) is
orthogonal to ker(A_ext), then <g,d> = 0 for every feasible direction d, so
by concavity c* is the global max of lambda_min over F: the extension cannot
improve the bound at all.  We compute ||P_ker(g_ext)|| for every survivor
shape; shapes with a large projection admit a first-order improving direction.

Also verifies the singlet assumption: <S_a^z> = 0 and <S_tot^2> = 0 at the
crown ground state (so crown-new Hamiltonian terms vanish on the ground space).
"""
import json
import time
import itertools
import numpy as np

import crown as C
import l3_ed as E
import pyro as P
from l4_ext import (CROWN_PL, CROWN, placement_lifts, build_lattice,
                    identity_system)
from crown_ident import pair_key, NN

D = 2 * 10 ** 9
N0 = 18
ORBITS = list(range(1, 20))


def crown_orbit_couplings():
    """Reconstruct the 19 orbit couplings (float) from the secured submission."""
    sub = json.load(open("submission/decomposition.json"))
    Kd = {}
    for a, b, K in sub["clusters"][0]["couplings"]:
        Kd[(a, b)] = K
    # orbit map: TABLE7 pairs are 1-based
    orbit_of = {}
    for m, prs in C.TABLE7.items():
        for a, b in prs:
            orbit_of[(a - 1, b - 1)] = m
    coup = {}
    Ks = {}
    for (a, b), m in orbit_of.items():
        K = Kd.get((a, b), 0)
        Ks.setdefault(m, set()).add(K)
    for m in ORBITS:
        vals = Ks.get(m, {0})
        assert len(vals) == 1, f"orbit {m} has inconsistent K: {vals}"
        coup[m] = list(vals)[0] / D
    return coup, Kd, orbit_of


def crown_gs_checks(coup):
    """lambda_min, ground state, singlet checks, per-pair subgradient."""
    lam, psi = E.lambda_min(coup, tol=1e-12,
                            v0=np.random.default_rng(7).standard_normal(E.DIM))
    psi2 = psi * psi
    # <S_a^z>
    sz = np.array([float(psi2 @ E.SITE_S[a]) for a in range(E.N)])
    # <S_tot^2> = sum_{ab} <S_a.S_b>  (a==b gives 3/4)
    stot2 = E.N * 0.75
    for a, b in itertools.combinations(range(E.N), 2):
        sab, idx, partner = E.PRE[(a, b)]
        v = float(psi2 @ sab)
        if len(idx):
            v += 0.5 * float(psi[idx] @ psi[partner])
        stot2 += 2.0 * v
    # per-pair subgradient g_ab = <psi| S_a.S_b |psi>
    g = {}
    for (a, b), (sab, idx, partner) in E.PRE.items():
        v = float(psi2 @ sab)
        if len(idx):
            v += 0.5 * float(psi[idx] @ psi[partner])
        g[(a, b)] = v
    return lam, psi, sz, stot2, g, None


def main():
    coup, Kd, orbit_of = crown_orbit_couplings()
    print("orbit couplings reconstructed from submission:")
    for m in ORBITS:
        print(f"  c{m:<2d} = {coup[m]:+.9f}")
    lam, psi, sz, stot2, g, lam2 = crown_gs_checks(coup)
    print(f"\ncrown lambda_min = {lam:.10f}   (secured bound -0.549606323766)")
    print(f"<S_tot^2> = {stot2:.2e}   (0 => singlet)")
    print(f"max |<S_a^z>| = {np.abs(sz).max():.2e}   (0 => no site magnetisation)")
    print(f"sum <S_a^z> = {sz.sum():+.2e}   (should be 0 in S^z=0 sector)")

    gvec = np.zeros(E.N * (E.N - 1) // 2)
    pairs153 = sorted(E.PRE.keys())
    for i, (a, b) in enumerate(pairs153):
        gvec[i] = g[(a, b)]
    print(f"crown subgradient: |g|_2 = {np.linalg.norm(gvec):.4e}, "
          f"|g|_1 = {np.abs(gvec).sum():.4f}")

    # ---- crown-only baseline: ||P_ker(g)|| for the 18-site system ----
    lifts = placement_lifts()
    sites, nb, tet_sets, coord2idx = build_lattice(R=8)
    M0, rhs0, _, colmap0 = identity_system(CROWN_PL, N0, 0)
    U0, S0, Vt0 = np.linalg.svd(M0)
    rank0 = int(np.linalg.matrix_rank(M0))
    N0_bas = Vt0[rank0:]
    g0 = np.zeros(M0.shape[1])
    for i, (a, b) in enumerate(pairs153):
        g0[colmap0[(a, b)]] = g[(a, b)]
    proj0 = N0_bas @ g0
    print(f"\ncrown-only baseline: rank={rank0}, nullity={M0.shape[1]-rank0}, "
          f"||P_ker(g)|| = {np.linalg.norm(proj0):.3e}")

    # ---- extended shapes ----
    surv = json.load(open("l4_ext_survivors.json"))
    print(f"\nloaded {len(surv)} survivor shapes")
    results = []
    t0 = time.time()
    for si, s in enumerate(surv):
        extra = [tuple(p) for p in s["extra"]]
        n = s["n"]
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
        U, S, Vt = np.linalg.svd(M)
        rank = int(np.linalg.matrix_rank(M))
        Nbas = Vt[rank:]
        gext = np.zeros(M.shape[1])
        for (a, b), val in g.items():
            gext[colmap[(a, b)]] = val
        proj = Nbas @ gext
        results.append({"fam": s["fam"], "n": n, "extra": s["extra"],
                        "nullity": M.shape[1] - rank,
                        "proj_norm": float(np.linalg.norm(proj)),
                        "proj_max": float(np.abs(proj).max()) if len(proj) else 0.0})
        if (si + 1) % 100 == 0:
            print(f"  {si+1}/{len(surv)}  ({time.time()-t0:.0f}s)", flush=True)

    pn = np.array([r["proj_norm"] for r in results])
    print(f"\n||P_ker(g_ext)|| over {len(results)} shapes:")
    print(f"  min = {pn.min():.3e}   median = {np.median(pn):.3e}   "
          f"max = {pn.max():.3e}")
    for thr in (1e-9, 1e-6, 1e-4, 1e-3, 1e-2):
        print(f"  shapes with ||P_ker|| > {thr:.0e}: {int((pn > thr).sum())}")
    # top shapes by projection
    results.sort(key=lambda r: -r["proj_norm"])
    print("\ntop 15 shapes by ||P_ker(g_ext)||:")
    for r in results[:15]:
        print(f"  {r['fam']:5s} n={r['n']} proj={r['proj_norm']:.3e} "
              f"extra={r['extra']}")
    json.dump(results, open("l4_deadtest.json", "w"))
    print("\nsaved l4_deadtest.json")


if __name__ == "__main__":
    main()
"""Build submission/decomposition.json for the pyrochlore Heisenberg lower bound.

Option B: ONE 18-site cluster type carrying the paper's (arXiv:2601.07800) crown
couplings in the paper's 0..17 labeling, with FOUR placements = the four
geometric crowns (one per hexagon F-class) relabelled through the confirmed
paper->local isomorphism phi. bound = lambda_min - margin (lambda_min from own
sparse ED, crown_lambda.py).

Steps:
  1. per-crown automorphisms + clean pair orbits + 768-candidate iso search
     (crown_ident.iso_search), dedup distinct correspondences;
  2. pick the unique correspondence combination by float identity (as crown_exact);
  3. exact integer couplings K_m = c_m * D, D = LCM of denominators;
  4. emit type + placements; re-verify the decomposition identity with a direct
     replica of check.py's check_identity (exact integers) before writing.
"""
import json
import math
import os
import itertools
from fractions import Fraction
from collections import defaultdict

import crown as C
from crown_iso import clean_pair_orbits, automorphisms
from crown_ident import pair_key, sublattice, NN, iso_search
from crown_exact import exact_couplings

# lambda_min of the 18-site crown at the paper's couplings, own sparse ED in the
# S^z=0 sector (dim 48620), from crown_lambda.py.
LAM_MIN = -0.549833564
MARGIN = 1e-6          # >= certification margin (~1e-8 for ~6000-dim blocks);
                       # <= 8.4e-6 keeps E inside the L2 window [r-tol, r].
OUT = os.path.join("submission", "decomposition.json")


def main():
    data = json.load(open("cache_crowns_R8.json"))
    crowns = data["crowns"]

    # ---- paper structure (TABLE7 + Eq. 78/79/81), all 0-based ----
    cyc, ptets, pnn, porbit_of = C.paper_structure()
    bond_pos = {frozenset((cyc[k], cyc[(k + 1) % 6])): k for k in range(6)}
    ptet_by_pos = {}
    for bond, outer in ptets:
        ptet_by_pos[bond_pos[frozenset(bond)]] = outer
    p_orb = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
             for m, pairs in C.TABLE7.items()}
    p_sizes = {m: len(v) for m, v in p_orb.items()}
    coup = exact_couplings()                      # {orbit m: Fraction}
    coup_f = {m: float(v) for m, v in coup.items()}

    # ---- per-crown geometry + isomorphism search ----
    infos = []
    for ci, cr in enumerate(crowns):
        coords = [tuple(c) for c in cr["coords"]]
        for i, p in enumerate(coords):
            assert sublattice(p) is not None, f"crown {ci} site {i} off-lattice"
        auts, Dg = automorphisms(coords)
        orbits, oid = clean_pair_orbits(18, auts)
        valid = iso_search(dict(oid=oid, orbits=orbits), p_orb, p_sizes, cyc, ptet_by_pos)
        corrs = {}
        for phi, corr in valid:
            key = tuple(sorted(corr.items()))
            corrs.setdefault(key, (phi, corr))
        infos.append(dict(coords=coords, oid=oid, corrs=list(corrs.values())))
        print(f"crown {ci}: {len(auts)} auts, {len(valid)} valid phi, "
              f"{len(corrs)} distinct corrs", flush=True)

    # ---- pick correspondence combination by float identity ----
    def float_tot(combo):
        tot = defaultdict(float)
        for ci, info in enumerate(infos):
            phi, corr = combo[ci]
            inv = {v: k for k, v in corr.items()}
            for a in range(18):
                for b in range(a + 1, 18):
                    m = inv[info["oid"][(a, b)]]
                    if coup_f[m] == 0.0:
                        continue
                    tot[pair_key(info["coords"][a], info["coords"][b])] += coup_f[m]
        return tot

    best, best_score = None, None
    for combo in itertools.product(*[info["corrs"] for info in infos]):
        tot = float_tot(combo)
        nn_vals = [tot.get(k, 0.0) for k in NN]
        spread = max(nn_vals) - min(nn_vals)
        maxnon = max((abs(v) for k, v in tot.items() if k not in NN), default=0.0)
        score = spread + maxnon
        if best_score is None or score < best_score:
            best_score, best = score, combo
    print(f"best combo score = {best_score:.3e}")
    assert best_score < 1e-9, "no combination reproduces the identity"

    # ---- exact integer couplings ----
    D = 1
    for m, v in coup.items():
        D = D * v.denominator // math.gcd(D, v.denominator)
    K = {}
    for m, v in coup.items():
        fv = v * D
        assert fv.denominator == 1, f"coupling {m} not integral at D={D}"
        K[m] = fv.numerator
    assert all(abs(k) <= 2**31 for k in K.values())
    print(f"D = {D}")
    print("K_m:", {m: K[m] for m in sorted(K) if K[m] != 0})

    # ---- one type: paper-labeled couplings; four phi-relabelled placements ----
    type_couplings = []
    for m in sorted(p_orb):
        if K[m] == 0:
            continue
        for (a, b) in p_orb[m]:
            type_couplings.append([a, b, K[m]])
    placements = []
    for ci, info in enumerate(infos):
        phi, corr = best[ci]
        assert sorted(phi) == list(range(18))
        placements.append([list(info["coords"][phi[p]]) for p in range(18)])

    # ---- direct replica of check.py check_identity (exact integers) ----
    tot = defaultdict(int)
    Kd = {}
    for (a, b, k) in type_couplings:
        key = (min(a, b), max(a, b))
        assert key not in Kd, "pair listed twice"
        Kd[key] = k
    for P in placements:
        assert len(set(map(tuple, P))) == 18
        for (a, b), k in Kd.items():
            tot[pair_key(tuple(P[a]), tuple(P[b]))] += k
    bad = [f"NN class {k}: {tot.get(k, 0)} != {D}" for k in NN if tot.get(k, 0) != D]
    bad += [f"non-NN class {k}: {v} != 0" for k, v in tot.items() if k not in NN and v != 0]
    if bad:
        print("IDENTITY FAILED:")
        for line in bad[:20]:
            print("  ", line)
        raise SystemExit(1)
    print("identity verified exactly: all 12 NN classes == D, all other keys == 0")

    # ---- bound, E, expected score ----
    bound = LAM_MIN - MARGIN
    bound_str = f"{bound:.9f}"
    assert abs(Fraction(bound_str) - Fraction(bound)) < Fraction(1, 10**12)
    E = bound  # (4 placements * 1 bound) / 4
    r, tol = -0.549832, 1e-5
    assert r - tol <= E <= r, f"E={E} outside L2 window"

    # ---- symmetries: commuting involutions of the coupling table (paper labels) ----
    sym = json.load(open("symmetries.json"))["perms"]
    assert len(sym) + 1 <= 8
    for p in sym:
        assert sorted(p) == list(range(18))
        assert all(p[p[i]] == i for i in range(18)), "not an involution"
        assert p != list(range(18))
        for (a, b), k in Kd.items():
            img = (min(p[a], p[b]), max(p[a], p[b]))
            assert Kd.get(img, 0) == k, f"symmetry breaks coupling {(a, b)}"
    for i in range(len(sym)):
        for j in range(i + 1, len(sym)):
            p, q = sym[i], sym[j]
            assert all(p[q[t]] == q[p[t]] for t in range(18)), "do not commute"
    grp = {tuple(range(18))}
    for p in sym:
        grp |= {tuple(p[q[i]] for i in range(18)) for q in grp}
    assert len(grp) == 2 ** len(sym), "generators not independent"
    print(f"symmetries: {len(sym)} commuting involutions, group order {len(grp)}; "
          f"with spin flip |G| = {2 * len(grp)}, blocks ~{48620 // (2 * len(grp))}")

    submission = {
        "denominator": D,
        "clusters": [{
            "name": "crown18",
            "n": 18,
            "couplings": type_couplings,
            "bound": bound_str,
            "symmetries": sym,
            "spin_flip": True,
            "placements": placements,
        }],
    }
    os.makedirs("submission", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(submission, f)
    size = os.path.getsize(OUT)
    print(f"wrote {OUT} ({size} bytes)")
    print(f"bound = {bound_str}, E = {E:.9f}  -> checker score 30 (L2)")


if __name__ == "__main__":
    main()
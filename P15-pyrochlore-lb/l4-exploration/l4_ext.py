"""L4 crown-extension search, stage 1: shape generation + identity feasibility.

Extension = crown site set C0 (submission placement 0) + k extra lattice sites.
Placements = the submission's 4 crown placements extended by point-group lifts
(R_i, t_i) mapping P_0 -> P_i, so extra sites land consistently.

For each shape (deduplicated under the 48 lattice point-group ops + shifts) we
build the exact decomposition-identity system

    A[key, pair] = #placements in which `pair` has displacement-class `key`
    A c = rhs,  rhs[key] = 1 if key is an NN class else 0   (units of D)

and report consistency, nullity, and the dimension of the nullspace projected
onto the NEW pairs (pairs involving the extra sites).  Crown-plus-zeros is
always a feasible point when consistent; improvement over the crown requires
nullspace directions with nonzero new-pair weight.

Usage:  python -X utf8 l4_ext.py
"""
import itertools
import json
import sys
import numpy as np

import pyro as P
from crown_ident import pair_key, NN

SUB = json.load(open("submission/decomposition.json"))
CROWN_PL = [tuple(tuple(x) for x in p) for p in SUB["clusters"][0]["placements"]]
CROWN = frozenset(CROWN_PL[0])
N0 = 18  # crown size

SIGNED_PERMS = []
for perm in itertools.permutations(range(3)):
    for signs in itertools.product((1, -1), repeat=3):
        M = np.zeros((3, 3), dtype=int)
        for r in range(3):
            M[r, perm[r]] = signs[r]
        SIGNED_PERMS.append(M)


def apply_R(M, pts):
    return [tuple(int(x) for x in (M @ np.array(p))) for p in pts]


def shifts(pts):
    base = min(pts)
    return tuple(sorted(tuple(p[i] - base[i] for i in range(3)) for p in pts))


def canon_key(pts):
    best = None
    for M in SIGNED_PERMS:
        k = shifts(apply_R(M, pts))
        if best is None or k < best:
            best = k
    return best


def placement_lifts():
    """lifts[i-1] = list of distinct (M, t) with M*P0 + t == P_i (as coordinate sets).
    Also reports labelwise lifts (M*P0[a]+t == P_i[a] for every a), preferred."""
    lifts = []
    P0 = CROWN_PL[0]
    for i in range(1, len(CROWN_PL)):
        Pi = set(CROWN_PL[i])
        found = []
        seen = set()
        for M in SIGNED_PERMS:
            RP0 = apply_R(M, P0)
            for a in Pi:
                for b in RP0:
                    t = tuple(a[k] - b[k] for k in range(3))
                    Q = set(tuple(p[k] + t[k] for k in range(3)) for p in RP0)
                    if Q == Pi:
                        key = (tuple(M.ravel()), t)
                        if key not in seen:
                            seen.add(key)
                            found.append((M, t))
        # labelwise subset
        lw = []
        for (M, t) in found:
            Q = [tuple(int(x) for x in (M @ np.array(p)) + np.array(t)) for p in P0]
            if Q == list(CROWN_PL[i]):
                lw.append((M, t))
        print(f"placement {i}: {len(found)} setwise lifts, {len(lw)} labelwise")
        lifts.append(lw if lw else found)
    return lifts


def build_lattice(R=8):
    sites = P.make_sites(R)
    nb = P.neighbor_table(sites)
    tet_idx = P.find_tetrahedra(sites, nb)
    tet_sets = [frozenset(sites[i] for i in t) for t in tet_idx]  # coordinate sets
    coord2idx = {tuple(p): i for i, p in enumerate(sites)}
    return sites, nb, tet_sets, coord2idx


def gen_shapes_full(crown_set, shell, nb, tet_sets, coord2idx, sites):
    out = []
    shell_set = set(shell)
    for u in shell:
        out.append(("k1", (u,)))
    for u, v in itertools.combinations(shell, 2):
        out.append(("k2", (u, v)))
    for u in shell:
        for vi in nb[coord2idx[u]]:
            pv = tuple(sites[vi])
            if pv not in crown_set and pv not in shell_set:
                out.append(("k2c", (u, pv)))
    for trip in itertools.combinations(shell, 3):
        out.append(("k3", trip))
    # tetrahedron completions of outer crown sites
    crown_tets = [ts for ts in tet_sets if ts <= crown_set]
    outer = []
    for o in sorted(crown_set):
        partners = [ts for ts in tet_sets if o in ts and ts not in crown_tets]
        if len(partners) == 1 and any(ts <= crown_set for ts in tet_sets if o in ts):
            outer.append((o, partners[0]))
    for o, t in outer:
        add = tuple(sorted(t - {o} - crown_set))
        if add:
            out.append((f"k{len(add)}t", add))
    # pairs of tetrahedron completions
    for (o1, t1), (o2, t2) in itertools.combinations(outer, 2):
        add = tuple(sorted(((t1 - {o1}) | (t2 - {o2})) - crown_set))
        if add:
            out.append((f"k{len(add)}tt", add))
    return out


def identity_system(places, n, n_new):
    """places: list of 4 placement tuples (coords). Returns (A, rhs, keys, colmap)."""
    cols = list(itertools.combinations(range(n), 2))
    colmap = {c: i for i, c in enumerate(cols)}
    A = {}
    for pl in places:
        for c in cols:
            key = pair_key(pl[c[0]], pl[c[1]])
            row = A.setdefault(key, np.zeros(len(cols), dtype=np.int64))
            row[colmap[c]] += 1
    keys = sorted(A.keys())
    M = np.vstack([A[k] for k in keys]).astype(np.float64)
    rhs = np.array([1.0 if k in NN else 0.0 for k in keys])
    return M, rhs, keys, colmap


def analyze(M, rhs, n, n_new):
    rankA = np.linalg.matrix_rank(M)
    rankAug = np.linalg.matrix_rank(np.hstack([M, rhs[:, None]]))
    consistent = rankA == rankAug
    nullity = M.shape[1] - rankA
    # nullspace basis (SVD)
    U, S, Vt = np.linalg.svd(M)
    new_free = 0
    if consistent and nullity > 0 and n_new > 0:
        ns = Vt[rankA:]
        new_cols = [j for j, (a, b) in enumerate(itertools.combinations(range(n), 2))
                    if a >= n - n_new or b >= n - n_new]
        if new_cols:
            Vnew = ns[:, new_cols]
            new_free = int(np.linalg.matrix_rank(Vnew))
    return consistent, nullity, new_free


def main():
    lifts = placement_lifts()
    sites, nb, tet_sets, coord2idx = build_lattice()

    crown_set = set(CROWN)
    shell = set()
    for s in crown_set:
        for u in nb[coord2idx[s]]:
            pu = tuple(sites[u])
            if pu not in crown_set:
                shell.add(pu)
    shell = sorted(shell)
    print(f"crown: {len(crown_set)} sites, shell: {len(shell)} sites")

    # sanity: crown-only system from the submission placements
    M0, rhs0, _, _ = identity_system(CROWN_PL, N0, 0)
    c0, nu0, _ = analyze(M0, rhs0, N0, 0)
    print(f"sanity crown-only: consistent={c0} nullity={nu0} (expect >= 9)")

    shapes = gen_shapes_full(crown_set, shell, nb, tet_sets, coord2idx, sites)
    print(f"raw shapes: {len(shapes)}")
    uniq = {}
    for fam, extra in shapes:
        pts = tuple(sorted(crown_set)) + tuple(sorted(extra))
        k = canon_key(pts)
        uniq.setdefault(k, (fam, extra))
    print(f"unique shapes: {len(uniq)}")

    def f_same(pa, pb):
        d = tuple(pa[0][i] - pb[0][i] for i in range(3))
        if not P.in_F(d):
            return False
        return set(pa) == set(tuple(p[i] + d[i] for i in range(3)) for p in pb)

    survivors = []
    stats = {}
    for k in sorted(uniq, key=lambda kk: uniq[kk][0]):
        fam, extra = uniq[k]
        extra_sorted = tuple(sorted(extra))
        n = N0 + len(extra_sorted)
        places = []
        for i in range(4):
            if i == 0:
                pl = tuple(CROWN_PL[0]) + extra_sorted
            else:
                Mx, t = lifts[i - 1][0]
                ext = [tuple(int(x) for x in (Mx @ np.array(p)) + np.array(t))
                       for p in extra_sorted]
                pl = tuple(CROWN_PL[i]) + tuple(ext)
            places.append(pl)
        if any(f_same(places[a], places[b])
               for a, b in itertools.combinations(range(4), 2)):
            continue  # placements not F-distinct
        M, rhs, keys, colmap = identity_system(places, n, len(extra_sorted))
        consistent, nullity, new_free = analyze(M, rhs, n, len(extra_sorted))
        stats.setdefault(fam, [0, 0, 0])
        stats[fam][0] += 1
        if consistent:
            stats[fam][1] += 1
        if consistent and new_free > 0:
            stats[fam][2] += 1
            survivors.append({"fam": fam, "n": n, "extra": [list(p) for p in extra_sorted],
                              "nullity": int(nullity), "new_free": int(new_free),
                              "rows": int(M.shape[0]), "cols": int(M.shape[1])})
    print("\nfamily  shapes  consistent  with-new-freedom")
    for fam in sorted(stats):
        s = stats[fam]
        print(f"{fam:8s} {s[0]:6d} {s[1]:10d} {s[2]:16d}")
    print(f"\nsurvivors: {len(survivors)}")
    for s in sorted(survivors, key=lambda s: (s["fam"], s["n"]))[:60]:
        print(s)
    json.dump(survivors, open("l4_ext_survivors.json", "w"))


if __name__ == "__main__":
    main()
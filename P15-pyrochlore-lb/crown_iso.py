"""Isomorphism search: map paper crown labels {1..18} onto each geometric crown {0..17},
derive the paper-orbit -> geometric-orbit correspondence, and pull back couplings.

Candidate bijections: 12 hexagon alignments (dihedral) x 2^6 outer-pair orientations = 768.
Filter: orbit-constancy (each paper TABLE7 orbit maps into ONE geometric orbit) + size match.
"""
import json
import itertools
import numpy as np
import crown as C


def clean_pair_orbits(n, auts):
    """Orbits of unordered pairs under the automorphism group. auts: list of perm tuples
    (perm[i] = image of i). Returns (orbits list, pair->orbit_id dict). Clean BFS, no ID bug."""
    oid = {}
    orbits = []
    for i in range(n):
        for j in range(i + 1, n):
            if (i, j) in oid:
                continue
            orb = set()
            frontier = [(i, j)]
            while frontier:
                new = []
                for (a, b) in frontier:
                    if (a, b) in orb:
                        continue
                    orb.add((a, b))
                    for g in auts:
                        na, nb = g[a], g[b]
                        q = (min(na, nb), max(na, nb))
                        if q not in orb:
                            new.append(q)
                frontier = new
            for p in orb:
                oid[p] = len(orbits)
            orbits.append(tuple(sorted(orb)))
    return orbits, oid


def automorphisms(coords):
    """Distance-preserving permutations of the 18 sites (backtracking on signatures)."""
    import symm as S
    auts, D = S.crown_automorphisms(coords)
    return auts, D


def paper_orbits_0based():
    """TABLE7 orbits as 0-based label pairs, plus orbit_of map."""
    orb_pairs = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
                 for m, pairs in C.TABLE7.items()}
    return orb_pairs


def main():
    data = json.load(open("cache_crowns_R8.json"))
    crowns = data["crowns"]
    n = 18

    # paper structure
    cyc, ptets, pnn, porbit_of = C.paper_structure()
    print("paper cyc (1-based):", cyc)
    # paper tet cyclic positions: bond -> position k
    bond_pos = {}
    for k in range(6):
        bond_pos[frozenset((cyc[k], cyc[(k + 1) % 6]))] = k
    ptet_by_pos = {}
    for bond, outer in ptets:
        k = bond_pos[frozenset(bond)]
        ptet_by_pos[k] = outer  # outer pair (1-based)
    print("paper tet outer pairs by cyclic position:")
    for k in range(6):
        print(f"  pos {k}: bond {tuple(cyc[j] for j in (k,(k+1)%6))} outer {ptet_by_pos[k]}")

    p_orb = paper_orbits_0based()
    p_sizes = {m: len(v) for m, v in p_orb.items()}
    print("paper orbit sizes:", {m: p_sizes[m] for m in sorted(p_sizes)})

    # geometric orbits for each crown
    geo = []
    for ci, cr in enumerate(crowns):
        coords = [tuple(c) for c in cr["coords"]]
        auts, D = automorphisms(coords)
        orbits, oid = clean_pair_orbits(n, auts)
        sizes = sorted(len(o) for o in orbits)
        print(f"\ncrown {ci}: {len(auts)} automorphisms, {len(orbits)} pair orbits, sizes {sizes}")
        geo.append(dict(auts=auts, orbits=orbits, oid=oid, coords=coords, D=D))

    # sanity: geometric orbit sizes should match paper's [6x8, 12x8, 3x3]
    target = sorted(list([6] * 8 + [12] * 8 + [3] * 3))
    print("\ntarget orbit sizes (paper):", target)
    print("crown0 orbit sizes:", sorted(len(o) for o in geo[0]["orbits"]))

    # ---- isomorphism search for crown 0 ----
    # my tet i: bond (i,(i+1)%6), outer pair = tets[i][1]
    cr0 = crowns[0]
    # crown-local outer indices: tet i has outer sites at local indices 6+2i, 6+2i+1
    my_outer = {i: (6 + 2 * i, 6 + 2 * i + 1) for i in range(6)}
    print("\nmy crown0 tet outer pairs (crown-local):", my_outer)

    def build_phi(sigma, orient):
        """sigma: list length6, sigma[k]=my hex index for paper cyc[k].
        orient: dict pos->0/1 (outer-pair orientation). Returns phi array (18) or None."""
        phi = [-1] * n
        for k in range(6):
            phi[cyc[k] - 1] = sigma[k]
        for k in range(6):
            u, v = sigma[k], sigma[(k + 1) % 6]
            # my tet index for bond {u,v}
            jt = None
            for j in range(6):
                if frozenset((j, (j + 1) % 6)) == frozenset((u, v)):
                    jt = j
                    break
            if jt is None:
                return None
            x, y = ptet_by_pos[k]  # 1-based paper outer labels
            o0, o1 = my_outer[jt]
            if orient.get(k, 0) == 0:
                phi[x - 1], phi[y - 1] = o0, o1
            else:
                phi[x - 1], phi[y - 1] = o1, o0
        if any(p < 0 for p in phi) or len(set(phi)) != n:
            return None
        return phi

    def check_phi(phi, g):
        """orbit-constancy + size match. Returns (ok, correspondence dict m->geo orbit id)."""
        oid = g["oid"]
        corr = {}
        for m, pairs in p_orb.items():
            imgs = set()
            for (a, b) in pairs:
                pa, pb = phi[a], phi[b]
                q = (min(pa, pb), max(pa, pb))
                imgs.add(oid[q])
            if len(imgs) != 1:
                return False, None
            gid = next(iter(imgs))
            # size check
            if len(g["orbits"][gid]) != p_sizes[m]:
                return False, None
            corr[m] = gid
        if len(set(corr.values())) != len(corr):
            return False, None  # not a bijection on orbits
        return True, corr

    valid = []
    for a in (1, 5):
        for b in range(6):
            sigma = [(a * k + b) % 6 for k in range(6)]
            for bits in itertools.product((0, 1), repeat=6):
                orient = {k: bits[k] for k in range(6)}
                phi = build_phi(sigma, orient)
                if phi is None:
                    continue
                ok, corr = check_phi(phi, geo[0])
                if ok:
                    valid.append((phi, corr, sigma, bits))
    print(f"\nvalid isomorphisms for crown 0: {len(valid)}")
    # show correspondence (paper orbit -> geo orbit) for first few
    seen_corr = set()
    for phi, corr, sigma, bits in valid:
        key = tuple(sorted(corr.items()))
        if key in seen_corr:
            continue
        seen_corr.add(key)
        print("  sigma", sigma, "bits", bits, "-> corr", dict(sorted(corr.items())))
    print("distinct correspondences:", len(seen_corr))

    # save crown0 result
    if valid:
        phi0, corr0 = valid[0][0], valid[0][1]
        json.dump({"phi": phi0, "corr": {str(k): v for k, v in corr0.items()}},
                  open("iso_crown0.json", "w"))
        print("saved iso_crown0.json; phi (paper->geo):", phi0)


if __name__ == "__main__":
    main()
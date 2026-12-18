"""Local replica of check.py's decomposition-identity logic, used to resolve the
paper->geometric orbit correspondence (A vs B) and to verify that pulling the paper
couplings back through the isomorphism reproduces sum_C h_C = H exactly.

Identity semantics (check.py lines 194-202, 317-348):
  sublattice(p): parity in OFFSETS, and (sum(p)-sum(offset)) % 4 == 0 -> index s or None
  pair_key(p,q): min( (subl(p), q-p), (subl(q), p-q) )
  NN classes: {pair_key(offset_s, offset_s+v) : s, v in NN_VECS, sublattice ok} -> 12 classes
  identity: every NN class totals exactly D; every other key that appears totals 0.
"""
import json
import itertools
from collections import defaultdict
import crown as C
from crown_iso import clean_pair_orbits, automorphisms

OFFSETS = ((0, 0, 0), (0, 1, 1), (1, 0, 1), (1, 1, 0))
NN_VECS = ((0, 1, 1), (1, 0, 1), (1, 1, 0), (0, -1, -1), (-1, 0, -1), (-1, -1, 0),
           (0, 1, -1), (0, -1, 1), (1, 0, -1), (-1, 0, 1), (1, -1, 0), (-1, 1, 0))


def sublattice(p):
    par = (p[0] & 1, p[1] & 1, p[2] & 1)
    if par not in OFFSETS:
        return None
    s = OFFSETS.index(par)
    o = OFFSETS[s]
    if (p[0] - o[0] + p[1] - o[1] + p[2] - o[2]) % 4 != 0:
        return None
    return s


def pair_key(p, q):
    d = (q[0] - p[0], q[1] - p[1], q[2] - p[2])
    return min((sublattice(p), d), (sublattice(q), (-d[0], -d[1], -d[2])))


NN = set()
for s in range(4):
    o = OFFSETS[s]
    for v in NN_VECS:
        q = (o[0] + v[0], o[1] + v[1], o[2] + v[2])
        if sublattice(q) is not None:
            NN.add(pair_key(o, q))
assert len(NN) == 12, f"expected 12 NN classes, got {len(NN)}"


def iso_search(geo, p_orb, p_sizes, cyc, ptet_by_pos):
    """Replicate crown_iso's 768-candidate search for one crown. Returns list of (phi, corr)."""
    n = 18
    my_outer = {i: (6 + 2 * i, 6 + 2 * i + 1) for i in range(6)}
    oid = geo["oid"]
    orbits = geo["orbits"]

    def build_phi(sigma, orient):
        phi = [-1] * n
        for k in range(6):
            phi[cyc[k] - 1] = sigma[k]
        for k in range(6):
            u, v = sigma[k], sigma[(k + 1) % 6]
            jt = None
            for j in range(6):
                if frozenset((j, (j + 1) % 6)) == frozenset((u, v)):
                    jt = j
                    break
            if jt is None:
                return None
            x, y = ptet_by_pos[k]
            o0, o1 = my_outer[jt]
            if orient.get(k, 0) == 0:
                phi[x - 1], phi[y - 1] = o0, o1
            else:
                phi[x - 1], phi[y - 1] = o1, o0
        if any(p < 0 for p in phi) or len(set(phi)) != n:
            return None
        return phi

    def check_phi(phi):
        corr = {}
        for m, pairs in p_orb.items():
            imgs = set()
            for (a, b) in pairs:
                pa, pb = phi[a], phi[b]
                imgs.add(oid[(min(pa, pb), max(pa, pb))])
            if len(imgs) != 1:
                return None
            gid = next(iter(imgs))
            if len(orbits[gid]) != p_sizes[m]:
                return None
            corr[m] = gid
        if len(set(corr.values())) != len(corr):
            return None
        return corr

    valid = []
    for a in (1, 5):
        for b in range(6):
            sigma = [(a * k + b) % 6 for k in range(6)]
            for bits in itertools.product((0, 1), repeat=6):
                orient = {k: bits[k] for k in range(6)}
                phi = build_phi(sigma, orient)
                if phi is None:
                    continue
                corr = check_phi(phi)
                if corr is not None:
                    valid.append((phi, corr))
    return valid


def compute_tot(infos, combo, coup):
    """Sum couplings over all 4 crowns for a given combination of correspondences."""
    tot = defaultdict(float)
    for ci, info in enumerate(infos):
        corr = dict(combo[ci])
        inv = {v: k for k, v in corr.items()}  # geo orbit -> paper orbit
        oid = info["oid"]
        coords = info["coords"]
        for a in range(18):
            for b in range(a + 1, 18):
                gid = oid[(a, b)]
                m = inv[gid]
                c = coup[m]
                if c == 0.0:
                    continue
                key = pair_key(coords[a], coords[b])
                tot[key] += c
    return tot


def main():
    data = json.load(open("cache_crowns_R8.json"))
    crowns = data["crowns"]

    # paper structure
    cyc, ptets, pnn, porbit_of = C.paper_structure()
    bond_pos = {}
    for k in range(6):
        bond_pos[frozenset((cyc[k], cyc[(k + 1) % 6]))] = k
    ptet_by_pos = {}
    for bond, outer in ptets:
        ptet_by_pos[bond_pos[frozenset(bond)]] = outer
    p_orb = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
             for m, pairs in C.TABLE7.items()}
    p_sizes = {m: len(v) for m, v in p_orb.items()}
    coup = C.paper_couplings(**C.PAPER_OPT)  # {paper orbit m: float coupling}
    print("paper couplings:", {m: round(coup[m], 6) for m in sorted(coup)})

    # per-crown geometry + iso search
    infos = []
    for ci, cr in enumerate(crowns):
        coords = [tuple(c) for c in cr["coords"]]
        for i, p in enumerate(coords):
            assert sublattice(p) is not None, f"crown {ci} site {i} {p} not on lattice"
        auts, Dg = automorphisms(coords)
        orbits, oid = clean_pair_orbits(18, auts)
        valid = iso_search(dict(oid=oid, orbits=orbits), p_orb, p_sizes, cyc, ptet_by_pos)
        corrs = {}
        for phi, corr in valid:
            key = tuple(sorted(corr.items()))
            corrs.setdefault(key, corr)
        print(f"\ncrown {ci}: {len(auts)} auts, {len(orbits)} orbits, "
              f"{len(valid)} valid phi, {len(corrs)} distinct correspondences")
        infos.append(dict(coords=coords, oid=oid, corrs=list(corrs.keys())))

    # show crown 0's distinct correspondences in full (to identify A vs B)
    print("\n=== crown 0 distinct correspondences ===")
    for idx, corr in enumerate(infos[0]["corrs"]):
        d = dict(corr)
        print(f"  corr[{idx}]:", {m: d[m] for m in sorted(d)})

    # combination search
    ncorr = [len(info["corrs"]) for info in infos]
    total = 1
    for x in ncorr:
        total *= x
    print(f"\ncorrespondence counts per crown: {ncorr} -> {total} combinations")

    results = []
    for combo in itertools.product(*[info["corrs"] for info in infos]):
        tot = compute_tot(infos, combo, coup)
        nn_vals = [tot.get(k, 0.0) for k in NN]
        spread = max(nn_vals) - min(nn_vals)
        maxnon = max((abs(v) for k, v in tot.items() if k not in NN), default=0.0)
        results.append((spread, maxnon, combo, nn_vals))

    results.sort(key=lambda r: (r[0], r[1]))
    print("\n=== top combinations by NN-spread (best first) ===")
    for spread, maxnon, combo, nn_vals in results[:8]:
        idxs = tuple(infos[ci]["corrs"].index(c) for ci, c in enumerate(combo))
        print(f"  combo idx {idxs}: NN min={min(nn_vals):.6f} max={max(nn_vals):.6f} "
              f"spread={spread:.2e} max|nonNN|={maxnon:.2e}")

    best = results[0]
    print(f"\nBEST: spread={best[0]:.2e} max|nonNN|={best[1]:.2e}")
    print("NN totals:", sorted(round(v, 6) for v in best[3]))


if __name__ == "__main__":
    main()
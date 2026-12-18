"""Crown cluster: geometry, symmetry orbits, paper mapping.

Crown = 18-site ring of 6 corner-sharing tetrahedra = hexagon (6 sites) +
6 tetrahedra, one on each hexagon bond, adding 2 'outer' sites each.
"""
import itertools
import numpy as np
from collections import defaultdict

# ---------------------------------------------------------------- Table 7 (paper, 1-based labels)
TABLE7 = {
    1:  [(1,2),(3,10),(6,12),(7,13),(9,16),(17,18)],
    2:  [(1,3),(1,6),(2,10),(2,12),(3,7),(6,9),(7,17),(9,17),(10,13),(12,16),(13,18),(16,18)],
    3:  [(1,4),(1,5),(4,10),(5,12),(7,8),(7,14),(8,10),(9,11),(9,15),(11,12),(14,18),(15,18)],
    4:  [(1,7),(1,9),(7,9),(10,12),(10,18),(12,18)],
    5:  [(1,8),(1,11),(4,7),(4,12),(5,9),(5,10),(7,15),(8,18),(9,14),(10,14),(11,18),(12,15)],
    6:  [(1,10),(1,12),(7,10),(7,18),(9,12),(9,18)],
    7:  [(1,13),(1,16),(2,7),(2,9),(3,12),(3,18),(6,10),(6,18),(7,16),(9,13),(10,17),(12,17)],
    8:  [(1,14),(1,15),(4,9),(4,18),(5,7),(5,18),(7,11),(8,9),(8,12),(10,11),(10,15),(12,14)],
    9:  [(1,17),(2,18),(3,9),(6,7),(10,16),(12,13)],
    10: [(1,18),(7,12),(9,10)],
    11: [(2,3),(2,6),(3,13),(6,16),(13,17),(16,17)],
    12: [(2,4),(2,5),(3,4),(3,8),(5,6),(6,11),(8,13),(11,16),(13,14),(14,17),(15,16),(15,17)],
    13: [(2,8),(2,11),(3,5),(3,14),(4,6),(4,13),(5,16),(6,15),(8,17),(11,17),(13,15),(14,16)],
    14: [(2,13),(2,16),(3,6),(3,17),(6,17),(13,16)],
    15: [(2,14),(2,15),(3,11),(3,15),(4,16),(4,17),(5,13),(5,17),(6,8),(6,14),(8,16),(11,13)],
    16: [(2,17),(3,16),(6,13)],
    17: [(4,5),(4,8),(5,11),(8,14),(11,15),(14,15)],
    18: [(4,11),(4,14),(5,8),(5,15),(8,15),(11,14)],
    19: [(4,15),(5,14),(8,11)],
}


def paper_couplings(c1, c2, c3, c4, c5, c6, c7, c11, c12, J=1.0):
    """Orbit couplings c_m (paper Eq. 79), given the 9 free parameters."""
    return {
        1: c1, 2: c2, 3: c3, 4: c4, 5: c5, 6: c6, 7: c7,
        8: 0.0, 9: 0.0, 10: 0.0,
        11: c11, 12: c12, 13: -c6 / 2.0, 14: 0.0, 15: -c7, 16: 0.0,
        17: J / 2.0 - c1 - 2 * c3 - 2 * c12,
        18: -2 * (c2 + c5 + c11 / 2.0),
        19: -2 * c4,
    }


# paper optimum (Eq. 81)
PAPER_OPT = dict(c1=0.037416, c2=0.001151, c3=0.083729, c4=0.0000415,
                 c5=-0.000546, c6=-0.000210, c7=-0.000539, c11=0.001764, c12=0.080243)


def paper_structure():
    """Reconstruct the paper's crown structure from Table 7.

    Returns (cyc, tets, nn, orbit_of):
      cyc: 6 hexagon site labels in cyclic order
      tets: list of (bond, outer_pair) -> 4 labels forming each tetrahedron
      nn: 36 nearest-neighbour pairs
      orbit_of: dict sorted pair -> orbit index
    """
    hex_bonds = sorted(TABLE7[17])
    hex_sites = sorted(set(x for p in hex_bonds for x in p))
    assert len(hex_sites) == 6, hex_sites
    adj = defaultdict(set)
    for a, b in hex_bonds:
        adj[a].add(b); adj[b].add(a)
    cyc = [hex_sites[0]]
    prev = None
    while len(cyc) < 6:
        nxt = [x for x in adj[cyc[-1]] if x != prev]
        assert len(nxt) >= 1
        prev, x = cyc[-1], nxt[0]
        cyc.append(x)
    assert cyc[-1] in adj[cyc[0]], "hexagon bonds do not form a 6-cycle"
    # spokes: o_3 + o_12 (24 outer-hexagon NN pairs)
    spokes = set(TABLE7[3]) | set(TABLE7[12])
    assert len(spokes) == 24
    hexset = set(hex_sites)
    spoke_adj = defaultdict(set)  # hex site -> outer sites
    for a, b in spokes:
        if a in hexset:
            h, o = a, b
        else:
            h, o = b, a
        assert h in hexset
        spoke_adj[h].add(o)
    outer_pairs = TABLE7[1]
    tets = []
    for op in outer_pairs:
        x, y = op
        cand = []
        for hb in hex_bonds:
            if all(o in spoke_adj[hb[0]] and o in spoke_adj[hb[1]] for o in (x, y)):
                cand.append(hb)
        assert len(cand) == 1, (op, cand)
        tets.append((cand[0], op))
    nn = set(TABLE7[1]) | set(TABLE7[3]) | set(TABLE7[12]) | set(TABLE7[17])
    assert len(nn) == 36
    orbit_of = {}
    for m, pairs in TABLE7.items():
        for p in pairs:
            key = tuple(sorted(p))
            assert key not in orbit_of
            orbit_of[key] = m
    assert len(orbit_of) == 153
    return cyc, tets, nn, orbit_of


# ---------------------------------------------------------------- my geometric crown
def build_crown(hex_sites_ordered, sites, bond2tet):
    """Build crown from 6 hexagon site indices in cyclic order.

    sites: list of coordinate tuples (lattice sites), bond2tet: {(a,b): tet tuple}.
    Returns dict with index arrays 0..17 (0..5 = hexagon in cycle order,
    6..17 = outer pairs of bonds 0..5), distances, NN set, orbit structure.
    """
    def sqd(a, b):
        return sum((x - y) ** 2 for x, y in zip(a, b))

    hexv = list(hex_sites_ordered)
    coords = [tuple(sites[v]) for v in hexv]
    # verify cycle
    for i in range(6):
        assert sqd(coords[i], coords[(i + 1) % 6]) == 2, (i, sqd(coords[i], coords[(i + 1) % 6]))
    # tetrahedra on each cycle bond
    tets = []
    for i in range(6):
        u, v = hexv[i], hexv[(i + 1) % 6]
        t = bond2tet[(min(u, v), max(u, v))]
        others = tuple(x for x in t if x != u and x != v)
        assert len(others) == 2
        tets.append(((i, (i + 1) % 6), others))
    all_coords = coords + [tuple(sites[o]) for bond, pair in tets for o in pair]
    n = 18
    D = np.zeros((n, n), dtype=int)
    for a in range(n):
        for b in range(n):
            D[a, b] = sqd(all_coords[a], all_coords[b])
    nn = set((a, b) for a, b in itertools.combinations(range(n), 2) if D[a, b] == 2)
    return dict(coords=all_coords, hexv=hexv, tets=tets, nn=nn, dist=D,
                site_indices=hexv + [o for bond, pair in tets for o in pair])


def crown_orbits(n):
    """Orbits of the 153 pairs under the crown's point symmetries.

    Symmetries = all distance-preserving permutations of the 18 sites
    (computed as graph automorphisms of the distance matrix).
    Returns (orbits, symgens): orbits = list of tuples of sorted pairs.
    """
    return None  # placeholder; real implementation in symm.py


if __name__ == "__main__":
    cyc, tets, nn, orbit_of = paper_structure()
    print("paper hex cycle:", cyc)
    print("paper tetrahedra (bond, outer pair):")
    for b, op in sorted(tets):
        print(f"  bond {b} + outer {op} -> tet {sorted([b[0], b[1], op[0], op[1]])}")
    print("NN pairs:", len(nn))
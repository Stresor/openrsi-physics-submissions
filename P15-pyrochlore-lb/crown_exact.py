"""Exact-rational verification of the crown decomposition identity.

Answers two questions the float identity check (crown_ident.py) could not:
  (1) Do the paper's 6-digit couplings satisfy sum_C h_C = H EXACTLY over the
      rationals (so that scaling by a common denominator yields valid integer K)?
  (2) Do all four geometric crowns share ONE coupling assignment in the local
      0..17 labeling (=> a single cluster type with 4 placements), or does the
      class-3 crown (correspondence B) need its own type?

Also emits, per crown, the local-pair -> paper-orbit map so the submission
couplings can be read off directly.
"""
import json
import itertools
from fractions import Fraction
from collections import defaultdict
import crown as C
from crown_iso import clean_pair_orbits, automorphisms
from crown_ident import sublattice, pair_key, NN, iso_search

# Paper Eq. (81) free parameters as EXACT rationals (6-digit decimals).
FREE = {
    "c1": Fraction("0.037416"), "c2": Fraction("0.001151"),
    "c3": Fraction("0.083729"), "c4": Fraction("0.0000415"),
    "c5": Fraction("-0.000546"), "c6": Fraction("-0.000210"),
    "c7": Fraction("-0.000539"), "c11": Fraction("0.001764"),
    "c12": Fraction("0.080243"),
}
J = Fraction(1)


def exact_couplings():
    c = FREE
    coup = {m: Fraction(0) for m in range(1, 20)}
    coup[1], coup[2], coup[3], coup[4] = c["c1"], c["c2"], c["c3"], c["c4"]
    coup[5], coup[6], coup[7] = c["c5"], c["c6"], c["c7"]
    coup[11], coup[12] = c["c11"], c["c12"]
    coup[13] = -c["c6"] / 2
    coup[15] = -c["c7"]
    coup[17] = J / 2 - c["c1"] - 2 * c["c3"] - 2 * c["c12"]
    coup[18] = -2 * (c["c2"] + c["c5"] + c["c11"] / 2)
    coup[19] = -2 * c["c4"]
    return coup


def main():
    data = json.load(open("cache_crowns_R8.json"))
    crowns = data["crowns"]

    cyc, ptets, pnn, porbit_of = C.paper_structure()
    bond_pos = {frozenset((cyc[k], cyc[(k + 1) % 6])): k for k in range(6)}
    ptet_by_pos = {}
    for bond, outer in ptets:
        ptet_by_pos[bond_pos[frozenset(bond)]] = outer
    p_orb = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
             for m, pairs in C.TABLE7.items()}
    p_sizes = {m: len(v) for m, v in p_orb.items()}
    coup = exact_couplings()
    coup_f = {m: float(v) for m, v in coup.items()}

    # per-crown geometry + iso search
    infos = []
    for ci, cr in enumerate(crowns):
        coords = [tuple(c) for c in cr["coords"]]
        auts, Dg = automorphisms(coords)
        orbits, oid = clean_pair_orbits(18, auts)
        valid = iso_search(dict(oid=oid, orbits=orbits), p_orb, p_sizes, cyc, ptet_by_pos)
        corrs = {}
        for phi, corr in valid:
            key = tuple(sorted(corr.items()))
            corrs.setdefault(key, (phi, corr))
        infos.append(dict(coords=coords, oid=oid, corrs=list(corrs.values())))
        print(f"crown {ci}: {len(valid)} valid phi, {len(corrs)} distinct corrs")

    # choose best combination by float identity (same criterion as crown_ident.py)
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
    print(f"\nbest combo score={best_score:.2e}")

    # ---- (2) coupling assignment per crown in the local labeling ----
    assigns = []
    for ci, info in enumerate(infos):
        phi, corr = best[ci]
        inv = {v: k for k, v in corr.items()}
        assign = {}
        for a in range(18):
            for b in range(a + 1, 18):
                m = inv[info["oid"][(a, b)]]
                assign[(a, b)] = m
        assigns.append(assign)
    same = all(assigns[ci] == assigns[0] for ci in range(4))
    print(f"\nall 4 crowns share ONE local coupling assignment: {same}")
    if not same:
        for ci in range(4):
            diff = [p for p in assigns[0] if assigns[ci][p] != assigns[0][p]]
            print(f"  crown {ci}: {len(diff)} pairs differ from crown 0")

    # ---- (1) exact-rational identity for the best combination ----
    tot = defaultdict(Fraction)
    for ci, info in enumerate(infos):
        phi, corr = best[ci]
        inv = {v: k for k, v in corr.items()}
        for a in range(18):
            for b in range(a + 1, 18):
                m = inv[info["oid"][(a, b)]]
                if coup[m] == 0:
                    continue
                tot[pair_key(info["coords"][a], info["coords"][b])] += coup[m]

    nn_exact = {tot.get(k, Fraction(0)) for k in NN}
    nonnn = {k: v for k, v in tot.items() if k not in NN and v != 0}
    print("\n=== exact-rational identity ===")
    print("distinct NN totals:", {str(v) for v in nn_exact})
    print("nonzero non-NN totals:", len(nonnn))
    if len(nn_exact) == 1 and not nonnn:
        D0 = next(iter(nn_exact))
        print(f"*** IDENTITY HOLDS EXACTLY. NN total = {D0} = {float(D0)} ***")
        # common denominator of all couplings -> integer scaling
        den = 1
        for m, v in coup.items():
            den = den * v.denominator // __import__("math").gcd(den, v.denominator)
        print(f"LCM of coupling denominators = {den}")
        print(f"scaled integer couplings K_m = c_m * {den}:")
        print({m: int(coup[m] * den) for m in sorted(coup) if coup[m] != 0})
    else:
        print("*** IDENTITY DOES NOT HOLD EXACTLY with 6-digit rationals ***")
        print("NN totals:", sorted(str(v) for v in nn_exact)[:5], "...")


if __name__ == "__main__":
    main()
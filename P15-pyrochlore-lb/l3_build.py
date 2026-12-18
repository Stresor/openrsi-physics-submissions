"""Rationalise the L3 optimum and rebuild the submission.

Pipeline:
  y_best (float, l3_bundle2.json) -> round to 1e-9 grid -> exact Fractions
  c_m = c_paper_m + (J' y)_m  ->  integer K_m = c_m * D (D = 2e9, |K| <= 2^31)
  -> exact identity check A c = rhs -> rigorous re-verification of lambda_min at
  the rationalised couplings (3 fresh seeds, tol=1e-13, residual intervals)
  -> bound = lam_safe - 1e-7, floored to 12 decimals
  -> submission_l3/decomposition.json (same format as the L2 submission;
  symmetries p1, p2 re-verified exactly against the new coupling table).
"""
import json
import math
import os
from fractions import Fraction
from collections import defaultdict

import numpy as np

import crown as C
import l3_ed as E
from l3_opt import ORBITS, coupling_jacobian, build_A, verify_param
from crown_exact import exact_couplings
from crown_ident import pair_key, NN

D = 2 * 10 ** 9                 # <= 2^31; divisible by all c_m denominators
GRID = 10 ** 9                  # y rounded to this grid
MARGIN = Fraction(1, 10 ** 7)   # certification margin (~1.7e-8 needed at ~6200-dim blocks)
RECORD = Fraction(-549832, 10 ** 6)
OUTDIR = "submission_l3"


def rigorous_lambda(coup, seeds=(11, 22, 33), tol=1e-13):
    """Fresh random starts every time (ARPACK warm-start pitfall); residual
    intervals give lam_min in [lam - eps, lam + eps] per seed."""
    H = E.build_H(coup)
    los, his, lams = [], [], []
    for s in seeds:
        v0 = np.random.default_rng(s).standard_normal(48620)
        lam, psi = E.lambda_min(coup, tol=tol, v0=v0)
        res = float(np.linalg.norm(H @ psi - lam * psi))
        lams.append(lam)
        los.append(lam - res)
        his.append(lam + res)
        print(f"    seed {s}: lam = {lam:.12f}  eps = {res:.2e}  "
              f"[{lam - res:.12f}, {lam + res:.12f}]", flush=True)
    return max(los), min(his), min(lams)


def main():
    bundle = json.load(open("l3_bundle2.json"))
    J = coupling_jacobian()
    c_paper = exact_couplings()
    rows, rhs = build_A()
    verify_param(rows, rhs, J, [c_paper[m] for m in ORBITS])

    # ---- exact rational y on the 1e-9 grid ----
    yq = [Fraction(round(float(v) * GRID), GRID) for v in bundle["y_best"]]
    print("\ny_q (exact, 1e-9 grid):")
    for k, yk in enumerate(yq):
        print(f"  y{k}: {float(yk):+.12f}   ({yk})")

    # ---- exact couplings and integer K_m ----
    c = {m: c_paper[m] + sum(J[m - 1][k] * yq[k] for k in range(9)) for m in ORBITS}
    K = {}
    for m in ORBITS:
        num = c[m] * D
        assert num.denominator == 1, f"orbit {m}: c*D not an integer: {num}"
        K[m] = int(num)
        assert abs(K[m]) <= 2 ** 31, f"orbit {m}: |K| = {abs(K[m])} > 2^31"
    print(f"\nexact couplings (D = {D}):")
    for m in ORBITS:
        print(f"  c{m:<2d} = {float(c[m]):+.9f}   K = {K[m]:+d}")

    # ---- identity A c = rhs, exactly (A J' = 0 already verified; assert anyway) ----
    for i, r in enumerate(rows):
        assert sum(Fraction(r[t]) * c[ORBITS[t]] for t in range(19)) == rhs[i], \
            f"identity row {i} fails"
    print(f"identity A c = rhs: exact over {len(rows)} pair classes")

    # ---- rigorous lambda_min at the rationalised couplings ----
    coup = {m: float(c[m]) for m in ORBITS}
    lo, hi, _ = rigorous_lambda(coup, seeds=(11, 22, 33), tol=1e-13)
    print(f"\nlambda_min at rationalised couplings: conservative {lo:.12f}  "
          f"(interval [{lo:.12f}, {hi:.12f}])")
    assert Fraction(lo) > RECORD + MARGIN, "record/margin check failed"
    print(f"beats record {float(RECORD)} by {lo - float(RECORD):.3e} "
          f"(margin needed ~1.7e-8, taken 1e-7)")

    # ---- bound: floored to 12 decimals, exactly <= lo - margin ----
    scaled = math.floor((lo - float(MARGIN)) * 10 ** 12)
    bound_frac = Fraction(scaled, 10 ** 12)
    assert bound_frac <= Fraction(lo) - MARGIN
    assert bound_frac > RECORD + Fraction(1, 10 ** 9)
    bound_str = format(bound_frac, ".12f")
    assert Fraction(bound_str) == bound_frac
    print(f"bound = {bound_str}  (E per site = same, 4 placements / 4 sites)")

    # ---- coupling table on paper labels (0..17) ----
    p_orb = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
             for m, pairs in C.TABLE7.items()}
    Kd = {}
    for m in ORBITS:
        for (a, b) in p_orb[m]:
            Kd[(a, b)] = K[m]
    assert len(Kd) == 153, f"expected 153 pair classes, got {len(Kd)}"
    type_couplings = [[a, b, Kd[(a, b)]] for (a, b) in sorted(Kd) if Kd[(a, b)] != 0]
    print(f"type couplings: {len(type_couplings)} nonzero pairs "
          f"(of {len(Kd)}), max |K| = {max(abs(k) for k in Kd.values())}")

    # ---- identity replica of check.py check_identity (exact integers) ----
    sub_old = json.load(open("submission/decomposition.json"))
    placements = sub_old["clusters"][0]["placements"]
    tot = defaultdict(int)
    for P in placements:
        assert len(set(map(tuple, P))) == 18
        for (a, b), k in Kd.items():
            if k == 0:
                continue
            tot[pair_key(tuple(P[a]), tuple(P[b]))] += k
    bad = [f"NN class {k}: {tot.get(k, 0)} != {D}" for k in NN if tot.get(k, 0) != D]
    bad += [f"non-NN class {k}: {v} != 0" for k, v in tot.items() if k not in NN and v != 0]
    if bad:
        print("IDENTITY FAILED:")
        for line in bad[:20]:
            print("  ", line)
        raise SystemExit(1)
    print("identity verified exactly: all 12 NN classes == D, all other keys == 0")

    # ---- symmetries: same involutions, re-verified against the new table ----
    sym = json.load(open("symmetries.json"))["perms"]
    assert len(sym) + 1 <= 8
    for p in sym:
        assert sorted(p) == list(range(18))
        assert all(p[p[i]] == i for i in range(18)), "not an involution"
        for (a, b), k in Kd.items():
            img = (min(p[a], p[b]), max(p[a], p[b]))
            assert Kd[img] == k, f"symmetry breaks coupling {(a, b)} -> {img}"
    for i in range(len(sym)):
        for j in range(i + 1, len(sym)):
            p, q = sym[i], sym[j]
            assert all(p[q[t]] == q[p[t]] for t in range(18)), "do not commute"
    grp = {tuple(range(18))}
    for p in sym:
        grp |= {tuple(p[q[i]] for i in range(18)) for q in grp}
    assert len(grp) == 2 ** len(sym), "generators not independent"
    print(f"symmetries: {len(sym)} commuting involutions preserved exactly, "
          f"group order {len(grp)}; with spin flip |G| = {2 * len(grp)}, "
          f"blocks ~{48620 // (2 * len(grp))}")

    # ---- write ----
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
    os.makedirs(OUTDIR, exist_ok=True)
    out = os.path.join(OUTDIR, "decomposition.json")
    with open(out, "w") as f:
        json.dump(submission, f)
    print(f"wrote {out} ({os.path.getsize(out)} bytes)")

    # ---- expected score ----
    x = bound_frac
    t = Fraction(-53, 100)
    score = 30 + 70 * min(Fraction(1), (x - RECORD) / (t - RECORD))
    reward = min(50, 20 + (float(score) - 30) * 80 / 70)
    print(f"expected: x = {float(x):.9f} > r = -0.549832 -> milestone L3, "
          f"score {float(score):.4f}, reward ~{reward:.2f}")


if __name__ == "__main__":
    main()
"""L3 step 2: exact re-optimisation of lambda_min over the feasible affine space.

The feasible space (l3_space.py) is exactly 9-dimensional -- the paper's family.
Parameterisation: y = deviations of (c1..c7, c11, c12) from the paper's Eq.(81)
values; c(y) = c_paper + J' y with J' exact (19x9). Verified here EXACTLY that
A @ J' = 0 and A @ c_paper = rhs, so every y satisfies the identity.

lambda_min(c) is concave in c (pointwise min of linear functions), hence concave
in y. Method:
  1. Kelley cutting-plane: supergradient g_m = <psi|O_m|psi> at the ground state
     gives valid upper cuts; master LP max t s.t. t <= lam_k + gy_k.(y - y_k).
     The LP value is a rigorous UPPER bound on the max -> stop when
     upper - best < 1e-10.
  2. Nelder-Mead polish from the best point.
Everything is logged to l3_traj.jsonl (flushed) for background monitoring.
"""
import json
import time
import numpy as np
from fractions import Fraction
from collections import defaultdict
from scipy.optimize import linprog, minimize

import crown as C
import l3_ed as E
from crown_ident import pair_key, NN
from crown_exact import exact_couplings

ORBITS = list(range(1, 20))
YMAX = 0.05          # box on deviations (optimum expected near the paper point)
KELLEY_ITERS = 60
NM_MAXFEV = 600
TRAJ = "l3_traj.jsonl"


def coupling_jacobian():
    """J' (19x9 exact Fractions): dc_m/dy_k for c(y) = c_paper + J' y."""
    J = [[Fraction(0)] * 9 for _ in range(19)]
    J[0][0] = 1                                   # c1
    J[1][1] = 1                                   # c2
    J[2][2] = 1                                   # c3
    J[3][3] = 1                                   # c4
    J[4][4] = 1                                   # c5
    J[5][5] = 1                                   # c6
    J[6][6] = 1                                   # c7
    J[10][7] = 1                                  # c11
    J[11][8] = 1                                  # c12
    J[12][5] = Fraction(-1, 2)                   # c13 = -c6/2
    J[14][6] = -1                                # c15 = -c7
    J[16][0], J[16][2], J[16][8] = -1, -2, -2   # c17 = 1/2 - c1 - 2c3 - 2c12
    J[17][1], J[17][4], J[17][7] = -2, -2, -1   # c18 = -2c2 - 2c5 - c11
    J[18][3] = -2                                # c19 = -2c4
    return J


def build_A():
    sub = json.load(open("submission/decomposition.json"))
    placements = sub["clusters"][0]["placements"]
    p_orb = {m: [tuple(sorted((a - 1, b - 1))) for a, b in pairs]
             for m, pairs in C.TABLE7.items()}
    A = defaultdict(lambda: [0] * 20)
    for P in placements:
        for m in ORBITS:
            for (a, b) in p_orb[m]:
                A[pair_key(tuple(P[a]), tuple(P[b]))][m] += 1
    keys = sorted(A.keys(), key=repr)
    rows = [[Fraction(A[k][m]) for m in ORBITS] for k in keys]
    rhs = [Fraction(1) if k in NN else Fraction(0) for k in keys]
    return rows, rhs


def verify_param(rows, rhs, J, c_paper):
    for j in range(9):
        col = [J[i][j] for i in range(19)]
        for i, r in enumerate(rows):
            assert sum(r[t] * col[t] for t in range(19)) == 0, \
                f"A @ J' column {j} nonzero (row {i})"
    for i, r in enumerate(rows):
        assert sum(r[t] * c_paper[t] for t in range(19)) == rhs[i], \
            f"A @ c_paper != rhs (row {i})"
    print("EXACT check passed: paper parameterisation spans the full feasible "
          "space (A J' = 0, A c_paper = rhs)")


def log(rec):
    rec["t"] = round(time.time(), 1)
    with open(TRAJ, "a") as f:
        f.write(json.dumps(rec) + "\n")


def eval_point(y, v0=None, tol=1e-12):
    c = CF + JF @ np.asarray(y, dtype=float)
    coup = {m: float(c[m - 1]) for m in ORBITS}
    lam, psi = E.lambda_min(coup, tol=tol, v0=v0)
    g = E.subgradient(coup, psi)
    gy = JF.T @ g
    return lam, gy, coup, psi


def main():
    global JF, CF
    J = coupling_jacobian()
    c_paper = exact_couplings()          # {orbit: Fraction}
    rows, rhs = build_A()
    verify_param(rows, rhs, J, [c_paper[m] for m in ORBITS])
    JF = np.array([[float(x) for x in row] for row in J])
    CF = np.array([float(c_paper[m]) for m in ORBITS])

    y_paper = np.zeros(9)
    log(dict(event="start", lam_paper_target=-0.549832, ymax=YMAX))

    # ---- Kelley cutting-plane ----
    cuts = []            # (gy, lam, y)
    best = dict(lam=-1e9, y=None, coup=None)
    v0 = None
    y = y_paper
    upper = None
    for it in range(KELLEY_ITERS):
        t0 = time.time()
        lam, gy, coup, psi = eval_point(y, v0=v0)
        cuts.append((gy.copy(), lam, y.copy()))
        log(dict(event="kelley", it=it, lam=lam, upper=upper,
                 dy=float(np.abs(y - y_paper).max()), secs=round(time.time() - t0, 1)))
        print(f"kelley {it:2d}: lam = {lam:.10f}  upper = {upper}", flush=True)
        if lam > best["lam"]:
            best = dict(lam=lam, y=y.copy(), coup=coup)
            v0 = psi
        # master LP: max t  s.t.  t - gy.y <= lam_k - gy.y_k  for all cuts
        A_ub = np.array([np.append(-gy, 1.0) for (gy, _, _) in cuts])
        b_ub = np.array([lam_k - float(gy @ yk) for (gy, lam_k, yk) in cuts])
        res = linprog(np.concatenate([np.zeros(9), [-1.0]]), A_ub=A_ub, b_ub=b_ub,
                      bounds=[(-YMAX, YMAX)] * 9 + [(None, None)], method="highs")
        if not res.success:
            log(dict(event="lp_fail", msg=str(res.message)))
            break
        upper = float(res.x[9])
        y_new = res.x[:9]
        if upper - best["lam"] < 1e-10:
            log(dict(event="converged", upper=upper, best=best["lam"]))
            print(f"Kelley converged: upper {upper:.10f}, best {best['lam']:.10f}")
            break
        y = y_new

    # ---- Nelder-Mead polish ----
    state = dict(v0=None, n=0)

    def neg(x):
        t0 = time.time()
        lam, gy, coup, psi = eval_point(x, v0=state["v0"])
        state["v0"] = psi
        state["n"] += 1
        log(dict(event="nm", n=state["n"], lam=lam,
                 secs=round(time.time() - t0, 1)))
        if lam > best["lam"]:
            best.update(lam=lam, y=np.array(x, dtype=float), coup=coup)
        return -lam

    t0 = time.time()
    res = minimize(neg, best["y"], method="Nelder-Mead",
                   options=dict(xatol=1e-10, fatol=1e-13,
                                maxfev=NM_MAXFEV, maxiter=NM_MAXFEV))
    log(dict(event="nm_done", n=state["n"], best=best["lam"],
             secs=round(time.time() - t0, 1)))
    print(f"NM done in {state['n']} evals; best lam = {best['lam']:.10f}")

    # ---- save ----
    out = dict(
        lam_best=best["lam"],
        y_best=[float(v) for v in best["y"]],
        coup_best={str(m): best["coup"][m] for m in ORBITS},
        upper_bound=upper,
        record=-0.549832,
        beats_record=best["lam"] > -0.549832,
        beats_record_with_margin=best["lam"] > -0.549832 + 1e-7,
    )
    with open("l3_best.json", "w") as f:
        json.dump(out, f, indent=1)
    print(f"\nlambda_max over feasible space ~ {best['lam']:.10f}")
    print(f"record r = -0.549832; strictly beats: {out['beats_record']}; "
          f"beats with 1e-7 margin: {out['beats_record_with_margin']}")


if __name__ == "__main__":
    main()
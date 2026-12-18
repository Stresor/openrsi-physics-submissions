"""Wide-box continuation of the bundle optimisation (l3_opt4 -> l3_opt5).

Question: is -0.5496062 the global max of the 9-param feasible family, or does
lambda_min rise outside the |y|_inf <= 0.05 box? Same corrected trust-region
Kelley method, warm-started with the 100 cuts from l3_cuts2.json, box widened to
|y|_inf <= 0.25. Incumbent = the rationalised point from l3_build (lam =
-0.549606223765, 3-seed verified). Periodic full-box LP upper bounds; early stop
when upper - best < 1e-8 (global convergence over the wide box).
"""
import json
import time
import numpy as np
from scipy.optimize import linprog

import l3_ed as E
from l3_opt import ORBITS, coupling_jacobian, build_A, verify_param
from crown_exact import exact_couplings

YMAX = 0.25
R0 = 0.01
MAX_ITER = 150
TOL_EVAL = 1e-12
TRAJ = "l3_traj5.jsonl"

J = coupling_jacobian()
c_paper = exact_couplings()
rows, rhs = build_A()
verify_param(rows, rhs, J, [c_paper[m] for m in ORBITS])
JF = np.array([[float(x) for x in row] for row in J])
CF = np.array([float(c_paper[m]) for m in ORBITS])


def log(rec):
    rec["t"] = round(time.time(), 1)
    with open(TRAJ, "a") as f:
        f.write(json.dumps(rec) + "\n")


def evaluate(y, seed):
    c = CF + JF @ np.asarray(y, dtype=float)
    coup = {m: float(c[m - 1]) for m in ORBITS}
    v0 = np.random.default_rng(seed).standard_normal(48620)
    lam, psi = E.lambda_min(coup, tol=TOL_EVAL, v0=v0)
    g = E.subgradient(coup, psi)
    return lam, JF.T @ g


def lp_upper(cuts, lo, hi):
    A_ub = np.array([np.append(-gy, 1.0) for (gy, _, _) in cuts])
    b_ub = np.array([lam_k - float(gy @ yk) for (gy, lam_k, yk) in cuts])
    res = linprog(np.concatenate([np.zeros(9), [-1.0]]),
                  A_ub=A_ub, b_ub=b_ub,
                  bounds=[(lo[k], hi[k]) for k in range(9)] + [(None, None)],
                  method="highs")
    return (float(res.x[9]), res.x[:9]) if res.success else (None, None)


def main():
    cuts_raw = json.load(open("l3_cuts2.json"))
    cuts = [(np.array(gy), lam, np.array(y)) for (gy, lam, y) in cuts_raw]
    bundle = json.load(open("l3_bundle2.json"))
    # incumbent: rationalised y (1e-9 grid: round to integer at 1e-9, then /1e9),
    # re-evaluated fresh for its gradient
    y_inc = np.array([round(float(v) * 10 ** 9) / 10 ** 9 for v in bundle["y_best"]])
    assert np.all(np.abs(y_inc) <= YMAX), "incumbent outside wide box"
    seed = 20_000_000
    lam_i, gy_i = evaluate(y_inc, seed)
    print(f"incumbent (rationalised y) re-eval: {lam_i:.12f} "
          f"(stored {bundle['lam_safe']:.12f})", flush=True)
    cuts.append((gy_i, lam_i, y_inc.copy()))
    best = dict(lam=lam_i, y=y_inc.copy())

    y_ref = best["y"].copy()
    R = R0
    for it in range(MAX_ITER):
        lo = np.maximum(-YMAX, y_ref - R)
        hi = np.minimum(YMAX, y_ref + R)
        upper, y_new = lp_upper(cuts, lo, hi)
        if upper is None:
            log(dict(event="lp_fail", it=it))
            break
        seed += 1
        t0 = time.time()
        lam, gy = evaluate(y_new, seed)
        cuts.append((gy, lam, y_new.copy()))
        improved = lam > best["lam"]
        log(dict(event="iter", it=it, lam=lam, upper=upper, R=R,
                 improved=bool(improved), best=best["lam"],
                 dy=float(np.abs(y_new - y_ref).max()),
                 secs=round(time.time() - t0, 1)))
        print(f"it {it:3d}: R={R:.2e} lam={lam:.10f} upper={upper:.10f} "
              f"{'BETTER' if improved else ''}", flush=True)
        if improved:
            best = dict(lam=lam, y=y_new.copy())
            y_ref = y_new.copy()
            R = min(2 * R, YMAX)
        else:
            R = R / 2
        if it % 15 == 14:
            ub, _ = lp_upper(cuts, np.full(9, -YMAX), np.full(9, YMAX))
            print(f"  [wide-box upper so far: {ub:.10f}]", flush=True)
            log(dict(event="wide_box_upper", it=it, upper=ub))
            if ub - best["lam"] < 1e-8:
                print("  wide-box globally converged (upper - best < 1e-8)")
                break
        if R < 1e-7:
            log(dict(event="radius_crashed", it=it, best=best["lam"]))
            break

    upper_box, y_box = lp_upper(cuts, np.full(9, -YMAX), np.full(9, YMAX))
    print(f"\nfull wide-box upper bound (|y|<= {YMAX}): {upper_box:.10f} at "
          f"{np.round(y_box, 5)}")
    log(dict(event="full_box_upper", upper=upper_box))

    out = dict(lam_best=best["lam"],
               y_best=[float(v) for v in best["y"]],
               upper_box=upper_box, n_cuts=len(cuts),
               record=-0.549832,
               beats_record=best["lam"] > -0.549832,
               beats_record_with_margin=best["lam"] > -0.549832 + 1e-7)
    with open("l3_bundle3.json", "w") as f:
        json.dump(out, f, indent=1)
    with open("l3_cuts3.json", "w") as f:
        json.dump([[list(map(float, gy)), lam, list(map(float, y))]
                   for (gy, lam, y) in cuts], f)
    print(f"\nbest lam = {best['lam']:.10f}; wide-box upper = {upper_box:.10f}")


if __name__ == "__main__":
    main()
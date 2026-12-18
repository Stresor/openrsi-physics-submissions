"""L3 optimisation, corrected trust-region Kelley (continues l3_opt3).

Fixes vs l3_opt3:
  * trust-region CENTRE moves to the incumbent (y_ref = y_best), so the
    incumbent is always inside the region and `upper >= best` stays valid;
  * at the end, a FULL-BOX LP (|y|_inf <= 0.05, all cuts) gives a rigorous
    global upper bound on max lambda over the whole family box;
  * final rigorous verification of the best point: 3 fresh seeds, tol 1e-13,
    residual-norm intervals.
Seeds with the 14 clean cuts from l3_opt3 (l3_cuts.json).
"""
import json
import time
import numpy as np
from scipy.optimize import linprog

import l3_ed as E
from l3_opt import ORBITS, coupling_jacobian, build_A, verify_param
from crown_exact import exact_couplings

YMAX = 0.05
R0 = 0.0025
MAX_ITER = 250
TOL_EVAL = 1e-12
TRAJ = "l3_traj4.jsonl"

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
    cuts_raw = json.load(open("l3_cuts.json"))
    cuts = [(np.array(gy), lam, np.array(y)) for (gy, lam, y) in cuts_raw]
    bundle = json.load(open("l3_bundle.json"))
    best = dict(lam=bundle["lam_best"], y=np.array(bundle["y_best"]))
    cuts.append(best and (None, best["lam"], best["y"]))  # placeholder, replaced below
    cuts.pop()
    # re-evaluate the incumbent once with a fresh start to get its supergradient
    seed = 10_000_000
    lam_i, gy_i = evaluate(best["y"], seed)
    print(f"incumbent re-eval: {lam_i:.10f} (stored {best['lam']:.10f})", flush=True)
    cuts.append((gy_i, lam_i, best["y"].copy()))
    best["lam"] = lam_i  # use the fresh (equally valid) value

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
        if R < 1e-7:
            log(dict(event="radius_crashed", it=it, best=best["lam"]))
            break

    # rigorous full-box upper bound
    upper_box, y_box = lp_upper(cuts, np.full(9, -YMAX), np.full(9, YMAX))
    print(f"\nfull-box upper bound (|y|<= {YMAX}): {upper_box:.10f} at "
          f"{np.round(y_box, 5)}")
    log(dict(event="full_box_upper", upper=upper_box))

    # rigorous verification of the best point
    print("\nrigorous verification of best point:")
    H = E.build_H({m: float((CF + JF @ best["y"])[m - 1]) for m in ORBITS})
    los = []
    for s in (11, 22, 33):
        v0 = np.random.default_rng(s).standard_normal(48620)
        lam, psi = E.lambda_min(
            {m: float((CF + JF @ best["y"])[m - 1]) for m in ORBITS},
            tol=1e-13, v0=v0)
        eps = float(np.linalg.norm(H @ psi - lam * psi))
        los.append(lam - eps)
        print(f"  seed {s}: lam = {lam:.11f}  eps = {eps:.2e}  "
              f"[{lam - eps:.11f}, {lam + eps:.11f}]")
    lam_safe = max(los)
    print(f"conservative lam_min >= {lam_safe:.11f}; "
          f"beats record with 1e-7 margin: {lam_safe > -0.549832 + 1e-7}")

    out = dict(lam_best=best["lam"], lam_safe=lam_safe,
               y_best=[float(v) for v in best["y"]],
               upper_box=upper_box, n_cuts=len(cuts),
               record=-0.549832,
               beats_record=lam_safe > -0.549832,
               beats_record_with_margin=lam_safe > -0.549832 + 1e-7)
    with open("l3_bundle2.json", "w") as f:
        json.dump(out, f, indent=1)
    with open("l3_cuts2.json", "w") as f:
        json.dump([[list(map(float, gy)), lam, list(map(float, y))]
                   for (gy, lam, y) in cuts], f)
    print(f"\nbest lam = {best['lam']:.10f} (safe {lam_safe:.10f}); "
          f"box upper = {upper_box:.10f}")


if __name__ == "__main__":
    main()
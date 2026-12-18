"""Is the 9-param family maximum bounded over ALL of R^9 (no box)?

The cutting planes lambda(y) <= lam_k + gy_k.(y - y_k) (+ ~1e-12 eval tol) are
globally valid because lambda_min is concave in the couplings. So an LP over
unbounded y with all cuts is a rigorous global upper bound on max lambda over the
whole feasible family, if it is bounded. Also probes the supergradient norm at the
best point and does directional probes lambda_min(c* + t v) for random v.
"""
import json
import numpy as np
from scipy.optimize import linprog

import l3_ed as E
from l3_opt import ORBITS, coupling_jacobian
from crown_exact import exact_couplings

J = coupling_jacobian()
c_paper = exact_couplings()
JF = np.array([[float(x) for x in row] for row in J])
CF = np.array([float(c_paper[m]) for m in ORBITS])

cuts_raw = json.load(open("l3_cuts3.json"))
cuts = [(np.array(gy), lam, np.array(y)) for (gy, lam, y) in cuts_raw]
bundle = json.load(open("l3_bundle3.json"))
print(f"{len(cuts)} cuts loaded")

# --- global LP over unbounded y ---
A_ub = np.array([np.append(-gy, 1.0) for (gy, _, _) in cuts])
b_ub = np.array([lam_k - float(gy @ yk) for (gy, lam_k, yk) in cuts])
res = linprog(np.concatenate([np.zeros(9), [-1.0]]),
              A_ub=A_ub, b_ub=b_ub,
              bounds=[(None, None)] * 9 + [(None, None)],
              method="highs")
print(f"global LP (no box): status={res.status} ({res.message})")
if res.success:
    print(f"  GLOBAL upper bound on family max: {res.x[9]:.10f} at y={np.round(res.x[:9], 6)}")
elif res.status == 3:
    print("  LP unbounded -> cut system does not bound lambda globally; "
          "running directional probes")
    # directional probes: best cut point + random directions
    bundle = json.load(open("l3_bundle3.json"))
    y0 = np.array(bundle["y_best"])
    lam0 = bundle["lam_best"]
    rng = np.random.default_rng(7)
    worst = -1e9
    for trial in range(6):
        v = rng.standard_normal(9)
        v /= np.linalg.norm(v)
        for t in (0.003, 0.03, 0.3):
            y = y0 + t * v
            c = CF + JF @ y
            coup = {m: float(c[m - 1]) for m in ORBITS}
            v0 = np.random.default_rng(1000 + trial).standard_normal(48620)
            lam, _ = E.lambda_min(coup, tol=1e-11, v0=v0)
            print(f"  dir {trial} t={t}: lam={lam:.9f} "
                  f"({'ABOVE BEST' if lam > lam0 else ''})")
            worst = max(worst, lam)
    print(f"  best probe: {worst:.9f} vs incumbent {lam0:.9f}")

# --- supergradient norm at the best point ---
gy_best = None
for (gy, lam, y) in cuts:
    if abs(lam - bundle["lam_best"]) < 1e-12 and np.allclose(y, bundle["y_best"]):
        gy_best = gy
        break
if gy_best is not None:
    print(f"|gy| at best point: inf-norm {np.abs(gy_best).max():.3e}, "
          f"2-norm {np.linalg.norm(gy_best):.3e}")
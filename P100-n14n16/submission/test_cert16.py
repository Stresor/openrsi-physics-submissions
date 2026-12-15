"""Validation of cert16.py machinery.

1. Float-vs-exact error measurement: for random origins at n=11, compare the float C/S DFT values
   F_s(t), D_s(t) against exact integer-coefficient enumeration -> confirms TOL=1e-4 is safe.
2. Class-level cross-check against #543's cert.py results for n=11:
   - every rep must be fully certified at E = 387/1000 except the Golay rep;
   - the Golay rep's exception fiber must collapse to exactly ONE class (the exempted
     standard branch), whose threshold is the root of 15x^3-31x^2+33x-9 ~ 0.387154 > 0.387;
   - spot-exact rechecks of exception origins confirm no witness <= 0.387 exists.
Usage: python test_cert16.py
"""
import numpy as np, json, math, time
from fractions import Fraction as Fr
import cert16 as c16
c16.n = 11                      # override module-level default (cert16 reads argv)
c16.US = [u for u in range(1, 11) if math.gcd(u, 11) == 1]   # recompute for n=11
from qdist import golay
from search import basis_perp, all_origins, thresholds
from cyclic import enumerate_codes

n = 11
E_FR = Fr(387, 1000)

# ---------- part 1: float vs exact error ----------
Cg, _ = golay()
codes = list(enumerate_codes(n))
C1 = None
for lab, C in codes:
    if c16.key(C) == c16.key(Cg):
        C1 = C
        break
if C1 is None:
    C1 = Cg
Cb1, Pb1 = basis_perp(C1, n)
wt1, ik1 = c16.weights_chunked(Pb1, n)
POW = np.empty(2 * n + 1); POW[0] = 1.0
for w in range(1, 2 * n + 1):
    POW[w] = POW[w - 1] * c16.T_F
cs = POW[wt1]; ss = np.zeros(3 ** (n + 1))
CF, _ = c16.cst(cs, ss, n + 1)
wtC1 = wt1[:3 ** (n - 1)]
csC = POW[wtC1]; ssC = np.zeros(3 ** (n - 1))
CD, _ = c16.cst(csC, ssC, n - 1)

rng = np.random.default_rng(12345)
maxerrF = 0.0; maxerrD = 0.0
for trial in range(8):
    s = int(rng.integers(0, 3 ** (n + 1)))
    sdigF = [(s // 3 ** k) % 3 for k in range(n + 1)]
    sC = s % 3 ** (n - 1)
    sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
    cF = c16.exact_poly(sdigF, wt1, ik1, n)
    cD = c16.exact_poly(sdigD, wtC1, ik1, n)
    Fx = float(c16.horner(cF, c16.T_STAR)); Dx = float(c16.horner(cD, c16.T_STAR))
    errF = abs(CF[s] - Fx); errD = abs(CD[sC] - Dx)
    maxerrF = max(maxerrF, errF); maxerrD = max(maxerrD, errD)
    print(f"trial {trial}: float F={CF[s]:.6f} exact={Fx:.6f} err={errF:.2e} | "
          f"float D={CD[sC]:.6f} exact={Dx:.6f} err={errD:.2e}", flush=True)
print("maxerrF", maxerrF, "maxerrD", maxerrD, flush=True)
assert max(maxerrF, maxerrD) < 1e-4, "float error too large -> TOL unsafe"
print("TOL=1e-4 safe by factor", 1e-4 / max(maxerrF, maxerrD), flush=True)

# ---------- part 2: class-level cross-check ----------
print("\n--- class-level cross-check (n=11) ---", flush=True)
allkeys = {c16.key(C) for _, C in codes}
seen = set(); reps = []
for i, (lab, C) in enumerate(codes):
    k = c16.key(C)
    if k in seen:
        continue
    orb = {c16.key(D) for D in c16.images(C)}
    assert all(o in allkeys for o in orb)
    seen |= orb
    reps.append((i, lab, C.astype(np.int8), len(orb)))

golay_i = None
for i, lab, C, orb in reps:
    if c16.key(C) == c16.key(Cg):
        golay_i = i
print("golay rep index:", golay_i, flush=True)

rnd = np.random.default_rng(0).integers(1, 2 ** 40)  # length set below per code
bad = 0
for i, lab, C, orb in reps:
    Cb, Pb = basis_perp(C, n)
    # per-origin float check (same math as cert16.worker, but return exception list)
    wtF, ik = c16.weights_chunked(Pb, n)
    POWl = np.empty(2 * n + 1); POWl[0] = 1.0
    for w in range(1, 2 * n + 1):
        POWl[w] = POWl[w - 1] * c16.T_F
    cs = POWl[wtF]; ss = np.zeros(3 ** (n + 1))
    CF, _ = c16.cst(cs, ss, n + 1)
    wtC = wtF[:3 ** (n - 1)]
    csC = POWl[wtC]; ssC = np.zeros(3 ** (n - 1))
    CD, _ = c16.cst(csC, ssC, n - 1)
    Dv = np.broadcast_to(CD, (3, 3, 3 ** (n - 1))).reshape(-1)
    margin = CF - c16.ONE8T_F * Dv
    certified = (Dv <= 0) | (margin >= 0)
    exc = np.nonzero(~certified)[0]
    bnd = np.nonzero((Dv > 0) & (np.abs(margin) <= c16.TOL))[0]
    if i == golay_i:
        # exception fiber must be exactly one class; class threshold must be > 0.387
        d, F = all_origins(C, n)
        keyarr = np.concatenate([d, F], axis=1)
        rnd = np.random.default_rng(0).integers(1, 2 ** 40, keyarr.shape[1])
        h = keyarr @ rnd
        uh, idx = np.unique(h, return_index=True)
        uniq = keyarr[idx]
        cls_of_origin = np.searchsorted(uh, h)
        exc_cls = set(cls_of_origin[exc].tolist())
        thr = thresholds(uniq[:, :n + 1], uniq[:, n + 1:])
        print("Golay rep: exception classes:", sorted(exc_cls), "of", len(uniq),
              "their thresholds:", [round(float(thr[c]), 6) for c in sorted(exc_cls)], flush=True)
        if len(exc_cls) != 1:
            bad += 1; print("UNEXPECTED: exception fiber spans multiple classes", flush=True)
        else:
            c0 = next(iter(exc_cls))
            if not (float(thr[c0]) > 0.387 and float(thr[c0]) < 0.3872):
                bad += 1; print("UNEXPECTED: exception class threshold not in (0.387, 0.3872)", flush=True)
            else:
                print("Golay standard branch confirmed: threshold in (0.387, 0.3872), "
                      f"fiber size {len(exc)}, boundary {len(bnd)}", flush=True)
        # spot exact rechecks: 25 exception origins must have NO witness <= 0.387
        samp = rng.choice(exc, size=min(25, len(exc)), replace=False)
        ok = 0
        for s in samp:
            sdigF = [(int(s) // 3 ** k) % 3 for k in range(n + 1)]
            sC = int(s) % 3 ** (n - 1)
            sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
            cD = c16.exact_poly(sdigD, wtC, ik, n)
            cF = c16.exact_poly(sdigF, wtF, ik, n)
            if c16.witness_exact(cD, cF) is None:
                ok += 1
        print(f"spot exact rechecks: {ok}/{len(samp)} genuinely without witness <= 0.387", flush=True)
        if ok != len(samp):
            bad += 1
    else:
        if len(exc) == 0 and len(bnd) == 0:
            print("rep", i, "fully certified at E=0.387 (no exceptions, no boundary)", flush=True)
        elif len(exc) == 0 and len(bnd) > 0:
            # boundary origins: verify each exactly at E
            okb = 0
            for s in bnd:
                sdigF = [(int(s) // 3 ** k) % 3 for k in range(n + 1)]
                sC = int(s) % 3 ** (n - 1)
                sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
                cD = c16.exact_poly(sdigD, wtC, ik, n)
                cF = c16.exact_poly(sdigF, wtF, ik, n)
                if c16.exact_fails(cD, cF, E_FR):
                    okb += 1
            print(f"rep {i}: {len(bnd)} boundary origins, {okb} confirmed at E exactly", flush=True)
            if okb != len(bnd):
                bad += 1
        else:
            bad += 1; print("UNEXPECTED exceptions in rep", i, len(exc), flush=True)
print("VALIDATION", "PASSED" if bad == 0 else f"FAILED ({bad})", flush=True)
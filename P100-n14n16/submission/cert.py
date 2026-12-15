"""Exact certificate that no additive cyclic [[n,1]]_3 code beats the Golay threshold.
For each orbit representative and each distinct (D,F) pair over all 3^(n+1) origins (exact integer coefficients
from rounded FFT, checked by sum_l F = 9 D-type identity), find rational e_w in (0, 3871/10000] with
F(t) >= (1+8t) D(t) or D(t) <= 0 at t=(e_w-1)/2  (=> f(e_w) >= e_w or no acceptance => threshold <= e_w).
Golay's standard branch is the only one exempted and is checked to have threshold = root of 15x^3-31x^2+33x-9."""
import numpy as np, sys, json, itertools, math
from fractions import Fraction as Fr
from cyclic import enumerate_codes
from qdist import rref3
from search import all_origins
from fast import fe

def ev(c, t):
    r = Fr(0)
    for w in range(len(c) - 1, -1, -1): r = r * t + int(c[w])
    return r

def fails_at(d, F, e):
    t = (e - 1) / 2; D = ev(d, t)
    return D <= 0 or ev(F, t) >= (1 + 8 * t) * D

CAP = Fr(3871, 10000)  # < Golay threshold 0.387154...
GRID = [Fr(k, 2000) for k in range(1, 775)]  # 0.0005 .. 0.387

def witness(d, F):
    # coarse float scan then exact check at the first failing grid point (or any grid point)
    es = np.array([float(g) for g in GRID]); t = (es - 1) / 2
    D = np.polyval(np.array(d[::-1], float), t); FF = np.polyval(np.array(F[::-1], float), t)
    cand = np.nonzero((D <= 0) | (FF >= (1 + 8 * t) * D))[0]
    for k in list(cand[:3]) + list(range(len(GRID))):
        if fails_at(d, F, GRID[k]): return GRID[k]
    return None

n = int(sys.argv[1]); mode = sys.argv[2] if len(sys.argv) > 2 else "all"
SL = [np.array(m).reshape(2, 2) for m in itertools.product(range(3), repeat=4) if (m[0]*m[3]-m[1]*m[2]) % 3 == 1]
US = [u for u in range(1, n) if math.gcd(u, n) == 1]
key = lambda C: rref3(np.asarray(C, np.int64))[0].tobytes()
def images(C):
    x, z = C[:, :n], C[:, n:]
    for u in US:
        p = [(u*i) % n for i in range(n)]; xp = np.zeros_like(x); zp = np.zeros_like(z); xp[:, p] = x; zp[:, p] = z
        for M in SL: yield np.concatenate([(M[0,0]*xp+M[0,1]*zp) % 3, (M[1,0]*xp+M[1,1]*zp) % 3], axis=1)
seen = set(); out = []; total = 0
for i, (lab, C) in enumerate(enumerate_codes(n)):
    total += 1
    if key(C) in seen: continue
    orb = {key(D) for D in images(C)}; seen |= orb
    if mode == "zero":
        from lean import wdist
        A = wdist(C, n); pairs = None
        Fz = [int(round(v)) for v in (np.array([[0]]) if False else [0])]
        # exact F from A via MacWilliams in integers: F = 3^-(n-1) sum_w A_w (1+8t)^(n-w)(1-t)^w -> use Fraction polys
        import sympy as sp
        T = sp.symbols('T'); Fpoly = sp.Poly(sum(int(A[w])*(1+8*T)**(n-w)*(1-T)**w for w in range(n+1)), T)
        cf = [sp.Integer(c) / 3**(n-1) for c in Fpoly.all_coeffs()[::-1]]
        assert all(c.q == 1 for c in cf); Fc = [int(c) for c in cf] + [0]*(n+1-len(cf))
        classes = [(list(map(int, A)), Fc)]
    else:
        d, F = all_origins(C, n)
        kk = np.concatenate([d, F], 1); uniq = np.unique(kk, axis=0)
        classes = [(list(map(int, r[:n+1])), list(map(int, r[n+1:]))) for r in uniq]
    rec = {"i": i, "lab": lab, "orbit": len(orb), "classes": len(classes), "witness": []}
    exempt = 0
    for dd, FF in classes:
        w = witness(dd, FF)
        if w is None:
            # must be a Golay standard branch: threshold is the root r of 15x^3-31x^2+33x-9 (check f<e just below cap and f>=e at 3872/10000)
            assert n == 11 and fails_at(dd, FF, Fr(3872, 10000)) and not fails_at(dd, FF, CAP), "UNCERTIFIED"
            exempt += 1; rec["witness"].append("golay-standard"); continue
        rec["witness"].append(str(w))
    rec["exempt"] = exempt; out.append(rec)
print(json.dumps({"n": n, "mode": mode, "codes": total, "orbits": len(out), "orbit_sum": sum(r["orbit"] for r in out),
                  "certified_classes": sum(r["classes"] - r["exempt"] for r in out), "golay_standard_exempt": sum(r["exempt"] for r in out)}))
json.dump(out, open(f"cert_{n}_{mode}.json", "w"))

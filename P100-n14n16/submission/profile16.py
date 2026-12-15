"""Phase timing for one cert16 rep (n=16), single process, idle machine."""
import numpy as np, time, math, itertools
import cert16 as c16
from search import basis_perp
from cyclic import enumerate_codes

n = 16
codes = list(enumerate_codes(n))
# pick rep index 2 (third orbit representative)
from qdist import rref3
SL = c16.SL; US = c16.US
def key(C): return rref3(np.asarray(C, np.int64))[0].tobytes()
def images(C):
    x, z = C[:, :n], C[:, n:]
    for u in US:
        p = [(u * i) % n for i in range(n)]
        xp = np.zeros_like(x); zp = np.zeros_like(z); xp[:, p] = x; zp[:, p] = z
        for M in SL:
            yield np.concatenate([(M[0, 0] * xp + M[0, 1] * zp) % 3,
                                  (M[1, 0] * xp + M[1, 1] * zp) % 3], axis=1)
seen = set(); reps = []
for i, (lab, C) in enumerate(codes):
    k = key(C)
    if k in seen: continue
    orb = {key(D) for D in images(C)}
    seen |= orb
    reps.append((i, lab, C.astype(np.int8), len(orb)))
print("reps", len(reps), flush=True)
i, lab, C, orb = reps[2]
print("profiling rep", i, "lab", lab, flush=True)

def tm(label, fn):
    t0 = time.perf_counter()
    r = fn()
    dt = time.perf_counter() - t0
    print(f"{label}: {dt:.1f} s", flush=True)
    return r

Cb, Pb = tm("basis_perp", lambda: basis_perp(C, n))
wtF, ik = tm("weights_chunked", lambda: c16.weights_chunked(Pb, n))
wtC = wtF[:3 ** (n - 1)]
def build_pow():
    P = np.empty(2 * n + 1)
    P[0] = 1.0
    for w in range(1, 2 * n + 1):
        P[w] = P[w - 1] * c16.T_F
    return P
POW = tm("POW build", build_pow)
cs = tm("POW[wtF] gather", lambda: POW[wtF])
ss = tm("zeros 3^17", lambda: np.zeros(3 ** (n + 1)))
t0 = time.perf_counter()
CF, SF = c16.cst(cs, ss, n + 1)
print(f"cst F-side (17 axes): {time.perf_counter() - t0:.1f} s", flush=True)
csC = tm("POW[wtC] gather", lambda: POW[wtC])
ssC = tm("zeros 3^15", lambda: np.zeros(3 ** (n - 1)))
t0 = time.perf_counter()
CD, SD = c16.cst(csC, ssC, n - 1)
print(f"cst D-side (15 axes): {time.perf_counter() - t0:.1f} s", flush=True)
Dv = tm("Dv broadcast", lambda: np.broadcast_to(CD, (3, 3, 3 ** (n - 1))).reshape(-1))
margin = tm("margin", lambda: CF - c16.ONE8T_F * Dv)
certified = tm("certified mask", lambda: (Dv <= 0) | (margin >= 0))
exc = tm("nonzero exc", lambda: np.nonzero(~certified)[0])
bnd = tm("nonzero bnd", lambda: np.nonzero((Dv > 0) & (np.abs(margin) <= c16.TOL))[0])
print("exc", len(exc), "bnd", len(bnd), flush=True)
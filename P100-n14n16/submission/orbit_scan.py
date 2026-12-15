"""Orbit-reduced zero-origin scan: codes equivalent under coordinate multipliers i->u*i (u in Z_n^*)
and global SL(2,3) (same symplectic map on every site) have identical zero-origin weight distributions."""
import numpy as np, sys, json, itertools, math, os, time
from cyclic import enumerate_codes
from qdist import rref3
from lean import wdist
from fast import fe
n = int(sys.argv[1]); ALL = len(sys.argv) > 2; fn = f"orb_{n}{'_all' if ALL else ''}.jsonl"
from search import best_origin
SL = [np.array(m).reshape(2, 2) for m in itertools.product(range(3), repeat=4)
      if (m[0] * m[3] - m[1] * m[2]) % 3 == 1]
assert len(SL) == 24
US = [u for u in range(1, n) if math.gcd(u, n) == 1]
def key(C): return rref3(np.asarray(C, dtype=np.int64))[0].tobytes()
def images(C):
    x, z = C[:, :n], C[:, n:]
    for u in US:
        perm = [(u * i) % n for i in range(n)]
        xp = np.zeros_like(x); zp = np.zeros_like(z); xp[:, perm] = x; zp[:, perm] = z
        for M in SL:
            yield np.concatenate([(M[0, 0] * xp + M[0, 1] * zp) % 3, (M[1, 0] * xp + M[1, 1] * zp) % 3], axis=1)
codes = [(l, C.astype(np.int8)) for l, C in enumerate_codes(n)]; keys = {key(C): i for i, (_, C) in enumerate(codes)}
seen = set(); reps = []
for i, (lab, C) in enumerate(codes):
    k = key(C)
    if k in seen: continue
    orb = {key(D) for D in images(C)}
    assert all(o in keys for o in orb), "image not cyclic?"
    seen |= orb; reps.append((i, lab, C, len(orb)))
print("codes", len(codes), "orbits", len(reps), "sum", sum(r[3] for r in reps), flush=True)
ES = np.linspace(1e-3, 0.999, 3000)
with open(fn, "w") as out:
    for i, lab, C, sz in reps:
        if ALL and sys.argv[2] == "lean":
            from lean_allorig import screen
            r = screen(C.astype(np.int64), n)
            out.write(json.dumps({"i": i, "lab": lab, "orbit": sz, "thr_all": float(r[0])}) + "\n"); out.flush(); continue
        if ALL:
            r = best_origin(C.astype(np.int64), n)
            out.write(json.dumps({"i": i, "lab": lab, "orbit": sz, "thr_all": float(r[0])}) + "\n"); out.flush(); continue
        A = wdist(C.astype(np.int64), n)
        f, D = fe(A, A, n, ES); ok = (f < ES) & (D > 0)
        th = 1.0 if ok.all() else (0.0 if np.argmin(ok) == 0 else float(ES[np.argmin(ok) - 1]))
        out.write(json.dumps({"i": i, "lab": lab, "orbit": sz, "thr0": th, "A": A.tolist()}) + "\n"); out.flush()
print("done", flush=True)

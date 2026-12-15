"""R2: independent check of the cyclic enumeration. Generate cyclic submodules as F3-spans of all
cyclic shifts of 1 or 2 random generator pairs (gx,gz); keep isotropic dim n-1 ones; every such code must
appear in enumerate_codes(n). Also check enumeration has no duplicates."""
import numpy as np, sys
from cyclic import enumerate_codes, isotropic
from qdist import rref3
n = int(sys.argv[1]); trials = int(sys.argv[2])
key = lambda C: rref3(C)[0].tobytes()
E = {}
for lab, C in enumerate_codes(n):
    k = key(C); assert k not in E, "duplicate"; E[k] = lab
print("enumerated", len(E))
rng = np.random.default_rng(0); found = set(); hits = 0
def shifts(g):
    return [np.concatenate([np.roll(g[:n], k), np.roll(g[n:], k)]) for k in range(n)]
for _ in range(trials):
    gens = [rng.integers(0, 3, 2 * n) for _ in range(rng.integers(1, 3))]
    # bias toward low-dim modules: multiply by random factors of X^n-1 via random polynomial products
    rows = [s for g in gens for s in shifts(g)]
    C = rref3(np.array(rows))[0]
    # shrink: intersect with its own complement repeatedly is overkill; instead use C^perp-closure test
    if C.shape[0] == n - 1 and isotropic(C, n):
        hits += 1; k = key(C); assert k in E, "missing code!"; found.add(k)
print("random isotropic dim n-1 cyclic codes hit:", hits, "distinct", len(found))

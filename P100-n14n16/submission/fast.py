"""Per-origin evaluation enumerating only C (3^(n-1) words).
D(t) = sum_{v in C} w^{[a,v]} t^{wt v};  F(t) = 3^-(n-1) sum_{u in a+C} (1+8t)^{n-wt u} (1-t)^{wt u}.
Returned as integer arrays: d[w] (coeff of t^w), M[w] = weight distribution of a+C."""
import numpy as np
from math import comb
from qdist import span, rref3

def dist(Cb, a, n, W=None):
    if W is None: W = span(Cb)
    wt = np.count_nonzero(W[:, :n] | W[:, n:], axis=1)
    if not np.any(a):
        A = np.bincount(wt, minlength=n + 1).astype(np.int64)
        return A, A.copy()
    ch = (W[:, n:].astype(np.int64) @ a[:n] - W[:, :n].astype(np.int64) @ a[n:]) % 3
    d = np.bincount(wt, weights=np.where(ch == 0, 1.0, -0.5), minlength=n + 1)
    U = (W + a.astype(np.int8)) % 3
    wu = np.count_nonzero(U[:, :n] | U[:, n:], axis=1)
    M = np.bincount(wu, minlength=n + 1)
    return np.rint(d).astype(np.int64), M.astype(np.int64)

def fe(d, M, n, e):
    e = np.asarray(e, float); t = (e - 1) / 2
    D = sum(d[w] * t ** w for w in range(n + 1))
    F = sum(M[w] * (1 + 8 * t) ** (n - w) * (1 - t) ** w for w in range(n + 1)) / 3 ** (n - 1)
    return 0.75 + F / (4 * D), D

if __name__ == "__main__":
    from qdist import golay, polys, fmap
    C, n = golay(); Cb = rref3(C)[0]
    rng = np.random.default_rng(0)
    for k in range(4):
        a = rng.integers(0, 3, 2 * n) if k else np.zeros(2 * n, dtype=np.int64)
        d, M = dist(Cb, a, n)
        d0, F0 = polys(C, a, n)
        es = np.array([0.1, 0.3, 0.38, 0.5])
        print(np.allclose(fe(d, M, n, es)[0], fmap(d0, F0, es)), (d == d0).all())

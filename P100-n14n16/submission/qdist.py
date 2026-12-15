"""Qutrit Strange-state distillation map for a stabilizer code C (isotropic, dim n-1) and origin a.

f(e) = 3/4 + F(t)/(4 D(t)),  t = (e-1)/2,
D = sum_{v in C} w^{[a,v]} t^{wt v},  F = sum_{v in C^perp} w^{[a,v]} t^{wt v}  (real integer polys).
"""
import numpy as np
from fractions import Fraction


def rref3(M):
    M = M.copy() % 3
    r, piv = 0, []
    for c in range(M.shape[1]):
        p = next((i for i in range(r, M.shape[0]) if M[i, c]), None)
        if p is None:
            continue
        M[[r, p]] = M[[p, r]]
        M[r] = (M[r] * M[r, c]) % 3  # inverse of 1 is 1, of 2 is 2
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % 3
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def symp_perp(C, n):
    """Basis of symplectic complement {v : [c,v]=0 for all c in C}."""
    # [c,v] = c_x.v_z - c_z.v_x  -> linear form row: (-c_z, c_x) dotted with v
    A = np.concatenate([(-C[:, n:]) % 3, C[:, :n]], axis=1) % 3
    R, piv = rref3(A)
    free = [j for j in range(2 * n) if j not in piv]
    B = []
    for f in free:
        v = np.zeros(2 * n, dtype=np.int64)
        v[f] = 1
        for i, p in enumerate(piv):
            v[p] = (-R[i, f]) % 3
        B.append(v)
    return np.array(B, dtype=np.int64)


def span(B):
    W = np.zeros((1, B.shape[1]), dtype=np.int8)
    for row in B.astype(np.int8):
        W = np.concatenate([W, (W + row) % 3, (W + 2 * row) % 3])
    return W


def signed_enum(B, a, n):
    """Integer coefficients c_w = N_{w,0} - N_{w,1} over span(B) with character [a,v]."""
    W = span(B)
    wt = np.count_nonzero(W[:, :n] | W[:, n:], axis=1)
    ch = (W[:, n:].astype(np.int64) @ a[:n] - W[:, :n].astype(np.int64) @ a[n:]) % 3
    c = np.zeros(n + 1, dtype=np.int64)
    np.add.at(c, wt, np.where(ch == 0, 1, np.where(ch == 1, -1, 0)))
    # ch==2 count equals ch==1 count (v -> -v); we used -N1 once => c = N0 - N1.
    return c


def polys(C, a, n):
    C = rref3(np.asarray(C, dtype=np.int64))[0]
    assert C.shape[0] == n - 1, C.shape
    P = symp_perp(C, n)
    assert P.shape[0] == n + 1
    a = np.asarray(a, dtype=np.int64) % 3
    return signed_enum(C, a, n), signed_enum(P, a, n)


def fmap(d, F, e):
    t = (np.asarray(e, dtype=float) - 1) / 2
    D = np.polyval(d[::-1], t)
    FF = np.polyval(F[::-1], t)
    return 0.75 + FF / (4 * D)


def threshold(d, F, grid=4000):
    """First e in (0,1) where f(e) >= e, float, by grid + bisection. Returns (thr, f(0))."""
    es = np.linspace(1e-6, 1 - 1e-9, grid)
    g = fmap(d, F, es) - es
    bad = np.nonzero(g >= 0)[0]
    if len(bad) == 0:
        return 1.0
    i = bad[0]
    if i == 0:
        return 0.0
    lo, hi = es[i - 1], es[i]
    for _ in range(60):
        m = (lo + hi) / 2
        if fmap(d, F, m) - m < 0:
            lo = m
        else:
            hi = m
    return lo


def golay():
    g = [1, 0, 1, 2, 2, 2, 1]
    H = np.array([[0] * i + g + [0] * (4 - i) for i in range(5)])
    Z = np.zeros_like(H)
    return np.block([[H, Z], [Z, H]]), 11


if __name__ == "__main__":
    C, n = golay()
    d, F = polys(C, np.zeros(2 * n, dtype=int), n)
    print("D", d, "\nF", F)
    thr = threshold(d, F)
    print("threshold", thr)
    assert abs(thr - 0.387154346471795) < 1e-9
    a = np.zeros(2 * n, dtype=int); a[0] = 1
    d1, F1 = polys(C, a, n)
    print("origin X1 threshold", threshold(d1, F1))

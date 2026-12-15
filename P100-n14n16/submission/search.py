"""All-origin evaluation of a code via FFT over the coordinates of C^perp, plus code generators."""
import numpy as np
from qdist import rref3, symp_perp, span

ES = np.linspace(1e-4, 0.999, 1999)
TS = (ES - 1) / 2
POW = None


def basis_perp(C, n):
    """Return (Cb, Pb) where Pb = [Cb; two logical rows] spans C^perp."""
    Cb = rref3(np.asarray(C, dtype=np.int64) % 3)[0]
    if Cb.shape[0] != n - 1:
        return None
    P = symp_perp(Cb, n)
    if P.shape[0] != n + 1:
        return None
    rows = list(Cb)
    for v in P:
        R = rref3(np.array(rows + [v]))[0]
        if R.shape[0] > len(rows):
            rows.append(v)
    return Cb, np.array(rows, dtype=np.int64)


def shell_fft(B, n, m):
    """For span of first m rows of B: array T[s, w] = sum_r cos(2pi s.r/3) [wt(rB)=w], s over F3^m."""
    W = span(B[:m])  # order: row k is most significant? span builds blocks -> last row outermost
    wt = np.count_nonzero(W[:, :n] | W[:, n:], axis=1)
    ind = np.zeros((3 ** m, n + 1))
    ind[np.arange(3 ** m), wt] = 1.0
    out = np.fft.fftn(ind.reshape((3,) * m + (n + 1,)), axes=tuple(range(m))).real
    return np.rint(out.reshape(3 ** m, n + 1)).astype(np.int64)


def all_origins(C, n):
    """Return list of (d, F) integer coefficient arrays for all 3^(n+1) characters on C^perp."""
    bp = basis_perp(C, n)
    if bp is None:
        return None
    Cb, Pb = bp
    TF = shell_fft(Pb, n, n + 1)  # index layout: (3,)*(n+1), axis0 <-> last row (outermost)
    TD = shell_fft(Pb, n, n - 1)
    # span(): W built as [W, W+row, W+2row] concatenated -> row j's digit is axis 0 for the last row.
    # reshape((3,)*m) puts the LAST added row on axis 0. character s index likewise (same axes).
    # F index s over all n+1 axes; D for s uses axes of the first n-1 rows = trailing n-1 axes.
    TFr = TF.reshape((3, 3, 3 ** (n - 1), n + 1))
    d = np.broadcast_to(TD[None, None], TFr.shape).reshape(-1, n + 1)
    return d, TF


def thresholds(d, F):
    """Vectorized first-crossing threshold on grid ES (float). d, F: (k, n+1)."""
    V = np.vander(TS, d.shape[1], increasing=True)  # (g, n+1)
    Dv = d @ V.T
    Fv = F @ V.T
    g = Fv - (1 + 8 * TS) * Dv  # <0 means f<e (if D>0)
    ok = (g < 0) & (Dv > 0)
    # threshold = ES index of first not ok
    first_bad = np.where(ok.all(axis=1), len(ES), np.argmin(ok, axis=1))
    thr = np.where(first_bad == 0, 0.0, ES[np.minimum(first_bad, len(ES) - 1) - 0])
    thr = np.where(first_bad == len(ES), 1.0, ES[np.maximum(first_bad - 1, 0)])
    thr = np.where(first_bad == 0, 0.0, thr)
    return thr


def best_origin(C, n):
    r = all_origins(C, n)
    if r is None:
        return None
    d, F = r
    key = np.concatenate([d, F], axis=1)
    h = key @ np.random.default_rng(0).integers(1, 2**40, key.shape[1])
    _, idx = np.unique(h, return_index=True)
    uniq = key[idx]
    thr = thresholds(uniq[:, : n + 1], uniq[:, n + 1:])
    i = np.argmax(thr)
    return thr[i], uniq[i, : n + 1], uniq[i, n + 1:], idx[i]


def graph_code(G, gamma):
    """C = {(x, xG) : x.gamma = 0}; G symmetric n x n (diag ignored? keep 0), gamma in F3^n."""
    n = len(gamma)
    gamma = np.asarray(gamma) % 3
    # basis of gamma^perp
    R, piv = rref3(gamma[None, :])
    p = piv[0]
    X = []
    for j in range(n):
        if j == p:
            continue
        x = np.zeros(n, dtype=np.int64)
        x[j] = 1
        x[p] = (-gamma[j] * gamma[p]) % 3  # gamma[p]^{-1} = gamma[p] in F3
        X.append(x)
    X = np.array(X)
    return np.concatenate([X, X @ G % 3], axis=1) % 3


if __name__ == "__main__":
    from qdist import golay
    C, n = golay()
    print(best_origin(C, n)[0])

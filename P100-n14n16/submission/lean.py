"""Constant-memory zero-origin weight distribution of span(Cb): low part (<=8 rows) materialised, rest iterated."""
import numpy as np, itertools
from qdist import span
def wdist(Cb, n, low=8):
    m = Cb.shape[0]; lo = Cb[max(0, m - low):]; hi = Cb[:max(0, m - low)]
    L = span(lo).astype(np.int8)
    A = np.zeros(n + 1, dtype=np.int64)
    for c in itertools.product(range(3), repeat=hi.shape[0]):
        o = (np.array(c, dtype=np.int64) @ hi % 3).astype(np.int8) if hi.shape[0] else np.zeros(2 * n, np.int8)
        W = (L + o) % 3
        A += np.bincount(np.count_nonzero(W[:, :n] | W[:, n:], axis=1), minlength=n + 1)
    return A
if __name__ == "__main__":
    from qdist import golay, rref3
    from fast import dist
    C, n = golay(); Cb = rref3(C)[0]
    assert (wdist(Cb, n) == dist(Cb, np.zeros(2*n, dtype=np.int64), n)[0]).all(); print("ok")

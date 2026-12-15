"""Memory-lean all-origin screen: for grid e_k (increasing), FFT t_k^{wt} over C^perp coords (n+1 axes) and over C (n-1 axes);
an origin s survives while F_s(t) < (1+8t) D_s(t) and D_s>0. Returns largest grid e reached by any origin."""
import numpy as np
from search import basis_perp
from qdist import span
def screen(C, n, EG=np.linspace(0.01, 0.42, 42)):
    Cb, Pb = basis_perp(C, n)
    WP = span(Pb); wP = np.count_nonzero(WP[:, :n] | WP[:, n:], axis=1).astype(np.int8); del WP
    WC = span(Pb[: n - 1]); wC = np.count_nonzero(WC[:, :n] | WC[:, n:], axis=1).astype(np.int8); del WC
    alive = np.ones(3 ** (n + 1), dtype=bool); reached = 0.0
    for e in EG:
        t = (e - 1) / 2
        F = np.fft.fftn((t ** wP.astype(float)).reshape((3,) * (n + 1))).real.reshape(-1)
        D = np.fft.fftn((t ** wC.astype(float)).reshape((3,) * (n - 1))).real.reshape(-1)
        D = np.broadcast_to(D[None, :], (9, 3 ** (n - 1))).reshape(-1)
        alive &= (D > 1e-12 * np.abs(D).max()) & (F < (1 + 8 * t) * D)
        del F, D
        if not alive.any(): break
        reached = e
    return reached, int(alive.sum())
if __name__ == "__main__":
    from qdist import golay
    C, n = golay(); print(screen(C, n))  # expect reached 0.38 (grid), few alive

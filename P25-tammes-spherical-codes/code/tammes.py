"""Tammes spherical codes: minimize c(P) = max_{i<j} cos(angle between unit vectors P_i, P_j).

Smaller c == larger minimal angle == better spread.  This is a min-max problem; the non-smooth
max is smoothed with a log-sum-exp and driven by continuation:

    F_b(P) = (1/b) * log sum_{i<j} exp(b * cos_ij)   ->  max_ij cos_ij   as b -> inf.

The sphere constraint |P_i| = 1 is enforced with a quadratic penalty + L-BFGS-B + renormalisation,
the same pattern used in the Thomson core (pc27/opt/thomson.py).  The log-sum-exp gradient is
tangential to the sphere for unit vectors, so the constraint is nearly inactive and the optimiser
converges cleanly.

Gradient (unit vectors U_i = P_i/|P_i|, cos_ij = <U_i,U_j>, w_ij = softmax weights over pairs):
    dF/dU_i = sum_{j!=i} w_ij (U_j - cos_ij U_i)          (tangential)
    dF/dP_i = (dF/dU_i) / |P_i|                            (chain rule through U = P/|P|)
"""
import numpy as np
from scipy.optimize import minimize


# ------------------------------------------------------------------ objective
def _prep(P):
    P = np.asarray(P, dtype=np.float64)
    nrm = np.linalg.norm(P, axis=1, keepdims=True)
    U = P / nrm
    return P, U, nrm.ravel()


def softmax_obj(P, beta, need_grad=True):
    """F_b(P) and ambient gradient (n,3).  P is ambient (n,3); cosines use the normalised directions."""
    P, U, nrm = _prep(P)
    n = P.shape[0]
    Gm = U @ U.T                       # Gram: Gm[i,j] = cos_ij
    iu = np.triu_indices(n, 1)
    cos = Gm[iu]
    M = cos.max()
    z = beta * (cos - M)
    e = np.exp(z)
    S = e.sum()
    F = M + np.log(S) / beta
    if not need_grad:
        return F, None
    w = e / S                          # softmax weights over the pairs (i<j)
    W = np.zeros((n, n))
    W[iu] = w
    W += W.T                           # symmetric pair-weight matrix
    # tangential grad: Gt_i = sum_j W_ij U_j - U_i * sum_j W_ij cos_ij
    Gt = (W @ U) - U * (W * Gm).sum(axis=1)[:, None]
    G = Gt / nrm[:, None]              # ambient gradient (Gt is tangential)
    return F, G


def max_cos(P):
    """Float max pairwise cosine of the configuration (evaluation metric)."""
    _, U, _ = _prep(P)
    Gm = U @ U.T
    np.fill_diagonal(Gm, -np.inf)
    return float(Gm.max())


def min_angle_deg(P):
    return float(np.degrees(np.arccos(np.clip(max_cos(P), -1.0, 1.0))))


# ------------------------------------------------------------------ minimiser
def _pen_fun(x, beta, lam, need_grad):
    P = x.reshape(-1, 3)
    F, G = softmax_obj(P, beta, need_grad)
    nrm2 = np.sum(P * P, axis=1)
    pen = lam * np.sum((nrm2 - 1.0) ** 2)
    if not need_grad:
        return F + pen, None
    GP = G + 4.0 * lam * (nrm2 - 1.0)[:, None] * P
    return F + pen, GP.ravel()


def _pen_minimise(P, beta, lam=1e3, maxiter=1500, n_outer=6, dev_tol=1e-8):
    """One beta level: inner penalty continuation + L-BFGS-B.  Returns (P, F)."""
    cur_lam = lam
    bestF = np.inf
    bestP = P.copy()
    for _ in range(n_outer):
        res = minimize(_pen_fun, P.ravel(), args=(beta, cur_lam, True), jac=True,
                       method='L-BFGS-B',
                       options={'maxiter': maxiter, 'ftol': 1e-18, 'gtol': 1e-14, 'maxcor': 25})
        P = res.x.reshape(-1, 3)
        dev = np.max(np.abs(np.linalg.norm(P, axis=1) - 1.0))
        P /= np.linalg.norm(P, axis=1, keepdims=True)
        F = softmax_obj(P, beta, need_grad=False)[0]
        if F < bestF:
            bestF, bestP = F, P.copy()
        if dev < dev_tol:
            break
        cur_lam *= 30.0
    return bestP, bestF


def minimise(P0, betas=(20.0, 80.0, 300.0, 1200.0, 5000.0), lam=1e3, maxiter=1500):
    """Full beta-continuation.  Returns (P, max_cos) with P renormalised to the unit sphere."""
    P = np.asarray(P0, dtype=np.float64).copy()
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    best = np.inf
    bestP = P.copy()
    for beta in betas:
        P, _ = _pen_minimise(P, beta, lam=lam, maxiter=maxiter)
        mc = max_cos(P)
        if mc < best:
            best, bestP = mc, P.copy()
    return bestP, best


# ------------------------------------------------------------------ initialisers
def random_on_sphere(n, rng):
    v = rng.normal(size=(n, 3))
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def spiral(n):
    i = np.arange(n) + 0.5
    phi = np.arccos(1.0 - 2.0 * i / n)
    th = np.pi * (1 + 5 ** 0.5) * i
    P = np.stack([np.sin(phi) * np.cos(th), np.sin(phi) * np.sin(th), np.cos(phi)], axis=1)
    return P / np.linalg.norm(P, axis=1, keepdims=True)


def multistart(n, n_starts, seed=0, betas=None, use_spiral=True):
    """Run minimise() from random + spiral starts; return the best (P, max_cos)."""
    rng = np.random.default_rng(seed)
    if betas is None:
        betas = (20.0, 80.0, 300.0, 1200.0, 5000.0)
    best = np.inf
    bestP = None
    starts = []
    if use_spiral:
        starts.append(spiral(n))
    for _ in range(n_starts):
        starts.append(random_on_sphere(n, rng))
    for k, P0 in enumerate(starts):
        P, mc = minimise(P0, betas=betas)
        if mc < best:
            best, bestP = mc, P.copy()
    return bestP, best


if __name__ == "__main__":
    import math
    # validation against known small-N Tammes optima (max pairwise cosine at the optimum)
    checks = {
        4: -1.0 / 3.0,                       # regular tetrahedron, min angle 109.47 deg
        6: 0.0,                             # regular octahedron, min angle 90 deg
        12: 1.0 / math.sqrt(5.0),          # regular icosahedron, min angle ~63.4349 deg
    }
    rng = np.random.default_rng(1)
    for n, expect in sorted(checks.items()):
        P, mc = multistart(n, n_starts=25, seed=7)
        print(f"N={n:3d}  got max_cos={mc:.10f}  expected={expect:.10f}  "
              f"{'OK' if abs(mc - expect) < 1e-6 else 'MISS'}  min_angle={min_angle_deg(P):.6f} deg")
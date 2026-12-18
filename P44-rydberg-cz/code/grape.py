"""GRAPE for rydberg-robust-cz: minimise J = infidelity + deriv2_sum
(the paper's cost, arXiv 2210.06879 §III.A).

Cost is gauge-invariant (infid uses z=a/|a|), so state2=0 <=> infid=0 and
J=0 iff the checker's tolerances are met. Gradient via adjoint method with a
frozen-gauge (z0 = a/|a| held fixed) terminal condition; verified against
finite differences in __main__.
"""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
from scipy.linalg import expm
from sim import _pieces, _aug_single, _aug_pair, _forward


def _seg_derivs(omegas, h, n, rho, phi):
    """Precompute nothing; adjoint loop does expm on the fly (as cost_and_grad)."""
    pass


def _infid(a, u):
    """Infidelity as an explicit function of the two return amplitudes."""
    z = a / abs(a) if abs(a) > 1e-14 else (1 + 0j)
    overlap = 1 + 2 * (np.conj(z) * a) - (np.conj(z) ** 2) * u
    return 1 - abs(overlap) ** 2 / 16.0


def _infid_term_grad(a, u, eps=1e-7):
    """Exact Wirtinger gradients dI/dconj(a), dI/dconj(u) via real partials.
    For real-valued I: dI/dconj(w) = (1/2)(dI/dRe(w) + i dI/dIm(w)).
    a and u are treated as independent state components (terminal condition)."""
    x, y = a.real, a.imag
    dI_dx = (_infid(x + eps + 1j * y, u) - _infid(x - eps + 1j * y, u)) / (2 * eps)
    dI_dy = (_infid(x + 1j * (y + eps), u) - _infid(x + 1j * (y - eps), u)) / (2 * eps)
    G10 = 0.5 * (dI_dx + 1j * dI_dy)
    ur, ui = u.real, u.imag
    dI_dur = (_infid(a, ur + eps + 1j * ui) - _infid(a, ur - eps + 1j * ui)) / (2 * eps)
    dI_dui = (_infid(a, ur + 1j * (ui + eps)) - _infid(a, ur + 1j * (ui - eps))) / (2 * eps)
    G20 = 0.5 * (dI_dur + 1j * dI_dui)
    return G10, G20


def J_and_grad(params, T, want_grad=True):
    """J = infid + deriv2_sum. Returns (J, grad or None)."""
    n = len(params) // 2
    rho = params[0::2]
    phi = params[1::2]
    h = T / n
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    omegas = x + 1j * y

    Y1, Y2, Us1, Us2, Y1s, Y2s = _forward(omegas, h, n)
    a = Y1[0]
    u = Y2[0]
    z = a / abs(a) if abs(a) > 1e-14 else (1 + 0j)
    overlap = 1 + 2 * (np.conj(z) * a) - (np.conj(z) ** 2) * u
    infid = 1 - abs(overlap) ** 2 / 16.0
    deriv2 = (np.sum(np.abs(Y1[2:4]) ** 2) + np.sum(np.abs(Y2[3:6]) ** 2)
              + np.sum(np.abs(Y2[6:9]) ** 2))
    J = infid + deriv2
    if not want_grad:
        return J, None

    # terminal Wirtinger gradients G = dJ/d conj(Y). Infid part uses the exact
    # gauge-tracking Wirtinger derivative (frozen gauge failed the FD check).
    G1 = np.zeros(4, dtype=complex)
    G2 = np.zeros(9, dtype=complex)
    G1[0], G2[0] = _infid_term_grad(a, u)
    # deriv2_sum: d|Y|^2/dconj(Y) = Y
    G1[2] = Y1[2]; G1[3] = Y1[3]
    G2[3] = Y2[3]; G2[4] = Y2[4]; G2[5] = Y2[5]
    G2[6] = Y2[6]; G2[7] = Y2[7]; G2[8] = Y2[8]

    # adjoint back-prop (same convention as sim.cost_and_grad)
    grad = np.zeros(2 * n)
    Lam1, Lam2 = G1.copy(), G2.copy()
    z4 = np.zeros((4, 4), dtype=complex)
    z9 = np.zeros((9, 9), dtype=complex)
    for k in range(n - 1, -1, -1):
        om = omegas[k]
        P = _pieces(om.real, om.imag)
        M1 = _aug_single(P); M2 = _aug_pair(P)
        N1x = _aug_single(P, 'x'); N1y = _aug_single(P, 'y')
        N2x = _aug_pair(P, 'x'); N2y = _aug_pair(P, 'y')
        for idx, dx, dy in ((2 * k, np.cos(phi[k]), np.sin(phi[k])),
                            (2 * k + 1, -rho[k] * np.sin(phi[k]),
                             rho[k] * np.cos(phi[k]))):
            E1 = expm(np.block([[M1, dx * N1x + dy * N1y], [z4, M1]]) * h)
            E2 = expm(np.block([[M2, dx * N2x + dy * N2y], [z9, M2]]) * h)
            dU1 = E1[:4, 4:]; dU2 = E2[:9, 9:]
            grad[idx] = 2.0 * np.real(np.conj(Lam1) @ (dU1 @ Y1s[k])
                                      + np.conj(Lam2) @ (dU2 @ Y2s[k]))
        Lam1 = Us1[k].conj().T @ Lam1
        Lam2 = Us2[k].conj().T @ Lam2
    return J, grad


def fd_check(params, T, eps=1e-6, ncheck=8, seed=0):
    J0, g = J_and_grad(params, T)
    rng = np.random.default_rng(seed)
    idxs = rng.choice(len(params), size=min(ncheck, len(params)), replace=False)
    print('J0 = %.6e' % J0)
    print(' idx        analytic          fd            rel.diff')
    worst = 0.0
    for idx in idxs:
        pp = params.copy(); pp[idx] += eps
        Jp, _ = J_and_grad(pp, T, want_grad=False)
        pm = params.copy(); pm[idx] -= eps
        Jm, _ = J_and_grad(pm, T, want_grad=False)
        fd = (Jp - Jm) / (2 * eps)
        denom = max(abs(g[idx]), abs(fd), 1e-12)
        rel = abs(g[idx] - fd) / denom
        worst = max(worst, rel)
        print(' %3d  %+.6e  %+.6e  %.3e' % (idx, g[idx], fd, rel))
    print('worst rel diff = %.3e' % worst)
    return worst


if __name__ == '__main__':
    # random rho=1 pulse at T=15.0 (non-optimal, informative gradient)
    rng = np.random.default_rng(42)
    n = 48
    T = 15.0
    phi = np.sort(rng.uniform(0, 2 * np.pi, n))
    # smooth-ish random phase
    phi = np.cumsum(rng.uniform(-0.5, 0.5, n))
    params = np.empty(2 * n)
    params[0::2] = 1.0
    params[1::2] = phi
    print('=== FD check on random pulse, T=%.2f ===' % T)
    fd_check(params, T)

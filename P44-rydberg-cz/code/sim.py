"""Exact piecewise-constant simulator + adjoint GRAPE gradients for the
rydberg-robust-cz problem (Physics Commons Problem 44).

State layout (matches the official interval_solver):
  single block Y1 = (psi10, psir0, Dp, Dq)          dim 4
  pair   block Y2 = (u, v, w, D1u,D1v,D1w, D2u,D2v,D2w)  dim 9
where u=|11>, v=|r1>, w=|1r>; D1 = d/de1, D2 = d/de2 at e=0.

Per segment with control omega = x+iy (|omega| <= 1):
  A  = -i H(omega)            (state generator)
  B1 = -i dH/de1, B2 = -i dH/de2
  dY/dt = [[A,0],[B,A]] Y     (augmented, exact via scipy expm)

Targets: single -> (z0, 0), pair -> (-z0^2, 0, 0) with z0 a fixed gauge
phase (z0 = a/|a| at the reference solution); derivatives -> 0.
"""
import numpy as np
from scipy.linalg import expm

# ---------- generator pieces ----------

def _pieces(x, y):
    """A = -i H pieces (state generator) and B = -i dH/de (derivative forcing),
    plus their derivatives wrt x = Re(omega), y = Im(omega)."""
    c = 0.5 * (x + 1j * y)          # omega/2
    cc = np.conj(c)
    A1 = np.array([[0, -1j * c], [-1j * cc, 0]], dtype=complex)
    B1 = A1.copy()                  # dH/de1 == H at e=0 in this block
    A2 = np.array([[0, -1j * c, -1j * c],
                   [-1j * cc, 0, 0],
                   [-1j * cc, 0, 0]], dtype=complex)
    dH1 = np.array([[0, c, 0], [cc, 0, 0], [0, 0, 0]], dtype=complex)
    dH2 = np.array([[0, 0, c], [0, 0, 0], [cc, 0, 0]], dtype=complex)
    B21 = -1j * dH1
    B22 = -1j * dH2
    # derivatives wrt x (dc/dx = 1/2, dcc/dx = 1/2) and y (dc/dy = i/2, dcc/dy = -i/2)
    dA1x = -1j * np.array([[0, 0.5], [0.5, 0]], dtype=complex)
    dA1y = -1j * np.array([[0, 0.5j], [-0.5j, 0]], dtype=complex)
    dA2x = -1j * np.array([[0, 0.5, 0.5], [0.5, 0, 0], [0.5, 0, 0]], dtype=complex)
    dA2y = -1j * np.array([[0, 0.5j, 0.5j], [-0.5j, 0, 0], [-0.5j, 0, 0]], dtype=complex)
    dB21x = -1j * np.array([[0, 0.5, 0], [0.5, 0, 0], [0, 0, 0]], dtype=complex)
    dB21y = -1j * np.array([[0, 0.5j, 0], [-0.5j, 0, 0], [0, 0, 0]], dtype=complex)
    dB22x = -1j * np.array([[0, 0, 0.5], [0, 0, 0], [0.5, 0, 0]], dtype=complex)
    dB22y = -1j * np.array([[0, 0, 0.5j], [0, 0, 0], [-0.5j, 0, 0]], dtype=complex)
    return dict(A1=A1, B1=B1, A2=A2, B21=B21, B22=B22,
                A1x=dA1x, A1y=dA1y, B1x=dA1x, B1y=dA1y,
                A2x=dA2x, A2y=dA2y, B21x=dB21x, B21y=dB21y,
                B22x=dB22x, B22y=dB22y)


def _aug_single(P, which=None):
    z2 = np.zeros((2, 2), dtype=complex)
    if which is None:
        return np.block([[P['A1'], z2], [P['B1'], P['A1']]])
    return np.block([[P['A1' + which], z2], [P['B1' + which], P['A1' + which]]])


def _aug_pair(P, which=None):
    z3 = np.zeros((3, 3), dtype=complex)
    if which is None:
        return np.block([[P['A2'], z3, z3], [P['B21'], P['A2'], z3],
                          [P['B22'], z3, P['A2']]])
    return np.block([
        [P['A2' + which], z3, z3],
        [P['B21' + which], P['A2' + which], z3],
        [P['B22' + which], z3, P['A2' + which]]])


# ---------- propagation ----------

def propagate(segs, want_traj=False):
    """segs: list of (h, omega complex). Returns (Y1, Y2[, Us, Ystarts])."""
    Y1 = np.array([1, 0, 0, 0], dtype=complex)
    Y2 = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
    Us, Ys = [], []
    for h, om in segs:
        P = _pieces(om.real, om.imag)
        U1 = expm(_aug_single(P) * h)
        U2 = expm(_aug_pair(P) * h)
        if want_traj:
            Us.append((U1, U2)); Ys.append((Y1.copy(), Y2.copy()))
        Y1 = U1 @ Y1
        Y2 = U2 @ Y2
    if want_traj:
        return Y1, Y2, Us, Ys
    return Y1, Y2


def metrics(Y1, Y2):
    a, q = Y1[0], Y1[1]
    u, v, w = Y2[0], Y2[1], Y2[2]
    z = a / abs(a) if abs(a) > 1e-14 else 1.0 + 0j
    state_error2 = max(abs(q) ** 2 + abs(a - z) ** 2,
                       abs(v) ** 2 + abs(w) ** 2 + abs(u - (-z * z)) ** 2)
    deriv_norm2 = max(np.sum(np.abs(Y1[2:4]) ** 2),
                      np.sum(np.abs(Y2[3:6]) ** 2),
                      np.sum(np.abs(Y2[6:9]) ** 2))
    # infidelity to the ideal CZ subspace: target (z|10>, -z^2|11>)
    overlap = 1 + 2 * (np.conj(z) * a) - (np.conj(z) ** 2) * u
    infidelity = 1 - abs(overlap) ** 2 / 16.0
    return dict(state_error2=float(state_error2),
                deriv_norm2=float(deriv_norm2),
                infidelity=float(infidelity), z=z, a=a, u=u)


# ---------- penalty cost + adjoint gradient (legacy, still useful) ----------

def cost_and_grad(params, T, lam_D=1.0, w_u=1.0, w_amp=0.0, z_fix=None):
    n = len(params) // 2
    rho = params[0::2]
    phi = params[1::2]
    h = T / n
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    omegas = x + 1j * y

    Y1, Y2, Us1, Us2, Y1s, Y2s = _forward(omegas, h, n)
    m = metrics(Y1, Y2)
    a = Y1[0]
    z = z_fix if z_fix is not None else (a / abs(a) if abs(a) > 1e-14 else 1 + 0j)
    J = abs(Y1[1]) ** 2 + abs(Y2[1]) ** 2 + abs(Y2[2]) ** 2 \
        + w_u * abs(Y2[0] + z * z) ** 2
    J += lam_D * (np.sum(np.abs(Y1[2:4]) ** 2) + np.sum(np.abs(Y2[3:6]) ** 2)
                  + np.sum(np.abs(Y2[6:9]) ** 2))
    if w_amp:
        J += w_amp * np.sum(rho ** 2)

    # terminal gradients (Wirtinger: G = dJ/d conj(Y))
    G1 = np.zeros(4, dtype=complex)
    G2 = np.zeros(9, dtype=complex)
    G1[1] = Y1[1]                                   # |q|^2
    G2[1] = Y2[1]
    G2[2] = Y2[2]
    G2[0] = w_u * (Y2[0] + z * z)                  # w_u |u+z^2|^2
    d = lam_D
    G1[2] = d * Y1[2]; G1[3] = d * Y1[3]
    G2[3] = d * Y2[3]; G2[4] = d * Y2[4]; G2[5] = d * Y2[5]
    G2[6] = d * Y2[6]; G2[7] = d * Y2[7]; G2[8] = d * Y2[8]
    if w_amp:
        pass  # handled below via rho gradient

    grad = np.zeros(2 * n)
    Lam1, Lam2 = G1.copy(), G2.copy()
    z4 = np.zeros((4, 4), dtype=complex)
    z9 = np.zeros((9, 9), dtype=complex)
    for k in range(n - 1, -1, -1):
        om = omegas[k]
        P = _pieces(om.real, om.imag)
        M1 = _aug_single(P)
        M2 = _aug_pair(P)
        N1x = _aug_single(P, 'x'); N1y = _aug_single(P, 'y')
        N2x = _aug_pair(P, 'x'); N2y = _aug_pair(P, 'y')
        for idx, dx, dy in ((2 * k, np.cos(phi[k]), np.sin(phi[k])),
                            (2 * k + 1, -rho[k] * np.sin(phi[k]), rho[k] * np.cos(phi[k]))):
            E1 = expm(np.block([[M1, dx * N1x + dy * N1y], [z4, M1]]) * h)
            E2 = expm(np.block([[M2, dx * N2x + dy * N2y], [z9, M2]]) * h)
            dU1 = E1[:4, 4:]
            dU2 = E2[:9, 9:]
            grad[idx] = 2.0 * np.real(np.conj(Lam1) @ (dU1 @ Y1s[k])
                                      + np.conj(Lam2) @ (dU2 @ Y2s[k]))
        if w_amp:
            grad[2 * k] += 2 * w_amp * rho[k]
        Lam1 = Us1[k].conj().T @ Lam1
        Lam2 = Us2[k].conj().T @ Lam2
    return J, grad


def _forward(omegas, h, n):
    Y1 = np.array([1, 0, 0, 0], dtype=complex)
    Y2 = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0], dtype=complex)
    Us1, Us2, Y1s, Y2s = [], [], [], []
    for om in omegas:
        P = _pieces(om.real, om.imag)
        U1 = expm(_aug_single(P) * h)
        U2 = expm(_aug_pair(P) * h)
        Us1.append(U1); Us2.append(U2)
        Y1s.append(Y1.copy()); Y2s.append(Y2.copy())
        Y1 = U1 @ Y1
        Y2 = U2 @ Y2
    return Y1, Y2, Us1, Us2, Y1s, Y2s


def feasible(Y1, Y2, tol_state2=1e-12, tol_deriv2=1e-18, tol_inf=1e-12):
    m = metrics(Y1, Y2)
    return (m['state_error2'] <= tol_state2 and m['deriv_norm2'] <= tol_deriv2
            and m['infidelity'] <= tol_inf), m


# ---------- least-squares residuals + analytic Jacobian ----------
# 13 complex residuals (26 real rows):
#   single block (Y1): q, a-z0, Dp, Dq                      (residuals 0-3)
#   pair block   (Y2): v, w, u+z0^2, D1u,v,w, D2u,v,w      (residuals 4-12)
_SING_SRC = [1, 0, 2, 3]
_PAIR_SRC = [1, 2, 0, 3, 4, 5, 6, 7, 8]
_NRES = 13


def residual_vector(Y1, Y2, z0):
    z2 = z0 * z0
    return np.array([Y1[1], Y1[0] - z0, Y1[2], Y1[3],
                     Y2[1], Y2[2], Y2[0] + z2,
                     Y2[3], Y2[4], Y2[5],
                     Y2[6], Y2[7], Y2[8]], dtype=complex)


def residual_jacobian(params, T, z0):
    """Return (r (26,), Jm (26, 2n)); params interleaved [rho, phi]."""
    n = len(params) // 2
    rho = params[0::2]
    phi = params[1::2]
    h = T / n
    x = rho * np.cos(phi)
    y = rho * np.sin(phi)
    omegas = x + 1j * y

    Y1, Y2, U1s, U2s, Y1s, Y2s = _forward(omegas, h, n)
    Ps = [_pieces(om.real, om.imag) for om in omegas]

    rc = residual_vector(Y1, Y2, z0)
    r = np.empty(2 * _NRES)
    r[0::2] = rc.real
    r[1::2] = rc.imag

    # adjoint rows at step k+1 (complexified gradient convention)
    G1 = np.zeros((4, 4), dtype=complex)
    G2 = np.zeros((9, 9), dtype=complex)
    for i, s in enumerate(_SING_SRC):
        G1[i, s] = 1.0
    for i, s in enumerate(_PAIR_SRC):
        G2[i, s] = 1.0

    Jm = np.zeros((2 * _NRES, 2 * n))
    z4 = np.zeros((4, 4), dtype=complex)
    z9 = np.zeros((9, 9), dtype=complex)
    for k in range(n - 1, -1, -1):
        P = Ps[k]
        M1 = _aug_single(P); M2 = _aug_pair(P)
        N1x = _aug_single(P, 'x'); N1y = _aug_single(P, 'y')
        N2x = _aug_pair(P, 'x'); N2y = _aug_pair(P, 'y')
        E1x = expm(np.block([[M1, N1x], [z4, M1]]) * h)
        E1y = expm(np.block([[M1, N1y], [z4, M1]]) * h)
        E2x = expm(np.block([[M2, N2x], [z9, M2]]) * h)
        E2y = expm(np.block([[M2, N2y], [z9, M2]]) * h)
        d1x = E1x[:4, 4:] @ Y1s[k]
        d1y = E1y[:4, 4:] @ Y1s[k]
        d2x = E2x[:9, 9:] @ Y2s[k]
        d2y = E2y[:9, 9:] @ Y2s[k]
        k1x = np.conj(G1) @ d1x
        k1y = np.conj(G1) @ d1y
        k2x = np.conj(G2) @ d2x
        k2y = np.conj(G2) @ d2y
        c, s = np.cos(phi[k]), np.sin(phi[k])
        for i in range(4):
            kx, ky = k1x[i], k1y[i]
            rr, ri = 2 * i, 2 * i + 1
            Jm[rr, 2 * k] = kx.real * c + ky.real * s
            Jm[ri, 2 * k] = kx.imag * c + ky.imag * s
            Jm[rr, 2 * k + 1] = rho[k] * (ky.real * c - kx.real * s)
            Jm[ri, 2 * k + 1] = rho[k] * (ky.imag * c - kx.imag * s)
        for i in range(9):
            kx, ky = k2x[i], k2y[i]
            rr, ri = 2 * (4 + i), 2 * (4 + i) + 1
            Jm[rr, 2 * k] = kx.real * c + ky.real * s
            Jm[ri, 2 * k] = kx.imag * c + ky.imag * s
            Jm[rr, 2 * k + 1] = rho[k] * (ky.real * c - kx.real * s)
            Jm[ri, 2 * k + 1] = rho[k] * (ky.imag * c - kx.imag * s)
        G1 = G1 @ U1s[k].conj()
        G2 = G2 @ U2s[k].conj()
    return r, Jm
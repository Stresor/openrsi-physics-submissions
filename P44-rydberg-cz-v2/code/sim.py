"""Float simulator + GRAPE gradient for OpenRSI physics-commons problem 44
(rydberg-robust-cz).

Augmented 13-component state, exactly mirroring the official integer-interval
solver (hf/environment_task_files_interval_solver.py) ODE:
  y[0]=psi10, y[1]=psiR0, y[2:4]=d/de1 of |10> block,
  y[4]=psi11, y[5]=psiR1, y[6]=psi1R,
  y[7:10]=d/de1 of |11> block, y[10:13]=d/de2 of |11> block.
Generator A(Om) = Om*B1 + conj(Om)*B2, Om = (re + i*im)/scale, duration dt/scale.

Cost/residuals target the checker's acceptance:
  |10> return: y1 = 0 (then |a|=1 automatic by unitarity, kept as residual)
  |11> return: y5 = y6 = 0, overlap O = 1 + 2 zbar a - zbar^2 b, |O| = 4
  derivatives: |D10|^2, |D11|^2, |D21|^2 -> 0
"""
import numpy as np
from scipy.linalg import expm

DIM = 13
_P = [(0, 1), (2, 1), (2, 3), (4, 5), (4, 6), (7, 5), (7, 8), (7, 9),
      (10, 6), (10, 11), (10, 12)]
_Q = [(1, 0), (3, 0), (3, 2), (5, 4), (6, 4), (8, 4), (8, 7), (9, 7),
      (11, 10), (12, 4), (12, 10)]


def _build():
    P = np.zeros((DIM, DIM))
    Q = np.zeros((DIM, DIM))
    for i, j in _P:
        P[i, j] = 1.0
    for i, j in _Q:
        Q[i, j] = 1.0
    return -0.5j * P, -0.5j * Q


B1, B2 = _build()


def A_mat(om):
    return om * B1 + np.conj(om) * B2


def initial_state():
    y = np.zeros(DIM, complex)
    y[0] = 1.0
    y[4] = 1.0
    return y


def propagate(oms, durs, y0=None):
    """Exact segment matrix exponentials. Returns (states[0..N], Ms)."""
    if y0 is None:
        y0 = initial_state()
    y = y0.copy()
    Ys = [y]
    Ms = []
    for om, d in zip(oms, durs):
        M = expm(A_mat(om) * d)
        y = M @ y
        Ys.append(y)
        Ms.append(M)
    return Ys, Ms


# Cost = weighted sum of the checker's own squared-error residuals, so that
# driving J -> 0 drives each acceptance residual -> 0 LINEARLY (the old
# fidelity-only form (16-|O|^2)^2 was quartic in |b+z^2| and stalled ~1e-9).
DEFAULT_W = dict(state=1.0, D=1.0, fid=0.0)


def cost(Y, w=DEFAULT_W):
    a = Y[0]
    b = Y[4]
    aa = abs(a)
    z = a / aa if aa > 1e-14 else 1.0 + 0j
    # single-atom block: |10> return amplitude + leakage  (checker 'single')
    res_state = (abs(a - z) ** 2 + abs(Y[1]) ** 2
                 # two-atom block: |11> return + both leakage dirs ('pair')
                 + abs(b + z ** 2) ** 2 + abs(Y[5]) ** 2 + abs(Y[6]) ** 2)
    res_deriv = (abs(Y[2]) ** 2 + abs(Y[3]) ** 2
                 + abs(Y[7]) ** 2 + abs(Y[8]) ** 2 + abs(Y[9]) ** 2
                 + abs(Y[10]) ** 2 + abs(Y[11]) ** 2 + abs(Y[12]) ** 2)
    J = w['state'] * res_state + w['D'] * res_deriv
    fw = w.get('fid', 0.0)
    if fw:
        O = 1 + 2 * np.conj(z) * a - np.conj(z) ** 2 * b
        J += fw * max(0.0, 16.0 - abs(O) ** 2) ** 2
    return J


def violations(Y):
    """Checker-style diagnostics in float."""
    a = Y[0]
    b = Y[4]
    aa = abs(a)
    z = a / aa if aa > 1e-14 else 1.0 + 0j
    state10 = abs(a - z) ** 2 + abs(Y[1]) ** 2
    state11 = abs(b + z ** 2) ** 2 + abs(Y[5]) ** 2 + abs(Y[6]) ** 2
    O = 1 + 2 * np.conj(z) * a - np.conj(z) ** 2 * b
    infid = max(0.0, 1 - abs(O) ** 2 / 16)
    d10 = abs(Y[2]) ** 2 + abs(Y[3]) ** 2
    d11 = abs(Y[7]) ** 2 + abs(Y[8]) ** 2 + abs(Y[9]) ** 2
    d21 = abs(Y[10]) ** 2 + abs(Y[11]) ** 2 + abs(Y[12]) ** 2
    return dict(state_error2=max(state10, state11),
                der10=d10, der11=d11, der21=d21,
                derivative_error2=max(d10, d11, d21),
                infidelity=infid)


def grad_cost_Y(Y, w=DEFAULT_W, h=1e-6):
    """G with dJ = 2*Re[G^H dY], via central FD: G_i = (J_u + i J_v)/2."""
    G = np.zeros(DIM, complex)
    for i in range(DIM):
        for dirn in (1.0, 1j):
            Yp = Y.copy()
            Ym = Y.copy()
            Yp[i] += dirn * h
            Ym[i] -= dirn * h
            d = (cost(Yp, w) - cost(Ym, w)) / (2 * h)
            G[i] += (d if dirn == 1.0 else 1j * d) / 2.0
    return G


def frechet_action(Ad, Cd, v):
    """(d/dt exp(Ad + t Cd)|_{t=0}) v via the 2n x 2n block trick."""
    n = Ad.shape[0]
    E = expm(np.block([[Ad, Cd], [np.zeros((n, n), complex), Ad]]))
    return E[:n, n:] @ v


def grad_oms(oms, durs, w=DEFAULT_W):
    """Analytic adjoint gradient dJ/d(Re Om_k), dJ/d(Im Om_k) for arbitrary
    (unconstrained) complex Om_k. Returns (J, grad_re[N], grad_im[N], Ys)."""
    Ys, Ms = propagate(oms, durs)
    J = cost(Ys[-1], w)
    G = grad_cost_Y(Ys[-1], w)
    n = len(oms)
    gre = np.zeros(n)
    gim = np.zeros(n)
    mu = G  # mu = w_k at loop entry: w_k = R_k^H G, R_k = Ms[n-1]...Ms[k+1]
    for k in range(n - 1, -1, -1):
        om = oms[k]
        d = durs[k]
        Ad = A_mat(om) * d
        Cx = (B1 + B2) * d          # dA/dRe(om) * d  (conj(om) depends on Re too)
        Cy = 1j * (B1 - B2) * d     # dA/dIm(om) * d
        v = Ys[k]
        fx = frechet_action(Ad, Cx, v)
        fy = frechet_action(Ad, Cy, v)
        gre[k] = 2.0 * np.real(np.conj(mu) @ fx)
        gim[k] = 2.0 * np.real(np.conj(mu) @ fy)
        if k > 0:
            mu = Ms[k].conj().T @ mu   # w_{k-1} = Ms[k]^H w_k
    return J, gre, gim, Ys


def grad_phi(phi, durs, w=DEFAULT_W):
    """Same but for unit-amplitude parameterisation Om_k = exp(i phi_k)."""
    oms = np.exp(1j * phi)
    Ys, Ms = propagate(oms, durs)
    J = cost(Ys[-1], w)
    G = grad_cost_Y(Ys[-1], w)
    n = len(phi)
    gphi = np.zeros(n)
    mu = G  # mu = w_k at loop entry
    for k in range(n - 1, -1, -1):
        om = oms[k]
        d = durs[k]
        Ad = A_mat(om) * d
        Cd = (1j * om * B1 - 1j * np.conj(om) * B2) * d
        v = Ys[k]
        f = frechet_action(Ad, Cd, v)
        gphi[k] = 2.0 * np.real(np.conj(mu) @ f)
        if k > 0:
            mu = Ms[k].conj().T @ mu
    return J, gphi, Ys


def grad_durs(oms, durs, w=DEFAULT_W):
    """Analytic adjoint gradient dJ/d(dt_k) for fixed complex Om_k.
    dM_k/d(dt_k) = A(om_k) M_k, so dYs[k+1]/d(dt_k) = A Ys[k+1].
    Returns (J, gdt[N], Ys)."""
    Ys, Ms = propagate(oms, durs)
    J = cost(Ys[-1], w)
    G = grad_cost_Y(Ys[-1], w)
    n = len(oms)
    gdt = np.zeros(n)
    mu = G
    for k in range(n - 1, -1, -1):
        # mu is the adjoint w.r.t. Ys[k+1] at this point
        gdt[k] = 2.0 * np.real(np.conj(mu) @ (A_mat(oms[k]) @ Ys[k + 1]))
        if k > 0:
            mu = Ms[k].conj().T @ mu
    return J, gdt, Ys


# ---------------- self tests ----------------

def _fd_check_grad_oms(seed=0, n=7, T=12.0):
    rng = np.random.default_rng(seed)
    oms = rng.normal(size=n) + 1j * rng.normal(size=n)
    oms = oms / np.maximum(abs(oms), 1e-9) * 0.9
    durs = np.full(n, T / n)
    J, gre, gim, _ = grad_oms(oms, durs)
    h = 1e-6
    errs = []
    for k in range(n):
        for ax, g in ((0, gre[k]), (1, gim[k])):
            op = oms.copy(); om = op[k]
            op[k] = om + (1.0 if ax == 0 else 1j) * h
            om2 = oms.copy(); om2[k] = om - (1.0 if ax == 0 else 1j) * h
            Jp = cost(propagate(op, durs)[0][-1])
            Jm = cost(propagate(om2, durs)[0][-1])
            fd = (Jp - Jm) / (2 * h)
            errs.append(abs(fd - g) / max(1e-8, abs(fd) + abs(g)))
    return max(errs)


def _fd_check_grad_phi(seed=1, n=9, T=13.0):
    rng = np.random.default_rng(seed)
    phi = rng.uniform(0, 2 * np.pi, n)
    durs = np.full(n, T / n)
    J, gphi, _ = grad_phi(phi, durs)
    h = 1e-6
    errs = []
    for k in range(n):
        pp = phi.copy(); pp[k] += h
        pm = phi.copy(); pm[k] -= h
        Jp = cost(propagate(np.exp(1j * pp), durs)[0][-1])
        Jm = cost(propagate(np.exp(1j * pm), durs)[0][-1])
        fd = (Jp - Jm) / (2 * h)
        errs.append(abs(fd - gphi[k]) / max(1e-8, abs(fd) + abs(gphi[k])))
    return max(errs)


def _fd_check_grad_durs(seed=2, n=7, T=12.0):
    rng = np.random.default_rng(seed)
    oms = np.exp(1j * rng.uniform(0, 2 * np.pi, n))
    durs = rng.uniform(0.8, 2.5, n)
    durs = durs / durs.sum() * T
    J, gdt, _ = grad_durs(oms, durs)
    h = 1e-6
    errs = []
    for k in range(n):
        dp = durs.copy(); dp[k] += h
        dm = durs.copy(); dm[k] -= h
        Jp = cost(propagate(oms, dp)[0][-1])
        Jm = cost(propagate(oms, dm)[0][-1])
        fd = (Jp - Jm) / (2 * h)
        errs.append(abs(fd - gdt[k]) / max(1e-8, abs(fd) + abs(gdt[k])))
    return max(errs)


def _structure_check():
    """D1 and D2 in the |11> block must satisfy D1_11=D2_11, D1_s=D2_s,
    D1_d=-D2_d for any pulse; verify numerically."""
    rng = np.random.default_rng(2)
    n = 6
    oms = rng.normal(size=n) + 1j * rng.normal(size=n)
    durs = np.full(n, 2.0)
    Y = propagate(oms, durs)[0][-1]
    # bright/dark decomposition of the r1/1r part of the derivative vectors
    D1 = Y[7:10]
    D2 = Y[10:13]
    ok = True
    ok &= abs(D1[0] - D2[0]) < 1e-10            # 11 components
    s1 = (D1[1] + D1[2]) / np.sqrt(2)
    s2 = (D2[1] + D2[2]) / np.sqrt(2)
    ok &= abs(s1 - s2) < 1e-10
    d1 = (D1[1] - D1[2]) / np.sqrt(2)
    d2 = (D2[1] - D2[2]) / np.sqrt(2)
    ok &= abs(d1 + d2) < 1e-10
    return bool(ok)


def _interval_check():
    """Compare float propagation against the official integer-interval solver."""
    import importlib.util
    path = r'C:\Users\Alex\Documents\Strata\Workspace\pc44\hf\environment_task_files_interval_solver.py'
    spec = importlib.util.spec_from_file_location('ivs', path)
    ivs = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ivs)

    def run(segments_int, scale):
        y_int, S, steps = ivs.propagate(segments_int, scale, bits=256,
                                        refinement=1)
        yf = np.array([((lo + hi) / 2 + (clo + chi) / 2 * 1j) / S
                       for (lo, hi, clo, chi) in y_int])
        oms = [(re + 1j * im) / scale for dt, re, im in segments_int]
        durs = [dt / scale for dt, re, im in segments_int]
        Y = propagate(oms, durs)[0][-1]
        err = max(abs(x - y) for x, y in zip(yf, Y))
        m = ivs.metrics(y_int, S)
        return err, m, Y

    results = []
    # example.json pulse
    err, m, _ = run([(100, 1000, 0), (200, 0, -1000)], 1000)
    results.append(('example', err, m['derivative_error2']))
    # random multi-segment pulse
    rng = np.random.default_rng(3)
    scale = 512
    segs = []
    for _ in range(8):
        dt = int(rng.integers(20, 120))
        re = int(rng.integers(-scale, scale + 1))
        im = int(rng.integers(-scale, scale + 1))
        segs.append((dt, re, im))
    err, m, _ = run(segs, scale)
    results.append(('random', err, m['derivative_error2']))
    return results


if __name__ == '__main__':
    print('structure check (D1/D2 relations):', _structure_check())
    print('grad_oms  max rel err vs FD:', _fd_check_grad_oms())
    print('grad_phi  max rel err vs FD:', _fd_check_grad_phi())
    print('grad_durs max rel err vs FD:', _fd_check_grad_durs())
    for name, err, der in _interval_check():
        print(f'interval check [{name}]: max |float - interval midpoint| = {err:.3e}, '
              f'derivative_error2 = {der:.3e}')
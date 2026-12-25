"""GRAPE-style optimizer for rydberg-robust-cz (problem 44).

Parameterisation: N equal segments of duration T/N, unit-amplitude control
Om_k = exp(i phi_k)  (matches the record paper's constant-amplitude AR pulse).
Analytic adjoint gradient from sim.grad_phi.  Continuation in T with
multi-start; minimise the checker-aligned cost, then bisect on T for the
smallest feasible T.
"""
import numpy as np
from scipy.optimize import minimize

import sim


def final_state(phi, T, w=None):
    N = len(phi)
    durs = np.full(N, T / N)
    oms = np.exp(1j * phi)
    return sim.propagate(oms, durs)[0][-1]


def cost_phi(phi, T, w=sim.DEFAULT_W):
    Y = final_state(phi, T)
    return sim.cost(Y, w)


def fg_phi(phi, T, w=sim.DEFAULT_W):
    """(J, grad) for scipy with jac=True."""
    N = len(phi)
    durs = np.full(N, T / N)
    J, g, _ = sim.grad_phi(phi, durs, w)
    return J, g


def grad_phi(phi, T, w=sim.DEFAULT_W):
    N = len(phi)
    durs = np.full(N, T / N)
    J, g, _ = sim.grad_phi(phi, durs, w)
    return J, g


def optimize(phi0, T, w=sim.DEFAULT_W, maxiter=4000, verbose=False):
    res = minimize(fg_phi, phi0, args=(T, w), jac=True, method='L-BFGS-B',
                   options=dict(maxiter=maxiter, maxfun=maxiter * 2,
                                ftol=1e-16, gtol=1e-14))
    if verbose:
        print('  optimize: J=%.3e nit=%d' % (res.fun, res.nit))
    return res.x, res.fun


def report(phi, T, w=sim.DEFAULT_W):
    Y = final_state(phi, T)
    v = sim.violations(Y)
    J = sim.cost(Y, w)
    print('  T=%.4f J=%.3e  state=%.2e der=%.2e infid=%.2e  '
          '(|D10|=%.1e |D11|=%.1e |D21|=%.1e)' % (
              T, J, v['state_error2'], v['derivative_error2'],
              v['infidelity'],
              v['der10'] ** 0.5, v['der11'] ** 0.5, v['der21'] ** 0.5))
    return v


# robustness weights: state + derivatives both must vanish
W_ROBUST = dict(state=1.0, D=1.0, fid=0.0)
# state-only (non-robust) for pipeline validation
W_STATE = dict(state=1.0, D=0.0, fid=0.0)


def continuation(T_start, T_end, dT, N, w, n_starts=6, seed=0,
                 maxiter=4000, report_every=True):
    """Start at T_start (feasible), walk T down to T_end in steps dT,
    warm-starting phases from the previous solution (time-rescaled)."""
    rng = np.random.default_rng(seed)
    # multi-start at T_start to find a good feasible basin
    best = None
    for s in range(n_starts):
        phi0 = rng.uniform(0, 2 * np.pi, N)
        phi, J = optimize(phi0, T_start, w, maxiter)
        if best is None or J < best[1]:
            best = (phi.copy(), J)
        if report_every:
            print('start %d @T=%.3f J=%.3e' % (s, T_start, J))
    phi, J = best
    if report_every:
        print('best @T=%.3f J=%.3e' % (T_start, J))
        report(phi, T_start, w)

    history = [(T_start, J, phi.copy())]
    T = T_start
    while T - dT >= T_end - 1e-9:
        T_new = T - dT
        phi = phi.copy()  # warm start (same phase pattern, shorter duration)
        phi, J = optimize(phi, T_new, w, maxiter)
        T = T_new
        history.append((T, J, phi.copy()))
        if report_every:
            print('T=%.4f J=%.3e' % (T, J))
            report(phi, T, w)
    return history


if __name__ == '__main__':
    import sys
    mode = sys.argv[1] if len(sys.argv) > 1 else 'validate'
    if mode == 'validate':
        # non-robust CZ: expect feasible near the trivial bound T~7.6
        N = 24
        hist = continuation(T_start=12.0, T_end=7.0, dT=0.5, N=N,
                            w=W_STATE, n_starts=8, seed=1)
        print('\n--- validation done ---')
        for T, J, phi in hist:
            print('T=%.2f J=%.3e' % (T, J))
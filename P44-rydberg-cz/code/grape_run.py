"""GRAPE runner: minimise J=infid+deriv2 at a target T via L-BFGS-B.

Modes:
  validate : warm-start from the T=15.6 branch-A solution at T=15.0, watch J fall.
  chain    : successive warm starts stepping T down (15.0 -> 14.5 -> 14.32 ...).
  ar       : fresh amplitude-robust init (rho=1, smooth phi) multi-start at target T.
"""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import minimize
from grape import J_and_grad

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')


def bounds(n, rho_lo=0.0):
    lo = np.empty(2 * n); hi = np.empty(2 * n)
    lo[0::2] = rho_lo; hi[0::2] = 1.0
    lo[1::2] = -50 * np.pi; hi[1::2] = 50 * np.pi
    return lo, hi


def run(T, p0, maxiter=800, tag='', cb_every=50, rho_lo=0.0):
    n = len(p0) // 2
    lo, hi = bounds(n, rho_lo=rho_lo)
    p0 = np.clip(np.asarray(p0, float), lo + 1e-9, hi - 1e-9)
    J_init, _ = J_and_grad(p0, T, want_grad=False)
    print('  [%s] J(init)=%.4e' % (tag, J_init), flush=True)
    hist = []

    def cb(p):
        J, _ = J_and_grad(p, T, want_grad=False)
        hist.append(J)
        if len(hist) % cb_every == 0:
            print('    iter %3d  J=%.4e' % (len(hist), J), flush=True)

    t0 = time.time()
    res = minimize(J_and_grad, p0, args=(T,), jac=True, method='L-BFGS-B',
                   bounds=list(zip(lo, hi)),
                   options=dict(maxiter=maxiter, ftol=1e-18, gtol=1e-14,
                                maxcor=50, maxls=40),
                   callback=cb)
    J = float(res.fun)
    print('[%s] T=%.4f  J=%.4e  nit=%d  time=%.0fs  %s'
          % (tag, T, J, res.nit, time.time() - t0, res.message), flush=True)
    return res.x, J


def smooth_phi(n, T, winding, wobble=0.0, seed=0):
    """Linear winding + small smooth wobble; rho=1 AR ansatz."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n)
    phi = winding * t + wobble * np.sin(2 * np.pi * t + rng.uniform(0, 2 * np.pi))
    return phi


def pack(rho, phi):
    p = np.empty(2 * len(rho))
    p[0::2] = rho; p[1::2] = phi
    return p


if __name__ == '__main__':
    mode = sys.argv[1] if len(sys.argv) > 1 else 'validate'

    if mode == 'validate':
        p156 = np.load(os.path.join(RUNS, 'fine_h_p156.npy'))
        print('p156: n=%d rho[%.4f,%.4f] phi[%.3f,%.3f]'
              % (len(p156) // 2, p156[0::2].min(), p156[0::2].max(),
                 p156[1::2].min(), p156[1::2].max()))
        J0, _ = J_and_grad(p156, 15.6, want_grad=False)
        print('J(p156 @15.6) = %.4e' % J0)
        x, J = run(15.0, p156, maxiter=800, tag='warm15.0')
        np.save(os.path.join(RUNS, 'grape_p150.npy'), x)
        print('saved grape_p150.npy  J=%.4e' % J)

    elif mode == 'chain':
        # Step T down from a warm start, tracking the J=0 solution branch.
        T_hi = float(sys.argv[2]) if len(sys.argv) > 2 else 15.0
        T_lo = float(sys.argv[3]) if len(sys.argv) > 3 else 13.4
        dT = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1
        p = np.load(os.path.join(RUNS, 'grape_p150.npy'))
        T = T_hi
        Jcur, _ = J_and_grad(p, T, want_grad=False)
        print('start T=%.3f J=%.3e' % (T, Jcur), flush=True)
        frontier = None
        while T >= T_lo - 1e-9:
            T_new = round(T - dT, 6)
            x, J = run(T_new, p, maxiter=400, tag='chain->%.2f' % T_new,
                       cb_every=100)
            if J < 1e-9:
                p = x
                np.save(os.path.join(RUNS, 'grape_p%.3f.npy' % T_new), x)
                print('  OK  T=%.3f J=%.3e -> saved' % (T_new, J), flush=True)
                T = T_new
            else:
                print('  STALL at T=%.3f (J=%.3e); warm branch ended' % (T_new, J),
                      flush=True)
                frontier = T_new
                break
        print('FRONTIER (warm branch lowest J<1e-9): T=%.3f' % (T if frontier is None else frontier + dT))
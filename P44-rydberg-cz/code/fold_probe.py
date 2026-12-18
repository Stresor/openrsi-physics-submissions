"""Below-the-fold probe.

The warm chain stalls at T~14.32-14.33 (J~1e-6), but the official record
T=14.32 is certified feasible, so a feasible pulse exists at/below the stall.
This probe re-optimises the n=192 frontier pulse at several target T with
perturbed restarts to try to reach J<1e-9 below the warm-branch fold.

Usage: python fold_probe.py [T1 T2 ...]   (default: 14.325 14.320 14.315)
"""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from grape import J_and_grad
from grape_run import run

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')

START = 'grape_n192_p14.330.npy'
FEAS_TOL = 1e-9


def main():
    Ts = [float(a) for a in sys.argv[1:]] or [14.325, 14.320, 14.315]
    p = np.load(os.path.join(RUNS, START))
    n = len(p) // 2
    rho, phi = p[0::2], p[1::2]
    print('start %s  n=%d  rho[%.4f,%.4f]  phi[%.2f,%.2f]'
          % (START, n, rho.min(), rho.max(), phi.min(), phi.max()), flush=True)
    # keep rho_lo safely above the rho=0 trap but allow some freedom
    rho_lo = float(max(0.2, min(0.6, rho.min() - 0.1)))
    print('rho_lo = %.3f' % rho_lo, flush=True)

    best_overall = (None, np.inf, None)
    for T in Ts:
        best_x, best_J = None, np.inf
        # 1) plain warm re-optimisation
        x, J = run(T, p, maxiter=1200, tag='T%.3f-warm' % T, cb_every=400,
                   rho_lo=rho_lo)
        if J < best_J:
            best_x, best_J = x, J
        # 2) perturbed restarts
        rng = np.random.default_rng(abs(hash(round(T, 3))) % (2**31))
        for i in range(3):
            pp = p.copy()
            pp[0::2] = np.clip(pp[0::2] + rng.normal(0, 0.05, n), rho_lo, 1.0)
            pp[1::2] = pp[1::2] + rng.normal(0, 0.15, n)
            x, J = run(T, pp, maxiter=1200, tag='T%.3f-pert%d' % (T, i),
                       cb_every=400, rho_lo=rho_lo)
            if J < best_J:
                best_x, best_J = x, J
        tag = 'FEASIBLE' if best_J < FEAS_TOL else 'stall'
        print('PROBE T=%.3f  best J=%.4e  [%s]' % (T, best_J, tag), flush=True)
        if best_J < FEAS_TOL:
            fn = os.path.join(RUNS, 'grape_feas_T%.3f.npy' % T)
            np.save(fn, best_x)
            print('  saved %s' % fn, flush=True)
        if best_J < best_overall[1]:
            best_overall = (best_x, best_J, T)

    print('BEST OVERALL: T=%.3f  J=%.4e' % (best_overall[2], best_overall[1]),
          flush=True)


if __name__ == '__main__':
    main()
"""Refined search below the warm-branch frontier.

Stage 1: warm chain 14.40 -> 14.30 in 0.01 steps (find warm frontier).
Stage 2: fresh AR multi-start at the lowest warm-feasible T and below.
Reports the best J achievable and saves pulses.
"""
import numpy as np, sys, os, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scipy.optimize import minimize
from grape import J_and_grad
from grape_run import bounds, run, pack, smooth_phi

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')


def warm_chain(start_file, T_start, T_end, dT, maxiter=500):
    p = np.load(os.path.join(RUNS, start_file))
    T = T_start
    frontier = T_start
    while T > T_end + 1e-9:
        Tn = round(T - dT, 6)
        x, J = run(Tn, p, maxiter=maxiter, tag='warm->%.3f' % Tn, cb_every=200)
        if J < 1e-9:
            p = x
            np.save(os.path.join(RUNS, 'grape_p%.3f.npy' % Tn), x)
            frontier = Tn
            T = Tn
        else:
            print('  warm frontier ends below T=%.3f (J=%.3e)' % (Tn, J), flush=True)
            break
    return frontier, p


def ar_init(n, T, winding, wobble, seed):
    phi = smooth_phi(n, T, winding, wobble=wobble, seed=seed)
    rho = np.ones(n)
    return pack(rho, phi)


def dup_params(p, factor):
    """Split each segment into `factor` identical sub-segments (waveform kept)."""
    return pack(np.repeat(p[0::2], factor), np.repeat(p[1::2], factor))


def chain_from(p0, T_start, T_end, dT, maxiter=500, tag=''):
    p = np.asarray(p0, float)
    T = T_start
    frontier = T_start
    while T > T_end + 1e-9:
        Tn = round(T - dT, 6)
        x, J = run(Tn, p, maxiter=maxiter, tag='%swarm->%.3f' % (tag, Tn), cb_every=200)
        if J < 1e-9:
            p = x
            np.save(os.path.join(RUNS, 'grape%s_p%.3f.npy' % (tag, Tn)), x)
            frontier = Tn
            T = Tn
        else:
            print('  %sfrontier ends below T=%.3f (J=%.3e)' % (tag, Tn, J), flush=True)
            break
    return frontier, p


def fresh_search(T, p_warm, n_starts=6, maxiter=600, rho_lo=0.0):
    """Try warm + several fresh AR inits at target T; return best (x, J)."""
    n = len(p_warm) // 2
    best_x, best_J = None, np.inf
    # warm
    x, J = run(T, p_warm, maxiter=maxiter, tag='T%.3f-warm' % T, cb_every=200,
               rho_lo=rho_lo)
    if J < best_J:
        best_x, best_J = x, J
    # fresh AR: vary winding around ~pi and wobble
    rng = np.random.default_rng(123)
    windings = [np.pi, -np.pi, 0.5 * np.pi, -0.5 * np.pi, 2 * np.pi, -2 * np.pi]
    for i in range(n_starts):
        w = windings[i % len(windings)]
        wob = rng.uniform(0.0, 1.5)
        seed = int(rng.integers(0, 10**6))
        p0 = ar_init(n, T, w, wob, seed)
        x, J = run(T, p0, maxiter=maxiter, tag='T%.3f-ar%d' % (T, i), cb_every=300,
                   rho_lo=rho_lo)
        if J < best_J:
            best_x, best_J = x, J
    return best_x, best_J


if __name__ == '__main__':
    stage = sys.argv[1] if len(sys.argv) > 1 else 'warm'
    if stage == 'warm':
        frontier, p = warm_chain('grape_p14.400.npy', 14.4, 14.29, 0.01)
        print('WARM FRONTIER = %.3f' % frontier)
        np.save(os.path.join(RUNS, 'grape_frontier.npy'), p)
    elif stage == 'dup':
        start_file = sys.argv[2]
        T0 = float(sys.argv[3])
        factor = int(sys.argv[4])
        T_end = float(sys.argv[5])
        pf = np.load(os.path.join(RUNS, start_file))
        n0 = len(pf) // 2
        pd = dup_params(pf, factor)
        J0, _ = J_and_grad(pd, T0, want_grad=False)
        print('dup %d->%d  J(start @%.3f) = %.4e' % (n0, n0 * factor, T0, J0), flush=True)
        tag = '_n%d' % (n0 * factor)
        frontier, p = chain_from(pd, T0, T_end, 0.01, maxiter=600, tag=tag)
        print('DUP FRONTIER n=%d: T=%.3f' % (n0 * factor, frontier))
    elif stage == 'fresh':
        T = float(sys.argv[2])
        rho_lo = float(sys.argv[4]) if len(sys.argv) > 4 else 0.0
        pw = np.load(os.path.join(RUNS, 'grape_frontier.npy'))
        x, J = fresh_search(T, pw, n_starts=int(sys.argv[3]) if len(sys.argv) > 3 else 6,
                            rho_lo=rho_lo)
        print('BEST at T=%.3f: J=%.4e' % (T, J))
        np.save(os.path.join(RUNS, 'grape_bestT%.3f.npy' % T), x)
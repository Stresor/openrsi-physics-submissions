"""Push from 14.330 to <= 14.325 (L2) and below.

Route A: N=80 duration-aware heavy retry (16 restarts, varied noise).
Route B: N=96 duration-aware continuation from the uniform N=96 wall.
Route C: free-amplitude + phase + durations at N=80.
"""
import glob
import re
import numpy as np
from scipy.optimize import minimize

import sim
import opt

ST, DR, IF = 1e-10, 1e-16, 1e-10
W = opt.W_ROBUST


def durs_from_s(s, T):
    e = np.exp(s - s.max())
    return T * e / e.sum()


# ---------- Route A/B: phase + durations ----------

def fg_pd(x, T, N):
    phi, s = x[:N], x[N:]
    oms = np.exp(1j * phi)
    durs = durs_from_s(s, T)
    J, gphi, _ = sim.grad_phi(phi, durs, W)
    _, gdt, _ = sim.grad_durs(oms, durs, W)
    c = float(np.sum(gdt * durs)) / T
    return J, np.concatenate([gphi, durs * (gdt - c)])


def run_pd(x0, T, N, maxiter=60000):
    r = minimize(fg_pd, x0, args=(T, N), jac=True, method='L-BFGS-B',
                 options=dict(maxiter=maxiter, maxfun=2 * maxiter,
                              ftol=1e-22, gtol=1e-22))
    return r.x, r.fun


def feas_pd(phi, durs):
    v = sim.violations(sim.propagate(np.exp(1j * phi), durs)[0][-1])
    return (v['state_error2'] <= ST and v['derivative_error2'] <= DR
            and v['infidelity'] <= IF), v


def try_T_pd(N, phi0, s0, T, n_cands, noises, seed, maxiter=60000):
    rng = np.random.default_rng(seed)
    cands = [np.concatenate([phi0, s0])]
    for nz in noises:
        for _ in range(3):
            cands.append(np.concatenate([
                phi0 + rng.normal(0, nz, N),
                s0 + rng.normal(0, min(1.0, nz * 3), N)]))
    for x0 in cands[:n_cands]:
        xr, J = run_pd(x0, T, N, maxiter)
        phi_r, s_r = xr[:N], xr[N:]
        good, v = feas_pd(phi_r, durs_from_s(s_r, T))
        if good:
            print('T=%.4f N=%d feasible J=%.2e spread=%.2f'
                  % (T, N, J, durs_from_s(s_r, T).max()
                     / durs_from_s(s_r, T).min()), flush=True)
            np.savez('dur_best_T%.4f_N%d.npz' % (T, N), phi=phi_r, s=s_r,
                     T=T, N=N)
            return phi_r, s_r, T
    print('T=%.4f N=%d INFEASIBLE (%d cands)' % (T, N, n_cands), flush=True)
    return None


def load_lowest(pattern):
    files = glob.glob(pattern)
    if not files:
        return None
    files.sort(key=lambda f: float(re.search(r'T([\d.]+)_', f).group(1)))
    return files[0]


# ---------- Route C: free amplitude + phase + durations ----------

def fg_fpd(x, T, N):
    u, phi, s = x[:N], x[N:2 * N], x[2 * N:]
    oms = u * np.exp(1j * phi)
    durs = durs_from_s(s, T)
    J, gre, gim, _ = sim.grad_oms(oms, durs, W)
    c, sn = np.cos(phi), np.sin(phi)
    gu = c * gre + sn * gim
    gphi = -u * sn * gre + u * c * gim
    _, gdt, _ = sim.grad_durs(oms, durs, W)
    cc = float(np.sum(gdt * durs)) / T
    gs = durs * (gdt - cc)
    return J, np.concatenate([gu, gphi, gs])


def run_fpd(x0, T, N, maxiter=60000):
    lo = np.concatenate([np.zeros(N), np.full(N, -4 * np.pi), np.full(N, -8.0)])
    hi = np.concatenate([np.ones(N), np.full(N, 4 * np.pi), np.full(N, 8.0)])
    r = minimize(fg_fpd, x0, args=(T, N), jac=True, method='L-BFGS-B',
                 bounds=list(zip(lo, hi)),
                 options=dict(maxiter=maxiter, maxfun=2 * maxiter,
                              ftol=1e-22, gtol=1e-22))
    return r.x, r.fun


def try_T_fpd(N, phi0, s0, T, seed, maxiter=60000):
    rng = np.random.default_rng(seed)
    for s in range(12):
        u0 = np.ones(N) if s == 0 else rng.uniform(0.5, 1.0, N)
        phi0_s = phi0 if s == 0 else phi0 + rng.normal(0, 0.3, N)
        s0_s = s0 if s == 0 else s0 + rng.normal(0, 0.3, N)
        x0 = np.concatenate([u0, phi0_s, s0_s])
        xr, J = run_fpd(x0, T, N, maxiter)
        u, phi, s = xr[:N], xr[N:2 * N], xr[2 * N:]
        durs = durs_from_s(s, T)
        v = sim.violations(sim.propagate(u * np.exp(1j * phi), durs)[0][-1])
        if (v['state_error2'] <= ST and v['derivative_error2'] <= DR
                and v['infidelity'] <= IF):
            print('T=%.4f N=%d FEASIBLE free-amp J=%.2e |Om| in [%.2f,%.2f]'
                  % (T, N, J, u.min(), u.max()), flush=True)
            np.savez('fpd_best_T%.4f_N%d.npz' % (T, N), u=u, phi=phi, s=s,
                     T=T, N=N)
            return True
    print('T=%.4f N=%d free-amp INFEASIBLE (12 starts)' % (T, N), flush=True)
    return False


if __name__ == '__main__':
    # Route A: N=80 from 14.330
    f = load_lowest('dur_best_T*_N80.npz')
    if f:
        d = np.load(f)
        phi0, s0, T = d['phi'], d['s'], float(d['T'])
        print('Route A start %s T=%.4f' % (f, T), flush=True)
        res = None
        for Tt in (14.325, 14.320, 14.315):
            res = try_T_pd(80, phi0, s0, Tt, n_cands=16,
                           noises=(0.05, 0.15, 0.4), seed=int(Tt * 100000))
            if res:
                phi0, s0, T = res
            else:
                break
    # Route B: N=96 duration-aware from uniform wall
    f = load_lowest('fine_best_T*_N96.npz')
    if f:
        d = np.load(f)
        phi0, T = d['phi'], float(d['T'])
        s0 = np.zeros(96)
        print('Route B start %s T=%.4f' % (f, T), flush=True)
        for Tt in (14.330, 14.325, 14.320):
            res = try_T_pd(96, phi0, s0, Tt, n_cands=16,
                           noises=(0.05, 0.15, 0.4), seed=int(Tt * 100000) + 7)
            if res is None:
                break
    # Route C: free-amp at N=80 from best duration-aware
    f = load_lowest('dur_best_T*_N80.npz')
    if f:
        d = np.load(f)
        phi0, s0, T = d['phi'], d['s'], float(d['T'])
        print('Route C start %s T=%.4f' % (f, T), flush=True)
        for Tt in (14.325, 14.320, 14.315, 14.310):
            if not try_T_fpd(80, phi0, s0, Tt, seed=int(Tt * 100000) + 13):
                break
    print('push3 done', flush=True)
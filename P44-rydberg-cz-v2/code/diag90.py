"""diag90.py — why did the first probe at T_REC-1e-6 stall at J=2.76e-13?

The campaign objective W=(state=1, D=1, fid=0) is blind to infidelity
(tolerance 1e-10) and trades D (tolerance 1e-16!) against state (1e-10)
with equal weight. This script sweeps T below the record with two
objectives and reports the per-metric breakdown:

  A: W=(1, 1, 0)                       campaign's original objective
  B: W=(1e10, 1e16, 1/(16e-10)^2)      tolerance-normalised: each term is
                                        ~1 exactly at its checker tolerance,
                                        so J_B <= 1  =>  feasible.

Also validates the C kernel against sim under W_B (never tested with fid!=0).
"""
import time
from fractions import Fraction

import numpy as np

import sim
import push3 as p3
import p44fast

T_REC = Fraction(6991585125379, 488281250000)
N = 2048
ST, DR, IF = 1e-10, 1e-16, 1e-10
FIDW = 1.0 / (16.0 * IF) ** 2          # fid term == 1 at infidelity == IF
W_A = dict(state=1.0, D=1.0, fid=0.0)
W_B = dict(state=1.0 / ST, D=1.0 / DR, fid=FIDW)
LOG = 'diag90_log.txt'


def log(msg):
    print(msg, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(msg + '\n')


def metrics(phi, s, T):
    durs = p3.durs_from_s(s, T)
    Ys, _ = sim.propagate(np.exp(1j * phi), durs)
    v = sim.violations(Ys[-1])
    return v['state_error2'], v['derivative_error2'], v['infidelity']


def make_fg(w):
    def fg(x, T, N_):
        return p44fast.fg_pd(x, T, N_, w=(w['state'], w['D'], w.get('fid', 0.0)))
    return fg


def run(T, x0, w, maxiter):
    orig = p3.fg_pd
    p3.fg_pd = make_fg(w)
    t0 = time.time()
    try:
        xr, J = p3.run_pd(x0, T, N, maxiter)
    finally:
        p3.fg_pd = orig
    return xr, J, time.time() - t0


def main():
    d = np.load('dur90_record_T14.3187663_N2048.npz')
    phi0, s0 = d['phi'].copy(), d['s'].copy()
    Tf = float(T_REC)

    # ---- kernel validation under W_B (fid != 0 never tested before) ----
    x0 = np.concatenate([phi0, s0])
    Jk, gk = p44fast.fg_pd(x0, Tf, N, w=(W_B['state'], W_B['D'], W_B['fid']))
    Js, gphi, _ = sim.grad_phi(phi0, p3.durs_from_s(s0, Tf), W_B)
    oms = np.exp(1j * phi0)
    _, gdt, _ = sim.grad_durs(oms, p3.durs_from_s(s0, Tf), W_B)
    c = float(np.sum(gdt * p3.durs_from_s(s0, Tf))) / Tf
    gs = p3.durs_from_s(s0, Tf) * (gdt - c)
    gsim = np.concatenate([gphi, gs])
    log('kernel W_B check: J relerr=%.2e  grad relerr=%.2e  (Jk=%.6e)'
        % (abs(Jk - Js) / max(abs(Js), 1e-300),
           np.linalg.norm(gk - gsim) / np.linalg.norm(gsim), Jk))

    # ---- sanity: #90 pulse at T_REC itself ----
    st, dv, fi = metrics(phi0, s0, Tf)
    log('T_REC #90 pulse: state=%.2e deriv=%.2e fid=%.2e' % (st, dv, fi))

    # ---- sweep ----
    maxiter = 4000
    deltas = [Fraction(0), Fraction(1, 10 ** 9), Fraction(1, 10 ** 8),
              Fraction(1, 10 ** 7), Fraction(5, 10 ** 7), Fraction(1, 10 ** 6),
              Fraction(2, 10 ** 6), Fraction(5, 10 ** 6), Fraction(1, 10 ** 5)]
    for delta in deltas:
        Tt = T_REC - delta
        Tf_t = float(Tt)
        x0 = np.concatenate([phi0, s0])
        log('--- delta=%s  T=%.15f' % (delta, Tf_t))
        for tag, w in (('A(W=1,1,0)', W_A), ('B(W norm)', W_B)):
            xr, J, dt = run(Tf_t, x0, w, maxiter)
            phi_r, s_r = xr[:N], xr[N:]
            st, dv, fi = metrics(phi_r, s_r, Tf_t)
            good = st <= ST and dv <= DR and fi <= IF
            log('  %-12s J=%.3e (%4.0fs) state=%.2e deriv=%.2e fid=%.2e '
                'good=%s' % (tag, J, dt, st, dv, fi, good))


if __name__ == '__main__':
    main()
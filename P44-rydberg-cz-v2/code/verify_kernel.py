"""verify_kernel.py — sanity-check the recompiled p44fast.dll.

1) Numerical identity: run the new kernel and the backed-up old kernel on the
   same record-pulse input; J and grad must match to ~1e-12 (the NULL checks
   only touch the error path, so the happy path must be bit-identical).
2) End-to-end: a short L-BFGS probe through the new kernel (as campaign90
   does) must converge to a feasible pulse without crashing.
"""
import ctypes

import numpy as np

import p44fast as newk
import push3 as p3

W_B = (1e10, 1e16, 1.0 / (16.0 * 1e-10) ** 2)
_dp = ctypes.POINTER(ctypes.c_double)

# old kernel as a separate handle (full path; the loader must resolve it)
import os
old = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               'p44fast.dll.bak'))
old.fg_pd.restype = None
old.fg_pd.argtypes = [_dp, _dp, _dp, _dp, ctypes.c_int, ctypes.c_double,
                      ctypes.c_double, ctypes.c_double, ctypes.c_double]


def call_old(x, T, N):
    phi = np.ascontiguousarray(x[:N], dtype=np.float64)
    s = np.ascontiguousarray(x[N:], dtype=np.float64)
    J = ctypes.c_double(0.0)
    grad = np.empty(2 * N, dtype=np.float64)
    old.fg_pd(ctypes.byref(J), grad.ctypes.data_as(_dp),
              phi.ctypes.data_as(_dp), s.ctypes.data_as(_dp),
              N, T, W_B[0], W_B[1], W_B[2])
    return float(J.value), grad


d = np.load('dur90_record_T14.3187663_N2048.npz')
phi, s = d['phi'], d['s']
N = len(phi)
T = 6991585125379 / 488281250000
x = np.concatenate([phi, s])

Jn, gn = newk.fg_pd(x, T, N, w=W_B)
Jo, go = call_old(x, T, N)
print('new J=%.12e  old J=%.12e  |dJ|=%.3e' % (Jn, Jo, abs(Jn - Jo)))
print('grad: max|new-old|=%.3e  new_finite=%s  new_norm=%.6e'
      % (float(np.max(np.abs(gn - go))), bool(np.all(np.isfinite(gn))),
         float(np.linalg.norm(gn))))

# end-to-end probe through the new kernel
p3.fg_pd = lambda xx, TT, NN: newk.fg_pd(xx, TT, NN, w=W_B)
Tf = T - 1e-9
xr, Jr = p3.run_pd(x.copy(), Tf, N, 60)
durs = p3.durs_from_s(xr[N:], Tf)
good, v = p3.feas_pd(xr[:N], durs)
print('probe T_REC-1e-9 (60 it): J=%.6e good=%s state=%.2e deriv=%.2e fid=%.2e'
      % (Jr, good, v['state_error2'], v['derivative_error2'],
         v['infidelity']))
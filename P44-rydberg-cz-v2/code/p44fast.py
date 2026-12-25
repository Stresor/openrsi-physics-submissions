"""ctypes wrapper for the p44fast.dll fused native kernel (P44).

fg_pd is a drop-in replacement for push3.fg_pd: same inputs (x = [phi, s]),
same returned (J, grad) layout — grad = [gphi, gs] with the softmax chain
rule (gs = durs*(gdt - c)) already applied inside the kernel, exactly as
push3.fg_pd returns.
"""
import ctypes
import os

import numpy as np

_dir = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.CDLL(os.path.join(_dir, 'p44fast.dll'))

_dp = ctypes.POINTER(ctypes.c_double)
_lib.fg_pd.restype = None
_lib.fg_pd.argtypes = [_dp, _dp, _dp, _dp,
                       ctypes.c_int, ctypes.c_double,
                       ctypes.c_double, ctypes.c_double, ctypes.c_double]

W_ROBUST = (1.0, 1.0, 0.0)   # == opt.W_ROBUST / sim.DEFAULT_W


def fg_pd(x, T, N=None, w=W_ROBUST):
    """Drop-in for push3.fg_pd: (x, T, N) -> (J, grad). N inferred if omitted."""
    N = len(x) // 2 if N is None else N
    phi = np.ascontiguousarray(x[:N], dtype=np.float64)
    s = np.ascontiguousarray(x[N:], dtype=np.float64)
    J = ctypes.c_double(0.0)
    grad = np.empty(2 * N, dtype=np.float64)
    _lib.fg_pd(ctypes.byref(J),
               grad.ctypes.data_as(_dp),
               phi.ctypes.data_as(_dp),
               s.ctypes.data_as(_dp),
               N, T, w[0], w[1], w[2])
    return float(J.value), grad
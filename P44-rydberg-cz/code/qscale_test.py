"""Q-scaling probe: does a finer integer grid let a near-fold pulse survive
export?  For each Q, export the pulse to integers, propagate the ROUNDED pulse
in float, and report metrics against the checker caps
(state2<=1e-10, deriv2<=1e-16, infid<=1.6e-9).  Usage:
    python qscale_test.py <npy> <T>
"""
import numpy as np
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
from export import export_pulse

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')

f = sys.argv[1]
T = float(sys.argv[2])
p = np.load(os.path.join(RUNS, f))
if p.ndim == 2:
    rho, phi = p[:, 0], p[:, 1]
else:
    rho, phi = p[0::2], p[1::2]
n = len(rho)
segs = [(T / n, om) for om in rho * np.exp(1j * phi)]

Y1, Y2 = sim.propagate(segs)
mc = sim.metrics(Y1, Y2)
print('continuous   : state2=%.3e deriv2=%.3e infid=%.3e'
      % (mc['state_error2'], mc['deriv_norm2'], mc['infidelity']))

QS = [2**46, 2**50, 2**54, 2**58, 10**18]
for Q in QS:
    si, Qq, Tsum = export_pulse(segs, Q=Q)
    Y1r, Y2r = sim.propagate([(d / Qq, (x + 1j * y) / Qq) for d, x, y in si])
    m = sim.metrics(Y1r, Y2r)
    ok = (m['state_error2'] <= 1e-10 and m['deriv_norm2'] <= 1e-16
          and m['infidelity'] <= 1.6e-9)
    print('Q=%-20d T=%.15f state2=%.3e deriv2=%.3e infid=%.3e  %s'
          % (Q, Tsum / Qq, m['state_error2'], m['deriv_norm2'],
             m['infidelity'], 'PASS' if ok else 'fail'))
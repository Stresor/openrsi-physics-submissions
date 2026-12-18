"""Export a chosen feasible pulse to pulse.json and certify it.

Usage: python finalize_tie.py <npy_file> <T>

Steps:
  1. Build continuous segments (h=T/n, om=rho*exp(i*phi)).
  2. Check float feasibility of the continuous pulse.
  3. Export to the integer grid (export_pulse, Q=2^46).
  4. Verify the exported duration Fraction(T_sum,Q) <= 14.325 (the score-30 /
     L2 ceiling). This is the critical guard: if integer rounding pushes T even
     1e-12 above 14.325 the score drops to L1 (<30).
  5. Check feasibility of the ROUNDED pulse.
  6. Certify with the official interval solver (256/320 bits).
  7. Write runs/pulse.json only if everything passes.
"""
import numpy as np, sys, os, json
from fractions import Fraction
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import sim
from export import export_pulse, certify

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, '..', 'runs')
CEIL = Fraction(573, 40)          # 14.325 == r + match_tol (inclusive L2 cap)

if len(sys.argv) < 3:
    print('usage: python finalize_tie.py <npy_file> <T>'); sys.exit(2)
f = sys.argv[1]; T = float(sys.argv[2])

p = np.load(os.path.join(RUNS, f))
if p.ndim == 2:
    rho, phi = p[:, 0], p[:, 1]
else:
    rho, phi = p[0::2], p[1::2]
n = len(rho)
print('file=%s  n=%d  T=%.4f' % (f, n, T))
print('rho in [%.6f, %.6f]  phi in [%.6f, %.6f]'
      % (rho.min(), rho.max(), phi.min(), phi.max()))

h = T / n
segs = [(h, om) for om in rho * np.exp(1j * phi)]

# --- continuous pulse ---
Y1, Y2 = sim.propagate(segs)
m = sim.metrics(Y1, Y2)
print('continuous: state2=%.3e deriv2=%.3e infid=%.3e'
      % (m['state_error2'], m['deriv_norm2'], m['infidelity']))
ok_c, _ = sim.feasible(Y1, Y2)
print('continuous feasible (strict):', ok_c)

# --- integer export ---
segs_int, Q, T_sum = export_pulse(segs, Q=2**46)
Texp = Fraction(T_sum, Q)
print('exported T = %d/%d = %.15f   <=14.325 ? %s'
      % (T_sum, Q, float(Texp), Texp <= CEIL))

# --- rounded pulse metrics ---
Y1r, Y2r = sim.propagate([(d / Q, (x + 1j * y) / Q) for d, x, y in segs_int])
mr = sim.metrics(Y1r, Y2r)
print('rounded:    state2=%.3e deriv2=%.3e infid=%.3e'
      % (mr['state_error2'], mr['deriv_norm2'], mr['infidelity']))
ok_r, _ = sim.feasible(Y1r, Y2r)
print('rounded feasible (strict):', ok_r)

if Texp > CEIL:
    print('STOP: exported T above the 14.325 ceiling -> would score L1.')
    sys.exit(1)
if not (ok_c and ok_r):
    print('NOTE: float pulse outside strict tolerances; official certify is the final judge.')

# --- official certification ---
okc = certify(segs_int, Q)
print('OFFICIAL certify:', okc)
if okc:
    outp = os.path.join(RUNS, 'pulse.json')
    with open(outp, 'w') as fh:
        json.dump({'scale': Q, 'segments': segs_int}, fh)
    print('WROTE %s   T=%.15f' % (outp, float(Texp)))
else:
    print('certify FAILED; pulse.json not written.')
    sys.exit(1)
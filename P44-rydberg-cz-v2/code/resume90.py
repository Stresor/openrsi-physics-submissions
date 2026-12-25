"""resume90.py — finish the bisection that the kernel crash interrupted.

campaign90.py crashed during bisection probe 9 (unchecked malloc in the old
p44fast.dll, since fixed with NULL checks). State at crash, replayed exactly
from the bracket arithmetic in the log: after probe 8 the bracket was
    (T_REC - 2.130859375e-8, T_REC - 2.12890625e-8]   width 1.95e-11 > 1e-11
with the best certifiable pulse = probe 7 (T_REC - 2.12890625e-8), saved as
win_bisect_T28637532630974259.2000000000000000_N2048.npz. Probe 9's warm run
was ok=False, but the crash hit during a noise restart, so fail_T/hi_T were
never updated and the bracket never formally closed.

This script (using the now NULL-checked kernel) re-runs the bisection loop
from that state. The single interrupted midpoint closes it: width drops to
9.77e-12 < 1e-11. If that midpoint turns out feasible it becomes a new, lower
record and is certified; otherwise probe 7 is confirmed optimal.
"""
import os
from fractions import Fraction

import numpy as np

import campaign90 as cm90

T_REC = cm90.T_REC
maxiter = 3 if cm90.SMOKE else 2000

# --- replay bisection arithmetic to the state after probe 8 -----------------
fail_T = T_REC - Fraction(25, 10 ** 9)     # sweep: delta 2.5e-8 infeasible
hi_T = T_REC - Fraction(2, 10 ** 8)        # sweep: delta 2e-8 last feasible
outcomes = [False, True, False, False, False, False, True, False]  # probes 1-8
for ok in outcomes:
    mid = (fail_T + hi_T) / 2
    if ok:
        hi_T = mid
    else:
        fail_T = mid
cm90.log('resume90: state after probe 8: bracket (%.15f, %.15f] width %.3e'
         % (float(fail_T), float(hi_T), float(hi_T - fail_T)))

# --- warm start = probe 7 (best certifiable pulse) --------------------------
best_npz = os.path.join(
    cm90.WIN_DIR,
    'win_bisect_T28637532630974259.2000000000000000_N2048.npz')
d = np.load(best_npz)
best_phi, best_s = d['phi'], d['s']
best_T = hi_T
new_best = False

# --- continue the bisection loop (the interrupted probe 9 closes it) --------
n_probes = 8
while (hi_T - fail_T) > Fraction(1, 10 ** 11) and n_probes < 20:
    mid = (fail_T + hi_T) / 2
    cm90.log('resume90: probe %d: T=%.15f' % (n_probes + 1, float(mid)))
    r = cm90.attempt(mid, best_phi, best_s, maxiter)
    n_probes += 1
    if r is not None:
        best_phi, best_s, hi_T = r[0], r[1], mid
        best_T = mid
        new_best = True
        fn = cm90.save_npz('bisect_resume', r[0], r[1], mid)
        cm90.log('resume90: feasible -> NEW best T=%.15f -> %s'
                 % (float(mid), fn))
    else:
        fail_T = mid
        cm90.log('resume90: infeasible (confirmed)')

width = hi_T - fail_T
cm90.log('resume90: bracket (%.15f, %.15f] width %.3e — %s'
         % (float(fail_T), float(hi_T), float(width),
            'CONVERGED (<1e-11)' if width <= Fraction(1, 10 ** 11) else 'OPEN'))

if not new_best:
    cm90.log('resume90: probe 7 (T=%.15f) confirmed optimal certifiable '
             'pulse; certified record stands' % float(best_T))
else:
    cm90.log('resume90: NEW lower feasible T=%.15f — certifying' % float(best_T))
    sub, Tq = cm90.export_submission(best_phi, best_s, best_T, 'cert_resume')
    if sub is not None:
        verdict = cm90.certify(sub)
        cm90.log('resume90: certify valid=%s score=%s segments=%s T_q=%s'
                 % (verdict.get('valid'), verdict.get('score'),
                    verdict.get('segments'), Tq))
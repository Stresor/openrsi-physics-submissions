"""certify90.py — certify the saved winners90 pulses below the #90 record.

campaign90.py crashed in the native C kernel during an *exploratory noise
restart* (bisection probe 9) AFTER the derivative fold was already bracketed
and after all feasible winners were saved to winners90/.  The warm-start
winners themselves came from clean L-BFGS runs, so the saved npz files are
valid.  This script re-opens Phase 3: it loads every win_*.npz, sorts by T
ascending, requantises the smallest few to official integer pulse.json and
runs the official local checker, stopping at the first pulse it validates
with T < T_REC.

Certification uses the interval-solver checker only (no C kernel), so it is
unaffected by the kernel crash.
"""
import glob
import os
from fractions import Fraction

import numpy as np

import campaign90 as cm90


def main():
    files = glob.glob(os.path.join(cm90.WIN_DIR, 'win_*.npz'))
    winners = []
    for fn in files:
        d = np.load(fn)
        winners.append((float(d['T']), d['phi'], d['s'], os.path.basename(fn)))
    winners.sort(key=lambda w: w[0])
    if not winners:
        cm90.log('certify90: no winners found')
        return
    cm90.log('certify90: %d winners; smallest T=%.15f (record=%.15f)'
             % (len(winners), winners[0][0], float(cm90.T_REC)))
    for i, (Tf, phi, s, fn) in enumerate(winners[:5]):
        sub, Tq = cm90.export_submission(phi, s, Tf, 'cert90_%d' % i)
        if sub is None:
            cm90.log('certify90 #%d (%s): export skipped (Tq >= record)' % (i, fn))
            continue
        cm90.log('certify90 #%d: %s -> T_q=%s=%.15f' % (i, fn, Tq, float(Tq)))
        try:
            verdict = cm90.certify(sub)
        except Exception as e:  # noqa: BLE001
            cm90.log('certify90 #%d: checker error %r' % (i, e))
            continue
        cm90.log('certify90 #%d: valid=%s milestone=%s score=%s segments=%s '
                 'state_err2=%s deriv_norm=%s infid=%s'
                 % (i, verdict.get('valid'), verdict.get('milestone'),
                    verdict.get('score'), verdict.get('segments'),
                    verdict.get('state_error2_upper'),
                    verdict.get('derivative_norm_upper'),
                    verdict.get('infidelity_upper')))
        dur = verdict.get('duration_exact', '')
        if verdict.get('valid') and '/' in dur:
            num, den = dur.split('/')
            if Fraction(int(num), int(den)) < cm90.T_REC:
                cm90.log('*** NEW RECORD CERTIFIED: T = %s = %.15f < %s ***'
                         % (Tq, float(Tq), cm90.T_REC))
                return
    cm90.log('certify90: no winner certified below the record')


if __name__ == '__main__':
    main()
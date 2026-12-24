# Task 12 -- attractor diagnosis.
#
# Campaign v3 found a reproducible attractor: 14 jobs (F3_* low-q homotopy and
# G3_* random packets) all terminate at bb84 q=0.1179127 Ic=1.0523e-07 and
# 2pauli q=0.1174956 Ic=2.6969e-08, far below the stop threshold and without
# exhausting steps. The Newton target must have collapsed (ic/slope < 5e-8 ->
# rounds to noise) or the slope died -- i.e. the homotopy hit a fold.
#
# Question: is this branch's true q_zero above the frontier (bb84 0.123560526,
# 2pauli 0.1225781872) -- a genuine improvement -- or a dead end?
#
# Phase 1: sweep the frozen attractor state over q; find where its I_c crosses 0.
# Phase 2: warm-started adaptive homotopy crawl (re-optimizing at each q) to
#          follow the branch past any fold the Newton push could not cross.
#
# Detached launch (BLAS single-thread env REQUIRED before Start-Process):
#   Start-Process python -ArgumentList 'attractor_probe.py' -WindowStyle Hidden ...
# Output: work/campaign/logs/attractor_probe.log

import sys, os, math, time
from pathlib import Path
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, str(Path(__file__).parent))
import campaign as C
from modular import reduced

LOG = C.LOGS / 'attractor_probe.log'


def log(msg):
    line = f'{time.strftime("%m-%d %H:%M:%S")} {msg}'
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as fh:
        fh.write(line + '\n')


def family_state(full, origin, positions, period=3):
    """Project a saved (2, size+1) family state back onto family coefficients."""
    state = np.zeros(len(positions))
    for slot in range(2):
        active = np.flatnonzero(origin == slot)
        segment = full[:, slot::period]
        direction = segment[:, int(np.argmax(np.linalg.norm(segment, axis=0)))]
        coeff = direction @ segment / np.linalg.norm(direction)
        length = min(len(active), len(coeff))
        state[active[:length]] = coeff[:length]
    return state / np.linalg.norm(state)


def probe(channel, tag, q0, q_end):
    t0 = time.time()
    full = np.load(C.OUT / f'{channel}_{tag}_full.npy').reshape(2, -1)
    loss, origin, positions = reduced(64, channel, q0, 3, [0, 1])
    state = family_state(full, origin, positions)
    ic_fixed = -loss(state)[0]
    log(f'### {channel} {tag}: start q={q0:.7f} Ic_fixed={ic_fixed:+.4e}')

    # Phase 1 -- frozen-state sweep (cheap; no re-optimization).
    q = q0
    crossings = []
    while q < q_end:
        q = round(q + 5e-5, 7)
        loss, _, _ = reduced(64, channel, q, 3, [0, 1])
        ic = -loss(state)[0]
        if ic < 0:
            crossings.append(q)
            log(f'  {channel} frozen Ic crosses 0 at q~{q:.7f} (Ic={ic:+.3e}); '
                f'sweep stops here')
            break
        if abs(q - q0) % 0.001 < 5e-5:
            log(f'  {channel} q={q:.7f} Ic_fixed={ic:+.4e}')
    else:
        log(f'  {channel} frozen Ic still positive at q_end={q:.7f}')
        crossings.append(q_end)
    # Phase 2 -- warm-started adaptive crawl with re-optimization.
    log(f'### {channel} {tag}: optimized crawl from q={q0:.7f} toward {q_end:.7f}')
    loss, origin, positions = reduced(64, channel, q0, 3, [0, 1])
    best = None
    nsteps = 0
    while q < q_end and nsteps < 120:
        nsteps += 1
        result = minimize(lambda v: (40.0 * loss(v)[0], 40.0 * loss(v)[1]),
                          state, method='BFGS', jac=True,
                          options={'gtol': 1e-10, 'maxiter': 350})
        state = result.x / np.linalg.norm(result.x)
        ic = -loss(state)[0]
        log(f'  {channel} crawl q={q:.7f} Ic_opt={ic:+.4e} nit={result.nit} '
            f'{time.time() - t0:.0f}s')
        if ic > 0 and (best is None or q > best[0]):
            best = (q, ic, state.copy())
        if ic < -1e-4:
            log(f'  {channel} crawl: I_c went negative at q={q:.7f}; branch ends')
            break
        loss2, _, _ = reduced(64, channel, q + 1e-6, 3, [0, 1])
        ic2 = -loss2(state)[0]
        slope = (ic - ic2) * 1e6
        if slope <= 0:
            dq = 1e-6          # Newton failed: crawl
        else:
            dq = min(0.0004, max(1e-7, 0.4 * ic / slope))
        dq = round(dq, 7)
        qn = round(q + dq, 7)
        if dq <= 0 or qn <= q:
            log(f'  {channel} crawl: no progress at q={q:.7f} (dq={dq})')
            break
        q = qn
        loss, origin, positions = reduced(64, channel, q, 3, [0, 1])

    if best and best[0] > q0 + 1e-9:
        log(f'BEST {channel} attractor-branch q={best[0]:.9f} Ic={best[1]:.4e} '
            f'(start was {q0:.7f})')
    else:
        log(f'VERDICT {channel}: attractor branch does not extend above q={q0:.7f}')
    log(f'### {channel} {tag} done in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    log('attractor probe launched')
    probe('bb84', 'G3_26', 0.1179127, 0.1246)
    probe('2pauli', 'G3_27', 0.1174956, 0.1236)
    log('attractor probe finished')
"""Export float pulse segments to an integer pulse.json and certify locally
with the official interval solver."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, r'C:\Users\Alex\Documents\Strata\Workspace\pc\p44_rydberg\checker')
import sim
from files import interval_solver as isolver


def _round_to_disk(x, y, Q):
    """Nearest integer point to (x, y) with x^2 + y^2 <= Q^2 (exact ints).
    Error <= ~2 units; unlike multiplicative shrinking this is Q-independent
    only in *relative* terms ~1/Q, which is what near-fold pulses need."""
    if x * x + y * y <= Q * Q:
        return x, y
    import math
    s = Q / math.hypot(float(x), float(y))
    x = int(round(x * s))
    y = int(round(y * s))
    # walk inward one unit at a time until exactly inside the disk
    while x * x + y * y > Q * Q:
        if abs(x) >= abs(y):
            x += -1 if x > 0 else 1
        else:
            y += -1 if y > 0 else 1
    return x, y


def export_pulse(segs, Q=2**46):
    """Round (h, omega) segments onto the integer grid scale=Q.
    Returns (segments, scale, T_int)."""
    assert Q <= 10**18
    out = []
    T_sum = 0
    for h, om in segs:
        d = int(round(h * Q))
        d = max(1, d)
        x, y = _round_to_disk(int(round(om.real * Q)),
                              int(round(om.imag * Q)), Q)
        out.append([d, x, y])
        T_sum += d
    assert T_sum <= 40 * Q, 'total duration exceeds 40'
    return out, Q, T_sum


def float_segs_from_int(segs, scale):
    return [(d / scale, (x + 1j * y) / scale) for d, x, y in segs]


def certify(segs_int, scale, verbose=True):
    """Run the official interval solver at the checker's two resolutions."""
    y1, S1, n1 = isolver.propagate(segs_int, scale, 256, 1)
    m1 = isolver.metrics(y1, S1)
    y2, S2, n2 = isolver.propagate(segs_int, scale, 320, 2)
    m2 = isolver.metrics(y2, S2)
    inter = isolver.intersect(y1, S1, y2, S2)
    ok = inter and isolver.passes(m1, S1) and isolver.passes(m2, S2)
    if verbose:
        print(f'intersect={inter} passes={ok}')
        for name, m, S in (('256x1', m1, S1), ('320x2', m2, S2)):
            print(f'  {name}: state2={m["state_error2"]/S**2:.3e} '
                  f'deriv_norm={(m["derivative_error2"]/S**2)**0.5:.3e} '
                  f'infid={m["infidelity_numerator"]/(16*S**2):.3e}')
    return ok


if __name__ == '__main__':
    # quick self-test on the reference pulse: round-trip through integers
    with open(r'C:\Users\Alex\Documents\Strata\Workspace\pc\p44_rydberg\package\tasks\rydberg-robust-cz\solution\submission\pulse.json') as f:
        ref = json.load(f)
    ok = certify(ref['segments'], ref['scale'])
    print('reference certification:', 'PASS' if ok else 'FAIL')
"""Rational-q refinement for a fixed rank-2 state.

For a saved Y-basis state (2,65), float I_c(q) is smooth and decreasing near the
threshold. We locate q_zero (I_c=0) and, for a chosen safety margin, the largest
rational q (denominator <= 1e7) whose float I_c stays >= margin. Writes a
submission-format JSON using the record's export convention (full @ rotation.conj(),
rows stacked real/imag).
"""
import sys, json, math
from fractions import Fraction
from pathlib import Path
import numpy as np

REFS = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\refs\opb-p12-bb84-threshold-l3-main\src')
sys.path.insert(0, str(REFS))
from search import rotation, kernel, objective  # noqa: E402

N = 64
MAX_DEN = 10 ** 7


def ic_at(channel, q, vec):
    op, dims = kernel(N, channel, float(q))
    return -objective(vec, op, dims)[0]


def bracket(channel, vec, margin, q_center):
    lo, hi = q_center - 1e-6, q_center + 1e-6
    # expand until f(lo) > margin > f(hi)
    for _ in range(40):
        if ic_at(channel, lo, vec) <= margin:
            lo -= 1e-6
        else:
            break
    for _ in range(40):
        if ic_at(channel, hi, vec) >= margin:
            hi += 1e-6
        else:
            break
    return lo, hi


def bisect(channel, vec, target, lo, hi, iters=70):
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        if ic_at(channel, mid, vec) > target:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def largest_rational_leq(x, max_den=MAX_DEN):
    """Largest p/d <= x with d <= max_den, close to x (within ~1e-13).

    limit_denominator gives the closest fraction with d <= max_den; near x~0.12
    the Farey(max_den) spacing is ~1e-14, so it is already within ~5e-15. If it
    rounds above x, re-query a value just below x (dense Farey guarantees a
    fraction <= x arbitrarily close). The old numerator-decrement bug stepped by
    1/denominator (~1e-7), overshooting far below x.
    """
    xf = Fraction(x)
    frac = xf.limit_denominator(max_den)
    if frac <= xf:
        return frac
    eps = Fraction(1, 10 ** 13)
    for _ in range(60):
        cand = (xf - eps).limit_denominator(max_den)
        if cand <= xf:
            return cand
        eps *= 4
        if eps > Fraction(1, 10 ** 6):
            break
    # fallback: exact floor at max_den (<= x, within 1/max_den)
    return Fraction(xf.numerator * max_den // xf.denominator, max_den)


def refine(channel, npy_path, q_stop, margin, record_q):
    vec = np.load(str(npy_path)).astype(float)  # flat (130,) C-order
    lo, hi = bracket(channel, vec, margin, q_stop)
    q_margin = bisect(channel, vec, margin, lo, hi)
    q_zero = bisect(channel, vec, 0.0, q_margin, hi) if ic_at(channel, hi, vec) < 0 else q_margin
    q_frac = largest_rational_leq(q_margin)
    ic_frac = ic_at(channel, float(q_frac), vec)
    qf = float(q_frac)
    return dict(channel=channel, file=Path(npy_path).name, q_stop=q_stop,
                margin=margin, q_margin=q_margin, q_zero=q_zero,
                q_frac=str(q_frac), q_frac_float=qf, ic_at_frac=ic_frac,
                above_record=qf - record_q)


def main():
    # channel, list of (npy_path, q_stop), record_q
    jobs = [
        ('bb84', [
            (r'..\campaign\out\bb84_B26_full.npy', 0.1235605),
            (r'..\campaign\out\bb84_B08_full.npy', 0.1235605),
            (r'..\campaign\out\bb84_B10_full.npy', 0.1235605),
            (r'..\campaign\out\bb84_B20_full.npy', 0.1235605),
            (r'..\campaign\out\bb84_B12_full.npy', 0.1235604),
            (r'..\campaign\out\bb84_B16_full.npy', 0.1235604),
            (r'..\campaign\out\bb84_B22_full.npy', 0.1235604),
            (r'..\campaign\out\bb84_B02_full.npy', 0.1235604),
            (r'..\campaign\out\bb84_B06_full.npy', 0.1235604),
            (r'..\campaign\out\bb84_bb84_A01_rec_low_full.npy', 0.1235604),
        ], 0.123560437),
        ('2pauli', [
            (r'..\campaign\out\2pauli_B03_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_B21_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_B19_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_B09_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_B05_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_2pauli_A01_rec_full.npy', 0.1225781),
            (r'..\campaign\out\2pauli_2pauli_A01_rec_low_full.npy', 0.1225781),
        ], 0.122578125),
    ]
    margin = float(sys.argv[1]) if len(sys.argv) > 1 else 2e-11
    results = []
    for channel, cands, rec_q in jobs:
        for npy, q_stop in cands:
            p = Path(__file__).resolve().parent / npy
            if not p.exists():
                print(f'MISSING {p}')
                continue
            r = refine(channel, p, q_stop, margin, rec_q)
            results.append(r)
            print(f"{channel:8s} {r['file']:24s} q_stop={q_stop:.9f} "
                  f"q_frac={r['q_frac']:>22s} ({r['q_frac_float']:.12f}) "
                  f"Ic={r['ic_at_frac']:.3e} above_rec={r['above_record']:+.3e} "
                  f"q_zero={r['q_zero']:.10f}")
    # best per channel by q_frac_float
    best = {}
    for r in results:
        c = r['channel']
        if c not in best or r['q_frac_float'] > best[c]['q_frac_float']:
            best[c] = r
    print('\n=== BEST PER CHANNEL ===')
    for c, r in best.items():
        print(f"{c}: q={r['q_frac']} ic={r['ic_at_frac']:.3e} above_record={r['above_record']:+.3e}")
    with open(Path(__file__).resolve().parent / 'refine_results.json', 'w') as fh:
        json.dump(dict(margin=margin, results=results,
                       best={c: {k: v for k, v in r.items()} for c, r in best.items()}),
                  fh, indent=2, default=str)


if __name__ == '__main__':
    main()
"""Focused rational-q refinement: best state per channel at a safe margin.

margin=3e-11 chosen from certification evidence: interval slack ~2.54e-11
(record lo=8.11e-13 at I_c=2.64e-11; B08 lo=-5.18e-12 at I_c=2e-11), so
I_c=3e-11 -> lo ~ +4.6e-12, ~5.7x the record's own certified slack.
Writes refine_focus.json in the same schema build_submission.py expects.
"""
import sys, json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from refine_q import ic_at, bracket, bisect, largest_rational_leq  # noqa: E402

OUT = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\work\campaign\out')
JOBS = [
    ('bb84',   OUT / 'bb84_B26_full.npy',   0.1235605, 0.123560437),
    ('2pauli', OUT / '2pauli_B03_full.npy', 0.1225781, 0.122578125),
]


def main():
    margin = float(sys.argv[1]) if len(sys.argv) > 1 else 3e-11
    results = []
    for ch, npy, q_stop, rec in JOBS:
        if not npy.exists():
            print(f'MISSING {npy}')
            continue
        vec = np.load(str(npy)).astype(float)
        lo, hi = bracket(ch, vec, margin, q_stop)
        q_margin = bisect(ch, vec, margin, lo, hi)
        q_zero = bisect(ch, vec, 0.0, q_margin, hi) if ic_at(ch, hi, vec) < 0 else q_margin
        q_frac = largest_rational_leq(q_margin)
        qf = float(q_frac)
        ic = ic_at(ch, qf, vec)
        r = dict(channel=ch, file=npy.name, q_stop=q_stop, margin=margin,
                 q_margin=q_margin, q_zero=q_zero, q_frac=str(q_frac),
                 q_frac_float=qf, ic_at_frac=ic, above_record=qf - rec)
        results.append(r)
        print(f"{ch:8s} q_margin={q_margin:.12f} q_frac={str(q_frac):>22s} "
              f"({qf:.12f}) Ic={ic:.4e} above_rec={qf - rec:+.3e} q_zero={q_zero:.10f}")
    best = {}
    for r in results:
        c = r['channel']
        if c not in best or r['q_frac_float'] > best[c]['q_frac_float']:
            best[c] = r
    print('\n=== BEST PER CHANNEL ===')
    for c, r in best.items():
        print(f"{c}: q={r['q_frac']} ic={r['ic_at_frac']:.4e} above_record={r['above_record']:+.3e}")
    with open(HERE / 'refine_focus.json', 'w') as fh:
        json.dump(dict(margin=margin, results=results, best=best), fh, indent=2, default=str)
    print(f"\nwrote {HERE / 'refine_focus.json'}")


if __name__ == '__main__':
    main()
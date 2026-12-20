#!/usr/bin/env python3
"""Wave 4 for Physics Commons problem 19 (own search).

NEW move classes vs wave 3: block flips (contiguous segment flips, exact
delta) + sampled 3-flips (exact delta), inside VND descent and ILS, plus
block-flip kicks. Four intensify from OWN bests, two explore fresh basins
at 455, two at 493. 2 BLAS threads per worker (8 workers = 16).
"""
import os
import subprocess
import sys

SECONDS = 5400  # 90 minutes

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

INIT_455 = 'results/best_455_k704.json'    # own best E=19375
INIT_493 = 'results/best_493_c493_5.json'  # own best E=23526

# (length, seed, tag, kick_lo, kick_hi, revert, bmax, init_file_or_None)
CONFIGS = [
    (455, 501, 'v501', 4, 25, 400, 60, INIT_455),
    (455, 502, 'v502', 8, 40, 400, 80, INIT_455),
    (455, 503, 'v503', 4, 25, 600, 40, INIT_455),
    (455, 504, 'v504', 15, 60, 300, 100, INIT_455),
    (455, 505, 'v505', 4, 25, 400, 60, None),
    (455, 506, 'v506', 20, 70, 400, 80, None),
    (493, 507, 'v507', 4, 25, 400, 60, INIT_493),
    (493, 508, 'v508', 10, 50, 300, 80, INIT_493),
]


def main():
    procs = []
    for (length, seed, tag, klo, khi, rev, bmax, init) in CONFIGS:
        cmd = [sys.executable, 'labs_vnd.py',
               '--length', str(length),
               '--seed', str(seed),
               '--seconds', str(SECONDS),
               '--outdir', 'results',
               '--tag', tag,
               '--kick-lo', str(klo),
               '--kick-hi', str(khi),
               '--revert', str(rev),
               '--bmax', str(bmax)]
        if init:
            cmd += ['--init', init]
        p = subprocess.Popen(cmd)
        procs.append((tag, p))
        print(f'launched {tag}: length={length} seed={seed} '
              f'kick={klo}-{khi} revert={rev} bmax={bmax} '
              f'init={"own-best" if init else "random"}', flush=True)
    print(f'waiting for {len(procs)} workers ({SECONDS}s each)...', flush=True)
    for tag, p in procs:
        rc = p.wait()
        print(f'{tag} exited rc={rc}', flush=True)
    print('wave 4 (VND block/3-flip) done', flush=True)


if __name__ == '__main__':
    main()
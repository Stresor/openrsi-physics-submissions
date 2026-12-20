#!/usr/bin/env python3
"""Wave 5 for Physics Commons problem 19 (own search).

NEW approach vs waves 1-4: dual-step style from arXiv:2409.07222 method
prose only (no tables/strings):
  - skew workers: search restricted to skew-symmetric odd-length class
    (s[k+i] = (-1)^i s[k-i]) which zeroes all odd lags; ILS with
    skew-preserving flips (labs_dual.py --mode skew).
  - pq workers: best-first priority-queue refinement over the unrestricted
    1-flip space with seen-hash dedup + rotations of new bests
    (labs_dual.py --mode pq).
6 skew (4x n=455, 2x n=493), 2 PQ refinements from OWN bests.
2 BLAS threads per worker (8 workers = 16).
"""
import os
import subprocess
import sys

SECONDS = 32400  # 9 hours, overnight

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

INIT_455 = 'results/best_455_k704.json'    # own best E=19375
INIT_493 = 'results/best_493_c493_5.json'  # own best E=23526
SMOKE_455 = 'results/best_455_smoke.json'  # skew smoke E=20675

# (mode, length, seed, tag, revert, init_file_or_None)
CONFIGS = [
    ('skew', 455, 601, 'd601', 300, None),
    ('skew', 455, 602, 'd602', 600, None),
    ('skew', 455, 603, 'd603', 200, None),
    ('skew', 455, 608, 'd608', 400, SMOKE_455),
    ('skew', 493, 604, 'd604', 400, None),
    ('skew', 493, 605, 'd605', 300, None),
    ('pq',   455, 606, 'd606', 0, INIT_455),
    ('pq',   493, 607, 'd607', 0, INIT_493),
]


def main():
    procs = []
    for (mode, length, seed, tag, rev, init) in CONFIGS:
        cmd = [sys.executable, 'labs_dual.py',
               '--mode', mode,
               '--length', str(length),
               '--seed', str(seed),
               '--seconds', str(SECONDS),
               '--outdir', 'results',
               '--tag', tag,
               '--revert', str(rev)]
        if init:
            cmd += ['--init', init]
        p = subprocess.Popen(cmd)
        procs.append((tag, p))
        print(f'launched {tag}: mode={mode} length={length} seed={seed} '
              f'revert={rev} init={"file" if init else "random"}', flush=True)
    print(f'waiting for {len(procs)} workers ({SECONDS}s each)...', flush=True)
    for tag, p in procs:
        rc = p.wait()
        print(f'{tag} exited rc={rc}', flush=True)
    print('wave 5 (dual-step skew/PQ) done', flush=True)


if __name__ == '__main__':
    main()
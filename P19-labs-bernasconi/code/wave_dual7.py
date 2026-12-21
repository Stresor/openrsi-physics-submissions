#!/usr/bin/env python3
"""Wave 7 for Physics Commons problem 19 (2026-12-21, launched ~00:30 MSK).

Context: campaign bests are 455 -> E=18667 (p617, PQ) and 493 -> E=21510
(s626, fresh skew). Wave 6 lessons: fresh skew starts keep paying (s626 broke
the 493 wall); PQ-from-best and skew-from-best plateaued at the seed value.

This wave (21600 s = 6 h):
  - 3 fresh skew @455 (fresh starts were the historically productive line)
  - 1 skew @455 seeded from own 18667 (intensification)
  - 1 skew @493 seeded from own 21510, 1 fresh skew @493
  - 2 memory-capped PQ refinements from the own bests
"""
import os
import subprocess
import sys

SECONDS = 21600  # 6 hours

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

BEST_455 = 'results/best_455_p617.json'   # own best E=18667
BEST_493 = 'results/best_493_s626.json'  # own best E=21510

# (mode, length, seed, tag, revert, init_file_or_None)
CONFIGS = [
    ('skew', 455, 631, 's631', 300, None),
    ('skew', 455, 632, 's632', 600, None),
    ('skew', 455, 633, 's633', 200, None),
    ('skew', 455, 634, 's634', 400, BEST_455),
    ('skew', 493, 635, 's635', 400, BEST_493),
    ('skew', 493, 636, 's636', 300, None),
    ('pq',   455, 637, 'p637', 0, BEST_455),
    ('pq',   493, 638, 'p638', 0, BEST_493),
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
    print('wave 7 (dual-step skew/PQ) done', flush=True)


if __name__ == '__main__':
    main()
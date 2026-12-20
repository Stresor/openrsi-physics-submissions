#!/usr/bin/env python3
"""Wave 6 for Physics Commons problem 19 (2026-12-20, launched ~08:55 MSK).

Context: campaign bests are 455 -> E=18667 (p617, PQ) and 493 -> E=22430
(s615, fresh skew). Wave 5b lessons: fresh skew starts and PQ-from-best are
the productive lines; skew @493 fresh also paid (s615 -> 22430).

This wave (21600 s = 6 h, ends ~14:55 MSK):
  - 3 fresh skew @455 (fresh starts were the historically productive line)
  - 1 skew @455 seeded from own 18667 (intensification)
  - 1 skew @493 seeded from own 22430, 1 fresh skew @493
  - 2 memory-capped PQ refinements from the own bests (p617 pattern won @455)
"""
import os
import subprocess
import sys

SECONDS = 21600  # 6 hours

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

BEST_455 = 'results/best_455_p617.json'   # own best E=18667
BEST_493 = 'results/best_493_s615.json'  # own best E=22430

# (mode, length, seed, tag, revert, init_file_or_None)
CONFIGS = [
    ('skew', 455, 621, 's621', 300, None),
    ('skew', 455, 622, 's622', 600, None),
    ('skew', 455, 623, 's623', 200, None),
    ('skew', 455, 624, 's624', 400, BEST_455),
    ('skew', 493, 625, 's625', 400, BEST_493),
    ('skew', 493, 626, 's626', 300, None),
    ('pq',   455, 627, 'p627', 0, BEST_455),
    ('pq',   493, 628, 'p628', 0, BEST_493),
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
    print('wave 6 (dual-step skew/PQ) done', flush=True)


if __name__ == '__main__':
    main()
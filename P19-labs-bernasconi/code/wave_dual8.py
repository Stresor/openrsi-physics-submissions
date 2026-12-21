# -*- coding: utf-8 -*-
"""Wave 8 for Physics Commons problem 19 (2026-12-21, launched ~06:15 MSK).

Context: campaign bests are 455 -> E=18387 (s632, fresh skew) and 493 ->
E=21510 (s626, fresh skew). Lesson of waves 6-7: fresh skew starts keep
paying; skew/PQ seeded from the own best plateau at the seed value (s634
18683 > seed 18667; s635/p637/p638 stayed at their seeds). So this wave is
fresh-skew-heavy.

Wave 7 workers stopped early (~03:08 MSK) with no error output; wave 8 keeps
the same 6 h budget but the launcher also re-checks worker liveness.

This wave (21600 s = 6 h):
  - 4 fresh skew @455 (diverse revert budgets)
  - 1 skew @455 seeded from own 18387 (cheap intensification)
  - 2 fresh skew @493
  - 1 skew @493 seeded from own 21510
"""
import os
import subprocess
import sys

SECONDS = 21600  # 6 hours

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

BEST_455 = 'results/best_455_s632.json'   # own best E=18387
BEST_493 = 'results/best_493_s626.json'  # own best E=21510

# (mode, length, seed, tag, revert, init_file_or_None)
CONFIGS = [
    ('skew', 455, 641, 's641', 300, None),
    ('skew', 455, 642, 's642', 600, None),
    ('skew', 455, 643, 's643', 900, None),
    ('skew', 455, 644, 's644', 200, None),
    ('skew', 455, 645, 's645', 400, BEST_455),
    ('skew', 493, 646, 's646', 300, None),
    ('skew', 493, 647, 's647', 600, None),
    ('skew', 493, 648, 's648', 400, BEST_493),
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
    print('wave 8 (dual-step skew) done', flush=True)


if __name__ == '__main__':
    main()
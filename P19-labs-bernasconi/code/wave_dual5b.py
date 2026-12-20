#!/usr/bin/env python3
"""Wave 5b for Physics Commons problem 19 — relaunch after the wave-5 OOM.

Wave 5 (19:41) found big gains before dying at ~21:00 from system-wide memory
exhaustion (unbounded seen set in the PQ workers):
  - skew ILS @455: 19375 -> 18683 (d602, fresh start) and 19147 (d603)
  - PQ @455: 19375 -> 18759 (d606r); 90s smoke from 18683 already hit 18667
  - skew @493: 23526 -> 23054 (d604)
labs_dual.py run_pq is now memory-capped (seen_cap=15M, pq_cap=400k).

This wave (21600 s = 6 h, ends ~04:35 MSK):
  - 3 fresh skew @455 (fresh starts were the productive line)
  - 1 skew @455 seeded from own 18683 (intensification)
  - 1 skew @493 seeded from own 23054, 1 fresh skew @493
  - 2 memory-capped PQ refinements from the new own bests
"""
import os
import subprocess
import sys

SECONDS = 21600  # 6 hours

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '2'

BEST_455 = 'results/best_455_d602.json'   # own best E=18683
BEST_493 = 'results/best_493_d604.json'  # own best E=23054

# (mode, length, seed, tag, revert, init_file_or_None)
CONFIGS = [
    ('skew', 455, 611, 's611', 300, None),
    ('skew', 455, 612, 's612', 600, None),
    ('skew', 455, 613, 's613', 200, None),
    ('skew', 455, 614, 's614', 400, BEST_455),
    ('skew', 493, 615, 's615', 400, BEST_493),
    ('skew', 493, 616, 's616', 300, None),
    ('pq',   455, 617, 'p617', 0, BEST_455),
    ('pq',   493, 618, 'p618', 0, BEST_493),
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
    print('wave 5b (dual-step skew/PQ) done', flush=True)


if __name__ == '__main__':
    main()
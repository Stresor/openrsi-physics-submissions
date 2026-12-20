#!/usr/bin/env python3
"""Wave 2 for Physics Commons problem 19 (own search).

ILS workers, memory-safe (single-threaded BLAS). Six intensify from OWN
previous bests (--init), two explore fresh random basins.
"""
import json
import os
import subprocess
import sys

SECONDS = 2700  # 45 minutes

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

INIT_455 = 'results/best_455_k704.json'    # own best E=19375
INIT_493 = 'results/best_493_c493_5.json'  # own best E=23526

# (length, seed, tag, T, kick_lo, kick_hi, revert, init_file_or_None)
CONFIGS = [
    (455, 201, 'w201', 96, 4, 25, 400, INIT_455),
    (455, 202, 'w202', 96, 8, 40, 400, INIT_455),
    (455, 203, 'w203', 64, 4, 25, 600, INIT_455),
    (455, 204, 'w204', 128, 6, 30, 300, INIT_455),
    (455, 205, 'w205', 96, 4, 25, 400, None),
    (455, 206, 'w206', 48, 15, 60, 400, None),
    (493, 211, 'w211', 96, 4, 25, 400, INIT_493),
    (493, 212, 'w212', 64, 10, 50, 300, INIT_493),
]


def main():
    procs = []
    for (length, seed, tag, T, klo, khi, rev, init) in CONFIGS:
        cmd = [sys.executable, 'labs_ils.py',
               '--length', str(length),
               '--seed', str(seed),
               '--seconds', str(SECONDS),
               '--outdir', 'results',
               '--tag', tag,
               '--T', str(T),
               '--kick-lo', str(klo),
               '--kick-hi', str(khi),
               '--revert', str(rev)]
        if init:
            cmd += ['--init', init]
        p = subprocess.Popen(cmd)
        procs.append((tag, p))
        print(f'launched {tag}: length={length} seed={seed} T={T} '
              f'kick={klo}-{khi} revert={rev} '
              f'init={"own-best" if init else "random"}', flush=True)
    print(f'waiting for {len(procs)} workers ({SECONDS}s each)...', flush=True)
    for tag, p in procs:
        rc = p.wait()
        print(f'{tag} exited rc={rc}', flush=True)
    print('wave 2 done', flush=True)


if __name__ == '__main__':
    main()
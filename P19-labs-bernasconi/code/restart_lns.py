#!/usr/bin/env python3
"""Restart dead LNS workers with single-threaded BLAS (memory-safe).

The first LNS wave lost 5 of 6 workers to commit-memory exhaustion while
the Strata harness held ~31.6 GB. With OPENBLAS_NUM_THREADS=1 each worker
commits far less, so the machine can host them alongside the live ILS wave.
"""
import os
import subprocess
import sys

SECONDS = 2400  # 40 minutes (fits inside current wave window)

for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[var] = '1'

# (length, seed, L, tag)
CONFIGS = [
    (455, 901, 14, 'l901'),
    (455, 903, 18, 'l903'),
    (493, 911, 14, 'l911'),
    (493, 912, 16, 'l912'),
    (493, 913, 18, 'l913'),
]


def main():
    procs = []
    for (length, seed, L, tag) in CONFIGS:
        cmd = [sys.executable, 'labs_lns.py',
               '--length', str(length),
               '--seed', str(seed),
               '--seconds', str(SECONDS),
               '--outdir', 'results',
               '--tag', tag,
               '--L', str(L),
               '--segs', '8',
               '--stall', '40']
        p = subprocess.Popen(cmd)
        procs.append((tag, p))
        print(f'launched {tag}: length={length} seed={seed} L={L}', flush=True)
    print(f'waiting for {len(procs)} workers ({SECONDS}s each)...', flush=True)
    for tag, p in procs:
        rc = p.wait()
        print(f'{tag} exited rc={rc}', flush=True)
    print('lns restart done', flush=True)


if __name__ == '__main__':
    main()
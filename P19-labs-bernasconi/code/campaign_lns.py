#!/usr/bin/env python3
"""LNS campaign for Physics Commons problem 19 (own search).

Launches labs_lns.py workers with varied segment lengths L for both target
lengths. Each worker writes results/best_<n>_<tag>.json on improvement.
"""
import subprocess
import sys

SECONDS = 2700  # 45 minutes

# (length, seed, L, tag)
CONFIGS = [
    (455, 901, 14, 'l901'),
    (455, 902, 16, 'l902'),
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
    print('lns campaign done', flush=True)


if __name__ == '__main__':
    main()
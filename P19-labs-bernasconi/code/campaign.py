#!/usr/bin/env python3
"""Diverse ILS campaign for Physics Commons problem 19 (own search).

Launches several labs_ils.py workers with varied parameters so the campaign
is not a repeat of the earlier (plateaued) run. Each worker writes its own
results/best_<n>_<tag>.json whenever it improves.
"""
import subprocess
import sys

SECONDS = 2700  # 45 minutes per worker

# (length, seed, T, kick_lo, kick_hi, revert, tag)
CONFIGS = [
    (455, 701, 48, 4, 25, 200, 'k701'),
    (455, 702, 64, 6, 35, 200, 'k702'),
    (455, 703, 48, 10, 50, 300, 'k703'),
    (455, 704, 96, 4, 25, 400, 'k704'),
    (493, 801, 48, 4, 25, 200, 'k801'),
    (493, 802, 64, 6, 35, 200, 'k802'),
    (493, 803, 48, 10, 50, 300, 'k803'),
    (493, 804, 96, 4, 25, 400, 'k804'),
]


def main():
    procs = []
    for (length, seed, T, klo, khi, rev, tag) in CONFIGS:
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
        p = subprocess.Popen(cmd)
        procs.append((tag, p))
        print(f'launched {tag}: length={length} seed={seed} T={T} '
              f'kick={klo}-{khi} revert={rev}', flush=True)
    print(f'waiting for {len(procs)} workers ({SECONDS}s each)...', flush=True)
    for tag, p in procs:
        rc = p.wait()
        print(f'{tag} exited rc={rc}', flush=True)
    print('campaign done', flush=True)


if __name__ == '__main__':
    main()
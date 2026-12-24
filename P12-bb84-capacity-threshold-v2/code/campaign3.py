# Task 12 (bb84-capacity-threshold-v2) search campaign -- v3.
#
# Goal: push q_zero beyond v2's best (bb84 B26 q_zero=0.123560526,
# 2pauli B03 q_zero=0.1225781872) to earn a larger certified margin over
# record #1251. v2 established that the period-3 [0,1] residue family is the
# clear frontier (p2 -> 0.12218, p4 -> 0.12336, p3[1,2] -> 0.1031), so v3 digs
# deeper INSIDE that family plus a few escape hatches:
#   E) perturbed top states (B26/B08/B10/B20, B03/B21/B05) re-pushed up from
#      Q_REC-0.001 -- escape each local optimum into a neighbouring basin.
#   F) low-q homotopy: re-push the top states starting from q=0.10 so the
#      continuation traces a different path to the root.
#   G) fresh random-packet multistarts (new RNG seed, wider center/width grid,
#      lower starting q) -- new basins in the proven family.
#   H) a couple of untouched residue families (period 5, 6) as a sanity check.
#   I) full-support (130-dim) pushes from the top states -- leave the residue
#      subspace entirely.
# Mechanism = the record pipeline's homotopy push (see campaign.py). CPU only;
# resumable: jobs whose output .npy already exists are skipped, so a crash can
# be relaunched without redoing work.
#
# Detached launch:
#   Start-Process python -ArgumentList 'campaign3.py' -WindowStyle Hidden ...
# Results: work/campaign/out/*.npy (+ .json), work/campaign/logs/job_*.log

import sys, os, random
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import campaign as C  # reuse push_family / push_full / run_job / log / save_state / OUT / Q_REC

# v2 best states (the frontier candidates) -- seeds for perturbation / re-push.
TOP = {
    'bb84': ['B26', 'B08', 'B10', 'B20'],
    '2pauli': ['B03', 'B21', 'B05'],
}


def done(tag, channel):
    """Resumability: skip a job whose output state already exists."""
    return (C.OUT / f'{channel}_{tag}_full.npy').exists()


def build_jobs():
    jobs = []

    # E) perturbed top states, pushed up from just below the frontier.
    for channel, tags in TOP.items():
        for src in tags:
            base = np.load(C.OUT / f'{channel}_{src}_full.npy').reshape(2, -1)
            for k, scale in enumerate((0.02, 0.05, 0.10)):
                r = np.random.default_rng(abs(hash((channel, src, k))) % (2**31))
                pert = base + scale * r.normal(size=base.shape)
                pert /= np.linalg.norm(pert)
                p = C.OUT / f'pert3_{channel}_{src}_{k}.npy'
                np.save(p, pert.ravel())
                tag = f'E3_{src}_{k}'
                if done(tag, channel):
                    continue
                jobs.append(('family', tag, channel, 64, 3, [0, 1],
                             C.Q_REC[channel] - 0.001, str(p), 250))

    # F) low-q homotopy from each top state (different continuation path).
    for channel, tags in TOP.items():
        for src in tags:
            tag = f'F3_{src}'
            if done(tag, channel):
                continue
            jobs.append(('family', tag, channel, 64, 3, [0, 1], 0.10,
                         str(C.OUT / f'{channel}_{src}_full.npy'), 300))

    # G) fresh random-packet multistarts in the proven period-3 [0,1] family.
    rng = random.Random(20261224)
    for i in range(48):
        channel = 'bb84' if i % 2 == 0 else '2pauli'
        center = rng.uniform(8, 56)
        width = rng.uniform(2.5, 18.0)
        noise = rng.choice([0.100, 0.108, 0.113, 0.117, 0.120, 0.122, 0.1235])
        tag = f'G3_{i:02d}'
        if done(tag, channel):
            continue
        jobs.append(('family', tag, channel, 64, 3, [0, 1], noise,
                     f'{center:.2f}:{width:.2f}', 200))

    # H) untouched residue families (period 5, 6) -- sanity check on the frontier.
    for channel in ('bb84', '2pauli'):
        seed = str(C.SEEDS / f'{channel}-64.npy')
        for period in (5, 6):
            tag = f'H3_p{period}'
            if done(tag, channel):
                continue
            jobs.append(('family', tag, channel, 64, period, [0, 1],
                         C.Q_REC[channel] - 0.0005, seed, 250))

    # I) full-support pushes from the two best top states per channel.
    for channel, tags in TOP.items():
        for src in tags[:2]:
            tag = f'I3_{src}'
            if done(tag, channel):
                continue
            jobs.append(('full', tag, channel, 64, C.Q_REC[channel] - 0.0005,
                         np.load(C.OUT / f'{channel}_{src}_full.npy'), 200))

    return jobs


def main():
    jobs = build_jobs()
    workers = int(os.environ.get('CAMPAIGN_WORKERS', '6'))
    C.log('master3', f'launching {len(jobs)} jobs, {workers} workers, pid={os.getpid()}')
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    completed = 0
    with ctx.Pool(workers) as pool:
        for result in pool.imap_unordered(C.run_job, jobs):
            completed += 1
            if result:
                C.log('master3', f'[{completed}/{len(jobs)}] {result["channel"]} '
                                 f'{result["tag"]} q={result["q"]:.9f} Ic={result["value"]:.3e}')
            else:
                C.log('master3', f'[{completed}/{len(jobs)}] failed/empty')
    C.log('master3', 'campaign v3 finished')


if __name__ == '__main__':
    main()
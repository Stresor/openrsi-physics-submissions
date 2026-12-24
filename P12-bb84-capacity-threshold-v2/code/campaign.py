# Task 12 (bb84-capacity-threshold-v2) search campaign -- v2.
#
# The record state (Commons #1251, score 16.504383711755494) was verified to
# live in a period-3 residue-restricted rank-2 family: row0 supported on
# positions = 0 mod 3, row1 on positions = 1 mod 3 (22+22 coefficients).
# This campaign searches that frontier:
#   A) continuation pushes from the record seeds inside several residue
#      families ([0,1], [0,2], [1,2] mod 3; [0,1] mod 2; [0,1] mod 4),
#   B) random-packet multistart in the families (new basins),
#   C) perturbed record seeds (escape the exact local optimum),
#   D) a few full-support (130-dim) pushes via search.objective for contrast.
# Mechanism = the record pipeline's homotopy push: BFGS-optimize the state at
# noise q, estimate slope dI_c/dq by finite difference, advance q toward the
# root of I_c = 0 (step <= 6e-4, rounded to 7 decimals), stop when I_c < 1e-11
# bits or the slope dies. CPU only (65x65 linear algebra; GPU busy elsewhere).
#
# Detached launch:
#   Start-Process python -ArgumentList 'campaign.py' -WindowStyle Hidden -Redirect...
# Results: work/campaign/out/*.npy (+ .json), work/campaign/logs/job_*.log

import sys, os, math, time, json, random
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

BASE = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\work\campaign')
OUT = BASE / 'out'
LOGS = BASE / 'logs'
REFS = Path(r'C:\Users\Alex\Desktop\physics\task12_bb84\refs\opb-p12-bb84-threshold-l3-main\src')
SEEDS = REFS / 'seeds'
sys.path.insert(0, str(REFS))
from search import rotation, kernel, objective          # noqa: E402
from modular import reduced                             # noqa: E402

STOP_VALUE = 1e-11     # bits; same stall threshold as the record pipeline
MAX_STEP = 0.0006
LOSS_SCALE = 40.0
MAXITER = 350
GTOL = 1e-10

for d in (OUT, LOGS):
    d.mkdir(parents=True, exist_ok=True)


def log(tag, msg):
    with open(LOGS / f'job_{tag}.log', 'a', encoding='utf-8') as fh:
        fh.write(f'{time.strftime("%m-%d %H:%M:%S")} {msg}\n')


def save_state(tag, channel, size, full_state, noise, ic, transform):
    """full_state: (2, size+1) real Y-basis vector. Saves npy + submission-format json."""
    stem = OUT / f'{channel}_{tag}'
    np.save(str(stem) + '_full.npy', np.asarray(full_state, float).ravel())
    amplitudes = np.asarray(full_state, float) @ transform.conj()
    rows = np.stack([amplitudes.real, amplitudes.imag], axis=-1)
    stem.with_suffix('.json').write_text(json.dumps(dict(n=size, q=str(noise), rows=rows.tolist())))
    log(tag, f'BEST {channel} q={noise:.9f} Ic_bits={ic:.4e} -> {stem.name}')
    return dict(channel=channel, tag=tag, q=noise, value=ic, file=str(stem))


def push_family(tag, channel, size, period, residues, noise, seed_spec, steps):
    """Residue-restricted rank-2 push (the record's family mechanism)."""
    transform = rotation(size)
    loss, origin, positions = reduced(size, channel, noise, period, residues)
    if str(seed_spec).endswith('.npy'):
        initial = np.load(seed_spec).reshape(2, -1)
        state = np.zeros(len(positions))
        for slot in range(2):
            active = np.flatnonzero(origin == slot)
            segment = initial[:, slot::period]
            direction = segment[:, int(np.argmax(np.linalg.norm(segment, axis=0)))]
            coeff = direction @ segment / np.linalg.norm(direction)
            length = min(len(active), len(coeff))
            state[active[:length]] = coeff[:length]
    else:
        center, width = map(float, str(seed_spec).split(':'))
        state = np.exp(-((positions - center) / width) ** 2) * (-1.) ** (positions // period)
    state = state / np.linalg.norm(state)
    best = None
    for step in range(steps):
        start = time.time()
        result = minimize(lambda v: (LOSS_SCALE * loss(v)[0], LOSS_SCALE * loss(v)[1]),
                          state, method='BFGS', jac=True,
                          options={'gtol': GTOL, 'maxiter': MAXITER})
        state = result.x / np.linalg.norm(result.x)
        ic = -loss(state)[0]                      # I_c in bits
        log(tag, f'{channel} step={step} q={noise:.9f} Ic={ic:.4e} nit={result.nit} {time.time()-start:.1f}s')
        if ic > 0 and (best is None or noise > best[0]):
            best = (noise, ic, state.copy())
        if abs(ic) < STOP_VALUE or ic < -0.001:
            break
        loss2, _, _ = reduced(size, channel, noise + 1e-6, period, residues)
        ic2 = -loss2(state)[0]
        slope = (ic - ic2) * 1e6                  # ~ -dI_c/dq
        if slope <= 0:
            log(tag, f'{channel} slope<=0 at q={noise:.9f}')
            break
        target = math.floor((noise + ic / slope) * 1e7) * 1e-7
        target = round(min(noise + MAX_STEP, target), 7)
        if target == noise:
            break
        noise = target
        loss, origin, positions = reduced(size, channel, noise, period, residues)
    if best is None:
        log(tag, f'{channel} no positive state found')
        return None
    q, ic, st = best
    full = np.zeros((2, size + 1))
    full[origin, positions] = st
    return save_state(tag, channel, size, full, q, ic, transform)


def push_full(tag, channel, size, noise, seed_vec, steps):
    """Full-support rank-2 push via search.objective (130-dim)."""
    transform = rotation(size)
    v = np.asarray(seed_vec, float).ravel().copy()
    v /= np.linalg.norm(v)
    best = None
    for step in range(steps):
        start = time.time()
        op, dims = kernel(size, channel, noise)
        result = minimize(lambda x: (LOSS_SCALE * objective(x, op, dims)[0],
                                     LOSS_SCALE * objective(x, op, dims)[1]),
                          v, method='BFGS', jac=True,
                          options={'gtol': GTOL, 'maxiter': MAXITER})
        v = result.x / np.linalg.norm(result.x)
        ic = -objective(v, op, dims)[0]
        log(tag, f'{channel} step={step} q={noise:.9f} Ic={ic:.4e} nit={result.nit} {time.time()-start:.1f}s')
        if ic > 0 and (best is None or noise > best[0]):
            best = (noise, ic, v.copy())
        if abs(ic) < STOP_VALUE or ic < -0.001:
            break
        op2, dims2 = kernel(size, channel, noise + 1e-6)
        ic2 = -objective(v, op2, dims2)[0]
        slope = (ic - ic2) * 1e6
        if slope <= 0:
            log(tag, f'{channel} slope<=0 at q={noise:.9f}')
            break
        target = math.floor((noise + ic / slope) * 1e7) * 1e-7
        target = round(min(noise + MAX_STEP, target), 7)
        if target == noise:
            break
        noise = target
    if best is None:
        log(tag, f'{channel} no positive state found')
        return None
    q, ic, st = best
    return save_state(tag, channel, size, st.reshape(2, -1), q, ic, transform)


def run_job(spec):
    kind = spec[0]
    tag = spec[1]
    os.environ.setdefault('OMP_NUM_THREADS', '1')
    os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
    try:
        if kind == 'family':
            # spec: ('family', tag, channel, size, period, residues, noise, seed_spec, steps)
            _, _, channel, size, period, residues, noise, seed_spec, steps = spec
            return push_family(tag, channel, size, period, residues, noise, seed_spec, steps)
        if kind == 'full':
            # spec: ('full', tag, channel, size, noise, seed_vec, steps)
            _, _, channel, size, noise, seed_vec, steps = spec
            return push_full(tag, channel, size, noise, seed_vec, steps)
    except Exception:
        import traceback
        log(tag, 'ERROR\n' + traceback.format_exc())
    return None


Q_REC = {'bb84': 0.1235605, '2pauli': 0.1225781}


def build_jobs():
    jobs = []
    # A) continuation from record seeds in each residue family
    for channel in ('bb84', '2pauli'):
        seed = str(SEEDS / f'{channel}-64.npy')
        jobs.append(('family', f'{channel}_A01_rec', channel, 64, 3, [0, 1], Q_REC[channel], seed, 300))
        jobs.append(('family', f'{channel}_A01_rec_low', channel, 64, 3, [0, 1], Q_REC[channel] - 0.0005, seed, 300))
        for period, residues in ((3, [0, 2]), (3, [1, 2]), (2, [0, 1]), (4, [0, 1])):
            jobs.append(('family', f'{channel}_p{period}_{"-".join(map(str, residues))}_rec',
                         channel, 64, period, residues, Q_REC[channel] - 0.0002, seed, 250))
    # B) random-packet multistart (period-3 family [0,1] is the proven frontier)
    rng = random.Random(20261223)
    for i in range(40):
        channel = 'bb84' if i % 2 == 0 else '2pauli'
        center = rng.uniform(10, 54)
        width = rng.uniform(3.0, 16.0)
        noise = rng.choice([0.110, 0.114, 0.117, 0.119, 0.121, 0.123])
        jobs.append(('family', f'B{i:02d}', channel, 64, 3, [0, 1], noise, f'{center:.2f}:{width:.2f}', 150))
    # C) perturbed record seeds (full support, then family projection happens via .npy)
    for channel in ('bb84', '2pauli'):
        base = np.load(SEEDS / f'{channel}-64.npy').reshape(2, -1)
        for k in range(4):
            r = np.random.default_rng(7000 + k)
            pert = base + r.normal(scale=0.03, size=base.shape) * np.exp(-np.arange(65) / 18)
            pert /= np.linalg.norm(pert)
            p = OUT / f'pert_{channel}_{k}.npy'
            np.save(p, pert.ravel())
            jobs.append(('family', f'C_{channel}_{k}', channel, 64, 3, [0, 1],
                         Q_REC[channel], str(p), 250))
    # D) full-support pushes from the projected record states (contrast / escape check)
    for channel in ('bb84', '2pauli'):
        seed = np.load(SEEDS / f'{channel}-64.npy')
        jobs.append(('full', f'D_{channel}', channel, 64, Q_REC[channel], seed, 200))
    return jobs


def main():
    jobs = build_jobs()
    workers = int(os.environ.get('CAMPAIGN_WORKERS', '16'))
    log('master', f'launching {len(jobs)} jobs, {workers} workers, pid={os.getpid()}')
    import multiprocessing as mp
    ctx = mp.get_context('spawn')
    done = 0
    with ctx.Pool(workers) as pool:
        for result in pool.imap_unordered(run_job, jobs):
            done += 1
            if result:
                log('master', f'[{done}/{len(jobs)}] {result["channel"]} {result["tag"]} '
                              f'q={result["q"]:.9f} Ic={result["value"]:.3e}')
            else:
                log('master', f'[{done}/{len(jobs)}] failed/empty')
    log('master', 'campaign finished')


if __name__ == '__main__':
    main()
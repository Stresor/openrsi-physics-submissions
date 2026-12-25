"""campaign90.py — continuation descent below the #90 record.

Start point: the #90 record pulse itself (M=2048 uniform, T_REC =
6991585125379/488281250000 = 14.318766336776192, locally re-verified with
the official interval checker: valid:true, score 30).

Goal: a checker-passing pulse with T < T_REC (leaderboard quantity: total
duration, smaller is better). #90 interval-proves no passing pulse exists
for T <= 14.316. diag90 (warm-start sweep from the record) shows the
derivative tolerance fold lies only ~2-3e-8 below T_REC (deriv ~ delta^2;
infidelity/state never bind), so the record is near-optimal and the
achievable gain is a few 1e-8 — still a certified new record.

Method:
  Phase 1  geometric sweep: probe T = T_REC - delta for delta in
           {1e-9, 3e-9, 6e-9, 1e-8, 1.5e-8, 2e-8, 2.5e-8, 3e-8, 5e-8,
           7e-8, 1e-7} (diag90: derivative fold ~2-3e-8 below record),
           each a warm-started L-BFGS run on (phi, s) at fixed T through
           the native C kernel (p44fast, ~26 ms/iter at N=2048) under the
           tolerance-normalised objective B, with up to 2 noise restarts.
  Phase 2  bisection between the last feasible and first infeasible T
           down to 1e-11 resolution (max 20 probes).
  Phase 3  requantise the smallest feasible pulse to official integer
           pulse.json (Q=1e15, <=2048 segments) and certify it with the
           official local checker (check_local/run_check.py).

Floor: never probe below 14.316066 (#90 impossibility proof at T<=14.316).
Usage: python campaign90.py          (smoke: P44_SMOKE=1)
"""
import json
import os
import subprocess
import sys
import time
from fractions import Fraction

import numpy as np

import push3 as p3
import p44fast

# route every push3 hot-loop call through the native C kernel, using the
# tolerance-normalised objective B (state 1e10, D 1e16, fid 1/(16*IF)^2) so
# each term is O(1) at its checker tolerance. diag90: B tracks the derivative
# fold ~30% deeper than the raw (1,1,0) objective (2.1e-8 vs 3.0e-8 below rec).
_MARG = 0.9                                  # certification safety margin
_FIDW = 1.0 / (16.0 * 1e-10) ** 2           # 3.90625e17
_W_B = (1e10, 1e16, _FIDW)
p3.fg_pd = lambda x, T, N: p44fast.fg_pd(x, T, N, w=_W_B)

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(
    HERE, '..', 'physics-commons-p44-rydberg-robust-cz-main', 'src'))
from export_pulse import quantize_unit_circle  # noqa: E402

Q = 10 ** 15
T_REC = Fraction(6991585125379, 488281250000)   # exact #90 record duration
FLOOR_T = Fraction(14316066, 10 ** 6)          # 14.316066 > 14.316 (proof)
N = 2048                                        # official MAX_SEGMENTS
SMOKE = os.environ.get('P44_SMOKE') == '1'
LOG = os.path.join(HERE, 'campaign90_log.txt')
WIN_DIR = os.path.join(HERE, 'winners90')
START = os.path.join(HERE, 'dur90_record_T14.3187663_N2048.npz')


def log(msg):
    line = '[%s]%s %s' % (time.strftime('%m-%d %H:%M:%S'),
                          ' SMOKE' if SMOKE else '', msg)
    print(line, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(line + '\n')


def probe(T_target, phi0, s0, maxiter, seed=0, noise=False):
    """One fixed-T L-BFGS run. Returns (phi, s, J, ok, v, spread) or None."""
    Tf = float(T_target)
    if noise:
        rng = np.random.default_rng(seed)
        x0 = np.concatenate([phi0 + rng.normal(0, 0.02, N),
                             s0 + rng.normal(0, 0.05, N)])
    else:
        x0 = np.concatenate([phi0, s0])
    t0 = time.time()
    xr, J = p3.run_pd(x0, Tf, N, maxiter)
    phi_r, s_r = xr[:N], xr[N:]
    durs = p3.durs_from_s(s_r, Tf)
    spread = float(durs.max() / durs.min())
    good, v = p3.feas_pd(phi_r, durs)
    # certification safety: require _MARG below each checker tolerance so the
    # official interval upper bounds stay under tolerance after requantisation
    good_m = (v['state_error2'] <= _MARG * p3.ST
              and v['derivative_error2'] <= _MARG * p3.DR
              and v['infidelity'] <= _MARG * p3.IF)
    # submission safety: quantisable durations, sane spread
    ok = bool(good_m and spread <= 1e4 and durs.min() * Q >= 1e6)
    log('    probe T=%s J=%.3e good=%s marg=%s state=%.2e deriv=%.2e fid=%.2e'
        ' ok=%s spread=%.2f (%.0fs)'
        % (float(T_target), J, good, good_m, v['state_error2'],
           v['derivative_error2'], v['infidelity'], ok, spread,
           time.time() - t0))
    return phi_r, s_r, J, ok, v, spread


def attempt(T_target, phi0, s0, maxiter):
    """Warm probe + up to 2 noise restarts. Returns probe tuple or None."""
    r = probe(T_target, phi0, s0, maxiter)
    if r is not None and r[3]:
        return r
    for seed in (11, 22):
        r = probe(T_target, phi0, s0, maxiter, seed=seed, noise=True)
        if r is not None and r[3]:
            return r
    return None


def save_npz(tag, phi, s, T_target):
    fn = os.path.join(WIN_DIR, 'win_%s_T%s_N%d.npz'
                      % (tag, str(T_target).replace('/', '.'), N))
    os.makedirs(WIN_DIR, exist_ok=True)
    np.savez(fn, phi=phi, s=s, T=float(T_target), N=N)
    return fn


def export_submission(phi, s, T_target, tag):
    """Requantise (phi, durs) to official integer pulse.json.
    Returns (submission_dir, T_quantised Fraction) or (None, None)."""
    durs = p3.durs_from_s(s, float(T_target))
    segs = []
    for dt, ph in zip(durs, phi):
        d_int = int(round(dt * Q))
        if d_int <= 0:
            return None, None
        x, y = quantize_unit_circle(float(ph), Q)
        segs.append([d_int, x, y])
    Tq = Fraction(sum(t for t, _, _ in segs), Q)
    if Tq >= T_REC:
        log('    export T_q=%s not below record — skipped' % Tq)
        return None, None
    sub = os.path.join(WIN_DIR, tag)
    os.makedirs(sub, exist_ok=True)
    with open(os.path.join(sub, 'pulse.json'), 'w') as f:
        json.dump({'scale': Q, 'segments': segs}, f, separators=(',', ':'))
    return sub, Tq


def certify(sub_dir):
    """Run the official local checker on a submission directory."""
    shim = os.path.join(HERE, '..', 'check_local', 'run_check.py')
    out = subprocess.run([sys.executable, shim, sub_dir],
                         capture_output=True, text=True, timeout=3600)
    line = out.stdout.strip().splitlines()[-1]
    return json.loads(line)


def main():
    d = np.load(START)
    phi0, s0 = d['phi'], d['s']
    maxiter = 3 if SMOKE else 2000
    log('campaign90 start: #90 pulse N=%d T=%s = %.15f (float64 re-verified,'
        ' official verdict valid:true score 30)' % (N, T_REC, float(T_REC)))

    best_phi, best_s, best_T = phi0, s0, T_REC
    winners = []          # (T, phi, s) ascending... collected below

    # ---- Phase 0: sanity — record pulse must pass float64 with margin ----
    durs0 = p3.durs_from_s(s0, float(T_REC))
    good0, v0 = p3.feas_pd(phi0, durs0)
    log('sanity: record pulse good=%s state=%.2e deriv=%.2e fid=%.2e '
        '(margin targets %.1e/%.1e/%.1e)'
        % (good0, v0['state_error2'], v0['derivative_error2'],
           v0['infidelity'], _MARG * p3.ST, _MARG * p3.DR, _MARG * p3.IF))
    if not good0:
        log('sanity: record pulse FAILS float64 feasibility — abort')
        return

    # ---- Phase 1: geometric sweep downward from the record ----
    # diag90: derivative fold is ~2-3e-8 below the record (deriv ~ delta^2);
    # infidelity/state never bind. Ladder brackets the fold from 1e-9 up.
    deltas = [Fraction(1, 10 ** 9), Fraction(3, 10 ** 9), Fraction(6, 10 ** 9),
              Fraction(1, 10 ** 8), Fraction(15, 10 ** 9), Fraction(2, 10 ** 8),
              Fraction(25, 10 ** 9), Fraction(3, 10 ** 8), Fraction(5, 10 ** 8),
              Fraction(7, 10 ** 8), Fraction(1, 10 ** 7)]
    fail_T = None
    for delta in deltas:
        Tt = T_REC - delta
        if Tt < FLOOR_T:
            log('sweep: T=%s below floor %s — stop' % (Tt, FLOOR_T))
            fail_T = Tt
            break
        log('sweep: probing T = T_REC - %s = %.15f' % (delta, float(Tt)))
        r = attempt(Tt, best_phi, best_s, maxiter)
        if r is not None:
            best_phi, best_s, best_T = r[0], r[1], Tt
            winners.append((Tt, r[0], r[1]))
            fn = save_npz('sweep', r[0], r[1], Tt)
            log('sweep: *** FEASIBLE T=%.15f < record -> %s ***' % (float(Tt), fn))
        else:
            fail_T = Tt
            log('sweep: INFEASIBLE at T=%.15f (3 runs) — bracket opened' % float(Tt))
            break

    # ---- Phase 2: bisection inside (fail_T, last-feasible T] ----
    if fail_T is not None and not SMOKE:
        hi_T = best_T if best_T < T_REC else None
        # hi_T: highest feasible T below the record; if the first delta
        # already failed, hi_T is T_REC itself (record pulse feasible).
        if hi_T is None:
            hi_T = T_REC
        log('bisect: bracket (%.15f, %.15f]' % (float(fail_T), float(hi_T)))
        n_probes = 0
        while (hi_T - fail_T) > Fraction(1, 10 ** 11) and n_probes < 20:
            mid = (fail_T + hi_T) / 2
            log('bisect: probe %d: T=%.15f' % (n_probes + 1, float(mid)))
            r = attempt(mid, best_phi, best_s, maxiter)
            n_probes += 1
            if r is not None:
                best_phi, best_s, hi_T = r[0], r[1], mid
                winners.append((mid, r[0], r[1]))
                fn = save_npz('bisect', r[0], r[1], mid)
                log('bisect: feasible -> %s' % fn)
            else:
                fail_T = mid
                log('bisect: infeasible')
        log('bisect: done — fold in (%.15f, %.15f], width %.2e'
            % (float(fail_T), float(hi_T), float(hi_T - fail_T)))

    # ---- Phase 3: certify the smallest feasible pulse ----
    if SMOKE:
        log('SMOKE: skipping certification (%d winners collected)' % len(winners))
        return
    if not winners:
        log('NO winner below the record — fold is at/above T_REC-1e-6')
        return
    winners.sort(key=lambda w: w[0])
    for i, (Tt, phi_w, s_w) in enumerate(winners[:5]):
        tag = 'cert%d_T%s' % (i, str(Tt).replace('/', '.'))
        sub, Tq = export_submission(phi_w, s_w, Tt, tag)
        if sub is None:
            continue
        log('certify #%d: T_q = %s = %.15f (%s)' % (i, Tq, float(Tq), sub))
        try:
            verdict = certify(sub)
        except Exception as e:  # noqa: BLE001
            log('certify #%d: checker error %r' % (i, e))
            continue
        log('certify #%d: valid=%s milestone=%s score=%s segments=%s '
            'state_error2=%s deriv_norm=%s infid=%s'
            % (i, verdict.get('valid'), verdict.get('milestone'),
               verdict.get('score'), verdict.get('segments'),
               verdict.get('state_error2_upper'),
               verdict.get('derivative_norm_upper'),
               verdict.get('infidelity_upper')))
        if verdict.get('valid') and Fraction(verdict['duration_exact'].split('/')[0],
                                             verdict['duration_exact'].split('/')[1]) < T_REC:
            log('*** NEW RECORD CERTIFIED: T = %s < %s ***' % (Tq, T_REC))
            break


if __name__ == '__main__':
    main()
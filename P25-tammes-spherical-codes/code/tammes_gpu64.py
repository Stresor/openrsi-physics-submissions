"""GPU fp64 deep Tammes campaign (numba CUDA, RTX 3070).

Float64 twin of tammes_gpu.py's Adam-on-LSE relaxation.  The fp32 engine is
capped at beta ~1e6..1e8 because cos resolution ~6e-8 drowns the LSE weights;
fp64 removes that floor (cos resolution ~1e-16), so the *batched* search can
run the deep ladder 1e9..1e13 where the record gaps live.  Strategy mirrors
deep_polish.py (perturb -> reconverge -> keep best) but relaxes R perturbed
configurations per kernel call instead of one.

Phases:
  1. deep ladder on the start config (+ optional elite pool) and its
     perturbations
  2. ILS rounds: perturb each elite, multi-sigma perturb of the best,
     relocate hops, a few fresh randoms -> reconverge -> dedupe elites
  3. optional CPU finish: deep_polish.py (L-BFGS-B) on the elite pool

Outputs (CWD):
  <out>.npy        best configuration, snapshotted after every improvement
  <out>_elite.npz  elite pool (deep_polish-compatible)

Usage:
  python tammes_gpu64.py 100 --start sub100.npy --restarts 128 --rounds 60 \
      --steps 600 --seed 101 --out deep100g1 --cpu-polish 300
"""
import os

# importing tammes_gpu runs the CUDA bootstrap (CUDA_HOME shim) and gives us
# the shared helpers; the fp32 kernels it defines stay unused here.
import tammes_gpu as _g32  # noqa: F401

import argparse
import math
import subprocess
import time

import numpy as np
from numba import cuda

import tammes as T

RECORDS = _g32.RECORDS
THREADS = _g32.THREADS
MAXR = _g32.MAXR
B1, B2, AEPS = _g32.B1, _g32.B2, _g32.AEPS


# ------------------------------------------------------------------ fp64 kernel
@cuda.jit
def _relax_kernel64(P, Am, Av, beta_sched, lr_sched, n_levels, steps):
    """Batched Adam relaxation, float64.  P: (R,N,3) on the unit sphere
    (renormalised after every step); Am/Av: Adam moments, same shape.
    Body identical to tammes_gpu._relax_kernel except float64 types."""
    r = cuda.blockIdx.x
    t = cuda.threadIdx.x
    T_ = cuda.blockDim.x
    N = P.shape[1]

    red_m = cuda.shared.array((THREADS,), dtype=np.float64)
    red_s = cuda.shared.array((THREADS,), dtype=np.float64)
    gl = cuda.local.array((MAXR, 3), dtype=np.float64)

    for lev in range(n_levels):
        b = beta_sched[lev]
        for s in range(steps):
            # ---- stage A: per-row max and log-sum-exp of b*cos (j != i) ----
            m_loc = -3.0e30
            s_loc = 0.0
            i = t
            while i < N:
                ux = P[r, i, 0]
                uy = P[r, i, 1]
                uz = P[r, i, 2]
                m_i = -3.0e30
                s_i = 0.0
                for j in range(N):
                    if j != i:
                        g = ux * P[r, j, 0] + uy * P[r, j, 1] + uz * P[r, j, 2]
                        if g > m_i:
                            s_i *= math.exp(b * (m_i - g))
                            m_i = g
                        s_i += math.exp(b * (g - m_i))
                if m_i > m_loc:
                    s_loc *= math.exp(b * (m_loc - m_i))
                    m_loc = m_i
                s_loc += s_i
                i += T_
            # ---- block reduce (m, s) pairs -> global M, S (sum over pairs) ----
            red_m[t] = m_loc
            red_s[t] = s_loc
            cuda.syncthreads()
            width = T_ // 2
            while width >= 1:
                if t < width:
                    m1 = red_m[t]
                    s1 = red_s[t]
                    m2 = red_m[t + width]
                    s2 = red_s[t + width]
                    if m2 > m1:
                        s1 *= math.exp(b * (m1 - m2))
                        m1 = m2
                    else:
                        s2 *= math.exp(b * (m2 - m1))
                    red_m[t] = m1
                    red_s[t] = s1 + s2
                cuda.syncthreads()
                width = width // 2
            M = red_m[0]
            logS = math.log(red_s[0] * 0.5)   # sum over pairs = half of sum over rows
            cuda.syncthreads()

            # ---- stage B1: tangential gradients (read-only over P) ----
            k = 0
            i = t
            while i < N:
                ux = P[r, i, 0]
                uy = P[r, i, 1]
                uz = P[r, i, 2]
                ax = 0.0
                ay = 0.0
                az = 0.0
                cs = 0.0
                for j in range(N):
                    if j != i:
                        vx = P[r, j, 0]
                        vy = P[r, j, 1]
                        vz = P[r, j, 2]
                        g = ux * vx + uy * vy + uz * vz
                        w = math.exp(b * (g - M) - logS)
                        ax += w * vx
                        ay += w * vy
                        az += w * vz
                        cs += w * g
                gl[k, 0] = ax - ux * cs
                gl[k, 1] = ay - uy * cs
                gl[k, 2] = az - uz * cs
                k += 1
                i += T_
            cuda.syncthreads()

            # ---- stage B2: Adam update + renormalise ----
            lr = lr_sched[lev] * (1.0 - 0.67 * (s / steps))
            tglob = lev * steps + s + 1
            c1 = 1.0 - B1 ** tglob
            c2 = 1.0 - B2 ** tglob
            k = 0
            i = t
            while i < N:
                for c in range(3):
                    gc = gl[k, c]
                    Am[r, i, c] = B1 * Am[r, i, c] + (1.0 - B1) * gc
                    Av[r, i, c] = B2 * Av[r, i, c] + (1.0 - B2) * gc * gc
                    mh = Am[r, i, c] / c1
                    vh = Av[r, i, c] / c2
                    P[r, i, c] -= lr * mh / (math.sqrt(vh) + AEPS)
                n2 = P[r, i, 0] * P[r, i, 0] + P[r, i, 1] * P[r, i, 1] + P[r, i, 2] * P[r, i, 2]
                inv = 1.0 / math.sqrt(n2)
                P[r, i, 0] *= inv
                P[r, i, 1] *= inv
                P[r, i, 2] *= inv
                k += 1
                i += T_
            cuda.syncthreads()


def relax_batch64(P0, betas, steps=600, lr0=1e-3):
    """Relax a batch (R,N,3) float64 through the beta ladder on GPU.
    Returns float64 host array.  Per-level lr = clip(lr0*sqrt(b0/beta), 1e-5, lr0)."""
    R, N, _ = P0.shape
    assert N <= THREADS * MAXR, f"N={N} too large for one block"
    Pd = cuda.to_device(np.ascontiguousarray(P0, dtype=np.float64))
    Am = cuda.to_device(np.zeros((R, N, 3), dtype=np.float64))
    Av = cuda.to_device(np.zeros((R, N, 3), dtype=np.float64))
    bs = cuda.to_device(np.asarray(betas, dtype=np.float64))
    b64 = np.asarray(betas, dtype=np.float64)
    lrs = np.clip(lr0 * np.sqrt(b64[0] / b64), 1e-5, lr0)
    ls = cuda.to_device(lrs.astype(np.float64))
    _relax_kernel64[(R, THREADS)](Pd, Am, Av, bs, ls, len(betas), steps)
    return Pd.copy_to_host()


# ------------------------------------------------------------------ campaign
def load_starts(path, R):
    """Read .npy (single config) or .npz (elite pool) -> list of float64 (N,3)."""
    if path.endswith(".npz"):
        z = np.load(path)
        mcs = z["mcs"]
        order = np.argsort(mcs)
        out = [z[f"P{i}"].astype(np.float64) for i in order]
        return out[:max(1, R // 2)]          # pool feeds at most half the batch
    return [np.load(path).astype(np.float64)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--start", required=True, help=".npy best config or .npz elite pool")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--restarts", type=int, default=128, help="batch size per call")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--elite", type=int, default=12)
    ap.add_argument("--sigma", type=float, default=0.06)
    ap.add_argument("--bottom", type=float, default=1e9, help="first ladder beta")
    ap.add_argument("--top", type=float, default=1e13, help="last ladder beta")
    ap.add_argument("--levels", type=int, default=6)
    ap.add_argument("--steps", type=int, default=600, help="Adam steps per level")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--relocate", type=int, default=4, help="relocate hops per round")
    ap.add_argument("--fresh", type=int, default=8, help="fresh randoms per round")
    ap.add_argument("--out", default=None)
    ap.add_argument("--cpu-polish", type=int, default=0,
                    help="deep_polish.py ILS iters on the elite pool at the end")
    a = ap.parse_args()

    N = a.N
    rec = RECORDS.get(N)
    rng = np.random.default_rng(a.seed)
    out = a.out or f"g64_{N}"
    t0 = time.time()
    betas = tuple(np.geomspace(a.bottom, a.top, a.levels))
    R = a.restarts

    starts = load_starts(a.start, R)   # pool order: best first
    best = (float(_g32.max_cos_batch([starts[0]])[0]), starts[0])

    # ---- phase 1: deep ladder on starts + perturbations of the best ----
    batch = [P.copy() for P in starts]
    while len(batch) < R:
        batch.append(_g32.perturb(best[1], rng, a.sigma))
    res = relax_batch64(np.array(batch), betas, a.steps, a.lr)
    mcs = _g32.max_cos_batch(list(res))
    elite = _g32.update_elite([(float(m), res[k]) for k, m in enumerate(mcs)],
                              [(best[0], best[1])], a.elite)
    best = (elite[0][0], elite[0][1])
    _g32.save_npy(out + ".npy", best[1])
    _g32.save_npz(out, elite, N)
    _g32.log_line("init", best[0], rec, t0,
                  extra=f" R={R} steps={a.steps} betas={a.bottom:.0e}..{a.top:.0e}")

    # ---- phase 2: ILS rounds ----
    for r in range(a.rounds):
        batch = [_g32.perturb(P, rng, a.sigma) for _, P in elite]
        for s in (a.sigma, 1.5 * a.sigma, 0.6 * a.sigma):
            batch.append(_g32.perturb(best[1], rng, s))
        for _ in range(a.relocate):
            batch.append(_g32.relocate(best[1], rng, n_remove=int(rng.integers(1, 7))))
        for _ in range(a.fresh):
            batch.append(T.random_on_sphere(N, rng))
        sigmas = (0.02, a.sigma, 1.5 * a.sigma, 0.6 * a.sigma)
        j = 0
        while len(batch) < R:
            batch.append(_g32.perturb(best[1], rng, sigmas[j % len(sigmas)]))
            j += 1
        batch = batch[:R]

        res = relax_batch64(np.array(batch), betas, a.steps, a.lr)
        mcs = _g32.max_cos_batch(list(res))
        cand = [(float(m), res[k]) for k, m in enumerate(mcs)]
        elite = _g32.update_elite(elite, cand, a.elite)
        if elite[0][0] < best[0] - 1e-13:
            best = (elite[0][0], elite[0][1])
            _g32.save_npy(out + ".npy", best[1])
            _g32.log_line(f"ils{r}", best[0], rec, t0, extra=" NEW BEST")
        else:
            _g32.log_line(f"ils{r}", best[0], rec, t0,
                          extra=f" cur={elite[0][0]:.13f}")
        _g32.save_npz(out, elite, N)

    # ---- phase 3: optional CPU L-BFGS-B finish (proven record chaser) ----
    if a.cpu_polish > 0:
        ep = _g32.elite_path(out)
        cmd = ["python", "deep_polish.py", ep, "--N", str(N), "--topk", "6",
               "--ils", str(a.cpu_polish), "--sigma", "0.05",
               "--seed", str(a.seed + 1), "--out", out + "_deep"]
        subprocess.run(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
        try:
            deepP = np.load(out + "_deep.npy")
            deepMC = float(T.max_cos(deepP))
            if deepMC < best[0]:
                best = (deepMC, deepP)
                _g32.save_npy(out + ".npy", best[1])
            _g32.log_line("cpu-polish", best[0], rec, t0)
        except FileNotFoundError:
            print("  deep_polish produced no output; keeping GPU best", flush=True)

    g = best[0] - rec if rec is not None else float("nan")
    print(f"DONE N={N}: max_cos={best[0]:.13f} gap={g:+.3e} "
          f"total {time.time()-t0:.0f}s -> {out}.npy", flush=True)


if __name__ == "__main__":
    main()
"""Parallel driver for the Tammes problem: multistart + iterated local search (ILS) on the
soft-max continuation minimiser in tammes.py.

Robustness notes (Windows):
  * BLAS threading is pinned to 1 thread per worker BEFORE numpy is imported, so N workers
    do not oversubscribe the CPU (the classic multiprocessing hang).
  * A single process pool is created once and reused for the multistart and every ILS round.
  * Pool size is capped below the core count to leave headroom.

Usage:
    python drive.py N [--budget SECONDS] [--restarts K] [--ils-pop M] [--seed S] [--out FILE]
"""
import os
# --- pin BLAS/OMP threading BEFORE numpy import (must be first) ---
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"

import argparse  # noqa: E402
import multiprocessing as mp  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tammes as T  # noqa: E402

RECORDS = {
    72: 0.906849285445, 85: 0.922004026342, 100: 0.933385128903, 110: 0.939026290863,
    130: 0.948266309315, 150: 0.955020893900, 161: 0.958127174616, 218: 0.968881995145,
    250: 0.972802667761, 400: 0.982905526758,
}

DEFAULT_BETAS = (50.0, 200.0, 800.0, 3000.0, 12000.0, 50000.0)


def _worker(args):
    P0, betas = args
    try:
        P, mc = T.minimise(P0, betas=betas)
        return mc, P
    except Exception:
        return float("inf"), None


def perturb(P, rng, sigma):
    Q = P + sigma * rng.normal(size=P.shape)
    return Q / np.linalg.norm(Q, axis=1, keepdims=True)


def run(N, budget=120.0, n_restarts=32, ils_pop=24, seed=0, betas=DEFAULT_BETAS,
        sigma=0.12, elite=6, pool_size=20, verbose=True):
    rng = np.random.default_rng(seed)
    nproc = min(pool_size, mp.cpu_count() or 8)
    t0 = time.time()
    deadline = t0 + budget

    pool = mp.Pool(nproc)
    try:
        # ---- initial multistart -------------------------------------------------
        starts = [T.spiral(N)] + [T.random_on_sphere(N, rng) for _ in range(max(0, n_restarts - 1))]
        results = pool.map(_worker, [(s, betas) for s in starts])
        results = [(mc, P) for (mc, P) in results if P is not None]
        results.sort(key=lambda r: r[0])
        best_mc, best_P = results[0]
        elites = [P for (_, P) in results[:elite]]
        if verbose:
            print(f"[N={N}] multistart {len(results)} -> best {best_mc:.12f} "
                  f"(delta {RECORDS[N]-best_mc:+.3e}) {time.time()-t0:.0f}s", flush=True)

        # ---- ILS loop -----------------------------------------------------------
        it = 0
        while time.time() < deadline:
            it += 1
            children = [(perturb(elites[rng.integers(len(elites))], rng, sigma), betas)
                        for _ in range(ils_pop)]
            cres = pool.map(_worker, children)
            cres = [(mc, P) for (mc, P) in cres if P is not None]
            if not cres:
                break
            cres.sort(key=lambda r: r[0])
            if cres[0][0] < best_mc - 1e-15:
                best_mc, best_P = cres[0]
                if verbose:
                    print(f"[N={N}] it {it}: {best_mc:.12f} (delta {RECORDS[N]-best_mc:+.3e}) "
                          f"t={time.time()-t0:.0f}s", flush=True)
            elites.extend(P for (_, P) in cres[:elite])
            if len(elites) > elite:
                scored = sorted(((T.max_cos(P), P) for P in elites), key=lambda r: r[0])
                elites = [P for (_, P) in scored[:elite]]
    finally:
        pool.close()
        pool.join()

    if verbose:
        print(f"[N={N}] FINAL {best_mc:.12f}  record {RECORDS[N]:.12f}  "
              f"delta {RECORDS[N]-best_mc:+.3e}  angle {T.min_angle_deg(best_P):.6f} deg  "
              f"({it} ILS rounds, {time.time()-t0:.0f}s)", flush=True)
    return best_P, best_mc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--budget", type=float, default=120.0)
    ap.add_argument("--restarts", type=int, default=32)
    ap.add_argument("--ils-pop", type=int, default=24)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--sigma", type=float, default=0.12)
    ap.add_argument("--pool-size", type=int, default=20)
    ap.add_argument("--out", type=str, default=None)
    a = ap.parse_args()
    P, mc = run(a.N, budget=a.budget, n_restarts=a.restarts, ils_pop=a.ils_pop,
                seed=a.seed, sigma=a.sigma, pool_size=a.pool_size)
    if a.out:
        np.save(a.out, P)
        print(f"saved {a.out}")


if __name__ == "__main__":
    main()
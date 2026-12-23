"""Parallel ILS campaign for one Tammes instance N.

Strategy:
  round 1  : spiral + greedy max-min init + (workers-2) random starts, each polished
             with a moderate soft-max continuation (top beta ~1e9).
  rounds 2+: ILS -- perturb elite parents (gaussian sigma, renormalise) + a few fresh
             randoms; keep an elite pool of distinct best configurations.
  final    : polish top-3 elites with a high-beta schedule (top 1e13) -> polished_<N>.npy

Usage:
  python campaign.py N [--workers 20] [--rounds 60] [--seed 1] [--out campaign_85]
                       [--sigma 0.10] [--elite 10] [--fresh 3]
                       [--start 150] [--top 1e9] [--levels 5] [--maxiter 1500]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import sys
import time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tammes as T

RECORDS = {
    72: 0.906849285445, 85: 0.922004026342, 100: 0.933385128903, 110: 0.939026290863,
    130: 0.948266309315, 150: 0.955020893900, 161: 0.958127174616, 218: 0.968881995145,
    250: 0.972802667761, 400: 0.982905526758,
}


def greedy_init(N, rng, n_cand=4000):
    """Sequential max-min-angle placement (classic Tammes heuristic)."""
    arr = np.empty((N, 3))
    arr[0] = T.random_on_sphere(1, rng)[0]
    for k in range(1, N):
        C = T.random_on_sphere(n_cand, rng)
        minc = (C @ arr[:k].T).max(axis=1)   # max cos to existing = closest approach
        arr[k] = C[np.argmin(minc)]
    return arr


def perturb(P, rng, sigma):
    Q = P + rng.normal(0.0, sigma, size=P.shape)
    return Q / np.linalg.norm(Q, axis=1, keepdims=True)


def relocate(P, rng, n_remove, n_cand=30000):
    """Remove the n_remove most-crowded points; reinsert greedily (max min-angle)."""
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    G = U @ U.T
    np.fill_diagonal(G, -np.inf)
    crowd = G.max(axis=1)
    drop = set(np.argsort(-crowd)[:n_remove].tolist())
    Q = np.array([U[i] for i in range(len(P)) if i not in drop])
    for _ in range(n_remove):
        C = T.random_on_sphere(n_cand, rng)
        minc = (C @ Q.T).max(axis=1)
        Q = np.vstack([Q, C[int(np.argmin(minc))]])
    return Q


def _work(job):
    P0, betas, maxiter = job
    P, mc = T.minimise(np.asarray(P0, dtype=np.float64), betas=betas, maxiter=maxiter)
    return float(mc), P


def update_elite(elite, results, elite_size, dedupe_tol=1e-11):
    allc = sorted(elite + list(results), key=lambda t: t[0])
    out = []
    for mc, P in allc:
        if any(abs(mc - emc) <= dedupe_tol for emc, _ in out):
            continue
        out.append((mc, P))
        if len(out) >= elite_size:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--workers", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--relocate-frac", type=float, default=0.5)
    ap.add_argument("--elite", type=int, default=10)
    ap.add_argument("--fresh", type=int, default=3)
    ap.add_argument("--start", type=float, default=150.0)
    ap.add_argument("--top", type=float, default=1e9)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--maxiter", type=int, default=1500)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    import multiprocessing as mp
    N = a.N
    rec = RECORDS.get(N)
    out = a.out or f"campaign_{N}"
    betas = tuple(np.geomspace(a.start, a.top, a.levels))
    rng = np.random.default_rng(a.seed)
    t0 = time.time()

    elite = []
    if a.resume and os.path.exists(out + "_elite.npz"):
        z = np.load(out + "_elite.npz")
        elite = [(float(m), z[f"P{i}"]) for i, m in enumerate(z["mcs"])]
        print(f"resumed with {len(elite)} elites", flush=True)

    ctx = mp.get_context("spawn")
    pool = ctx.Pool(a.workers)

    def run_jobs(jobs, tag):
        t1 = time.time()
        res = pool.map(_work, jobs)
        print(f"  [{tag}] {len(jobs)} runs in {time.time()-t1:.0f}s", flush=True)
        return res

    # ---- round 1: diverse inits ----
    jobs = [(T.spiral(N), betas, a.maxiter), (greedy_init(N, rng), betas, a.maxiter)]
    for w in range(a.workers - 2):
        jobs.append((T.random_on_sphere(N, np.random.default_rng(a.seed * 100003 + w)),
                     betas, a.maxiter))
    elite = update_elite(elite, run_jobs(jobs, "round1"), a.elite)
    log(elite, N, rec, t0, 1)
    save(out, elite, N)

    # ---- ILS rounds ----
    for r in range(2, a.rounds + 1):
        jobs = []
        n_pert = max(a.workers - a.fresh, 1)
        for i in range(n_pert):
            mc, P = elite[i % len(elite)]
            if rng.random() < a.relocate_frac:
                k = int(rng.choice([1, 2, 3, 5]))
                P0 = relocate(P, rng, k)
            else:
                sig = a.sigma * float(rng.choice([0.5, 1.0, 2.0]))
                P0 = perturb(P, rng, sig)
            jobs.append((P0, betas, a.maxiter))
        for j in range(a.fresh):
            jobs.append((T.random_on_sphere(N, np.random.default_rng(a.seed * 7919 + r * 131 + j)),
                         betas, a.maxiter))
        before = elite[0][0] if elite else np.inf
        elite = update_elite(elite, run_jobs(jobs, f"round{r}"), a.elite)
        log(elite, N, rec, t0, r, before)
        save(out, elite, N)

    pool.close()
    pool.join()

    # ---- final polish: top-3 elites, continue beta UPWARD (never restart low) ----
    pol_betas = tuple(np.geomspace(max(a.top, 1e9), 1e13, 4))
    best = (np.inf, None)
    for mc, P in elite[:3]:
        Pp, mc2 = T.minimise(P, betas=pol_betas, maxiter=3000)
        print(f"  polish: {mc:.12f} -> {mc2:.13f} (gap {mc2-rec:+.3e})", flush=True)
        if mc2 < best[0]:
            best = (mc2, Pp)
    np.save(f"polished_{N}.npy", best[1])
    print(f"DONE N={N}: polished max_cos={best[0]:.13f} gap={best[0]-rec:+.3e} "
          f"total {time.time()-t0:.0f}s -> polished_{N}.npy", flush=True)


def log(elite, N, rec, t0, r, before=None):
    b = elite[0][0] if elite else np.inf
    imp = "" if before is None or b >= before - 1e-12 else f"  (improved from {before:.12f})"
    top3 = " ".join(f"{m:.10f}" for m, _ in elite[:3])
    print(f"round {r}: best={b:.12f} gap={b-rec:+.3e} elite=[{top3}] "
          f"({time.time()-t0:.0f}s){imp}", flush=True)


def save(out, elite, N):
    np.savez(out + "_elite.npz", mcs=np.array([m for m, _ in elite]),
             **{f"P{i}": P for i, (_, P) in enumerate(elite)})


if __name__ == "__main__":
    main()
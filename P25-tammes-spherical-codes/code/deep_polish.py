"""Deep polish: take an elite pool (or single config), fully converge each at high beta,
then run a high-beta local ILS to hop between fine basins. Saves the overall best.

Usage:
  python deep_polish.py camp100_elite.npz --N 100 [--topk 10] [--ils 300] [--seed 0] [--out NAME]
  python deep_polish.py polished_85.npy --N 85 --ils 300
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import numpy as np
import tammes as T

RECORDS = {
    72: 0.906849285445, 85: 0.922004026342, 100: 0.933385128903, 110: 0.939026290863,
    130: 0.948266309315, 150: 0.955020893900, 161: 0.958127174616, 218: 0.968881995145,
    250: 0.972802667761, 400: 0.982905526758,
}

# Thorough convergence schedule: continue beta upward, many levels, plenty of iterations.
DEEP_BETAS = tuple(np.geomspace(1e10, 1e13, 7))
ILS_BETAS = tuple(np.geomspace(1e10, 1e13, 5))


def load_pool(path):
    if path.endswith(".npz"):
        z = np.load(path)
        mcs = z["mcs"]
        Ps = [z[f"P{i}"] for i in range(len(mcs))]
        order = np.argsort(mcs)
        return [(float(mcs[i]), Ps[i]) for i in order]
    P = np.load(path)
    return [(T.max_cos(P), P)]


def perturb(P, rng, sigma):
    Q = P + sigma * rng.standard_normal(P.shape)
    Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    return Q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--topk", type=int, default=10)
    ap.add_argument("--ils", type=int, default=300)
    ap.add_argument("--sigma", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = RECORDS.get(a.N)
    rng = np.random.default_rng(a.seed)
    out = a.out or f"deep_{a.N}"

    def snapshot(P):
        """Kill-resilience: persist the incumbent best (AV may briefly lock
        the file; a short retry is enough here since we retry on next call)."""
        try:
            np.save(out + ".npy", P)
        except PermissionError:
            import time
            for _ in range(10):
                time.sleep(0.5)
                try:
                    np.save(out + ".npy", P)
                    return
                except PermissionError:
                    continue

    pool = load_pool(a.src)
    best = (np.inf, None)
    print(f"N={a.N} pool={len(pool)} best_in={pool[0][0]-rec:+.3e}", flush=True)

    # 1) fully converge each elite at high beta
    for i, (mc, P) in enumerate(pool[:a.topk]):
        Pp, mc2 = T.minimise(P, betas=DEEP_BETAS, maxiter=4000)
        if mc2 < best[0]:
            best = (mc2, Pp)
        print(f"  deep[{i}] {mc:.12f} -> {mc2:.13f} (gap {mc2-rec:+.3e})", flush=True)
    snapshot(best[1])

    # 2) high-beta ILS from the best: small perturbations + re-converge
    bmc, bP = best
    cur = (bmc, bP.copy())
    for it in range(a.ils):
        Q = perturb(cur[1], rng, a.sigma)
        Q, mc = T.minimise(Q, betas=ILS_BETAS, maxiter=2500)
        if mc < cur[0] - 1e-13:
            cur = (mc, Q)
            if mc < best[0]:
                best = (mc, Q.copy())
                snapshot(best[1])
                print(f"  ils[{it}] new best gap={mc-rec:+.3e}", flush=True)
    print(f"DONE N={a.N}: best gap={best[0]-rec:+.3e} max_cos={best[0]:.13f}", flush=True)

    np.save(out + ".npy", best[1])
    print(f"saved -> {out}.npy", flush=True)


if __name__ == "__main__":
    main()
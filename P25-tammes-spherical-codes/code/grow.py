"""Cross-N growth: start from a good config for N0, add points one at a time at the
largest-gap position, re-optimising, to reach a target N. Produces a different (often
better) init than random/spiral for hard instances.

Usage:
  python grow.py --src cfg_150.npy --N 161 --seed 0 [--n-cand 60000] [--reopt-every 1]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse
import time
import numpy as np
import tammes as T

RECORDS = {
    72: 0.906849285445, 85: 0.922004026342, 100: 0.933385128903, 110: 0.939026290863,
    130: 0.948266309315, 150: 0.955020893900, 161: 0.958127174616, 218: 0.968881995145,
    250: 0.972802667761, 400: 0.982905526758,
}
GROW_BETAS = tuple(np.geomspace(300.0, 1e10, 6))
FINAL_BETAS = tuple(np.geomspace(1e3, 1e13, 7))


def add_point(P, rng, n_cand):
    """Append the candidate that minimises the max cosine to existing points (largest gap)."""
    C = T.random_on_sphere(n_cand, rng)
    maxcos = (C @ P.T).max(axis=1)
    b = int(np.argmin(maxcos))
    return np.vstack([P, C[b:b + 1]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True)
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--n-cand", type=int, default=60000)
    ap.add_argument("--reopt-every", type=int, default=1)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    rec = RECORDS.get(a.N)
    t0 = time.time()

    P = np.load(a.src)
    P /= np.linalg.norm(P, axis=1, keepdims=True)
    N0 = len(P)
    print(f"grow N={N0} -> {a.N} from {a.src} (start max_cos={T.max_cos(P):.9f})", flush=True)

    for n in range(N0 + 1, a.N + 1):
        P = add_point(P, rng, a.n_cand)
        if (n - N0) % a.reopt_every == 0:
            P, _ = T.minimise(P, betas=GROW_BETAS, maxiter=1200)
        if n % 10 == 0 or n == a.N:
            print(f"  +{n}: max_cos={T.max_cos(P):.9f} ({time.time()-t0:.0f}s)", flush=True)

    P, mc = T.minimise(P, betas=FINAL_BETAS, maxiter=3000)
    print(f"DONE N={a.N}: grown max_cos={mc:.13f} gap={mc-rec:+.3e} total {time.time()-t0:.0f}s",
          flush=True)
    out = a.out or f"grow_{a.N}"
    np.save(out + ".npy", P)
    print(f"saved -> {out}.npy", flush=True)


if __name__ == "__main__":
    main()
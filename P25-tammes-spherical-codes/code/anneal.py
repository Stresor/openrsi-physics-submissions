"""Simulated annealing global search for Tammes.

SA on the smoothed softmax energy F_beta at fixed beta (thermal hopping escapes local
minima that basin-hopping cannot), then continuation polish to converge on the true max.

Usage:
  python anneal.py 85 --runs 8 --steps 150000 --beta 200 --seed 0 --sigma 0.15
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

POLISH_BETAS = tuple(np.geomspace(1e3, 1e13, 8))


def uniform_unit(rng):
    v = rng.standard_normal(3)
    return v / np.linalg.norm(v)


def sa_run(N, rng, beta, n_steps, T0, Tend, sigma_move, p_global):
    P = T.random_on_sphere(N, rng)
    F, _ = T.softmax_obj(P, beta, False)
    bestF, bestP = F, P.copy()
    gam = (Tend / T0) ** (1.0 / n_steps)
    Temp = T0
    exp = np.exp
    for _ in range(n_steps):
        i = rng.integers(N)
        v = uniform_unit(rng)
        if rng.random() < p_global:
            Q = v
        else:
            Q = P[i] + sigma_move * v
        P2 = P.copy()
        P2[i] = Q
        F2, _ = T.softmax_obj(P2, beta, False)
        dE = F2 - F
        if dE <= 0.0 or rng.random() < exp(-dE / Temp):
            P, F = P2, F2
            if F < bestF:
                bestF = F
                bestP = P.copy()
        Temp *= gam
    return bestP, bestF


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--runs", type=int, default=8)
    ap.add_argument("--steps", type=int, default=150000)
    ap.add_argument("--beta", type=float, default=200.0)
    ap.add_argument("--T0", type=float, default=0.05)
    ap.add_argument("--Tend", type=float, default=1e-5)
    ap.add_argument("--sigma", type=float, default=0.15)
    ap.add_argument("--p-global", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    rec = RECORDS.get(a.N)
    t0 = time.time()
    best = (np.inf, None)
    for r in range(a.runs):
        rng = np.random.default_rng(a.seed + r)
        Pb, Fb = sa_run(a.N, rng, a.beta, a.steps, a.T0, a.Tend, a.sigma, a.p_global)
        mc0 = T.max_cos(Pb)
        Pp, mc = T.minimise(Pb, betas=POLISH_BETAS, maxiter=3000)
        if mc < best[0]:
            best = (mc, Pp)
        print(f"  run{r}: sa_F={Fb:.6f} max_cos={mc0:.9f} -> polished gap={mc-rec:+.3e} "
              f"({time.time()-t0:.0f}s)", flush=True)
    print(f"DONE N={a.N}: best gap={best[0]-rec:+.3e} max_cos={best[0]:.13f} "
          f"total {time.time()-t0:.0f}s", flush=True)
    out = a.out or f"anneal_{a.N}"
    np.save(out + ".npy", best[1])
    print(f"saved -> {out}.npy", flush=True)


if __name__ == "__main__":
    main()
"""GPU batched Tammes spherical-code optimizer (numba CUDA, RTX 3070).

Ports the search strategy of tammes.py + campaign.py + deep_polish.py to a single
GPU process: R restarts are relaxed simultaneously with Adam on the log-sum-exp
smoothed min-max objective.  The sphere constraint is enforced by exact
renormalisation after every step (the LSE gradient is tangential, so the quadratic
penalty + L-BFGS-B of the CPU pipeline is unnecessary on GPU).

Math (identical objective to tammes.softmax_obj):
    F_b(P) = (1/b) log sum_{i<j} exp(b cos_ij),   w_ij = softmax over pairs
    Gt_i   = sum_{j!=i} w_ij (U_j - cos_ij U_i)   (tangential)
    P_i   <- renormalise( P_i - lr * adam(Gt_i / |P_i|) )

Phases:
  1. multistart : spiral + greedy + (R-2) random starts through the beta ladder
                  geomspace(start, top, levels), per-level lr ~ sqrt rule [fp32 GPU]
  2. ILS rounds : perturb/relocate elites + fresh randoms, re-converge,
                  keep an elite pool (dedupe)                                   [fp32 GPU]
  3. deep       : top elites + batched ILS on capped ladders (1e5..1e8; above
                  that fp32 cos resolution ~6e-8 drowns the LSE weights) [fp32 GPU]
  4. final      : deep_polish.py -- fp64 L-BFGS-B on the elite pool (DEEP_BETAS
                  1e10..1e13) + high-beta ILS -- the proven record chaser [CPU]

Outputs (all in CWD):
  <out>_elite.npz   deep_polish-compatible elite pool (mcs, P0..Pk)
  <out>.npy         best configuration after the fp64 polish  (gpu<N>d<seed>.npy)
  <out>_raw.npy     best configuration before the fp64 polish

Usage:
  python tammes_gpu.py 110 --seed 12 --restarts 256 --rounds 40
  python tammes_gpu.py 161 --seed 15 --resume
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

# ------------------------------------------------------------------ CUDA bootstrap
# numba CUDA needs nvvm.dll + libdevice.10.bc + cudart/nvrtc; the pip wheels
# nvidia-cuda-{nvcc,nvrtc,runtime}-cu12 ship them under site-packages\nvidia.
# Assemble a pseudo CUDA_HOME (cuda_shim\) next to this file and point numba at it.
def _setup_cuda_home():
    import shutil
    import sysconfig
    sp = sysconfig.get_paths()["purelib"]
    here = os.path.dirname(os.path.abspath(__file__))
    ch = os.path.join(here, "cuda_shim")
    pairs = [
        (os.path.join(sp, r"nvidia\cuda_nvcc\nvvm\bin\nvvm64_40_0.dll"),
         os.path.join(ch, "nvvm", "bin", "nvvm.dll")),
        (os.path.join(sp, r"nvidia\cuda_nvcc\nvvm\libdevice\libdevice.10.bc"),
         os.path.join(ch, "nvvm", "libdevice", "libdevice.10.bc")),
        (os.path.join(sp, r"nvidia\cuda_runtime\bin\cudart64_12.dll"),
         os.path.join(ch, "bin", "cudart64_12.dll")),
        (os.path.join(sp, r"nvidia\cuda_nvrtc\bin\nvrtc64_120_0.dll"),
         os.path.join(ch, "bin", "nvrtc64_120_0.dll")),
        (os.path.join(sp, r"nvidia\cuda_nvrtc\bin\nvrtc-builtins64_129.dll"),
         os.path.join(ch, "bin", "nvrtc-builtins64_129.dll")),
    ]
    for src, dst in pairs:
        if os.path.exists(src) and not os.path.exists(dst):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copy2(src, dst)
    os.environ["CUDA_HOME"] = ch
    os.environ["CUDA_PATH"] = ch
    for d in (os.path.join(ch, "bin"), os.path.join(ch, "nvvm", "bin")):
        if d not in os.environ.get("PATH", ""):
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
        try:
            os.add_dll_directory(d)
        except OSError:
            pass


_setup_cuda_home()

import warnings

warnings.filterwarnings("ignore", message=".*GPU under-utilization.*")

import argparse
import math
import sys
import time

import numpy as np
from numba import cuda

import tammes as T

RECORDS = {
    72: 0.906849285445, 85: 0.922004026342, 100: 0.933385128903, 110: 0.939026290863,
    130: 0.948266309315, 150: 0.955020893900, 161: 0.958127174616, 218: 0.968881995145,
    250: 0.972802667761, 400: 0.982905526758,
}

DEEP_BETAS = tuple(np.geomspace(1e10, 1e13, 7))
ILS_BETAS = tuple(np.geomspace(1e10, 1e13, 5))

THREADS = 128          # threads per block (one block per restart)
MAXR = 8               # max rows per thread  -> supports N <= THREADS*MAXR = 1024
B1, B2, AEPS = 0.9, 0.999, 1e-12


# ------------------------------------------------------------------ GPU kernels
@cuda.jit
def _relax_kernel(P, Am, Av, beta_sched, lr_sched, n_levels, steps):
    """Batched Adam relaxation.  P: (R,N,3) float32, kept on the unit sphere
    (renormalised after every step); Am/Av: Adam moments, same shape.
    lr_sched[lev] is the per-level learning rate (decays to 1/3 within a level);
    measured stability: max useful lr scales down with beta (~ sqrt rule)."""
    r = cuda.blockIdx.x
    t = cuda.threadIdx.x
    T_ = cuda.blockDim.x
    N = P.shape[1]

    red_m = cuda.shared.array((THREADS,), dtype=np.float32)
    red_s = cuda.shared.array((THREADS,), dtype=np.float32)
    gl = cuda.local.array((MAXR, 3), dtype=np.float32)

    for lev in range(n_levels):
        b = beta_sched[lev]
        for s in range(steps):
            # ---- stage A: per-row max and log-sum-exp of b*cos (j != i) ----
            m_loc = np.float32(-3.0e30)
            s_loc = np.float32(0.0)
            i = t
            while i < N:
                ux = P[r, i, 0]
                uy = P[r, i, 1]
                uz = P[r, i, 2]
                m_i = np.float32(-3.0e30)
                s_i = np.float32(0.0)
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
                ax = np.float32(0.0)
                ay = np.float32(0.0)
                az = np.float32(0.0)
                cs = np.float32(0.0)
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


@cuda.jit
def _perturb_kernel(P, noise, sigma):
    """P <- renormalise(P + sigma*noise), in place.  noise: (R,N,3) float32."""
    r = cuda.blockIdx.x
    t = cuda.threadIdx.x
    T_ = cuda.blockDim.x
    N = P.shape[1]
    i = t
    while i < N:
        for c in range(3):
            P[r, i, c] += sigma * noise[r, i, c]
        n2 = P[r, i, 0] * P[r, i, 0] + P[r, i, 1] * P[r, i, 1] + P[r, i, 2] * P[r, i, 2]
        inv = 1.0 / math.sqrt(n2)
        for c in range(3):
            P[r, i, c] *= inv
        i += T_


# ------------------------------------------------------------------ CPU helpers
def relax_batch(P0, betas, steps=2000, lr0=3e-3):
    """Relax a batch (R,N,3) float32 through the beta ladder on GPU.  In place.
    Per-level lr = clip(lr0 * sqrt(betas[0]/beta), 1e-5, lr0) -- measured
    stability curve of Adam-on-LSE (fixed lr overshoots as beta grows)."""
    R, N, _ = P0.shape
    assert N <= THREADS * MAXR, f"N={N} too large for one block"
    Pd = cuda.to_device(np.ascontiguousarray(P0, dtype=np.float32))
    Am = cuda.to_device(np.zeros((R, N, 3), dtype=np.float32))
    Av = cuda.to_device(np.zeros((R, N, 3), dtype=np.float32))
    bs = cuda.to_device(np.asarray(betas, dtype=np.float32))
    b64 = np.asarray(betas, dtype=np.float64)
    lrs = np.clip(lr0 * np.sqrt(b64[0] / b64), 1e-5, lr0)
    ls = cuda.to_device(lrs.astype(np.float32))
    _relax_kernel[(R, THREADS)](Pd, Am, Av, bs, ls, len(betas), steps)
    return Pd.copy_to_host().astype(np.float64)


def max_cos_batch(Ps):
    """max pairwise cosine for each (N,3) config; Ps: list of float64 arrays."""
    out = np.empty(len(Ps))
    for k, P in enumerate(Ps):
        U = P / np.linalg.norm(P, axis=1, keepdims=True)
        G = U @ U.T
        np.fill_diagonal(G, -np.inf)
        out[k] = G.max()
    return out


def update_elite(elite, results, elite_size, dedupe_tol=1e-6):
    allc = sorted(elite + list(results), key=lambda t: t[0])
    out = []
    for mc, P in allc:
        if any(abs(mc - emc) <= dedupe_tol for emc, _ in out):
            continue
        out.append((mc, P))
        if len(out) >= elite_size:
            break
    return out


def greedy_init(N, rng, n_cand=4000):
    arr = np.empty((N, 3))
    arr[0] = T.random_on_sphere(1, rng)[0]
    for k in range(1, N):
        C = T.random_on_sphere(n_cand, rng)
        minc = (C @ arr[:k].T).max(axis=1)
        arr[k] = C[np.argmin(minc)]
    return arr


def perturb(P, rng, sigma):
    Q = P + rng.normal(0.0, sigma, size=P.shape)
    return Q / np.linalg.norm(Q, axis=1, keepdims=True)


def relocate(P, rng, n_remove, n_cand=30000):
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    G = U @ U.T
    np.fill_diagonal(G, -np.inf)
    crowd = G.max(axis=1)
    drop = set(np.argsort(-crowd)[:n_remove].tolist())
    Q = np.array([U[i] for i in range(len(P)) if i not in drop])
    if Q.shape[0] == 0:                      # guard for tiny N
        Q = U[: max(1, len(P) // 2)].copy()
    for _ in range(n_remove):
        C = T.random_on_sphere(n_cand, rng)
        minc = (C @ Q.T).max(axis=1)
        Q = np.vstack([Q, C[int(np.argmin(minc))]])
    return Q


def _replace_retry(src, dst, attempts=15, delay=0.4):
    """os.replace with retries: antivirus/Defender may briefly lock freshly
    written files on Windows (WinError 5), which otherwise kills the stream."""
    last = None
    for i in range(attempts):
        try:
            os.replace(src, dst)
            return
        except PermissionError as e:
            last = e
            time.sleep(delay * (1 + i * 0.5))
    raise last


def save_npz(out, elite, N):
    """Save the elite pool.  If the canonical *_elite.npz is locked by an
    external agent (AV/sync; seen holding it for minutes), fall back to
    *_elite_alt.npz -- resume and deep_polish pick whichever exists."""
    tmp = f"{out}_elite.tmp{os.getpid()}.npz"
    np.savez(tmp, mcs=np.array([m for m, _ in elite]),
             **{f"P{i}": P for i, (_, P) in enumerate(elite)})
    dst = out + "_elite.npz"
    try:
        _replace_retry(tmp, dst, attempts=40, delay=1.0)
    except PermissionError:
        dst = out + "_elite_alt.npz"
        _replace_retry(tmp, dst, attempts=10, delay=1.0)
        print(f"  note: {out}_elite.npz locked -> saved {dst}", flush=True)
    return dst


def save_npy(path, P):
    tmp = f"{path}.tmp{os.getpid()}.npy"
    np.save(tmp, P)
    try:
        _replace_retry(tmp, path, attempts=40, delay=1.0)
    except PermissionError:
        alt = path.replace(".npy", "_alt.npy")
        _replace_retry(tmp, alt, attempts=10, delay=1.0)
        print(f"  note: {path} locked -> saved {alt}", flush=True)


def elite_path(out):
    """Canonical elite file if present, else the alt fallback."""
    for suf in ("_elite.npz", "_elite_alt.npz"):
        p = out + suf
        if os.path.exists(p):
            return p
    return out + "_elite.npz"


def log_line(tag, best, rec, t0, extra=""):
    gap = best - rec if rec else float("nan")
    print(f"[{tag}] best={best:.13f} gap={gap:+.3e} ({time.time()-t0:.0f}s){extra}",
          flush=True)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("N", type=int)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--restarts", type=int, default=256, help="phase-1 batch size")
    ap.add_argument("--batch", type=int, default=256, help="per-ILS-round batch size")
    ap.add_argument("--rounds", type=int, default=40)
    ap.add_argument("--elite", type=int, default=12)
    ap.add_argument("--fresh", type=int, default=32, help="fresh randoms per ILS round")
    ap.add_argument("--sigma", type=float, default=0.10)
    ap.add_argument("--relocate-frac", type=float, default=0.5)
    ap.add_argument("--start", type=float, default=150.0)
    ap.add_argument("--top", type=float, default=1e9)
    ap.add_argument("--levels", type=int, default=5)
    ap.add_argument("--steps", type=int, default=2000, help="Adam steps per beta level")
    ap.add_argument("--lr", type=float, default=3e-3,
                    help="base lr; per-level lr = clip(lr*sqrt(start/beta), 1e-5, lr)")
    ap.add_argument("--deep-ils", type=int, default=400, help="batched high-beta ILS iters")
    ap.add_argument("--deep-steps", type=int, default=1000)
    ap.add_argument("--cpu-ils", type=int, default=200,
                    help="deep_polish.py fp64 ILS iterations (phase 4)")
    ap.add_argument("--no-cpu-polish", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    N = a.N
    rec = RECORDS.get(N)
    out = a.out or f"gpu{N}d{a.seed}"
    rng = np.random.default_rng(a.seed)
    t0 = time.time()
    betas = tuple(np.geomspace(a.start, a.top, a.levels))

    dev = cuda.gpus[0]
    print(f"N={N} seed={a.seed} device={dev.name} betas={betas} "
          f"restarts={a.restarts} rounds={a.rounds} steps/level={a.steps}", flush=True)

    elite = []
    best = (np.inf, None)

    # ---------------- phase 1: multistart ----------------
    ep = elite_path(out)
    if a.resume and os.path.exists(ep):
        z = np.load(ep)
        elite = [(float(m), z[f"P{i}"]) for i, m in enumerate(z["mcs"])]
        print(f"resumed with {len(elite)} elites from {os.path.basename(ep)}", flush=True)
    else:
        starts = [T.spiral(N), greedy_init(N, np.random.default_rng(a.seed * 100003))]
        for w in range(a.restarts - 2):
            starts.append(T.random_on_sphere(N, np.random.default_rng(a.seed * 100003 + w + 1)))
        P0 = np.stack(starts).astype(np.float32)
        P = relax_batch(P0, betas, steps=a.steps, lr0=a.lr)
        mcs = max_cos_batch([P[k] for k in range(len(P))])
        results = sorted(zip(mcs.tolist(), [P[k] for k in range(len(P))]), key=lambda t: t[0])
        elite = update_elite(elite, results, a.elite)
        best = (elite[0][0], elite[0][1])
        log_line("phase1", best[0], rec, t0, f"  elites={[f'{m:.10f}' for m,_ in elite[:3]]}")
        save_npz(out, elite, N)
        save_npy(out + "_raw.npy", best[1])

    # ---------------- phase 2: ILS rounds ----------------
    for r in range(1, a.rounds + 1):
        n_pert = max(a.batch - a.fresh, 1)
        jobs = []
        for i in range(n_pert):
            mc, P = elite[i % len(elite)]
            if rng.random() < a.relocate_frac:
                k = min(int(rng.choice([1, 2, 3, 5])), max(1, N // 8))
                jobs.append(relocate(P, rng, k))
            else:
                sig = a.sigma * float(rng.choice([0.5, 1.0, 2.0]))
                jobs.append(perturb(P, rng, sig))
        for j in range(a.fresh):
            jobs.append(T.random_on_sphere(N, np.random.default_rng(a.seed * 7919 + r * 131 + j)))
        P0 = np.stack(jobs).astype(np.float32)
        before = elite[0][0]
        P = relax_batch(P0, betas, steps=a.steps, lr0=a.lr)
        mcs = max_cos_batch([P[k] for k in range(len(P))])
        results = list(zip(mcs.tolist(), [P[k] for k in range(len(P))]))
        elite = update_elite(elite, results, a.elite)
        save_npz(out, elite, N)
        if elite[0][0] < best[0]:
            best = (elite[0][0], elite[0][1])
            save_npy(out + "_raw.npy", best[1])
        imp = "  ** improved **" if elite[0][0] < before - 1e-12 else ""
        log_line(f"round{r}", elite[0][0], rec, t0, imp)

    # ---------------- phase 3: deep GPU polish (capped ladders: fp32 noise floor
    # makes LSE weights garbage above beta ~1e8; sharp refinement is fp64/CPU) ----
    topk = min(len(elite), 10)
    deep_betas = tuple(np.geomspace(1e6, 1e8, 3))
    P0 = np.stack([elite[i][1] for i in range(topk)]).astype(np.float32)
    P = relax_batch(P0, deep_betas, steps=a.deep_steps, lr0=a.lr / 3)
    mcs = max_cos_batch([P[k] for k in range(len(P))])
    deep_elite = update_elite(elite, list(zip(mcs.tolist(), [P[k] for k in range(len(P))])),
                              topk)
    if deep_elite[0][0] < best[0]:
        best = (deep_elite[0][0], deep_elite[0][1])
    log_line("deep", best[0], rec, t0)

    # batched high-beta ILS from the deep elites
    cur = [(m, P.copy()) for m, P in deep_elite[:4]]
    ils_rng = np.random.default_rng(a.seed + 777)
    for it in range(a.deep_ils):
        P0 = np.stack([perturb(c[1], ils_rng, 0.06) for c in cur]).astype(np.float32)
        ils_betas = tuple(np.geomspace(1e5, 1e7, 3))
        P = relax_batch(P0, ils_betas, steps=max(a.deep_steps // 2, 200), lr0=a.lr / 10)
        mcs = max_cos_batch([P[k] for k in range(len(P))])
        new = []
        for k in range(len(cur)):
            if mcs[k] < cur[k][0] - 1e-7:
                new.append((float(mcs[k]), P[k]))
            else:
                new.append(cur[k])
            if mcs[k] < best[0]:
                best = (float(mcs[k]), P[k].copy())
                save_npy(out + "_raw.npy", best[1])
                g = best[0] - rec if rec is not None else float("nan")
                print(f"  ils[{it}] new best gap={g:+.3e}", flush=True)
        cur = new
        if it % 50 == 49:
            log_line(f"deepils{it+1}", best[0], rec, t0)

    # ---------------- phase 4: fp64 CPU deep polish (proven deep_polish.py) ----
    if not a.no_cpu_polish:
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        g = best[0] - rec if rec is not None else float("nan")
        print(f"deep_polish (fp64, ils={a.cpu_ils}) on elite pool (gap {g:+.3e}) ...",
              flush=True)
        cmd = [sys.executable, os.path.join(here, "deep_polish.py"),
               elite_path(out), "--N", str(N), "--topk", "6",
               "--ils", str(a.cpu_ils), "--sigma", "0.05",
               "--seed", str(a.seed + 1), "--out", out + "_deep"]
        subprocess.run(cmd, cwd=here)
        try:
            deepP = np.load(out + "_deep.npy")
            deepMC = float(T.max_cos(deepP))
            if deepMC < best[0]:
                best = (deepMC, deepP)
        except FileNotFoundError:
            print("  deep_polish produced no output; keeping GPU best", flush=True)
        log_line("cpu-polish", best[0], rec, t0)

    save_npy(out + ".npy", best[1])
    save_npz(out, update_elite(elite, [(best[0], best[1])], a.elite), N)
    g = best[0] - rec if rec is not None else float("nan")
    print(f"DONE N={N}: max_cos={best[0]:.13f} gap={g:+.3e} "
          f"total {time.time()-t0:.0f}s -> {out}.npy", flush=True)


if __name__ == "__main__":
    main()
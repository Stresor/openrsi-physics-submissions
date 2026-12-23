"""Run a sequential stream of (ILS campaign -> deep polish) for one or more instances.

Usage: python drive_stream.py 100:11 110:12 85:13
Each spec is N:seed. Outputs: camp<N>d<seed>_elite.npz, deep<N>d<seed>.npy.
After each campaign, restores backup_20261219/polished_<N>.npy if the campaign's
final polish produced a worse polished_<N>.npy (campaign.py overwrites it).
"""
import argparse
import os
import shutil
import subprocess
import sys

import numpy as np


def maxcos(P):
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    G = U @ U.T
    np.fill_diagonal(G, -np.inf)
    return float(G.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("specs", nargs="+", help="N:seed pairs, e.g. 100:11")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--rounds", type=int, default=80)
    ap.add_argument("--ils", type=int, default=400)
    a = ap.parse_args()

    for spec in a.specs:
        Ns, seed = spec.split(":")
        N, seed = int(Ns), int(seed)
        out = f"camp{N}d{seed}"
        print(f"=== campaign N={N} seed={seed} rounds={a.rounds} ===", flush=True)
        subprocess.run([sys.executable, "campaign.py", str(N),
                        "--workers", str(a.workers), "--rounds", str(a.rounds),
                        "--seed", str(seed), "--out", out], check=True)
        elite = out + "_elite.npz"
        if os.path.exists(elite):
            subprocess.run([sys.executable, "deep_polish.py", elite,
                            "--N", str(N), "--topk", "10",
                            "--ils", str(a.ils), "--seed", str(seed + 100),
                            "--out", f"deep{N}d{seed}"], check=True)
        # campaign.py overwrites polished_<N>.npy; keep the better of it vs the backup
        bak = os.path.join("backup_20261219", f"polished_{N}.npy")
        cur = f"polished_{N}.npy"
        if os.path.exists(bak) and os.path.exists(cur):
            if maxcos(np.load(bak)) < maxcos(np.load(cur)):
                shutil.copy2(bak, cur)
                print(f"restored backup polished_{N}.npy (campaign polish was worse)", flush=True)
    print("STREAM DONE", flush=True)


if __name__ == "__main__":
    main()
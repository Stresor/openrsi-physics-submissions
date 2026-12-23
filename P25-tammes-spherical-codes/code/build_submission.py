"""Build submission/tammes.json from the best config per N found in the working directory.

Scans *.npy whose name encodes an instance size (cfg_<N>, polished_<N>, deep<N>, deep_<N>,
grow_<N>, anneal<N>, anneal_<N>), verifies len(P)==N, renormalises to the unit sphere, and
keeps the configuration with the smallest max pairwise cosine for each N. Full float64
precision is emitted.

Usage: python build_submission.py [--out DIR] [--prefixes cfg,polished,deep,grow,anneal]
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import argparse
import glob
import json
import re
import numpy as np

DEFAULT_PREFIXES = ("cfg", "polished", "deep", "grow", "anneal", "elite", "gpu", "sub")
# prefix + optional '_' + digits + optional letter-digit tag (e.g. deep100d11) + '.npy'
NAME_RE = re.compile(r"^(?P<pre>[A-Za-z]+)_?(?P<n>\d+)(?:[A-Za-z]\d+)?\.npy$")


def _maxcos(P):
    U = P / np.linalg.norm(P, axis=1, keepdims=True)
    G = U @ U.T
    np.fill_diagonal(G, -np.inf)
    return float(G.max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../submission")
    ap.add_argument("--prefixes", default=",".join(DEFAULT_PREFIXES))
    a = ap.parse_args()
    prefixes = set(p.strip() for p in a.prefixes.split(",") if p.strip())

    best = {}  # N(str) -> (maxcos, path, P)
    for f in sorted(glob.glob("*.npy")):
        m = NAME_RE.match(os.path.basename(f))
        if not m or m.group("pre") not in prefixes:
            continue
        N = int(m.group("n"))
        try:
            P = np.asarray(np.load(f), dtype=np.float64)
        except Exception as e:
            print(f"  skip {f}: load error {e}")
            continue
        if P.ndim != 2 or P.shape[1] != 3 or P.shape[0] != N:
            print(f"  skip {f}: shape {P.shape} != ({N},3)")
            continue
        P = P / np.linalg.norm(P, axis=1, keepdims=True)
        mc = _maxcos(P)
        key = str(N)
        if key not in best or mc < best[key][0]:
            if key in best:
                print(f"  {key}: replace {os.path.basename(best[key][1])} ({best[key][0]:.13f}) "
                      f"-> {os.path.basename(f)} ({mc:.13f})")
            best[key] = (mc, f, P)
        else:
            print(f"  {key}: keep {os.path.basename(best[key][1])} ({best[key][0]:.13f}) "
                  f"over {os.path.basename(f)} ({mc:.13f})")

    sub = {k: best[k][2].tolist() for k in best}
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "tammes.json")
    with open(path, "w") as fh:
        json.dump(sub, fh)
    print(f"\nwrote {path}  ({os.path.getsize(path)} bytes, {len(sub)} instances: "
          f"{sorted(sub, key=int)})")
    for k in sorted(sub, key=int):
        print(f"  N={k}: max_cos={best[k][0]:.13f}  from {os.path.basename(best[k][1])}")


if __name__ == "__main__":
    main()
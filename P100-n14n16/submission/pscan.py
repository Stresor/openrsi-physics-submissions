"""Parallel all-origin screen for additive cyclic [[n,1]]_3 codes (extends #543's orbit_scan.py).

Phase 1 (fast, serial): enumerate cyclic codes, orbit-reduce under coordinate multipliers and
global SL(2,3), pick orbit representatives (same convention as orbit_scan.py/cert.py).
Phase 2 (parallel): lean all-origin float screen per representative; resumable via jsonl.

Usage: python pscan.py n nworkers [grid_hi]
Output: orb{n}_scan.jsonl with one record per orbit rep: {"i","lab","orbit","thr_all","alive"}.
"""
import numpy as np, sys, json, itertools, math, os, time
from multiprocessing import Pool
from cyclic import enumerate_codes
from qdist import rref3

n = int(sys.argv[1])
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 8
GRID_HI = float(sys.argv[3]) if len(sys.argv) > 3 else 0.42
FN = f"orb_{n}_scan.jsonl"

SL = [np.array(m).reshape(2, 2) for m in itertools.product(range(3), repeat=4)
      if (m[0] * m[3] - m[1] * m[2]) % 3 == 1]
assert len(SL) == 24
US = [u for u in range(1, n) if math.gcd(u, n) == 1]


def key(C):
    return rref3(np.asarray(C, dtype=np.int64))[0].tobytes()


def images(C):
    x, z = C[:, :n], C[:, n:]
    for u in US:
        perm = [(u * i) % n for i in range(n)]
        xp = np.zeros_like(x); zp = np.zeros_like(z); xp[:, perm] = x; zp[:, perm] = z
        for M in SL:
            yield np.concatenate([(M[0, 0] * xp + M[0, 1] * zp) % 3,
                                  (M[1, 0] * xp + M[1, 1] * zp) % 3], axis=1)


def screen_worker(args):
    i, lab, Cbytes, sz = args
    C = np.frombuffer(Cbytes, dtype=np.int8).reshape(n - 1, 2 * n).astype(np.int64)
    from lean_allorig import screen
    eg = np.linspace(0.01, GRID_HI, 42)
    r = screen(C, n, EG=eg)
    return {"i": i, "lab": lab, "orbit": sz, "thr_all": float(r[0]), "alive": int(r[1])}


if __name__ == "__main__":
    t0 = time.time()
    codes = [(l, C.astype(np.int8)) for l, C in enumerate_codes(n)]
    print("enumerated", len(codes), "codes in", round(time.time() - t0, 1), "s", flush=True)
    allkeys = {key(C) for _, C in codes}
    print("keys in", round(time.time() - t0, 1), "s", flush=True)
    seen = set(); reps = []
    for i, (lab, C) in enumerate(codes):
        k = key(C)
        if k in seen:
            continue
        orb = {key(D) for D in images(C)}
        assert all(o in allkeys for o in orb), "image not cyclic?"
        seen |= orb
        reps.append((i, lab, C.tobytes(), len(orb)))
    print("orbits", len(reps), "sum", sum(r[3] for r in reps), "in", round(time.time() - t0, 1), "s", flush=True)
    done = set()
    if os.path.exists(FN):
        with open(FN) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["i"])
                except Exception:
                    pass
    todo = [r for r in reps if r[0] not in done]
    print("todo", len(todo), flush=True)
    with open(FN, "a") as out, Pool(NW) as pool:
        for rec in pool.imap_unordered(screen_worker, todo, chunksize=1):
            out.write(json.dumps(rec) + "\n"); out.flush()
            print("rep", rec["i"], "thr_all", rec["thr_all"], "alive", rec["alive"],
                  round(time.time() - t0, 1), "s", flush=True)
    print("done", round(time.time() - t0, 1), "s", flush=True)
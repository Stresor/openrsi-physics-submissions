"""Single-e all-origin certification for additive cyclic [[n,1]]_3 codes (extends #543's cert.py to n=16).

For every orbit representative C and every origin (character of C^perp indexed by coefficient
vector s in F3^(n+1), same layout as search.all_origins):
  - float separable complex DFT (cos/sin slice passes) of ind[r] = t^wt(r), t = (E-1)/2, E = 387/1000,
    over C^perp (3^(n+1) points) gives F_s(t); over C (3^(n-1) points) gives D_s(t), broadcast over
    the two logical digits exactly as search.all_origins does.
  - fails_at(E):  D <= 0  or  F >= (1+8t) D   =>  threshold <= E   (cert.py's fails_at, E below the
    Golay threshold 0.38715434647179553, so this certifies "does not beat Golay").
  - Origins with margin < 0 (float exception) or |margin| <= TOL (float boundary) are rechecked
    exactly: integer weight/character enumeration + Fraction Horner + cert.py-style grid search
    (GRID = k/2000, k = 1..774). A witness anywhere on the grid certifies threshold <= witness.

Usage: python cert16.py n nworkers
Output: cert{n}_singleE.jsonl (one record per orbit rep, resumable) + cert{n}_singleE_summary.json
"""
import numpy as np, sys, json, os, time, itertools, math
from fractions import Fraction as Fr
from multiprocessing import Pool
from cyclic import enumerate_codes
from qdist import rref3, span
from search import basis_perp

E_FR = Fr(387, 1000)                 # certification point, < Golay threshold
T_STAR = (E_FR - 1) / 2              # -613/2000
ONE8T_FR = 1 + 8 * T_STAR            # -363/250
E_F = 387 / 1000
T_F = (E_F - 1) / 2
ONE8T_F = 1 + 8 * T_F                # float version
TOL = 1e-4                           # float margin tolerance (measured error ~1e-7, see test_cert16.py)
GRID = [Fr(k, 2000) for k in range(1, 775)]   # cert.py's grid 0.0005 .. 0.387

n = int(sys.argv[1]) if len(sys.argv) > 1 else 16
NW = int(sys.argv[2]) if len(sys.argv) > 2 else 3
FN = f"cert_{n}_singleE.jsonl"
SUM = f"cert_{n}_singleE_summary.json"

SL = [np.array(m).reshape(2, 2) for m in itertools.product(range(3), repeat=4)
      if (m[0] * m[3] - m[1] * m[2]) % 3 == 1]
US = [u for u in range(1, n) if math.gcd(u, n) == 1]


def key(C):
    return rref3(np.asarray(C, np.int64))[0].tobytes()


def images(C):
    x, z = C[:, :n], C[:, n:]
    for u in US:
        p = [(u * i) % n for i in range(n)]
        xp = np.zeros_like(x); zp = np.zeros_like(z); xp[:, p] = x; zp[:, p] = z
        for M in SL:
            yield np.concatenate([(M[0, 0] * xp + M[0, 1] * zp) % 3,
                                  (M[1, 0] * xp + M[1, 1] * zp) % 3], axis=1)


def cst(cs, ss, m):
    """Separable complex DFT over m axes of flat 3^m arrays; returns (real, imag) parts.
    Axis k <-> digit of row k (row 0 least significant), matching search.shell_fft's layout.
    Ping-pong buffers: allocations happen once per call, not once per pass."""
    SQ3 = math.sqrt(3) / 2
    nc = np.empty_like(cs)
    ns = np.empty_like(ss)
    for k in range(m):
        A = 3 ** k; B = 3 ** (m - 1 - k)
        C = cs.reshape(A, 3, B); S = ss.reshape(A, 3, B)
        c0, c1, c2 = C[:, 0], C[:, 1], C[:, 2]
        s0, s1, s2 = S[:, 0], S[:, 1], S[:, 2]
        NC = nc.reshape(A, 3, B); NS = ns.reshape(A, 3, B)
        u = c0 - 0.5 * (c1 + c2); v = s0 - 0.5 * (s1 + s2)
        p = SQ3 * (s1 - s2); q = SQ3 * (c1 - c2)
        NC[:, 0] = c0 + c1 + c2; NS[:, 0] = s0 + s1 + s2
        NC[:, 1] = u - p; NS[:, 1] = v + q
        NC[:, 2] = u + p; NS[:, 2] = v - q
        cs, nc = nc, cs
        ss, ns = ns, ss
    return cs, ss


def weights_chunked(Pb, n):
    """wt(r) for all r in span(Pb) (3^(n+1) rows), chunked to bound memory. Row k = digit 3^k.
    All arithmetic stays int8 (int64 promotion was the 29 s bottleneck)."""
    m = Pb.shape[0]
    inner_k = min(n - 1, 12)
    inner = span(Pb[:inner_k])                      # int8, 3^inner_k x 2n
    Pb8 = Pb.astype(np.int8)
    wt = np.empty(3 ** m, dtype=np.int8)
    outer = m - inner_k
    rowoff = 0
    for c in range(3 ** outer):
        base = np.zeros(2 * n, dtype=np.int8)
        for k in range(outer):
            d = (c // 3 ** k) % 3
            if d:
                base = (base + d * Pb8[inner_k + k]) % 3
        V = (inner + base) % 3
        wt[rowoff:rowoff + 3 ** inner_k] = \
            np.count_nonzero(V[:, :n] | V[:, n:], axis=1).astype(np.int8)
        rowoff += 3 ** inner_k
    return wt, inner_k


def digit_matrix(m):
    j = np.arange(3 ** m, dtype=np.int64)
    return ((j[:, None] // 3 ** np.arange(m)) % 3).astype(np.int8)


def exact_poly(sdig, wt, inner_k, nw):
    """coeff[w] = N_{w,0} - N_{w,1}: integer coefficients of sum_v w^[s,v] t^wt(v) over the span,
    s given by digit list sdig (length m), wt the matching weight array."""
    m = len(sdig)
    R = digit_matrix(inner_k)
    chi0 = (R @ np.array(sdig[:inner_k], dtype=np.int64)) % 3
    cnt = np.zeros(99, dtype=np.int64)
    outer = m - inner_k
    for c in range(3 ** outer):
        base = 0
        for k in range(outer):
            d = (c // 3 ** k) % 3
            if d and sdig[inner_k + k]:
                base += d * sdig[inner_k + k]
        chi = (chi0 + base) % 3 if base else chi0
        key = wt[c * 3 ** inner_k:(c + 1) * 3 ** inner_k].astype(np.int16) * 3 + chi
        cnt += np.bincount(key, minlength=99)
    return np.array([cnt[3 * w] - cnt[3 * w + 1] for w in range(2 * nw + 1)], dtype=np.int64)


def horner(coeff, t):
    r = Fr(0)
    for w in range(len(coeff) - 1, -1, -1):
        r = r * t + int(coeff[w])
    return r


def exact_fails(cD, cF, e):
    t = (e - 1) / 2
    D = horner(cD, t)
    return D <= 0 or horner(cF, t) >= (1 + 8 * t) * D


def witness_exact(cD, cF):
    for e in GRID:
        if exact_fails(cD, cF, e):
            return e
    return None


def worker(args):
    i, lab, Cbytes, orb = args
    t0 = time.time()
    C = np.frombuffer(Cbytes, dtype=np.int8).reshape(n - 1, 2 * n).astype(np.int64)
    Cb, Pb = basis_perp(C, n)
    assert Cb is not None and Pb.shape == (n + 1, 2 * n), f"rep {i}: bad basis"
    wtF, inner_k = weights_chunked(Pb, n)
    wtC = wtF[:3 ** (n - 1)]          # outer digits zero -> elements of C
    POW = np.empty(2 * n + 1)
    POW[0] = 1.0
    for w in range(1, 2 * n + 1):
        POW[w] = POW[w - 1] * T_F
    # F side: full C^perp transform
    cs = POW[wtF]
    ss = np.zeros(3 ** (n + 1))
    CF, SF = cst(cs, ss, n + 1)       # CF = F_s(t) (imag cancels by v <-> -v symmetry)
    # D side: C transform, broadcast over logical digits
    csC = POW[wtC]
    ssC = np.zeros(3 ** (n - 1))
    CD, SD = cst(csC, ssC, n - 1)
    Dv = np.broadcast_to(CD, (3, 3, 3 ** (n - 1))).reshape(-1)
    margin = CF - ONE8T_F * Dv        # fails_at(E) <=> margin >= 0 when D > 0
    certified = (Dv <= 0) | (margin >= 0)
    exc = np.nonzero((~certified))[0]
    bnd = np.nonzero((Dv > 0) & (np.abs(margin) <= TOL))[0]
    exact_set = np.union1d(exc, bnd)
    n_cert = int(certified.sum())
    genuine = []
    n_exact = len(exact_set)
    for s in exact_set:
        sdigF = [(int(s) // 3 ** k) % 3 for k in range(n + 1)]
        sC = int(s) % 3 ** (n - 1)
        sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
        inner_kD = min(n - 1, 12)
        cD = exact_poly(sdigD, wtC, inner_kD, n)
        cF = exact_poly(sdigF, wtF, inner_k, n)
        if exact_fails(cD, cF, E_FR):
            n_cert += 1               # float said certified but exact confirms at E
        else:
            w = witness_exact(cD, cF)
            if w is None:
                genuine.append(int(s))
            else:
                n_cert += 1           # witness below E => threshold <= w < ... <= 0.387 < E
    rec = {"i": i, "lab": lab, "orbit": orb, "origins": 3 ** (n + 1),
           "certified": n_cert, "exact_rechecked": n_exact, "genuine": genuine,
           "margin_min": float(margin.min()), "margin_max": float(margin.max()),
           "secs": round(time.time() - t0, 1)}
    return rec


if __name__ == "__main__":
    t0 = time.time()
    codes = [(l, C.astype(np.int8)) for l, C in enumerate_codes(n)]
    print("enumerated", len(codes), "in", round(time.time() - t0, 1), "s", flush=True)
    allkeys = {key(C) for _, C in codes}
    seen = set(); reps = []
    for i, (lab, C) in enumerate(codes):
        k = key(C)
        if k in seen:
            continue
        orb = {key(D) for D in images(C)}
        assert all(o in allkeys for o in orb), f"image not cyclic at rep {i}"
        seen |= orb
        reps.append((i, lab, C.tobytes(), len(orb)))
    print("orbits", len(reps), "sum", sum(r[3] for r in reps), flush=True)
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
        for rec in pool.imap_unordered(worker, todo, chunksize=1):
            out.write(json.dumps(rec) + "\n"); out.flush()
            flag = "" if not rec["genuine"] else "  *** GENUINE ***"
            print("rep", rec["i"], "cert", rec["certified"], "/", rec["origins"],
                  "exact", rec["exact_rechecked"], "genuine", len(rec["genuine"]),
                  "margin[", round(rec["margin_min"], 6), ",", round(rec["margin_max"], 4), "]",
                  rec["secs"], "s", flag, flush=True)
    # summary
    recs = []
    with open(FN) as f:
        for line in f:
            recs.append(json.loads(line))
    summ = {"n": n, "E": str(E_FR), "reps": len(recs),
            "codes": sum(r["orbit"] for r in recs),
            "origins_total": sum(r["origins"] for r in recs),
            "certified": sum(r["certified"] for r in recs),
            "genuine_exceptions": [r["genuine"] for r in recs if r["genuine"]],
            "worst_margin_min": min(r["margin_min"] for r in recs)}
    json.dump(summ, open(SUM, "w"), indent=1)
    print(json.dumps({k: v for k, v in summ.items() if k != "genuine_exceptions"}), flush=True)
    print("GENUINE:", summ["genuine_exceptions"], flush=True)
    print("done", round(time.time() - t0, 1), "s", flush=True)
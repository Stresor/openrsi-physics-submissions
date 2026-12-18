"""L3 ED primitives: lambda_min(c) and its supergradient for the 18-site crown.

lambda_min(c) = min spectrum of H(c) = sum_m c_m * sum_{(i,j) in o_m} S_i.S_j
in the S^z=0 sector (dim C(18,9) = 48620). For concave maximisation over the
9-dim feasible affine space we also need, at a ground state psi,
    g_m = <psi| sum_{(i,j) in o_m} S_i.S_j |psi>,
which is a supergradient of lambda_min at c (lambda_min = min of linear
functions of c, so any ground state gives a valid cutting plane).

Matrix elements of S_i.S_j in the mask basis:
  diagonal:  s_i s_j  (s = +/- 1/2 from the mask)
  off-diag:  1/2 * (flip-flop) between masks differing by swapping i,j
"""
import time
import numpy as np
from itertools import combinations
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
import crown as C

N = 18
ORBITS = list(range(1, 20))

# ---- S^z=0 basis: 18-bit masks with 9 up-spins ----
_up = []
for combo in combinations(range(N), N // 2):
    m = 0
    for s in combo:
        m |= 1 << s
    _up.append(m)
UP = np.array(_up, dtype=np.int64)
DIM = len(UP)
MASK2IDX = np.full(1 << N, -1, dtype=np.int64)
MASK2IDX[UP] = np.arange(DIM)

# ---- per-orbit pairs (0-based) and per-pair precomputation ----
PAIRS = {m: [(a - 1, b - 1) for a, b in prs] for m, prs in C.TABLE7.items()}
SITE_UP = [(UP & (1 << s)) != 0 for s in range(N)]
SITE_S = [np.where(SITE_UP[s], 0.5, -0.5) for s in range(N)]

PRE = {}  # (a,b) -> (s_a*s_b vector, opp indices, partner indices)
for _m, _prs in PAIRS.items():
    for (_a, _b) in _prs:
        _ba, _bb = 1 << _a, 1 << _b
        _sab = SITE_S[_a] * SITE_S[_b]
        _opp = SITE_UP[_a] != SITE_UP[_b]
        _idx = np.flatnonzero(_opp)
        _partner = MASK2IDX[UP[_idx] ^ (_ba | _bb)]
        assert (_partner >= 0).all()
        PRE[(_a, _b)] = (_sab, _idx, _partner)


def build_H(coup):
    """coup: dict orbit -> float coupling. Returns CSR H in the S^z=0 sector."""
    diag = np.zeros(DIM)
    rows, cols, vals = [], [], []
    for m in ORBITS:
        c = float(coup[m])
        if c == 0.0:
            continue
        for (a, b) in PAIRS[m]:
            sab, idx, partner = PRE[(a, b)]
            diag += c * sab
            if len(idx):
                rows.append(idx)
                cols.append(partner)
                vals.append(np.full(len(idx), 0.5 * c))
    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    H = coo_matrix((vals, (rows, cols)), shape=(DIM, DIM)).tocsr()
    return (H + diags(diag)).tocsr()


def lambda_min(coup, tol=1e-12, v0=None):
    """Lowest eigenvalue of H(coup) and its eigenvector."""
    H = build_H(coup)
    lam, psi = eigsh(H, k=1, which="SA", tol=tol, v0=v0)
    return float(np.asarray(lam).reshape(-1)[0]), np.asarray(psi).reshape(-1)


def subgradient(coup, psi):
    """g_m = <psi| O_m |psi> for each orbit m (array indexed 0..18 for 1..19)."""
    g = np.zeros(20)
    psi2 = psi * psi
    for m in ORBITS:
        s = 0.0
        for (a, b) in PAIRS[m]:
            sab, idx, partner = PRE[(a, b)]
            s += float(psi2 @ sab)
            if len(idx):
                s += 0.5 * float(psi[idx] @ psi[partner])
        g[m] = s
    return g[1:20]


def paper_coupling_vec():
    coup = C.paper_couplings(**C.PAPER_OPT)
    return {m: float(coup[m]) for m in ORBITS}


if __name__ == "__main__":
    coup = paper_coupling_vec()
    t0 = time.time()
    lam, psi = lambda_min(coup)
    t1 = time.time()
    print(f"lambda_min at paper couplings = {lam:.10f}")
    print(f"eigsh time = {t1 - t0:.2f} s")
    g = subgradient(coup, psi)
    print(f"subgradient norms: |g|_1 = {np.abs(g).sum():.4f}")
    print("g per orbit:", {m: round(float(g[m - 1]), 6) for m in ORBITS if g[m - 1] != 0})
    # sanity: <psi|H|psi> should equal lam
    hp = float(psi @ (build_H(coup) @ psi))
    print(f"<psi|H|psi> = {hp:.10f} (diff {hp - lam:.2e})")
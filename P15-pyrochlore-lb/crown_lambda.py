"""Compute lambda_min of the 18-site crown for the paper couplings (own ED).

Builds H = sum_m c_m * (sum_{(i,j) in orbit m} S_i.S_j) on the 18-site crown,
diagonalises in the full S^z_tot=0 sector (dim C(18,9)=48620) with scipy
sparse eigsh. Cross-checks against the paper's e_LB = -0.549832.

Crown structure taken from the paper's Table 7 (orbit -> site pairs, 1-based).
All 4 geometric crowns are isomorphic to this one with the same couplings, so
this single lambda_min applies to every cluster type in the submission.
"""
import numpy as np
from itertools import combinations
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh
import crown as C

N = 18


def main():
    coup = C.paper_couplings(**C.PAPER_OPT)
    print("couplings:", {m: round(coup[m], 6) for m in sorted(coup)})

    # S^z_tot = 0 basis: 9 sites up, represented as 18-bit masks.
    up_masks = []
    for combo in combinations(range(N), N // 2):
        m = 0
        for s in combo:
            m |= 1 << s
        up_masks.append(m)
    up_masks = np.array(up_masks, dtype=np.int64)
    dim = len(up_masks)
    print(f"S^z=0 sector dim = {dim}")

    # Lookup: mask -> basis index (for flip-flop targets).
    mask_to_idx = np.full(1 << N, -1, dtype=np.int64)
    mask_to_idx[up_masks] = np.arange(dim)

    diag = np.zeros(dim)
    rows, cols, vals = [], [], []
    for m_orbit, pairs in C.TABLE7.items():
        c = float(coup[m_orbit])
        if c == 0.0:
            continue
        for (a, b) in pairs:
            a -= 1
            b -= 1
            ba = 1 << a
            bb = 1 << b
            a_up = (up_masks & ba) != 0
            b_up = (up_masks & bb) != 0
            sa = np.where(a_up, 0.5, -0.5)
            sb = np.where(b_up, 0.5, -0.5)
            diag += c * sa * sb
            opp = a_up != b_up
            idx = np.flatnonzero(opp)
            if len(idx):
                newmasks = up_masks[idx] ^ (ba | bb)
                newidx = mask_to_idx[newmasks]
                rows.append(idx)
                cols.append(newidx)
                vals.append(np.full(len(idx), 0.5 * c))

    rows = np.concatenate(rows)
    cols = np.concatenate(cols)
    vals = np.concatenate(vals)
    H = coo_matrix((vals, (rows, cols)), shape=(dim, dim)).tocsr()
    H = (H + diags(diag)).tocsr()

    lam = eigsh(H, k=1, which="SA", return_eigenvectors=False)[0]
    print(f"lambda_min (S^z=0 sector) = {lam:.9f}")
    print(f"paper e_LB                = -0.549832")
    print(f"difference                = {lam - (-0.549832):.2e}")


if __name__ == "__main__":
    main()
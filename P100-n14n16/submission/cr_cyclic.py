"""Clean-room enumeration of every additive cyclic [[n,1]]_3 stabilizer code.

Setup.  Work in V = F_3^{2n} = R^2 with R = F_3[X]/(X^n - 1), gcd(n, 3) = 1,
and the symplectic form [u, v] = u_x . v_z - u_z . v_x (Hadamard dot over F_3).
A code is an F_3-subspace C of V with

  * dim C = n - 1            (one logical qutrit),
  * C isotropic: [u, v] = 0 for all u, v in C,
  * C invariant under the roll, i.e. an R-submodule of R^2.

Such a code is an additive cyclic [[n,1]]_3 stabilizer code, and every one of
them arises this way.

Component decomposition.  X^n - 1 is squarefree over F_3 (gcd(n,3)=1), so
R = (+)_f F_3[X]/(f) over its irreducible factors f, with idempotents e_f.
Every R-submodule splits as (+)_f S_f with S_f an F_q-submodule of the
component V_f = e_f R (q = 3^{deg f}), and the symplectic form pairs V_f with
V_{f*} (f* the reciprocal factor) while being nondegenerate on V_f itself
when f is self-reciprocal.  Dimension bookkeeping: a pair slot always
contributes dim S_f + dim S_{f*} = 2 deg f (S_{f*} is the annihilator of
S_f), a self-reciprocal slot must contribute a Lagrangian line (deg f), and
a degree-1 slot contributes 0 (S = 0) or 1 (a line).  Since
n - 1 = sum over pairs of 2 deg f + sum over self-reciprocal factors of deg f
+ (number of degree-1 factors) - 1, the degree-1 factors must supply exactly
one unit of dimension: if there is a single degree-1 factor it carries S = 0;
if there are two (X-1 and X+1, n even), exactly one carries S = 0 and the
other a line.  Hence the complete enumeration:

  * reciprocal pair (f, f*), f != f*:  S_f is any of the q + 3 submodules of
    V_f (zero, the q + 1 lines, all of V_f); S_{f*} is forced to be the
    annihilator of S_f inside V_{f*};
  * self-reciprocal f with deg f > 1:  S_f ranges over the isotropic lines,
    i.e. the candidate lines kept by an explicit isotropy check;
  * degree-1 factors: as above.

Each code is produced exactly once (the slots are independent).

Everything here is written fresh for the Problem 100 clean-room replay; the
mathematical structure is the standard one for cyclic codes over F_3.
"""
import itertools

import numpy as np

from cr_poly import factor_xn1, crt_idempotent, monic_reciprocal, poly_vec


# ---------------------------------------------------------------- F_3 linear algebra

def f3_rref(A):
    """Reduced row echelon form over F_3.  Returns (R, pivot columns)."""
    M = np.asarray(A, dtype=np.int64) % 3
    r, piv = 0, []
    for c in range(M.shape[1]):
        p = next((i for i in range(r, M.shape[0]) if M[i, c]), None)
        if p is None:
            continue
        if p != r:
            M[[r, p]] = M[[p, r]]
        inv = 1 if M[r, c] == 1 else 2      # 1^-1 = 1, 2^-1 = 2 in F_3
        M[r] = (M[r] * inv) % 3
        for i in range(M.shape[0]):
            if i != r and M[i, c]:
                M[i] = (M[i] - M[i, c] * M[r]) % 3
        piv.append(c)
        r += 1
        if r == M.shape[0]:
            break
    return M[:r], piv


def f3_nullspace(A):
    """Basis (rows) of {c : A c = 0} over F_3."""
    A = np.asarray(A, dtype=np.int64) % 3
    if A.shape[0] == 0:
        return np.eye(A.shape[1], dtype=np.int64)
    R, piv = f3_rref(A)
    free = [j for j in range(A.shape[1]) if j not in piv]
    rows = []
    for f in free:
        c = np.zeros(A.shape[1], dtype=np.int64)
        c[f] = 1
        for i, p in enumerate(piv):
            c[p] = (-R[i, f]) % 3
        rows.append(c)
    return np.array(rows, dtype=np.int64).reshape(-1, A.shape[1])


def symp(u, v, n):
    """Symplectic form [u, v] = u_x . v_z - u_z . v_x over F_3."""
    return int((u[:n] @ v[n:] - u[n:] @ v[:n]) % 3)


def is_isotropic(S, n):
    return all(symp(u, v, n) == 0 for u in S for v in S)


# ---------------------------------------------------------------- ring helpers (R = F_3[X]/(X^n-1))

def xroll(b, k):
    """Multiply by X^k in F_3[X]/(X^n - 1): coefficient shift with wraparound."""
    return np.roll(b, k % len(b))


def ring_mul(a, b, n):
    """Product a*b in R, result as a length-n F_3 vector."""
    r = np.zeros(n, dtype=np.int64)
    for k in np.nonzero(a)[0]:
        if a[k]:
            r = (r + int(a[k]) * xroll(b, k)) % 3
    return r


# ---------------------------------------------------------------- components

def components(n):
    """Irreducible factors of X^n - 1 over F_3.

    Each entry: dict(deg, coeffs (monic, high->low), rec (monic reciprocal,
    high->low), mate (index of the reciprocal factor), e (idempotent as a
    length-n F_3 vector, coefficient of X^k at position k)).
    """
    facs = []
    for f in factor_xn1(n):
        assert f[0] == 1, "factors must be monic"
        e = np.array(poly_vec(crt_idempotent(f, n), n), dtype=np.int64)
        deg = len(f) - 1
        rec = tuple(monic_reciprocal(f))
        facs.append(dict(deg=deg, coeffs=tuple(f), rec=rec, e=e))
    for F in facs:
        F["mate"] = next(j for j, G in enumerate(facs) if G["coeffs"] == F["rec"])
    return facs


def comp_basis(e, deg, n):
    """Basis (rows, rref'd) of the component V_f = e*R embedded in F_3^{2n}."""
    z = np.zeros(n, dtype=np.int64)
    rows = []
    for k in range(deg):
        ek = xroll(e, k)
        rows.append(np.concatenate([ek, z]))
        rows.append(np.concatenate([z, ek]))
    return f3_rref(np.array(rows))[0]


def field_elems(e, deg, n):
    """All 3^deg elements of F_3[X]/(f), embedded in R through the idempotent."""
    out = []
    for c in itertools.product(range(3), repeat=deg):
        a = np.zeros(n, dtype=np.int64)
        a[:deg] = c
        out.append(ring_mul(a, e, n))
    return out


def gen_span(gx, gz, deg, n):
    """Basis (rref'd) of the R-submodule of V_f generated by (gx, gz)."""
    rows = [np.concatenate([xroll(gx, k), xroll(gz, k)]) for k in range(deg)]
    return f3_rref(np.array(rows))[0]


def submodule_options(e, deg, n):
    """Every R-submodule of V_f: (label, basis) for 0, the q+1 lines, and V_f."""
    out = [("0", np.zeros((0, 2 * n), dtype=np.int64))]
    z = np.zeros(n, dtype=np.int64)
    out.append(("L(0:1)", gen_span(z, e, deg, n)))
    for i, b in enumerate(field_elems(e, deg, n)):
        out.append((f"L(1:{i})", gen_span(e, b, deg, n)))
    out.append(("P", comp_basis(e, deg, n)))
    return out


def annihilator(S, VB, n):
    """{v in span(VB) : [s, v] = 0 for every s in S} (rows, rref'd)."""
    if S.shape[0] == 0:
        return VB
    A = np.array([[symp(s, b, n) for b in VB] for s in S], dtype=np.int64)
    N = f3_nullspace(A)
    if N.shape[0] == 0:
        return np.zeros((0, 2 * n), dtype=np.int64)
    return f3_rref((N @ VB) % 3)[0]


# ---------------------------------------------------------------- enumeration

def enumerate_codes(n):
    """Yield (label, C) for every additive cyclic [[n,1]]_3 code, each exactly once.

    C is an (n-1) x 2n int64 array in reduced row echelon form.
    """
    facs = components(n)
    VB = [comp_basis(F["e"], F["deg"], n) for F in facs]
    deg1 = [i for i, F in enumerate(facs) if F["deg"] == 1]
    slots = []
    done = set()
    for i, F in enumerate(facs):
        if i in done or F["deg"] == 1:
            continue
        j = F["mate"]
        if j != i:
            # reciprocal pair: S_f free among all q+3 submodules, S_{f*} = annihilator
            opts = []
            for lab, S in submodule_options(F["e"], F["deg"], n):
                T = annihilator(S, VB[j], n)
                opts.append((f"f{i}:{lab}", [S, T]))
            done |= {i, j}
        else:
            # self-reciprocal factor: S_f must be a Lagrangian line
            opts = [(f"f{i}:{lab}", [S])
                    for lab, S in submodule_options(F["e"], F["deg"], n)
                    if S.shape[0] == F["deg"] and is_isotropic(S, n)]
            done.add(i)
        slots.append(opts)
    # degree-1 factors: exactly one unit of dimension must come from here
    if len(deg1) == 1:
        slots.append([("d1:0", [])])
    else:
        opts = []
        for zero in deg1:
            other = next(k for k in deg1 if k != zero)
            for lab, S in submodule_options(facs[other]["e"], facs[other]["deg"], n):
                if S.shape[0] == 1:
                    opts.append((f"d1:{zero}=0,{other}:{lab}", [S]))
        slots.append(opts)
    for combo in itertools.product(*slots):
        rows = [b for _, bl in combo for B in bl for b in B]
        C = f3_rref(np.array(rows))[0] if rows else np.zeros((0, 2 * n), dtype=np.int64)
        yield "|".join(l for l, _ in combo), C


def code_key(C):
    """Canonical key of a code (as an F_3-subspace): bytes of its rref."""
    return f3_rref(np.asarray(C, dtype=np.int64))[0].tobytes()


def factor_summary(n):
    """(degree, is_self_reciprocal) for each irreducible factor of X^n - 1."""
    return [(F["deg"], F["mate"] == i) for i, F in enumerate(components(n))]


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1])
    print("factors (deg, self-reciprocal):", factor_summary(n))
    k = 0
    for lab, C in enumerate_codes(n):
        assert C.shape == (n - 1, 2 * n), (lab, C.shape)
        assert is_isotropic(C, n), lab
        k += 1
    print("codes:", k)
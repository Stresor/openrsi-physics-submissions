"""Enumerate all additive cyclic [[n,1]]_3 stabilizer codes (gcd(n,3)=1).

V = F3^{2n} = R^2, R = F3[X]/(X^n-1) = (+)_i F3[X]/(f_i). An X-invariant subspace is (+)_i S_i with
S_i an F_{q_i}-subspace of (F_{q_i})^2 (q_i = 3^deg f_i). C isotropic of dim n-1:
 - reciprocal pairs (f, f*), f != f*: S_f arbitrary (q+3 choices), S_f* = annihilator of S_f inside V_f*;
 - self-reciprocal f of degree > 1: S_f Lagrangian line;
 - degree-1 factors X-1 (and X+1 if n even): exactly one has S = 0, the other (if present) a Lagrangian line.
"""
import numpy as np, itertools, sys, os
SIGN = int(os.environ.get("NEGA", "0")) and 2 or 1  # X^n = SIGN (1 cyclic, 2=-1 negacyclic)
import sympy as sp
from qdist import rref3

X = sp.symbols("X")


def poly_to_vec(p, n):
    c = sp.Poly(p, X, modulus=3).all_coeffs()[::-1]
    v = np.zeros(n, dtype=np.int64)
    for k, a in enumerate(c):
        v[k % n] = (v[k % n] + int(a)) % 3
    return v


def xroll(b, k):
    """Multiply by X^k in F3[X]/(X^n - SIGN)."""
    n = len(b); k %= n
    r = np.roll(b, k)
    if k and SIGN == 2:
        r = r.copy(); r[:k] = (2 * r[:k]) % 3
    return r


def mul(a, b, n):
    r = np.zeros(n, dtype=np.int64)
    for k in np.nonzero(a)[0]:
        r = (r + a[k] * xroll(b, k)) % 3
    return r


def nullspace3(A):
    """Basis of {c : A c = 0} over F3; A shape (m, k)."""
    k = A.shape[1]
    if A.shape[0] == 0:
        return np.eye(k, dtype=np.int64)
    R, piv = rref3(A % 3)
    free = [j for j in range(k) if j not in piv]
    B = []
    for f in free:
        c = np.zeros(k, dtype=np.int64); c[f] = 1
        for i, p in enumerate(piv):
            c[p] = (-R[i, f]) % 3
        B.append(c)
    return np.array(B, dtype=np.int64).reshape(-1, k)


def symp(u, v, n):
    return (u[:n] @ v[n:] - u[n:] @ v[:n]) % 3


def pdivmod(a, b):
    """a, b: coefficient lists high->low over F3, b monic. Returns (q, r)."""
    a = list(a); q = []
    while len(a) >= len(b):
        c = a[0] % 3; q.append(c)
        for k in range(len(b)):
            a[k] = (a[k] - c * b[k]) % 3
        a.pop(0)
    while a and a[0] == 0: a.pop(0)
    return q, a


def factor_xn1(n):
    P = [1] + [0] * (n - 1) + [(-SIGN) % 3]
    out = []; d = 1
    while len(P) > 1:
        for tail in itertools.product(range(3), repeat=d):
            b = [1] + list(tail)
            while len(P) > 1:
                q, r = pdivmod(P, b)
                if r: break
                out.append(b); P = q
        d += 1
    assert P == [1]
    return [sum(c * X**(len(b) - 1 - k) for k, c in enumerate(b)) for b in out]


def components(n):
    facs = []
    for f in factor_xn1(n):
        P = sp.Poly(f, X, modulus=3)
        g = sp.Poly(X**n - (SIGN if SIGN == 1 else -1), X, modulus=3).quo(P)
        inv = sp.invert(g.as_expr(), P.as_expr(), X, modulus=3) if P.degree() > 0 else 1
        e = poly_to_vec(sp.Poly(g.as_expr() * inv, X, modulus=3).rem(sp.Poly(X**n - (SIGN if SIGN == 1 else -1), X, modulus=3)).as_expr(), n)
        deg = P.degree()
        coeffs = [int(c) % 3 for c in P.all_coeffs()]
        rec = tuple(coeffs[::-1])
        lead = rec[0]
        rec = tuple((c * lead) % 3 for c in rec)  # monic reciprocal (lead in {1,2}, inverse = itself)
        facs.append(dict(deg=deg, coeffs=tuple(coeffs), rec=rec, e=e))
    for F in facs:
        F["mate"] = next(j for j, G in enumerate(facs) if G["coeffs"] == F["rec"])
    return facs


def comp_basis(F, n):
    e = F["e"]; z = np.zeros(n, dtype=np.int64); rows = []
    for k in range(F["deg"]):
        ek = xroll(e, k)
        rows.append(np.concatenate([ek, z])); rows.append(np.concatenate([z, ek]))
    return rref3(np.array(rows))[0]


def field_elems(F, n):
    """All elements of F3[X]/(f) embedded in R via the idempotent."""
    e = F["e"]; out = []
    for c in itertools.product(range(3), repeat=F["deg"]):
        a = np.zeros(n, dtype=np.int64); a[: F["deg"]] = c
        out.append(mul(a, e, n))
    return out


def gen_span(gx, gz, F, n):
    rows = [np.concatenate([xroll(gx, k), xroll(gz, k)]) for k in range(F["deg"])]
    return rref3(np.array(rows))[0]


def subspaces(F, n):
    """All R-submodules of V_f: zero, lines, plane. Returns list of (label, basis)."""
    e = F["e"]; z = np.zeros(n, dtype=np.int64)
    out = [("0", np.zeros((0, 2 * n), dtype=np.int64))]
    out.append(("L(0:1)", gen_span(z, e, F, n)))
    for i, b in enumerate(field_elems(F, n)):
        out.append((f"L(1:{i})", gen_span(e, b, F, n)))
    out.append(("P", comp_basis(F, n)))
    return out


def annihilator_in(S, Vb, n):
    """{v in span(Vb) : [s,v]=0 for s in S}."""
    if S.shape[0] == 0:
        return Vb
    A = np.array([[symp(s, b, n) for b in Vb] for s in S])
    N = nullspace3(A)
    return rref3((N @ Vb) % 3)[0] if N.shape[0] else np.zeros((0, 2 * n), dtype=np.int64)


def isotropic(S, n):
    return all(symp(u, v, n) == 0 for u in S for v in S)


def enumerate_codes(n):
    facs = components(n)
    VB = [comp_basis(F, n) for F in facs]
    choice_lists = []  # list of lists of (label, [bases]) per independent "slot"
    done = set()
    deg1 = [i for i, F in enumerate(facs) if F["deg"] == 1]
    for i, F in enumerate(facs):
        if i in done or F["deg"] == 1:
            continue
        j = F["mate"]
        if j != i:
            opts = []
            for lab, S in subspaces(F, n):
                T = annihilator_in(S, VB[j], n)
                opts.append((f"f{i}:{lab}", [S, T]))
            done |= {i, j}
        else:
            opts = [(f"f{i}:{lab}", [S]) for lab, S in subspaces(F, n)
                    if S.shape[0] == F["deg"] and isotropic(S, n)]
            done.add(i)
        choice_lists.append(opts)
    # degree-1 components
    if len(deg1) == 1:
        choice_lists.append([("d1:0", [])])
    else:
        opts = []
        for zero in deg1:
            other = [k for k in deg1 if k != zero][0]
            for lab, S in subspaces(facs[other], n):
                if S.shape[0] == 1:
                    opts.append((f"d1:{zero}=0,{other}:{lab}", [S]))
        choice_lists.append(opts)
    for combo in itertools.product(*choice_lists):
        rows = [b for _, bl in combo for B in bl for b in B]
        C = rref3(np.array(rows))[0] if rows else np.zeros((0, 2 * n), dtype=np.int64)
        yield "|".join(l for l, _ in combo), C


def count(n):
    facs = components(n)
    return [(F["deg"], F["mate"] == i) for i, F in enumerate(facs)]


if __name__ == "__main__":
    n = int(sys.argv[1])
    print(count(n))
    k = 0
    for lab, C in enumerate_codes(n):
        assert C.shape[0] == n - 1 and isotropic(C, n), (lab, C.shape)
        k += 1
    print("codes", k)

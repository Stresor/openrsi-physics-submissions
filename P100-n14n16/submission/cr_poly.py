"""Polynomial arithmetic over F_3 and factorization of X^n - 1 (clean-room).

Coefficients are lists in HIGH-to-LOW order with entries in {0,1,2}.
Written fresh for the Problem 100 clean-room replay; the algorithms
(trial-division factoring, extended Euclid, CRT idempotents) are textbook.

SIGN = 1 for X^n - 1 (cyclic, the only case Problem 100 needs).
"""
import itertools


def poly_mod(p):
    return [c % 3 for c in p]


def _align(a, b):
    if len(a) < len(b):
        a = [0] * (len(b) - len(a)) + list(a)
    elif len(b) < len(a):
        b = [0] * (len(a) - len(b)) + list(b)
    return list(a), list(b)


def padd(a, b):
    a, b = _align(a, b)
    return [(x + y) % 3 for x, y in zip(a, b)]


def psub(a, b):
    a, b = _align(a, b)
    return [(x - y) % 3 for x, y in zip(a, b)]


def pmul(a, b):
    r = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                r[i + j] = (r[i + j] + x * y) % 3
    return poly_mod(r)


def ptrim(p):
    """Strip leading zeros; return [0] for the zero polynomial."""
    p = list(p)
    while len(p) > 1 and p[0] == 0:
        p.pop(0)
    return p


def pdeg(p):
    p = ptrim(p)
    return len(p) - 1 if p != [0] else -1


def pdivmod(a, b):
    """Division by a MONIC divisor. Returns (quotient, remainder), high->low.

    The zero polynomial is always represented as [0], so callers can test
    "remainder is zero" with pdeg(r) < 0.
    """
    a = list(a)
    b = list(b)
    assert ptrim(b)[0] == 1 or b[0] == 1, "divisor must be monic"
    if len(a) < len(b):
        return [0], ptrim(a)         # deg a < deg b: q = 0, r = a
    la, lb = len(a), len(b)
    q = [0] * (la - lb + 1)
    for i in range(la - lb + 1):
        c = a[i]
        q[i] = c
        if c:
            for k in range(lb):
                a[i + k] = (a[i + k] - c * b[k]) % 3
    # positions 0..la-lb are eliminated; the remainder lives at la-lb+1..la-1
    return ptrim(q), ptrim(a[la - lb + 1:])


def factor_xn1(n, sign=1):
    """Monic irreducible factors of X^n - sign over F_3, by trial division.

    gcd(n, 3) = 1 => squarefree, so every irreducible factor appears once.
    Factors are returned as monic high->low lists, ordered by (degree, tail).
    """
    Xn = [1] + [0] * (n - 1) + [(-sign) % 3]
    P = list(Xn)
    out = []
    d = 1
    while pdeg(P) >= 1:
        for tail in itertools.product(range(3), repeat=d):
            b = [1] + list(tail)
            while True:
                q, r = pdivmod(P, b)
                if pdeg(r) >= 0:      # nonzero remainder: b does not divide P
                    break
                out.append(list(b))   # b divides P exactly (squarefree: once)
                P = ptrim(q)
        d += 1
    return out


def reciprocal(p):
    """X^d * p(1/X), high->low (monic p stays monic up to leading unit)."""
    return list(reversed(ptrim(p)))


def monic_reciprocal(p):
    r = reciprocal(p)
    lc = r[0]
    inv = 1 if lc == 1 else 2  # 2*2 = 4 = 1 mod 3
    return [(c * inv) % 3 for c in r]


def _monic(p):
    lc = p[0]
    inv = 1 if lc == 1 else 2
    return [(c * inv) % 3 for c in p]


def ext_gcd(a, b):
    """Extended Euclid over F_3. Returns (g, s, t): g = a*s + b*t, g monic.

    The remainder is monicised before each division step; the scaling is
    carried over to (s, t) so that the Bezout identity s*a + t*b = r is
    preserved exactly and the degree of r strictly decreases.
    """
    old_r, r = ptrim(a), ptrim(b)
    old_s, s = [1], [0]
    old_t, t = [0], [1]
    while pdeg(r) >= 0:
        if r[0] != 1:                 # make the remainder monic (2^-1 = 2)
            inv = 2
            r = [(c * inv) % 3 for c in r]
            s = [(c * inv) % 3 for c in s]
            t = [(c * inv) % 3 for c in t]
        q, rem = pdivmod(old_r, r)
        old_r, r = r, rem
        old_s, s = s, psub(old_s, pmul(q, s))
        old_t, t = t, psub(old_t, pmul(q, t))
    return _monic(old_r), old_s, old_t


def crt_idempotent(f, n, sign=1):
    """Idempotent e of F_3[X]/(X^n - sign) with e = 1 mod f, e = 0 in other
    components. e = g * (g^{-1} mod f) mod (X^n - sign), g = (X^n - sign)/f."""
    Xn = [1] + [0] * (n - 1) + [(-sign) % 3]
    q, r = pdivmod(Xn, f)
    assert pdeg(r) < 0, "f must divide X^n - sign"
    g = ptrim(q)
    _, inv, _ = ext_gcd(g, f)
    prod = pmul(g, inv)
    _, e = pdivmod(prod, Xn)
    e = ptrim(e)
    # verify: e^2 = e and e mod f = 1
    _, e2 = pdivmod(pmul(e, e), Xn)
    e2 = ptrim(e2)
    assert e2 == e, "idempotency check failed"
    _, rf = pdivmod(e, f)
    rf = ptrim(rf)
    assert rf == [1], "idempotent must be 1 mod f"
    return e


def poly_vec(p, n):
    """Polynomial -> length-n vector over F_3, coefficient of X^k at position k."""
    v = [0] * n
    c = ptrim(p)
    d = len(c) - 1
    for k, a in enumerate(c):
        v[(d - k) % n] = (v[(d - k) % n] + a) % 3
    return v
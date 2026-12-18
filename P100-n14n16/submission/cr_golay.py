"""cr_golay.py -- exact Golay strange-state distillation threshold from pre-cutoff literature.

Clean-room derivation of the calibration constant used by cr_cert.py.

Source (permitted; published before the Problem 100 literature cutoff 2026-11-27):
  S. Prakash, "Magic State Distillation with the Ternary Golay Code",
  arXiv:2003.02717 (v2, 2020).  The paper gives the output depolarizing-noise
  rate of one round of Golay distillation as

      delta_out = delta^3 * P(delta) / (2 Q(delta)),                    (1)

  with

      P(delta) = 3021 d^8 - 24816 d^7 + 92180 d^6 - 203280 d^5
                 + 292710 d^4 - 283536 d^3 + 181764 d^2 - 71280 d + 13365,
      Q(delta) = 495 d^11 - 3960 d^10 + 13750 d^9 - 25245 d^8
                 + 18810 d^7 + 23628 d^6 - 86328 d^5 + 121770 d^4
                 - 102465 d^3 + 53460 d^2 - 16038 d + 2187.

  The distillation threshold delta* is the non-trivial fixed point of (1):
  delta* > 0 with delta*^3 P(delta*) / (2 Q(delta*)) = delta*, i.e. a positive
  root of  2 Q(d) - d^2 P(d) = 0.                                       (2)

This script verifies (2) exactly over the rationals, step by step:
  1. 2Q - d^2 P is divisible by C(d) = 15 d^3 - 31 d^2 + 33 d - 9 with zero
     remainder, and the octic quotient factors completely over Z as
     (d-3)(d-1)(2d-3)(3d^2-8d+6)(11d^3-9d^2-3d+9).
  2. C'(d) = 45 d^2 - 62 d + 33 has negative discriminant
     (62^2 - 4*45*33 = 3844 - 5940 = -2096 < 0), so C is strictly increasing:
     delta* is its unique real root.
  3. Exact rational sign checks: C(387/1000) < 0 < C(3872/10000), hence
     387/1000 < delta* < 3872/10000.  [Calibration step: the certification
     point E = 387/1000 lies strictly below the Golay threshold.]
  4. Exact bisection locates delta* to well below 1e-18:
     delta* = 0.387154346471795..., matching the paper's closed form
     (~ 0.38715) and its figure caption ("threshold value of 0.387").
  5. Consistency: P(0)/(2Q(0)) = 13365/4374 = 55/18, the cubic-suppression
     prefactor of the paper (small-delta limit of (1): delta_out ~ (55/18) d^3).

Conclusion used by cr_cert.py: certifying every origin of every additive cyclic
[[n,1]]_3 code at E = 387/1000 < delta* proves "no additive cyclic [[n,1]]_3
code distills strange states with threshold above the Golay threshold".  The
n = 11 run identifies exactly one exception (the Golay standard branch, whose
exact threshold brackets (0.3871, 0.3872] match delta*); see cr_test.py.
"""
from fractions import Fraction as Fr

# --- Prakash (arXiv:2003.02717), coefficients in ascending order of delta ---
P_ASC = [13365, -71280, 181764, -283536, 292710, -203280, 92180, -24816, 3021]
Q_ASC = [2187, -16038, 53460, -102465, 121770, -86328, 23628, 18810,
         -25245, 13750, -3960, 495]
# C(d) = 15 d^3 - 31 d^2 + 33 d - 9  (ascending)
C_ASC = [-9, 33, -31, 15]


# --- integer polynomial helpers (ascending order) ---
def padd(a, b):
    out = [0] * max(len(a), len(b))
    for i, c in enumerate(a):
        out[i] += c
    for i, c in enumerate(b):
        out[i] += c
    return out


def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                out[i + j] += x * y
    return out


def ptrim(a):
    while len(a) > 1 and a[-1] == 0:
        a.pop()
    return a


def peval(a, x):
    """Horner evaluation at a Fraction or int; exact."""
    r = 0
    for c in reversed(a):
        r = r * x + c
    return r


def pdivmod_qq(a, b):
    """Exact division of integer polys over QQ; returns (quotient as Fractions, remainder)."""
    a = [Fr(c) for c in a]
    b = [Fr(c) for c in b]
    q = [Fr(0)] * max(1, len(a) - len(b) + 1)
    for i in range(len(a) - 1, len(b) - 2, -1):
        if i < len(b) - 1:
            break
        if a[i]:
            coef = a[i] / b[-1]
            q[i - len(b) + 1] = coef
            for j in range(len(b)):
                a[i - len(b) + 1 + j] -= coef * b[j]
    return ptrim([Fr(c) for c in q]), ptrim([Fr(c) for c in a])


def main():
    print("cr_golay: Golay threshold from Prakash arXiv:2003.02717 (exact rational arithmetic)")

    # (1) R(d) = 2Q - d^2 P
    R = ptrim(padd(pmul(Q_ASC, [2]), [-c for c in pmul(P_ASC, [0, 0, 1])]))
    print("2Q - d^2 P (asc):", R)
    assert len(R) == 12, "expected degree 11"

    # (2) divisibility by C(d), and factorization of the quotient
    q, r = pdivmod_qq(R, C_ASC)
    assert r == [0], f"remainder must vanish, got {r}"
    assert len(q) == 9, f"quotient must have degree 8, got degree {len(q) - 1}"
    q_int = [int(c) for c in q]
    assert all(c.denominator == 1 for c in q), "quotient must be integral"
    print("quotient (asc, integral):", q_int)
    factors = [[-3, 1], [-1, 1], [-3, 2], [6, -8, 3], [9, -3, -9, 11]]
    prod = [-3, 1]
    for f in factors[1:]:
        prod = ptrim(pmul(prod, f))
    assert ptrim(prod) == ptrim(q_int), "quotient factorization mismatch"
    print("quotient factors: (d-3)(d-1)(2d-3)(3d^2-8d+6)(11d^3-9d^2-3d+9)  [verified]")

    # (3) C strictly increasing -> unique real root
    Cp = [33, -62, 45]
    disc = Cp[1] ** 2 - 4 * Cp[0] * Cp[2]
    assert disc == -2096 and disc < 0, "C' discriminant must be negative"
    print(f"C' discriminant = {disc} < 0 -> C strictly increasing -> unique real root")

    # (4) calibration bracket: 387/1000 < delta* < 3872/10000
    lo0, hi0 = Fr(387, 1000), Fr(3872, 10000)
    clo, chi = peval(C_ASC, lo0), peval(C_ASC, hi0)
    assert clo < 0 < chi, f"bracket must straddle the root: C(387/1000)={clo}, C(3872/10000)={chi}"
    print(f"C(387/1000) = {clo} < 0 < {chi} = C(3872/10000)  ->  387/1000 < delta* < 3872/10000")

    # (5) exact bisection to machine precision
    lo, hi = lo0, hi0
    for _ in range(64):
        mid = (lo + hi) / 2
        if peval(C_ASC, mid) < 0:
            lo = mid
        else:
            hi = mid
    dstar = float((lo + hi) / 2)
    print(f"delta* = {dstar!r}")
    assert abs(dstar - 0.387154346471795) < 1e-12, "delta* mismatch with published value"
    assert Fr(387, 1000) < (lo + hi) / 2, "delta* must exceed the certification point E = 387/1000"

    # (6) consistency: cubic-suppression prefactor
    assert Fr(P_ASC[0], 2 * Q_ASC[0]) == Fr(55, 18), "P(0)/(2Q(0)) must be 55/18"
    print(f"P(0)/(2Q(0)) = {P_ASC[0]}/{2 * Q_ASC[0]} = 55/18  (cubic suppression, matches the paper)")

    print("CONCLUSION: E = 387/1000 < delta* = 0.387154346471795...  calibration verified")


if __name__ == "__main__":
    main()
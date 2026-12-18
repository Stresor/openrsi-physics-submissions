"""cr_test.py -- clean-room validation of cr_cert.py (Problem 100 revised submission).

Independent checks, all using fresh clean-room code (numpy used only as an
independent oracle inside the tests, never inside the submission machinery):

  1. sep3 (separable 3-point DFT) matches a brute-force DFT on random inputs.
  2. exact_coeffs matches brute-force character/weight counting over the span,
     and the identity N_{w,1} = N_{w,2} (which makes c_w = N_{w,0} - N_{w,1}
     the real part) is verified per weight.
  3. Float-vs-exact error at n = 11 over random origins: confirms TOL = 1e-4
     is safe, and that sampled DIRECT origins (margin > TOL, Dv > TOL_D) have
     exact margin > 0 at E = 387/1000.
  4. Enumeration + orbit counts for n = 7, 11, 13, 14, 16:
     28/3, 246/6, 900/22, 6272/196, 32256/732 (codes/orbits), every code
     isotropic, every G-image an enumerated code.
  5. Full n = 11 certification through cr_cert.worker: accounting invariant
     (single count by construction), exactly one exempt origin (the Golay
     standard branch, threshold bracketed exactly in (3871/10000, 3872/10000]),
     zero genuine exceptions; per-rep distinct-(D,F)-class counts cross-checked
     against #543's published cert_11_all.json totals (46915 certified +
     1 exempt = 46916 classes; Golay rep has 21 classes; the exempt fiber is a
     single origin).  The class oracle is a one-hot weight-indicator np.fft
     transform (a float path fully independent of sep3/exact_coeffs), and its
     integer rows are triangulated against exact_coeffs and cr_cert.class_arrays.

Usage: python cr_test.py [--quick]   (--quick skips the n=14/16 counts)
"""
import sys
import time
from fractions import Fraction as Fr

import numpy as np

import cr_cert as cc
from cr_cyclic import code_key, enumerate_codes, is_isotropic

QUICK = "--quick" in sys.argv
FAILURES = []


def check(name, cond, detail=""):
    print(("PASS  " if cond else "FAIL  ") + name + ("   " + detail if detail else ""),
          flush=True)
    if not cond:
        FAILURES.append(name)


# ---------------------------------------------------------------- part 1: DFT kernel

def brute_dft(z, m):
    """F[s] = sum_d z[d] * w^{sum_k s_k d_k mod 3}, w = e^{2 pi i/3}."""
    N = 3 ** m
    D = ((np.arange(N)[:, None] // 3 ** np.arange(m)) % 3).astype(np.int64)
    E = (D @ D.T) % 3
    w = np.exp(2j * np.pi / 3)
    return (z[None, :] * (w ** E)).sum(axis=1)


def part1():
    print("--- part 1: sep3 vs brute-force DFT ---", flush=True)
    rng = np.random.default_rng(7)
    worst = 0.0
    for m in (1, 2, 3):
        for trial in range(3):
            z = rng.standard_normal(3 ** m) + 1j * rng.standard_normal(3 ** m)
            ref = brute_dft(z, m)
            cr, ci = cc.sep3(z.real.copy(), z.imag.copy(), m)
            worst = max(worst, float(np.abs(cr - ref.real).max()),
                        float(np.abs(ci - ref.imag).max()))
    check("sep3 == brute-force DFT (real and imag input)", worst < 1e-9,
          f"max abs err {worst:.2e}")


# ---------------------------------------------------------------- part 2: exact coefficients

def part2():
    print("--- part 2: exact_coeffs vs brute-force counting ---", flush=True)
    rng = np.random.default_rng(11)
    worst = 0
    for n in (5, 7):
        codes = list(enumerate_codes(n))
        for _, C in (codes[0], codes[len(codes) // 2]):
            Cb, Pb = cc.basis_perp(C, n)
            wt, ik = cc.weights(Pb, n)
            W = cc.span_rows(Pb)
            wtB = np.count_nonzero(W[:, :n] | W[:, n:], axis=1)
            if not np.array_equal(wt.astype(np.int64), wtB):
                check(f"weights layout n={n}", False)
                continue
            m = n + 1
            for trial in range(4):
                sdig = (np.zeros(m, dtype=np.int64) if trial == 0
                        else rng.integers(0, 3, m))
                c_mine = cc.exact_coeffs(sdig, wt, ik, n)
                # character of span index j: chi_s(v) = w^{s . r(v)}, r(v) = j
                J = ((np.arange(3 ** m)[:, None] // 3 ** np.arange(m)) % 3).astype(np.int64)
                ch = (J @ sdig) % 3
                c_brute = np.zeros(2 * n + 1, dtype=np.int64)
                bal = True
                for w in range(2 * n + 1):
                    sel = wtB == w
                    N0 = int((ch[sel] == 0).sum())
                    N1 = int((ch[sel] == 1).sum())
                    N2 = int((ch[sel] == 2).sum())
                    if N1 != N2:
                        bal = False
                    c_brute[w] = N0 - N1
                if not bal:
                    check(f"N1==N2 identity n={n}", False)
                worst = max(worst, int(np.abs(c_mine - c_brute).max()))
    check("exact_coeffs == brute-force c_w = N0 - N1 (and N1 == N2)", worst == 0,
          f"max abs diff {worst}")


# ---------------------------------------------------------------- orbit helpers

def orbit_reps(n, codes):
    allkeys = {code_key(C) for _, C in codes}
    seen = set()
    reps = []
    for i, (lab, C) in enumerate(codes):
        k = code_key(C)
        if k in seen:
            continue
        orb = {code_key(D) for D in cc.images(C, n)}
        assert all(o in allkeys for o in orb), f"image not cyclic at rep {i}"
        seen |= orb
        reps.append((i, lab, C.astype(np.int8), len(orb)))
    return allkeys, reps


def float_fields(C, n):
    """(CF, Dv, margin) float evaluation at t = (E-1)/2 for all origins."""
    Cb, Pb = cc.basis_perp(C, n)
    wtF, ik = cc.weights(Pb, n)
    wtC = wtF[:3 ** (n - 1)]
    POW = np.empty(2 * n + 1)
    POW[0] = 1.0
    for w in range(1, 2 * n + 1):
        POW[w] = POW[w - 1] * cc.T_F
    CF, _ = cc.sep3(POW[wtF], np.zeros(3 ** (n + 1)), n + 1)
    CD, _ = cc.sep3(POW[wtC], np.zeros(3 ** (n - 1)), n - 1)
    Dv = np.broadcast_to(CD, (3, 3, 3 ** (n - 1))).reshape(-1)
    margin = CF - cc.ONE8T_F * Dv
    return CF, Dv, margin, wtF, ik, wtC


def oracle_arrays(C, n):
    """Independent class oracle: one-hot weight indicators transformed with
    np.fft.fftn (float path independent of sep3/exact_coeffs), rounded to the
    exact integer coefficient arrays.  Returns (TD, TF) with the same flat
    origin indexing as cr_cert (the C-order reshape pairs digits of equal
    weight on input and output, so the flat index is convention-independent)."""
    Cb, Pb = cc.basis_perp(C, n)
    out = []
    for rows, m in ((Pb[:n - 1], n - 1), (Pb, n + 1)):
        W = cc.span_rows(rows)
        wt = np.count_nonzero(W[:, :n] | W[:, n:], axis=1)
        ind = np.zeros((3 ** m, 2 * n + 1), dtype=np.int64)
        ind[np.arange(3 ** m), wt] = 1
        T = np.fft.fftn(ind.reshape((3,) * m + (2 * n + 1,)),
                        axes=tuple(range(m))).real
        out.append(np.rint(T.reshape(3 ** m, 2 * n + 1)).astype(np.int64))
    return out[0], out[1]


def class_key_matrix(TD, TF, n):
    """One row per origin: [cD(sC), cF(s)] integer coefficients."""
    d = TD[np.arange(3 ** (n + 1)) % 3 ** (n - 1)]
    return np.concatenate([d, TF], axis=1)


# ---------------------------------------------------------------- part 3+5: n = 11

def part35():
    print("--- part 3/5: n = 11 float-vs-exact, DIRECT rigor, full certification ---",
          flush=True)
    n = 11
    t0 = time.time()
    codes = list(enumerate_codes(n))
    check("n=11 enumeration count", len(codes) == 246, f"{len(codes)} codes")
    check("n=11 codes isotropic", all(is_isotropic(C, n) for _, C in codes))
    allkeys, reps = orbit_reps(n, codes)
    check("n=11 orbit count", len(reps) == 6, f"{len(reps)} orbits")
    check("n=11 orbit sizes sum to code count", sum(r[3] for r in reps) == 246)
    print(f"  (enumeration+orbits took {time.time() - t0:.1f} s)", flush=True)

    # float vs exact error + DIRECT rigor on every rep
    rng = np.random.default_rng(12345)
    maxerrF = maxerrD = 0.0
    direct_ok = direct_n = 0
    for i, lab, C, orb in reps:
        CF, Dv, margin, wtF, ik, wtC = float_fields(C, n)
        for _ in range(4):
            s = int(rng.integers(0, 3 ** (n + 1)))
            sC = s % 3 ** (n - 1)
            sdigF = [(s // 3 ** k) % 3 for k in range(n + 1)]
            sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
            cF = cc.exact_coeffs(sdigF, wtF, ik, n)
            cD = cc.exact_coeffs(sdigD, wtC, ik, n)
            Fx = cc.horner(cF, cc.T_STAR)
            Dx = cc.horner(cD, cc.T_STAR)
            maxerrF = max(maxerrF, abs(CF[s] - float(Fx)))
            maxerrD = max(maxerrD, abs(Dv[sC] - float(Dx)))
        # DIRECT rigor: sampled DIRECT origins must have exact margin > 0 at E
        dir_idx = np.nonzero((Dv > cc.TOL_D) & (margin > cc.TOL))[0]
        samp = rng.choice(dir_idx, size=min(6, len(dir_idx)), replace=False)
        for s in samp:
            s = int(s)
            sC = s % 3 ** (n - 1)
            sdigF = [(s // 3 ** k) % 3 for k in range(n + 1)]
            sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
            cF = cc.exact_coeffs(sdigF, wtF, ik, n)
            cD = cc.exact_coeffs(sdigD, wtC, ik, n)
            em = cc.horner(cF, cc.T_STAR) - cc.ONE8T_FR * cc.horner(cD, cc.T_STAR)
            direct_ok += int(em > 0)
            direct_n += 1
    check("float-vs-exact error < TOL at n=11", max(maxerrF, maxerrD) < 1e-4,
          f"maxerrF {maxerrF:.2e}, maxerrD {maxerrD:.2e}")
    check("DIRECT origins have exact margin > 0 at E", direct_ok == direct_n,
          f"{direct_ok}/{direct_n}")

    # full certification through the worker (serial, one process)
    recs = []
    for i, lab, C, orb in reps:
        recs.append(cc.worker((i, lab, C.tobytes(), orb, n)))
    tot_origins = sum(r["origins"] for r in recs)
    tot_cert = sum(r["certified"] for r in recs)
    tot_exempt = sum(r["exempt"] for r in recs)
    tot_genuine = sum(g["fiber"] for r in recs for g in r["genuine"])
    check("n=11 accounting: certified+exempt+genuine = origins (single count)",
          tot_cert + tot_exempt + tot_genuine == tot_origins,
          f"{tot_cert}+{tot_exempt}+{tot_genuine} = {tot_origins}")
    check("n=11 exactly one exempt origin", tot_exempt == 1, f"exempt {tot_exempt}")
    check("n=11 zero genuine exceptions", tot_genuine == 0)
    golay_recs = [r for r in recs if r["exempt"]]
    check("exempt rep rechecked >= 1", bool(golay_recs) and golay_recs[0]["rechecked"] >= 1,
          f"rechecked {golay_recs[0]['rechecked'] if golay_recs else '-'}")

    # exception origins: float-uncertified ones ((Dv <= 0 or margin >= 0) fails);
    # each is rechecked exactly once; none may lack a witness <= 0.387.
    g = golay_recs[0]
    i, lab, C, orb = next(r for r in reps if r[0] == g["i"])
    CF, Dv, margin, wtF, ik, wtC = float_fields(C, n)
    unc = np.nonzero(~((Dv <= 0) | (margin >= 0)))[0]
    exc = []
    for s in unc:
        s = int(s)
        sC = s % 3 ** (n - 1)
        sdigF = [(s // 3 ** k) % 3 for k in range(n + 1)]
        sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
        cD = cc.exact_coeffs(sdigD, wtC, ik, n)
        cF = cc.exact_coeffs(sdigF, wtF, ik, n)
        if cc.exact_fails(cD, cF, cc.E_FR):
            continue                       # exact confirms at E
        if cc.witness_exact(cD, cF) is not None:
            continue                       # witness <= 0.387 < E
        exc.append((s, cD, cF))
    check("float-uncertified origins: exactly 1 without witness <= 0.387",
          len(exc) == 1, f"{len(exc)} of {len(unc)} uncertified")
    if exc:
        s, cD, cF = exc[0]
        lo = cc.exact_fails(cD, cF, cc.CAP_FR)
        hi = cc.exact_fails(cD, cF, cc.HI_FR)
        check("exempt origin: threshold in (3871/10000, 3872/10000] exactly",
              (not lo) and hi, f"s={s}, fails@0.3871={lo}, fails@0.3872={hi}")

    # class-level cross-check vs #543 (independent np.fft oracle)
    counts = []
    for i, lab, C, orb in reps:
        TD, TF = oracle_arrays(C, n)
        key = class_key_matrix(TD, TF, n)
        counts.append(len(np.unique(key, axis=0)))
    check("per-rep class counts match #543 multiset",
          sorted(counts) == [21, 43, 10976, 10976, 12450, 12450],
          f"{sorted(counts)}")
    check("total classes = 46916 (46915 certified + 1 exempt)", sum(counts) == 46916,
          f"{sum(counts)}")

    # triangulate the three coefficient paths on random origins of the Golay rep,
    # then confirm the exempt origin's class fiber is a single origin.
    # (rebind C/wtF to the Golay rep: the counts loop above shadowed them)
    i, lab, C, orb = next(r for r in reps if r[0] == g["i"])
    CF, Dv, margin, wtF, ik, wtC = float_fields(C, n)
    rng2 = np.random.default_rng(999)
    TD, TF = oracle_arrays(C, n)
    TDc, TFc = cc.class_arrays(C, n)
    keyo = class_key_matrix(TD, TF, n)
    tri_ok = True
    for _ in range(5):
        s = int(rng2.integers(0, 3 ** (n + 1)))
        sC = s % 3 ** (n - 1)
        sdigF = [(s // 3 ** k) % 3 for k in range(n + 1)]
        sdigD = [(sC // 3 ** k) % 3 for k in range(n - 1)]
        cFx = cc.exact_coeffs(sdigF, wtF, ik, n)
        cDx = cc.exact_coeffs(sdigD, wtC, ik, n)
        tri_ok &= bool(np.array_equal(cFx, TF[s])) and bool(np.array_equal(cDx, TD[sC]))
        tri_ok &= bool(np.array_equal(cFx, TFc[s])) and bool(np.array_equal(cDx, TDc[sC]))
    check("oracle == class_arrays == exact_coeffs on random origins", tri_ok)
    if exc:
        s = exc[0][0]
        fiber = int((keyo == keyo[s]).all(axis=1).sum())
        check("exempt fiber is a single origin (class size 1)", fiber == 1, f"{fiber}")


# ---------------------------------------------------------------- part 4: counts

def part4():
    print("--- part 4: enumeration + orbit counts ---", flush=True)
    expect = {7: (28, 3), 11: (246, 6), 13: (900, 22)}
    if not QUICK:
        expect.update({14: (6272, 196), 16: (32256, 732)})
    for n, (ec, eo) in expect.items():
        t0 = time.time()
        codes = list(enumerate_codes(n))
        iso = all(is_isotropic(C, n) for _, C in codes)
        shape = all(C.shape == (n - 1, 2 * n) for _, C in codes)
        allkeys, reps = orbit_reps(n, codes)
        check(f"n={n}: codes={ec} orbits={eo} isotropic images-valid",
              len(codes) == ec and len(reps) == eo and iso and shape
              and sum(r[3] for r in reps) == ec,
              f"got {len(codes)}/{len(reps)}, {time.time() - t0:.1f} s")


if __name__ == "__main__":
    t0 = time.time()
    part1()
    part2()
    part35()
    part4()
    print(f"\n{'ALL CHECKS PASSED' if not FAILURES else 'FAILURES: ' + str(FAILURES)}"
          f"  ({time.time() - t0:.1f} s)", flush=True)
    sys.exit(0 if not FAILURES else 1)
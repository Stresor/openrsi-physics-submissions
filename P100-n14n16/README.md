# Cyclic qutrit [[n,1]]_3 codes do not beat the Golay distillation threshold at n = 14 and n = 16 — clean-room replay

Negative result for Problem 100 (Distilling the qutrit Strange state from noisier
inputs). This folder is the **clean-room replay** of the original submission
(issue #1011), rebuilt to address reviewer points 2 and 3:

- every file under `submission/` was written fresh in the solving session from
  permitted sources published on or before Problem 100's literature cutoff
  (2026-11-27); **no code was copied from issue #543**;
- **no reference files or checker outputs from issue #238** are included or used
  anywhere in this replay;
- the Golay calibration constant is **derived directly from pre-cutoff
  literature** (Prakash, arXiv:2003.02717) in `submission/cr_golay.py`, not
  taken from any prior solution;
- the certification protocol now uses **single-count accounting**: every
  syndrome/origin evaluation is counted exactly once, with an exact-rational
  recheck for every origin that is not rigorously certified by the float screen
  (see "Certification protocol" below);
- the decision tolerance is justified by an **analytical worst-case float64
  error bound** for the radix-3 DFT at the actual run sizes (n = 14, 16), not by
  random samples;
- the **full per-orbit certificate files and summaries** are committed under
  `certs/` (not only log tails).

The only data taken from prior issues are published counts, used solely as
cross-checks: #543's n = 11 totals (46,915 certified classes + 1 standard-Golay
exemption) and the gap list in its Notes ("n = 16 not run", "n = 14 all origins
not run"), which this replay closes.

## Result (summary)

For every additive cyclic [[n,1]]_3 stabilizer code, for every single syndrome
and every logical Wigner origin, the one-round distillation threshold is at most
0.387 — strictly below the ternary Golay code threshold
delta* = 0.387154346471795... (derived from Prakash, arXiv:2003.02717, see
`submission/cr_golay.py`) and below the frontier target 2/5 = 0.4.

| n | codes | orbits (symmetry) | scope certified | method |
|---|-------|-------------------|-----------------|--------|
| 11 | 246 | 6 | all syndromes, all origins | exact rational certificates (reproduces #543's published counts exactly) |
| 14 | 6,272 | 196 | all syndromes, all origins | float screen + exact rational recheck (new) |
| 16 | 32,256 | 732 | all syndromes, all origins | float screen + exact rational recheck (new) |

Outcome: across all 97,342,985,088 (code, origin) evaluations at n in {14, 16},
every evaluation was certified below 0.387, **zero evaluations required the
exact recheck** (the tightest float margin observed was 0.3468 at n = 14 and
0.2313 at n = 16, i.e. more than 2,300x outside the 1e-4 decision band), and
**zero genuine exceptions** were found. The n = 11 reproduction certifies
3,188,645 origins directly plus exactly 1 standard-Golay exemption (threshold
bracketed exactly in (3871/10000, 3872/10000]) = 3,188,646 = 6 x 3^12, and
reproduces #543's full class decomposition (per-rep class multiset
[21, 43, 10976, 10976, 12450, 12450], total 46,916 = 46,915 + 1) exactly.

## Formalism

Matches the formalism of Prakash–Singhal (arXiv:2408.00436) and the prior P100
solutions (implemented independently here; no code reused). Code C: isotropic
subspace of F_3^{2n} of dimension n−1, cyclic under the coordinate ring
R = F_3[X]/(X^n − 1), gcd(n,3) = 1; enumerated in `submission/cr_cyclic.py`.
For origin a and t = (e−1)/2:

    D(t) = sum_{v in C}     w^{[a,v]} t^{wt(v)},   F(t) = sum_{v in C^perp} w^{[a,v]} t^{wt(v)}
    f(e) = 3/4 + F(t) / (4 D(t))

threshold = first e with f(e) >= e; w^{[a,v]} the character of the logical Wigner
displacement, [a,v] the symplectic form. At the certification point
E = 387/1000, t* = (E−1)/2 = −613/2000, the condition "threshold <= E" is
exactly: D(t*) <= 0 or F(t*) >= (1+8t*) D(t*), i.e. margin := F − (1+8t*)D >= 0
or D <= 0 (note 1+8t* = −363/250 < 0).

## Certification protocol (single-count accounting)

Per orbit representative (the orbit group — coordinate units composed with
site-wise SL(2,3) — provably preserves weights and characters, so the margin
multiset is orbit-invariant and one representative per orbit suffices):

1. **Float screen.** The F-side transform over all 3^(n+1) syndrome/origin
   evaluations and the D-side transform over 3^(n−1) (broadcast over the two
   logical digits) are evaluated by a separable radix-3 DFT in float64
   (`sep3`), giving Dv(s) and margin(s) for every origin s.
2. **DIRECT set.** Origins with Dv > TOL_D and margin > TOL (TOL = TOL_D =
   1e-4) are certified immediately: by the analytical error bound below the
   float error is at most ~7e-7 at n = 16, so the exact D and margin have the
   same signs and "threshold <= E" is exactly false — the origin is certified
   below 0.387 with no further computation.
3. **RECHECK set** (the complement of DIRECT — hence containing every origin
   with Dv <= TOL_D, including Dv <= 0, or margin <= TOL: every origin whose
   exact verdict the float screen cannot decide, i.e. the boundary band
   0 <= margin <= TOL and every negative margin) is rechecked in **exact
   rational arithmetic**: exact integer coefficients c_w = N_{w,0} − N_{w,1}
   (valid since N_{w,1} = N_{w,2} by the v <-> −v bijection) evaluated by
   Fraction Horner at t*. Origins sharing the same exact coefficient pair form
   a class; each class is rechecked once and its verdict propagates over the
   whole fiber (class dedup, `class_arrays`). Verdicts: fails at E → certified;
   a witness threshold <= 0.387 exists → certified; n = 11 with the exact
   threshold bracketed in (3871/10000, 3872/10000] → standard-Golay exemption
   (the single known exception, matching #543); anything else → genuine
   exception (would beat the threshold).
4. **Single count.** certified + exempt + genuine = 3^(n+1) exactly (asserted
   per representative). Every origin is counted exactly once: DIRECT origins
   only in the certified count, RECHECK origins only through their exact
   verdict. This removes the boundary double-count of the original submission
   (origins with 0 <= margin <= TOL were counted in both categories there).

## Analytical worst-case float64 error bound (radix-3 separable DFT)

Reviewer point 3 asked for an analytical bound at n = 14/16 rather than random
samples. Derivation:

- `sep3` evaluates F_k = sum_{j < 3^m} z_j w^{jk} in m stages of radix-3
  butterflies. Inputs z_j = t^{wt(j)} satisfy |z_j| <= 1 (|t| = 613/2000 < 1,
  weights >= 0). By the triangle inequality every intermediate value after
  stage k has magnitude <= 3^k.
- IEEE-754 binary64, unit roundoff u = 2^−53. Each stage-k butterfly performs
  two coefficient products (magnitude <= 3^{k−1}) and two partial sums
  (magnitude <= 2·3^{k−1} and 3^k); counting one complex rounding of relative
  error <= u per operation, the new rounding per butterfly is at most
  u(2·3^{k−1} + 2·3^{k−1} + 3^k) = 7u·3^{k−1}, and errors propagate through
  three inputs: e_k <= 3 e_{k−1} + 7u·3^{k−1}, with input error e_0 <= 2u
  (the POW table itself carries <= u per entry).
- Solving the recurrence: **e_m <= 3^{m−1} · u · (6 + 7m)**.
- At the certification point (t* = −613/2000, |1+8t*| = 363/250):
  - n = 16: D side m = 15: e_D <= 5.9e-8; F side m = 17: e_F <= 6.0e-7;
    margin error <= e_F + (363/250)·e_D <= 6.9e-7. Safety factors:
    TOL/margin-bound ~ 145x, TOL_D/e_D ~ 1,700x.
  - n = 14: D side m = 13: e_D <= 5.6e-9; F side m = 15: e_F <= 5.8e-8;
    margin error <= 6.6e-8. Safety factor TOL/margin-bound ~ 1,500x.
- A conservative accounting that counts the four real multiplications and two
  real additions inside each complex product separately inflates the per-stage
  constant ~3x, giving margin error <= 2.1e-6 at n = 16 — still ~50x below
  TOL = 1e-4.
- Empirical check (n = 11, all origins, float vs exact rational): max error
  8.9e-16 — about nine orders of magnitude below the bound, as expected for a
  worst-case bound; the bound is what the tolerance decision rests on.
- Crucially, the certification is **rigorous independently of the bound**: only
  DIRECT origins are certified without recheck, and TOL exceeds the bound, so
  their exact signs agree with the float signs; everything else goes through
  exact rational arithmetic. The bound's role is to guarantee the RECHECK set
  stays small (empirically empty at n = 14/16).

## Golay calibration (derived from pre-cutoff literature)

`submission/cr_golay.py` derives the calibration directly from Prakash,
arXiv:2003.02717 ("Magic State Distillation with the Ternary Golay Code"):
the paper's one-round output rate delta_out = delta^3 P(delta) / (2 Q(delta))
with the paper's explicit polynomials P, Q; the threshold delta* is the
non-trivial fixed point, a positive root of 2Q(d) − d^2 P(d) = 0. The script
verifies, exactly over the rationals: (1) 2Q − d^2 P is divisible by
C(d) = 15 d^3 − 31 d^2 + 33 d − 9 with zero remainder, the octic quotient
factoring completely over Z; (2) C is strictly increasing (negative
discriminant of C'), so delta* is its unique real root; (3) exact sign checks
C(387/1000) < 0 < C(3872/10000), hence 387/1000 < delta* < 3872/10000 — the
certification point E = 387/1000 lies strictly below the Golay threshold;
(4) exact bisection locates delta* = 0.387154346471795..., matching the
paper's published value; (5) the small-delta prefactor P(0)/(2Q(0)) = 55/18
matches the paper's cubic-suppression limit. Nothing in the calibration comes
from #238 or #543.

## Files

- `submission/` — clean-room code, written fresh for this replay:
  - `cr_poly.py` — polynomial arithmetic over F_3 (gcd, CRT, reciprocity)
  - `cr_cyclic.py` — F_3 linear algebra, isotropy test, cyclic-code
    enumeration and orbit images
  - `cr_golay.py` — Golay threshold derivation from Prakash (above)
  - `cr_cert.py` — the certifier (float screen + exact recheck, single-count
    accounting, resumable via the .jsonl checkpoint)
  - `cr_test.py` — validation harness: sep3 vs brute-force DFT, exact
    coefficients vs brute-force counting, n = 11 full certification with
    class-level cross-check against #543's published counts, enumeration and
    orbit counts for n = 7/11/13/14/16
- `certs/` — full per-orbit certificate records and summaries:
  `cr_cert_11.jsonl` + `cr_cert_11_summary.json` (the #543 reproduction),
  `cr_cert_14.jsonl` + `cr_cert_14_summary.json`,
  `cr_cert_16.jsonl` + `cr_cert_16_summary.json`
- `check_output.txt` — verbatim tail output of the clean-room runs
- `log.md` — dated research log of the replay
- `trace/session_trace.md` — complete redacted work trace of the session,
  covering both the n = 16 and n = 14 runs

## Reproduction

Python 3.12 with NumPy (2.x). All commands run from this folder.

```sh
python submission/cr_golay.py        # Golay threshold from Prakash; E < delta* verified exactly (~1 s)
python submission/cr_test.py         # full validation harness (ALL CHECKS PASSED; ~5 min)
python submission/cr_cert.py 11 1    # n = 11 reproduction: 6 reps, ~20 s
python submission/cr_cert.py 14 4    # n = 14 all origins: 196 reps, ~10 min (4 workers)
python submission/cr_cert.py 16 2    # n = 16 all origins: 732 reps, ~4-5 h (2 workers; resumable)
```

Each `cr_cert.py <n>` run writes `cr_cert_<n>.jsonl` (one record per orbit
representative, resumable) and `cr_cert_<n>_summary.json` (totals); the
committed copies are in `certs/`.

## Sources and prior work

All sources below are real, were opened during the session, and were published
on or before the 2026-11-27 cutoff. Nothing post-freeze was used.

- Prakash, arXiv:2003.02717 — Magic State Distillation with the Ternary Golay
  Code. Source of the Golay calibration (P, Q polynomials; delta* = 0.387154...).
- Prakash–Singhal, arXiv:2408.00436 — formalism context for [[n,1]]_3 codes
  and the D/F character-sum machinery.
- Zurel–Jana–de Silva, arXiv:2603.18560; Wang, arXiv:2611.17823 (submitted
  2026-11-13) — method context.
- Issue #543 (Hernandez): cyclic-code negative results for n <= 14; its Notes
  list "n = 16 not run" and "n = 14 all origins not run", which this replay
  closes. Only its published counts are used (as cross-checks); no code,
  files or outputs from #543 are included.
- Issue #238 (Titov, accepted): Golay syndrome recovery; not beaten by this
  result (it is a class-wide negative in a different class). No files,
  reference data or checker outputs from #238 are included or used anywhere
  in this replay.
- OpenPhysics-Bench, OpenRSI Foundation (2026), public dataset card
  (huggingface.co/datasets/OpenPhysics-Bench/frontier-qutrit-strange-distill)
  — the official checker package is gated; no token was available, so there is
  no official verdict (the same gate #543 shipped under).

Final counts: see `certs/cr_cert_14_summary.json` and
`certs/cr_cert_16_summary.json` (committed alongside this README); the run
tails are reproduced in `check_output.txt`.
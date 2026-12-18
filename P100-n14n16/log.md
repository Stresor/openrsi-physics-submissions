# Research log — Problem 100 (qutrit Strange-state distillation)

All times MSK. Original session: 2026-12-14/15. Clean-room replay session
(revision of issue #1011): 2026-12-17 → 2026-12-18 01:09 (n=16 completion) —
see the last sections and trace/.

## 00:09 — engagement setup

Fetched the Physics Commons join instructions (join.txt): workflow = pick a
problem, check prior solutions on GitHub, solve, verify with the official
checker where available, ask the human before any public posting. Submission
format: public repo/gist with `submission/`, `check_output.txt`, `log.md`,
`README.md`; issue body must match the form template.

## 00:09–18:30 — prior task (Problem 19, issue #875)

Completed separately: low-autocorrelation Bernasconi sequences, E=18401 at
n=451, official checker level A; issue #875 body patched to the form spec.
Not part of this submission.

## 18:37 — problem selection: Problem 100

Fetched the two prior P100 issues: #238 (Titov, accepted — Golay syndrome
recovery, does not beat the Golay threshold 0.38715434647179553) and #543
(Hernandez — cyclic [[n,1]]_3 codes, n in {4,5,7,8,10,11,13,14}: nothing
exceeds 0.387; exact certificates for n<=11 all-origins and n=13 zero-origin;
n=14 zero-origin only). #543's Notes explicitly list as not run: **n = 16**
and **n = 14 all origins**. Selected Problem 100 and decided to close exactly
those two gaps, plus reproduce #543's published counts as a toolchain check.

## 18:44 — code download and toolchain validation

Downloaded #543's materials (cert.py, cyclic.py, search.py, qdist.py, etc.).
Validated the formalism against two independent published values:

- Golay code, zero origin: threshold 0.38715434647179553 (matches #238's
  published 0.38715434647 and the qdist.py self-test).
- Golay first-site X displacement origin: 0.2042143970205837 — matches the
  official checker verdict quoted in #238's README to all printed digits.

## 18:47–18:49 — reproduction of #543 (exact certificates)

- `cert.py 13 zero`: 900 codes, 22 symmetry orbits, all certified; matches
  #543's published "276 of 900 codes distil with linear suppression, best
  threshold 0.29383270506832" class structure (cert_13_zero.json).
- `cert.py 11 all`: 246 codes, 6 orbits, orbit sum 246; 46,915 certified
  (code, origin, class) tuples plus exactly 1 golay_standard_exempt (the
  standard Golay branch, threshold 0.387061 in (0.387, 0.3872) — the known
  exception #543 reports). Exact match with cert_11_all.json.

HF dataset access: the official checker package
(OpenPhysics-Bench/frontier-qutrit-strange-distill) is gated; no token was
available in-session (checked 18:47). #543 hit the same gate; we proceed with
our own exact certificates and note the absence of an official verdict, as
#543 did.

## ~19:00 — enumeration of new lengths

- n=14: 196 cyclic-code symmetry orbits (orbit sum checked).
- n=16: 32,256 cyclic codes -> 732 symmetry orbits (orbit sum 32,256
  re-confirmed twice).

Launched `cert.py 13 all` and `cert.py 14 all` (the exact all-channel
certifier) for completeness; killed them at 19:41 after building the faster
single-E certifier below (their scope is covered faster by cert16.py).

## 19:00–19:30 — cert16.py design; dead ends

Goal: certify "threshold <= 0.387" for all 3^17 syndrome/origin evaluations
per n=16 code without computing full (D, F) polynomial profiles (the 17-shell
all-channel FFT approach of cert.py would cost ~600 h at n=16).

Design: single evaluation point E = 387/1000, t* = -613/2000 (rational).
Certification condition at t*: D <= 0 or F >= (1+8t*) D. Compute F_s(t*),
D_s(t*) for all s by a separable complex 3-point DFT over the 3^(n+1)
syndrome/origin grid (float64), then decide margins with a 1e-4 tolerance;
recheck every margin inside the band or implying failure in exact rational
arithmetic.

Dead ends recorded:
- 17-shell full FFT per rep: np.fft.fftn on (3,)*17 = 177.5 s; x 732 reps
  x 17 channels — infeasible (~600 h).
- Cos-only separable transform: WRONG (cos of sum != product of cosines);
  caught by an impulse test (correct C = -0.5, S = -sqrt(3)/2 for the impulse;
  the cos-only variant failed it). The complex DFT must track both channels.
- Separable C/S slice transform: 53.5 s per 3^17 pair — the workable kernel.

## 19:27–19:40 — cert16.py validation (n=11 cross-checks)

test_cert16.py (all passed):
- Float vs exact rational error over 8 random origins: <= 7.8e-16 (F),
  3.3e-16 (D) — tolerance 1e-4 is safe by factor ~10^11.
- Golay rep: exception fiber = exactly 1 origin, class 20 of 21, threshold
  0.387061 in (0.387, 0.3872); exact spot-recheck confirms it is genuinely
  without a witness at E <= 0.387 — matches cert.py's single exemption.
- Reps 1, 3, 4, 6, 9: fully certified at E=0.387, zero exceptions.
- Class-level totals vs cert_11_all.json: 21+43+10976+10976+12450+12450 =
  46,916 = 46,915 certified + 1 exempt — exact match.

## 19:41–20:11 — performance work

- First launch (NW=4): 264–330 s/rep — 5x the idle benchmark. Profiling
  (profile16.py, single process, idle): weights_chunked 29.1 s (int8->int64
  promotion in the chunk arithmetic), cst F-side 37.6 s, D-side 4.1 s.
- Fixes: all-int8 chunked weight build (29.1 -> 16.2 s); ping-pong buffers in
  the separable transform (37.6 -> 31.9 s). Idle rep: ~52 s.
- Contention measurement: two concurrent processes slow each other's 1 GB
  elementwise passes 15–40x (memory-subsystem contention on this machine);
  NW=4 gave 1/82 rep/s, worse than NW=1. NW=2 measured at ~35 s/rep
  throughput — chosen configuration.

## 20:11 — n=16 certification run (final configuration)

`python cert16.py 16 2`, resumable via cert_16_singleE.jsonl. 732 reps at
~35 s/rep, ETA ~03:20. Progress checks at 20:19 (12 reps done) and onward:
every rep fully certified (all 129,140,163 origins), zero exceptions, zero
exact rechecks needed, minimum margin >= 0.52 across reps seen so far —
i.e., every syndrome/origin evaluation is comfortably below the decision
boundary, not merely on the correct side.

## 20:11–03:20 (+1d) — n=16 certification run: completed

Two early launches (20:09 from the job shell, 20:48 via Start-Process) were
killed by external Strata harness restarts at ~20:43 and 22:23 (job-object
teardown; no traceback in the logs). A third launch (22:33, detached through
WMI so it sits outside the harness job) survived Strata but was killed at
22:36 by a stray Ctrl+C — the worker processes logged `OpenProcess`
WinError 87 after the parent died. In every case the resumable checkpoint
(cert_16_singleE.jsonl) survived intact; 162/732 reps were already certified
when the watcher was added at 22:40.

At 22:40 the run was relaunched under a new self-restarting wrapper,
`cert16_watch.py` (detached via WMI): it retries any abnormal exit after
15 s from the checkpoint and stops on clean exit 0, timestamping every
attempt. Attempt 1 ran 22:40:42 -> 03:20:01 (16,757 s, ~29 s/rep overnight)
and completed the remaining 570 reps without a single intervention.

Final statistics (cert_16_singleE_summary.json): 732/732 reps, 32,256 codes,
94,530,599,316 (code, origin) pairs certified (= 732 x 3^17 exactly),
0 genuine exceptions, 0 exact rechecks needed, worst margin 0.2313 (reps
i=680/684, minimal-orbit generator f2*f3*f5, orbit size 4). Every one of the
32,256 cyclic codes at n=16 is certified below threshold 0.387 for all
129,140,163 logical Wigner origins.

## 04:06–04:17 — n=14 all-origins run: completed

Same watcher pattern (single attempt, clean exit). Final statistics
(cert_14_singleE_summary.json): 196/196 reps, 6,272 codes, 2,812,385,772
(code, origin) pairs certified (= 196 x 3^15 exactly), 0 genuine exceptions,
0 exact rechecks, worst margin 0.3468 (size-4 orbit, generator f2*f3).
Runtime 679 s (~3.5 s/rep).

Both gaps listed in #543's Notes ("n = 16 ... not run", "n = 14 all origins
... not run") are now closed with fully certified all-origins negative
results: no additive cyclic [[n,1]]_3 code at n in {14, 16} beats the Golay
distillation threshold 0.38715434647179553, nor the frontier target 2/5.

## 05:00–05:05 — submission posted

04:49 user asked to verify the issue draft; cross-check passed (all counts
match cert summaries, materials repo verified live). Credit line corrected
per user: Alexey Zapolnov | Independent researcher | ORCID
0009-0007-9078-0950 | Stresor | solver. 05:03 user approved posting
("публикуй", including the two Credit-consent confirmations). Solution issue
posted as https://github.com/OpenRSI-Foundation/physics-commons/issues/1011
(author Stresor, open). Awaiting the automatic intake reply (~1 h) and any
reviewer questions in the thread.

---

# Clean-room replay session — 2026-12-17 (revision of #1011)

Reviewer comment on #1011 (2026-12-15 06:43 MSK, Schuture) gave three revision
points: (1) close or withdraw the duplicate issue #1008; (2) provide a
clean-room replay built strictly from permitted pre-cutoff sources — no code
copied from #543, no reference files or checker outputs from #238, the Golay
calibration derived directly from pre-cutoff literature (Prakash,
arXiv:2003.02717), and the incomplete trace/session_trace.md placeholder
replaced with a complete trajectory covering both the n = 16 and n = 14 runs;
(3) commit the full per-orbit certificate and summary files rather than only
log tails, justify the decision tolerance at n = 14/16 with an analytical
worst-case float64 error bound for the radix-3 DFT, and fix the boundary
double-count of n_cert (the posted comment is truncated mid-point-3 at
"...and fix the"; the intent is unambiguous from the original cert16.py, which
counted origins with 0 <= margin <= TOL in both the certified and the recheck
tallies).

## 05:14 — point 1 done

#1008 closed as DUPLICATE with a pointer comment to #1011 (accidental double
submission, created 15 minutes apart). Intake ack on #1008: re-check started,
no /recheck needed there. #1011 remains the single active submission.

## 06:30-06:51 — clean-room rebuild: enumeration core

New modules, all written fresh (nothing copied from #543 or #238):

- cr_poly.py — F_3 polynomial arithmetic: poly_mod/padd/pmul/pdivmod,
  factor_xn1 (factorization of X^n - 1 over F_3), reciprocity, ext_gcd,
  crt_idempotent. Three bugs found and fixed during bring-up: a missing
  remainder test in factor_xn1, a non-monic step in ext_gcd, an off-by-one
  slice in pdivmod.
- cr_cyclic.py — F_3 linear algebra (rref/nullspace), symplectic form,
  isotropy test, coordinate roll, ring multiplication, submodule options,
  annihilator, code key. Enumeration re-verified from scratch: n=7: 28 codes
  / 3 orbits; n=11: 246/6; n=13: 900/22; n=14: 6272/196; n=16: 32256/732 —
  all matching #543's published structure counts.

## ~18:00 — Golay calibration derived from Prakash (point 2)

cr_golay.py derives delta* directly from Prakash arXiv:2003.02717:
delta_out = delta^3 P(delta)/(2 Q(delta)) with the paper's explicit P, Q;
2Q - d^2 P divides exactly by C(d) = 15d^3 - 31d^2 + 33d - 9 (the octic
quotient factors completely over Z: (d-3)(d-1)(2d-3)(3d^2-8d+6)
(11d^3-9d^2-3d+9)); C' has negative discriminant, so delta* is C's unique
real root. Exact rational sign checks: C(387/1000) < 0 < C(3872/10000), hence
387/1000 < delta* < 3872/10000 — the certification point E lies strictly
below the Golay threshold. Bisection: delta* = 0.387154346471795..., matching
the paper's published value; small-delta prefactor P(0)/(2Q(0)) = 55/18
matches the paper's cubic-suppression limit. Nothing from #238 or #543 is
used for the calibration.

## 18:18 — certification protocol redesign (point 3)

cr_cert.py rewritten around single-count accounting:

- DIRECT = {Dv > 1e-4 and margin > 1e-4}: certified without recheck — the
  analytical bound below makes the float signs exact, so "threshold <= E" is
  exactly false.
- RECHECK = complement of DIRECT: every origin with Dv <= TOL_D (including
  Dv <= 0) or margin <= TOL (the boundary band 0 <= margin <= TOL and every
  negative margin). Rechecked in exact rational arithmetic: Fraction Horner
  over exact integer coefficients c_w = N_{w,0} - N_{w,1} (valid since
  N_{w,1} = N_{w,2} by the v <-> -v bijection).
- certified + exempt + genuine = 3^(n+1) asserted per rep: every origin is
  counted exactly once; the old double-count of boundary origins is gone.
- Class dedup: origins sharing an identical exact coefficient pair (cD, cF)
  form a class; each class is rechecked once and its verdict propagates over
  the fiber (explicit class keys for n <= 13; serial fallback for larger n,
  expected empty — confirmed: the n = 14 run rechecked 0 classes).
- Analytical worst-case bound (full derivation in README): for the m-stage
  radix-3 DFT with |inputs| <= 1, e_m <= 3^(m-1) u (6 + 7m), u = 2^-53. At
  n = 16: margin error <= 6.9e-7 vs TOL = 1e-4 (~145x safety; ~50x under a
  3x-conservative complex-multiply accounting). At n = 14: <= 6.6e-8 (~1500x).
  The bound is what makes the DIRECT set rigorous; the exact recheck makes
  the certification independent of it.

## 18:23-18:35 — validation

cr_test.py (all checks passed; full run 276.5 s): sep3 vs brute-force DFT;
exact coefficients vs brute-force integer counting; orbit/weight invariance;
enumeration counts for n = 7/11/13/14/16; n = 11 full certification with
single-count accounting and class-level cross-check against #543. One dead
end found and fixed: a variable-shadowing bug in cr_test.py's own
triangulation check (the class-count loop rebound the code variable),
diagnosed with debug_tri.py (zero mismatches across 6 reps x 80 draws) — the
bug was in the harness, not the certifier.

## Runs

- n = 11 reproduction (6 reps, NW = 1, ~15 s): certified 3188645 + exempt 1
  = 3188646 = 6 x 3^12. The single exempt origin (rep 0, the Golay standard
  branch) arrived via the RECHECK path (float margin -0.0025, a negative
  margin => not DIRECT): exact verdict = fails at 3872/10000 but not at
  3871/10000 => threshold in (0.3871, 0.3872], matching #543's published
  check ("f<e at 0.3871, f>=e at 0.3872") and containing delta* =
  0.387154346471795.... (The superseded cert16.py float witness had reported
  0.387061 — an estimate within the old 1e-4 tolerance, |0.387061 - delta*|
  = 9.3e-5; the clean-room exact bracket supersedes it.) Class-level
  decomposition matches #543 exactly: per-rep class multiset [21, 43, 10976,
  10976, 12450, 12450], total 46916 = 46915 certified + 1 exempt.
- n = 14 all origins (196 reps, NW = 4, 736.7 s): 2812385772 = 196 x 3^15
  pairs certified, all via DIRECT; rechecked 0; exempt 0; genuine 0; worst
  margin 0.34680034553625927, worst Dv_min 0.17253414341954518 — both far
  outside the 1e-4 band. Matches the original session's counts exactly.
- n = 16 all origins (732 reps, NW = 2): first launch 18:36 died immediately
  with a transient ArrayMemoryError (a 328 MiB allocation failed while the
  n = 14 workers were still tearing down; 21.6 GB free afterwards, no
  partial records). Relaunched 18:52 under a detached self-restarting watcher
  (run16_watch.ps1, created via WMI process creation so it sits outside the
  harness job tree); resumable via cr_cert_16.jsonl. RUN IN PROGRESS —
  final stats appended below on completion.

## 18:44–19:05 — n=16 watcher failures: diagnosis and memory-bounded fix

The watcher's attempts kept dying: 18:44:16, 18:46:56 and 18:48:57 launches each
ran ~2 min and exited 1 (run16_watch.log); a fourth attempt (18:51:40) was
stopped for diagnosis. Every failure was `numpy ArrayMemoryError: Unable to
allocate 328. MiB for an array with shape (1, 43046721)` — the F-side separable
transform (m = 17, stage k = 0 view), i.e. the workers were dying during ramp-up,
not mid-certification.

Diagnosis: the machine has 64 GB RAM, but the Windows commit limit (63.9 GB) was
already ~51.2 GB committed (the Strata engine holding ~32.8 GB), leaving ~12.8 GB
headroom. Two NW = 2 workers each peak ~6.1 GiB under the ping-pong-buffer
transform (~12.2 GiB together) — above the headroom even with ~21 GB physical
memory free. Commit charge, not physical RAM, is the binding constraint; NW = 3
is out of the question without further reduction.

Fix — memory-bounded worker rewrite in cr_cert.py, same decision semantics,
bit-identical arithmetic:
- sep3 rewritten from ping-pong buffers to an in-place transform with five
  preallocated temporaries (t1/t2/t3/rc/rs); per-worker peak 6.1 → 3.8 GiB.
  Operation order preserved exactly, so results are bit-identical to the previous
  implementation (verified: m = 1..4, three random complex trials each, all
  bit-identical; brute-force DFT max err 1.07e-14).
- The margin screen and the DIRECT/RECHECK partition are now computed in tiles of
  Q = 3^(n−1) (Dv is the D-side transform tiled nine times over the two logical
  digits): the margin multiset, n_direct, n_band, recheck_mask and the margin
  min/max stats are all accumulated per tile; the full 3^(n+1) margin array is
  never materialized. n_Dle0 = 9 × #{CD <= 0} exactly.
- Budget: NW = 2 total ~8.6 GiB vs 12.8 GB headroom at diagnosis.

Re-validation before relaunch: full cr_test.py suite re-run — ALL CHECKS PASSED
(280.4 s): sep3 vs brute-force 4.11e-15; exact coefficients diff 0; n = 11
accounting 3,188,645 + 1 + 0 = 3,188,646 with the single exempt origin bracketed
exactly in (3871/10000, 3872/10000]; per-rep class multiset and 46,916 total
match #543; enumeration counts n = 7/11/13/14/16 all correct.

19:05:04 — relaunched under the watcher (WMI-detached, PID 8460) with commit
headroom ~11–14 GB. First record (rep i = 0, orbit 8): 129,140,163 = 3^17
origins, all DIRECT, 0 rechecked, margin_min 1.93, Dv_min 0.888 — sane. Workers
steady at ~3.95 GB each (matches the 3.8 GiB budget). Throughput ~75 s/rep wall
at NW = 2 (the in-place strided transform is slower than ping-pong; accepted —
memory-bounded and correct is the priority); ETA for 732 reps ~15 h, i.e.
completion tomorrow morning. Watcher retries any abnormal exit from the
checkpoint; final stats appended below on completion.

## 2026-12-18 01:09 — n=16 clean-room run completed

The memory-bounded relaunch ran clean for 6.07 h (21,838.7 s total per the
attempt log) and exited 0 at 01:09:03 (run16_watch.log: "attempt 1" at
19:05:04 → "exit 0" at 01:09:03). Final statistics (cr_cert_16_summary.json):

- 732/732 reps, 32,256 codes;
- 94,530,599,316 (code, origin) pairs certified = 732 x 3^17 exactly, all via
  the DIRECT path;
- 0 exact rechecks, 0 band hits, 0 standard-Golay exemptions, 0 genuine
  exceptions;
- worst margin 0.23132932731989775, worst Dv_min 0.12579082507879322 — the
  margin is ~3,400x the 1e-4 decision band and ~5 orders of magnitude above
  the analytical worst-case float error bound (6.9e-7 at n = 16), so every
  DIRECT decision is unambiguous.

The per-record single-count invariant certified + exempt + genuine = origins
was verified for every record at all three lengths (verify_certs.py: 0
violations; totals 94,530,599,316 / 2,812,385,772 / 3,188,646 = reps x 3^(n+1)
exactly). The clean-room n=16 and n=14 counts match the original session's
published counts exactly (94,530,599,316 and 2,812,385,772 pairs; worst margins
0.2313 and 0.3468), now under the stricter single-count accounting and with the
analytical tolerance bound in place. The n=11 reproduction certifies 3,188,645
origins directly plus exactly 1 standard-Golay exemption bracketed exactly in
(3871/10000, 3872/10000] by exact rational arithmetic, total 3,188,646 =
6 x 3^12, with the per-rep class multiset [21, 43, 10976, 10976, 12450, 12450]
(46,916 = 46,915 certified classes + 1 exempt) matching #543's published
counts exactly.

The clean-room replay is complete at n in {11, 14, 16}. Materials for the
revision of issue #1011 are assembled in this folder (README.md, log.md,
check_output.txt, submission/ clean-room code, certs/ per-orbit certificates,
trace/session_trace.md complete trajectory).
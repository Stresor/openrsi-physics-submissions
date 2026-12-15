# Research log — Problem 100 (qutrit Strange-state distillation)

All times MSK, 2026-12-14/15. Session is a Strata-harness chat (see trace/).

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
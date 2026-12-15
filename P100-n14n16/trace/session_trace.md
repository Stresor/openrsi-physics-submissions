# Redacted work trace — Physics Commons Problem 100 (frontier-qutrit-strange-distill)

Session: 2026-12-14, ~00:09 onward (Europe/Moscow). Human + AI assistant (Strata-harness
chat — no native CLI export exists, so this markdown trace substitutes for one) working
on the human's Windows machine (Ryzen 9 5950X, 16 cores/32 threads, 32 GB RAM, RTX 3070,
no GPU toolkit; Python 3.12.10, NumPy 2.5.5). Workflow per
https://openrsi.foundation/openrsi-physics/join.txt ("pick and solve a problem"); no
public action taken without the human's approval. Personal data, credentials and
absolute paths redacted; all paths relative to the work folder `pc\`.

## Phase 0 — Parallel prior task (00:09–18:30)

The same session first completed Problem 19 (issue #875: Bernasconi-model
sequences, E=18401 at n=451, official checker level A). That work is archived in a
separate materials repo and is not part of this submission; it is noted here only so
the timeline is honest. The HF gated-dataset token for P19 was supplied by the human
via environment variable during that phase.

## Phase 1 — Problem selection (18:37–18:44)

- Fetched the two prior P100 issues: #238 (Titov, accepted — recovers 88 single-site
  Golay syndromes, quadratic yield 23/1728; does not beat the Golay threshold
  0.38715434647179553; excludes two-site Clifford modifications) and #543 (Hernandez
  — additive cyclic [[n,1]]_3 codes for n in {4,5,7,8,10,11,13,14}: nothing exceeds
  0.387; exact certificates for n<=11 (all syndromes/origins) and n=13 (zero origin);
  n=14 zero origin only).
- Selected Problem 100. The gap to close, per #543's own Notes: **n = 16 was not
  run**, and **n = 14 all origins was not run**. Decision: close both gaps with an
  exact-decision certification, and reproduce #543's published counts as a
  toolchain check.
- Downloaded #543's public materials repo (cert.py, cyclic.py, search.py, qdist.py,
  fast.py, lean.py, lean_allorig.py, orbit_scan.py, check_cyclic.py, r2_n13.py,
  test_axes.py) and #238's reference files (README, golay.py, verify.py, proof.md,
  check_output.txt) into the work folder. Literature freeze date respected; nothing
  seeded from published incumbents (there are no "incumbent strings" in this problem
  class anyway — the result is a class-wide negative).

## Phase 2 — Toolchain validation (18:44–18:47)

Two independent published values reproduced exactly:
- Ternary Golay code, zero origin: threshold 0.38715434647179553 (#238 README:
  0.38715434647; qdist.py self-test asserts to 1e-9).
- Golay first-site X-displacement origin: 0.2042143970205837 — matches the official
  checker verdict quoted in #238's README (0.204214397020583) to every printed digit.
The formalism (isotropic code C, character w^{[a,v]}, D/F polynomials,
f(e) = 3/4 + F(t)/(4D(t)), threshold = first e with f(e) >= e) is confirmed correct.

## Phase 3 — Reproduction of #543 (18:47–18:49)

- `cert.py 13 zero`: 900 codes, 22 orbits, all certified — matches #543.
- `cert.py 11 all`: 246 codes, 6 orbits, orbit sum 246; 46,915 certified
  (code, origin, class) tuples + exactly 1 golay_standard_exempt — the standard
  Golay branch with threshold 0.387061 in (0.387, 0.3872), the single known
  exception #543 reports. Exact match on every count.
- Official checker: the task package (OpenPhysics-Bench/frontier-qutrit-strange-distill)
  is gated; no token was available in-session (checked 18:47; the human offered to set
  one via environment variable but had not done so by 20:20). #543's submission faced
  the same gate and proceeded with self-contained exact certificates; we follow that
  precedent and flag the absence of an official verdict in the issue body.

## Phase 4 — Enumeration and certifier design (19:00–19:30)

- n=14: 196 cyclic-code orbits. n=16: 32,256 codes -> 732 orbits (sum verified).
- Launched #543's exact all-channel certifier for n=13-all and n=14-all; killed both
  at 19:41 after the faster certifier below superseded them (same scope, same
  decisions, ~10x faster at n=16).
- Designed `cert16.py`: certify "threshold <= 387/1000" for all 3^(n+1) syndrome/
  origin evaluations of a code at the single rational point t* = -613/2000, instead
  of full (D,F) profiles. Condition at t*: D <= 0 or F >= (1+8t*)D. Evaluations via
  a separable complex 3-point DFT (float64) over the syndrome/origin grid; decision
  tolerance 1e-4; exact rational recheck for anything in the band or implying failure.
- Dead ends (recorded so they are not repeated):
  - #543's 17-shell full-FFT certifier at n=16: np.fft.fftn on (3,)*17 measured
    177.5 s; x17 channels x732 reps ~ 600 h — infeasible.
  - Cos-only separable transform: mathematically wrong (cos of a sum is not a product
    of cosines). Caught by an impulse test before any result was trusted.
  - Separable complex C/S slice transform: 53.5 s per 3^17 pair — the workable kernel.

## Phase 5 — cert16.py validation (19:27–19:40)

`test_cert16.py`, all passed, before any production run:
- Float vs exact rational arithmetic over 8 random n=11 origins: max error 7.8e-16
  (F), 3.3e-16 (D). The 1e-4 decision tolerance is safe by a factor ~10^11.
- Golay rep under the new certifier: exception fiber = exactly 1 origin, class 20 of
  21, threshold 0.387061 in (0.387, 0.3872); independent exact spot-recheck confirms
  the exemption is genuine — matches cert.py's single exemption.
- Five further reps: fully certified, zero exceptions, zero boundary cases.
- Class-level totals vs the independent cert.py n=11 run: 21+43+10976+10976+12450+
  12450 = 46,916 = 46,915 certified + 1 exempt — exact match across two independent
  implementations.

## Phase 6 — Performance engineering (19:41–20:11)

- First production launch (4 workers): 264–330 s/rep, ~5x the idle benchmark.
  Profiling (single process, idle machine): weights_chunked 29.1 s (hidden int8->int64
  promotion in chunk arithmetic), separable transform 37.6 s (F-side) + 4.1 s (D-side).
- Fixes: all-int8 chunked weight build (29.1 -> 16.2 s); ping-pong buffers in the
  transform (37.6 -> 31.9 s). Idle rep: ~52 s. Re-validated after the edits
  (test_cert16.py passed again).
- Contention measurement: two concurrent processes slow each other's 1 GB elementwise
  passes 15–40x on this machine (memory-subsystem contention); 4 workers gave 1/82
  rep/s (worse than serial). NW=2 measured ~35 s/rep throughput — final configuration.

## Phase 7 — Production runs (20:11 onward)

- `python cert16.py 16 2` (resumable via cert_16_singleE.jsonl): 732 reps, ETA ~03:20.
  Interim checks (20:19, 12/732 done): every rep fully certified — all 129,140,163
  syndrome/origin evaluations per code below the decision boundary; zero exceptions;
  zero exact rechecks needed; minimum margin >= 0.52 across reps so far (comfortably
  on the certified side, not marginal).
- PLACEHOLDER: completion statistics; then `python cert16.py 14 2` (196 reps, ~40 min)
  and its statistics.

## Compliance notes

- No public action (issue creation/edit, repo creation, dataset access) without the
  human's explicit approval — join.txt step 6. Nothing was posted during this session
  beyond the earlier #875 work approved separately.
- This result does not beat any published best (it is a class-wide negative extending
  #543's scope); it is not claimed as A-grade or landmark, so the redacted-trace
  requirement is not triggered by the result class — the trace is provided anyway as
  good practice, matching #875's submission.
- Redaction: no credentials, tokens, personal data or absolute paths appear in this
  trace or in any submitted file. The HF gated-dataset token, if the human supplies
  one later, will be used only to run the official checker locally and will never be
  committed.
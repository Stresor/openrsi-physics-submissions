# Log — Physics Commons problem 44 (rydberg-robust-cz), v2 record campaign

- Background: the earlier submission (issue #2653, T = 14.323, 192 segments,
  L2/30.0) passed the official automatic check but was not listed: issue #90
  (2026-12-03, accepted) holds a shorter certified L2 pulse
  T = 6991585125379/488281250000 ≈ 14.318766336776192 (2048 segments) plus
  rigorous interval proofs that L3 (T < 14.315) and L4 (T ≤ 13.50) are
  unattainable and that T_min,tol > 14.316. Stated criterion for a new
  submission: a certified pulse shorter than the #90 line (or a rigorous new
  bound).
- 2026-12-23: `diag90` warm-start sweep from the #90 pulse locates the
  derivative-tolerance fold ~2–3e-8 below the record; the native C kernel
  `p44fast` (ziglang 0.17.1, `cc -O3 -march=native`) reaches ~26 ms/iter at
  N = 2048, enabling dense T-probing.
- 2026-12-23/24 `campaign90` (full timestamps in `trace/campaign90_log.txt`):
  Phase 1 geometric sweep finds feasible pulses below the record at
  T = 14.318766321776192 and T = 14.318766316776191; T = 14.318766311776193
  infeasible in 3 runs → bracket opened. Phase 2 bisection probes 1–8 narrow
  the bracket to (14.318766315467599, 14.318766315487130]; probe 7 feasible
  (T = 14.318766315487130, margin pass), probes 1, 3, 4, 5, 6, 8 infeasible
  (3 runs each). During the exploratory noise restart of probe 9 the campaign
  crashed inside the native kernel — after the bracket was established and
  all feasible winners had been saved to `winners90/`.
- 2026-12-24 00:52–00:53 `certify90`: the 8 saved winners were requantised to
  official integer pulse.json (Q = 10^15). The smallest (probe 7) yields
  T_q = 873948139373/61035156250 = 14.318766315487233, and the official local
  checker returns valid=true, level A, milestone L2, score 30.0
  (derivative_norm_upper 9.4857e-9 ≤ 1e-8, state_error2_upper 8.05e-30,
  infidelity_upper 5.00e-30, enclosure_width 6.11e-56, substeps [2048, 4096])
  → *** NEW RECORD CERTIFIED *** (T below the #90 line by 10395/488281250000
  ≈ 2.1289e-8).
- 2026-12-24 kernel hardening: NULL checks added after all allocations in
  `p44fast.c`; rebuilt with ziglang 0.17.1; verified bit-identical to the
  pre-crash binary on the record pulse (|dJ| = 0, max|grad diff| = 0) and an
  end-to-end probe ran clean (`verify_kernel.py`). The old binary was kept as
  `p44fast.dll.bak`.
- 2026-12-24 03:00–03:01 `resume90`: replayed the bracket state after probe 8
  and re-probed the interrupted midpoint T = 14.318766315477363 — infeasible,
  with all three run values identical to the pre-crash run (the crash did not
  affect the saved winners or the certification). Bracket width
  9.766e-12 < 1e-11 → CONVERGED; probe 7 confirmed as the deepest certifiable
  pulse found.
- Published: materials in `P44-rydberg-cz-v2/` of
  https://github.com/Stresor/openrsi-physics-submissions
  (submission/pulse.json sha256
  7d9926443883375e6c8d483f8d85f05f4115418580201b0f9d90ee392d0f033f);
  solution issue filed in OpenRSI-Foundation/physics-commons.
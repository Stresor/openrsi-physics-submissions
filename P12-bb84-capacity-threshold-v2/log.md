# Physics Commons Problem #12 — `bb84-capacity-threshold-v2` — Final Report

**Date:** 2026-12-24 · **Status:** certified win over community record #1251.

## Objective
Beat community record #1251 (score **16.504383711755494**) on problem #12 via the
official numerical certification route (interval-certified coherent information,
rational noise parameter, n ≤ 64, rank ≤ 4).

## Result
| quantity | value |
|---|---|
| certified score | **16.504391376464525** (exact: 1818135005323774925957860/110160681715077293335893) |
| margin over #1251 | **+7.66e-6** |
| milestone / level | L2 / A (valid) |
| submission | `work/certify_v2/{bb84,2pauli}.json` |
| checker verdict | `work/certify_v2_verdict.json` (`work/checker/check_win.py --worker work/certify_v2`) |

Certified channels (both n=64, rank bound 2, interval route):

- **bb84:** q = 1012327/8192969 ≈ 0.12356045775, float I_c = 3.0e-11,
  rigorous interval [+5.287e-12, +4.9315e-11] (strictly positive → certified).
- **2pauli:** q = 1040113/8485306 ≈ 0.12257813684, float I_c = 3.0e-11,
  rigorous interval [+4.235e-12, +4.9855e-11] (certified).

Scoring (per frozen checker): `score = (3/5)·S_bb84 + (2/5)·S_2pauli`,
`S(ch) = 15 + 5·(q − record)/(strong − record)`, capped at 20.

## Method
1. **Ansatz:** rank-2 input (vector reshaped `(2,−1)`, inputs = outer products of the
   two rows), period-3 residue-restricted family ([0,1] mod 3, 22+22 coefficients),
   objective `−I_c/log 2` with analytic gradient.
2. **Homotopy push (record pipeline):** BFGS-optimize the state at noise q,
   finite-difference slope dI_c/dq, advance q toward the root of I_c = 0
   (step ≤ 6e-4, rounded to 7 decimals), stop at I_c < 1e-11 bits or slope death.
3. **Rational q selection:** largest fraction below `q_zero − margin/slope` such that
   the float I_c of the *actual submitted state* at that fraction is ≥ 3e-11
   (`work/refine/refine_focus.json`). The 3e-11 target lifts the checker's rigorous
   lower bound above zero (v1 at I_c ≈ 2e-11 failed: interval crossed zero).
4. **Certification:** `check_win.py` interval route — integer block construction,
   exact residual bounds for an untrusted Jacobi eigenbasis, directed 320-bit
   logarithm bounds. No claimed scientific number is trusted.

## Campaign history
- **v2 (`campaign.py`):** B-series family pushes from projected record states
  (bb84 B00–B26, 2pauli B01–B29) plus A/p-series baselines (period 2/3/4).
  Frontier states: bb84 B26, 2pauli B03.
- **v3 (`campaign3.py`):** 81 scheduled jobs, all completed —
  E: perturbed top states ×3 scales; F: low-q homotopy from q=0.10 (300 steps);
  G: 48 multistarts (RNG 20261224); H: period 5/6 families; I: full-support (130-dim)
  pushes. **No job produced a state outside the rank-2 period-3 frontier.**
- **Attractor probe (`attractor_probe.py`):** diagnosed the v3 low-q attractors
  (bb84 q=0.1179127, 2pauli q=0.1174956):
  - Frozen-state I_c crosses 0 only at q ≈ 0.1179627 / 0.1175456 → the attractor
    itself is a dead end (saddle/stall point).
  - Warm-started BFGS at the frozen root escapes to a state that tracks the
    **same main frontier branch** as B26/B03 (I_c values match to 4 digits).
  - Branch roots: bb84 ≈ 0.1235604 (last +2.83e-11 @ 0.1235603, first −1.87e-11
    @ 0.1235604); 2pauli ≈ 0.1225780 (+5.75e-12 @ 0.1225780, −5.90e-11 @ 0.1225781).
  - These match the certified q's within ~2e-7 (float noise near the fold).

## Why this is saturated
- Every branch explored (perturbations, multistarts, low-q homotopy, period 5/6,
  full support) converges to the same rank-2 period-3 frontier; the attractor
  escape merges onto it rather than finding a better branch.
- The certification wall (float I_c must exceed ≈2.54e-11; 2e-11 proven to fail)
  pins the certifiable q within ≈7e-8 of the branch root — the submitted q's are
  already inside that distance. Residual headroom (~3e-6 score) would require
  shrinking the certification margin to the proven-failure regime: not worth
  risking the +7.66e-6 win.
- The B26/B03 homotopy "early stalls" (I_c ~1e-11, slope noise-dominated) were
  diagnosed as numerical, not physical: the branches continue to the roots above,
  which the rational-q refinement already reaches.

## Artifacts
- Submission: `work/certify_v2/bb84.json`, `work/certify_v2/2pauli.json`
- Verdict: `work/certify_v2_verdict.json` (valid, score 16.504391376464525)
- Margin analysis: `work/refine/refine_focus.json`
- Campaign code/logs: `work/search/{campaign.py,campaign3.py,attractor_probe.py}`,
  `work/campaign/logs/` (job_master*.log, attractor_probe.log)
- Fallback (record #1251 reproduction): `work/repro/submission/`
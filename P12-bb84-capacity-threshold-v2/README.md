# P12 — `bb84-capacity-threshold-v2`

Certified n=64 rank-2 input states for Physics Commons Problem 12
(`bb84-capacity-threshold-v2`), a **marginal** improvement of the current best
community-certified record ([#1251](https://github.com/OpenRSI-Foundation/physics-commons/issues/1251)).

Problem: https://openrsi.foundation/openrsi-physics/#task-bb84-capacity-threshold-v2

## Result

| channel | q (exact) | q (decimal) | n | rank | certified I_c interval (bits) | route |
|---|---|---|---|---|---|---|
| BB84 | `1012327/8192969` | ≈ 0.12356045775 | 64 | 2 | [+5.287e-12, +4.9315e-11] | interval |
| two-Pauli | `1040113/8485306` | ≈ 0.12257813684 | 64 | 2 | [+4.235e-12, +4.9855e-11] | interval |

Checker verdict: **valid, Level A, Milestone L2, score 16.504391376464525**
(exact `1818135005323774925957860/110160681715077293335893`), records_version
`59241df312c0`. Full verdict in [`check_output.txt`](check_output.txt).

Margins:

- over the published ledger comparison points (0.1198803 BB84 / 0.1193415 two-Pauli):
  **+3.68e-3 / +3.24e-3** (see `gain_over_record` in `check_output.txt`);
- over the current best community state ([#1251](https://github.com/OpenRSI-Foundation/physics-commons/issues/1251),
  score 16.504383711755494): **+2.075e-8** (BB84, `1660932/80031616678801`) and
  **+1.184e-8** (two-Pauli, `1286/108611916800`) in q; score **+7.66e-6**.

This is a small, honest improvement — not a large scientific jump.

## Method (summary)

Rank-2 permutation-symmetric Dicke-basis input, period-3 residue-restricted family
(`[0,1]` mod 3, 22+22 coefficients) — the family in which the #1251 record was found
to live. The two submitted states were found by **independent random-packet multistart**
(campaign jobs B26 / B03) plus BFGS homotopy pushes (`code/campaign.py`), then
rational-q refinement to a certified margin of I_c ≥ 3e-11 (`code/refine_focus.py`).
A first attempt (v1, bb84 q=181550/1469321) failed certification because the rigorous
I_c interval crossed zero; v2 raises the target margin so the lower bound stays positive.
Full work log: [`log.md`](log.md).

## Provenance / prior-work disclosure (honest)

- The ansatz family (period-3 residue-restricted rank-2) is the family in which the
  #1251 record lives; this structure was identified by analysing the public record state.
  The search toolkit (coherent-information objective, channel-kernel construction, modular
  reduction, and the Dicke rotation used for the export convention) was adopted from the
  public repository of #1251. `code/campaign.py` and `code/attractor_probe.py` import that
  toolkit (see the `REFS` path in the code).
- The record state was used **only** as a seed for baseline continuation jobs (A/C/D series)
  that did **not** produce the submitted states. The two submitted states (B26, B03) are
  independent random-packet multistart discoveries within the family (they start from random
  Gaussian packets at noise q ∈ {0.110 … 0.123}, not from the record q).
- No record state, submitted file, or answer certificate was copied into `submission/`.
- We do **not** claim the family or the record as our discovery; the contribution is the
  marginally improved certified states, with full provenance.

## Verification

`submission/` is in the exact answer format (`{n, q, rows}`, n×rows = 128 ≤ cap,
0 < q < 1/6, denominators < 1e7, files ≪ 262144 B). The verdict was produced locally with
a faithful Windows port of the official `tests/check.py` (certify/scoring logic identical,
verified by diff). Official re-check by the maintainers pending.

## Files

- `submission/bb84.json`, `submission/2pauli.json` — the certified states.
- `SHA256SUMS.txt` — file hashes.
- `check_output.txt` — checker verdict (valid, A, L2).
- `log.md` — timestamped work log (campaign history, saturation analysis).
- `code/` — search and refinement scripts (`campaign.py`, `campaign3.py`,
  `attractor_probe.py`, `refine_q.py`, `refine_focus.py`, `build_submission.py`,
  `refine_focus.json`).
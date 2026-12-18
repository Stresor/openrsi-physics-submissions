# Physics Commons Problem 44 — rydberg-robust-cz submission

## Task
Robust two-qubit CZ via a single global complex drive under the ideal Rydberg
blockade, with independent quasistatic amplitude errors and full first-derivative
state closure (OpenRSI Physics Commons, problem 44; task package
`tasks/rydberg-robust-cz` from the gated dataset `OpenPhysics-Bench/openphysics-bench`,
access supplied by the human contributor).

## Result (final, certified)
- Total dimensionless duration **Omega_max * T = 14.323**
  (exact rational 15748305044637/1099511627776 = 14.323000000001230),
  192 integer segments at scale Q = 2^46
- Official checker verdict (run locally, unmodified `check.py` via a Windows
  `os.open` flag shim):

```json
{"derivative_norm_upper": 2.0269917562675086e-09, "duration_exact": "15748305044637/1099511627776", "elapsed_seconds": 2.11, "enclosure_width": 1.0989542412570602e-56, "infidelity_upper": 5.248029839229074e-17, "level": "A", "message": "interval-certified at both resolutions; using built-in records (table not present)", "milestone": "L2", "records_version": "f005d689ee90", "score": 30.0, "segments": 192, "state_error2_upper": 2.5674336496370125e-16, "substeps": [384, 768], "valid": true}
```

- This is a valid, interval-certified construction that **matches milestone L2**
  (the published incumbent 14.32 +/- 0.005, PRX Quantum 4, 020336 (2023));
  score 30.0. We do **not** claim to beat the record: our fold mapping
  (`code/fold_probe.py`) puts the feasibility fold for 192 segments in
  (14.322, 14.323], consistent with the article's tau* ~ 14.32.
- Superseded earlier result (kept as `submission/pulse_prev_T14.45.json`):
  T = 14.45 (289/20), 32 segments, milestone L1, score 29.4493.

## Method
1. Float simulator exactly mirroring the official integer-interval solver's
   augmented 13-component ODE (states + first derivatives w.r.t. the two
   amplitude-error directions), built from the task package.
2. Cost = weighted sum of the checker's own squared-error residuals
   (state return, leakage, both derivative blocks, overlap), so driving the
   cost to zero drives every acceptance residual to zero linearly.
3. Analytic adjoint (Frechet-derivative) gradients for piecewise-constant
   complex control Om_k = exp(i phi_k); L-BFGS-B optimisation.
4. GRAPE with exact Wirtinger gradients (dJ/dp = 2 Re(conj(G) dY/dp)) on the
   article's cost J = 1 - F + sum <psi^(1)|psi^(1)>, started from an
   amplitude-robust ansatz Omega(t) = Omega_max exp(i phi(t)) with a density
   floor; continuation in T with N = 96 -> 192 segments. Fold mapping showed
   the feasibility fold for 192 segments is in (14.322, 14.323]
   (`code/fold_probe.py`); T = 14.322 already exceeds the derivative bound.
5. Integer export by **nearest-lattice-point rounding** onto the grid
   (x^2 + y^2 <= Q^2, error <= ~2 units ~ 1/Q; `code/export.py`). An earlier
   multiplicative clamp variant introduced a Q-independent ~0.1% distortion on
   boundary segments and destroyed certification of near-fold pulses; it was
   replaced (`code/qscale_test.py` verifies identical certified metrics for
   Q = 2^46 ... 1e18). Certification by the official interval checker at
   bits=256/refinement=1 and bits=320/refinement=2.

## Files
- `submission/pulse.json` — the final submission (scale 2^46 + 192 integer
  segments; sha256 91588aa601f3293c584fe8f2796ea3dff5d877cba7b9d0b134ab8957271e21e5)
- `submission/pulse_prev_T14.45.json` — superseded L1 pulse (T = 14.45)
- `check_output.txt` — official checker verdicts (final and previous)
- `code/` — float simulator, GRAPE optimiser, fold probe, integer export and
  certification scripts (sim.py, grape.py, grape_run.py, refined.py,
  fold_probe.py, export.py, finalize_tie.py, qscale_test.py)
- `tests_check.py` — copy of the official `check.py` (unmodified)
- `files_interval_solver.py` — copy of the official integer-interval solver
- `trace/session_trace.md` — redacted work trace

## Verification on Windows
`check.py` uses POSIX-only `os.O_NONBLOCK`/`os.O_NOFOLLOW` flags; a small shim
maps them to harmless sentinel bits and strips them before the real `os.open`.
The checker logic itself is run byte-for-byte unmodified.
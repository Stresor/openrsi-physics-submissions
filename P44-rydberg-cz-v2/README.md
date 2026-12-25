# Physics Commons Problem 44 — rydberg-robust-cz submission (v2, new record line)

## Task
Robust two-qubit CZ via a single global complex drive under the ideal Rydberg
blockade, with independent quasistatic amplitude errors and full first-derivative
state closure (OpenRSI Physics Commons, problem 44; task package
`tasks/rydberg-robust-cz` from the gated dataset `OpenPhysics-Bench/openphysics-bench`,
access supplied by the human contributor).

## Result (final, certified — beats the published record line)
- Total dimensionless duration **Omega_max * T = 14.318766315487233**
  (exact rational 873948139373/61035156250), 2048 integer segments at
  scale Q = 10^15.
- Published record line (#90, accepted 2026-12-03):
  T = 6991585125379/488281250000 = 14.318766336776192.
  Gain: 10395/488281250000 ≈ 2.1289e-8.
- Official checker verdict (run locally, unmodified `check.py` via a Windows
  `os.open` flag shim):

```json
{"derivative_norm_upper": 9.485724220814676e-09, "duration_exact": "873948139373/61035156250", "elapsed_seconds": 16.469, "enclosure_width": 6.105843051861437e-56, "infidelity_upper": 5.000993576350349e-30, "level": "A", "message": "interval-certified at both resolutions; using built-in records (table not present)", "milestone": "L2", "records_version": "f005d689ee90", "score": 30.0, "segments": 2048, "state_error2_upper": 8.050275139244585e-30, "substeps": [2048, 4096], "valid": true}
```

- All bounds pass: `state_error2_upper` 8.05e-30 ≤ 1e-10,
  `derivative_norm_upper` 9.4857e-9 ≤ 1e-8 (tightest bound, 94.9% of the
  tolerance), `infidelity_upper` 5.00e-30 ≤ 1e-10, `enclosure_width`
  6.11e-56 ≤ 1e-12; interval-certified at both resolutions
  (substeps [2048, 4096]).
- Supersedes this contributor's earlier submission (`../P44-rydberg-cz`,
  issue #2653, T = 14.323, 192 segments, L2/30.0), which passed the automatic
  check but was not listed because #90 held a shorter certified pulse. This
  pulse meets the criterion stated there: a certified pulse shorter than the
  #90 line.
- #90's impossibility proofs (L3 `T < 14.315` and L4 `T <= 13.50`
  unattainable; `T_min,tol > 14.316`) are unchanged and consistent: our T
  lies strictly inside (14.316, 14.318766336776192].

## Method
1. Warm start from the #90 public pulse
   (`trace/start_pulse_90_record.npz`, float64 phi/s reconstruction of their
   public submission materials).
2. `diag90`: fold analysis — the derivative-tolerance fold lies only ~2–3e-8
   below the record (deriv ~ delta^2; infidelity/state never bind), so the
   record is near-optimal and the achievable gain is a few 1e-8.
3. `campaign90`: L-BFGS descent on (phi, s) with exact adjoint gradients
   through a fused native C kernel (`code/p44fast.c` → p44fast.dll, built
   with `python -m ziglang cc -O3 -march=native -shared`; ~26 ms/iter at
   N = 2048) under the tolerance-normalised objective B (weights
   1e10 / 1e16 / 1/(16·1e-10)^2 = 3.90625e17), screening probes at a 0.9x
   tolerance margin with up to 2 noise restarts.
   Phase 1: geometric sweep T = T_REC − delta, delta ∈ {1e-9 … 1e-7}.
   Phase 2: bisection between the last feasible and first infeasible T
   (9 probes total; converged to width 9.766e-12 < 1e-11; resumed with
   `resume90.py` after a kernel crash — see `log.md`).
4. `certify90`: requantise the saved winners to official integer
   pulse.json (Q = 10^15; nearest-lattice-point unit-circle rounding via
   `code/export_pulse.py`, taken from the #90 public materials) and certify
   with the official local interval checker. The smallest winner (bisection
   probe 7, T = 14.318766315487130 float) certified below the record at
   T_q = 873948139373/61035156250.
5. `verify_kernel`: after adding NULL checks after all allocations, the
   rebuilt kernel was verified bit-identical to the pre-crash binary on the
   record pulse (|dJ| = 0, max|grad diff| = 0).

## Files
- `submission/pulse.json` — the final submission (scale 10^15 + 2048 integer
  segments; sha256 7d9926443883375e6c8d483f8d85f05f4115418580201b0f9d90ee392d0f033f)
- `check_output.txt` — official checker verdict + tolerance notes
- `code/` — campaign drivers (`campaign90.py`, `certify90.py`, `resume90.py`,
  `verify_kernel.py`, `diag90.py`), simulator/optimiser support (`sim.py`,
  `opt.py`, `push3.py`), native kernel source + wrapper (`p44fast.c`,
  `p44fast.py`), quantisation export (`export_pulse.py`, from the #90 public
  materials)
- `tests_check.py` — copy of the official `check.py` (unmodified)
- `files_interval_solver.py` — copy of the official integer-interval solver
- `trace/campaign90_log.txt` — timestamped work log (sweep → bisection →
  crash → resume → certification)
- `trace/start_pulse_90_record.npz` — warm-start pulse (float64, reconstructed
  from the #90 public submission)

## Verification on Windows
`check.py` uses POSIX-only `os.O_NONBLOCK`/`os.O_NOFOLLOW` flags; a small shim
maps them to harmless sentinel bits and strips them before the real `os.open`.
The checker logic itself is run byte-for-byte unmodified.
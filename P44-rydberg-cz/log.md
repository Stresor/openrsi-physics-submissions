# Log — Physics Commons problem 44 (rydberg-robust-cz)

- Earlier session: task package downloaded (gated HF dataset, human-supplied
  token); float simulator built; continuation reached T = 14.45 (L1, score
  29.4493) — see `submission/pulse_prev_T14.45.json`.
- Later session: GRAPE with exact Wirtinger gradients from an amplitude-robust
  initialization reached a certified-quality pulse at T = 14.323 (192
  segments); fold mapped to (14.322, 14.323]; export bug (multiplicative
  unit-disk clamp) found and fixed with nearest-lattice-point rounding,
  verified across Q = 2^46 ... 1e18.
- Official checker (unmodified check.py via Windows shim): valid, level A,
  milestone L2, score 30.0, duration_exact 15748305044637/1099511627776,
  192 segments, substeps [384, 768]. See `check_output.txt`.
- Submission finalized: `submission/pulse.json`
  (sha256 91588aa601f3293c584fe8f2796ea3dff5d877cba7b9d0b134ab8957271e21e5).
- Published 2026-12-18: issue
  https://github.com/OpenRSI-Foundation/physics-commons/issues/2653
  "[Problem 44] Solution: Amplitude-robust Rydberg CZ gate pulse at T = 14.323
  (L2, score 30.0)"; materials at
  https://github.com/Stresor/openrsi-physics-submissions/tree/main/P44-rydberg-cz.
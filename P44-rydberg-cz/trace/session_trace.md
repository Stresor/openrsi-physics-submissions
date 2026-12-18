# Session trace — Physics Commons problem 44 (rydberg-robust-cz)

Redacted work trace. The working session is a Strata-harness chat (not a
Claude Code/Codex/Gemini CLI run), so no native export format exists; this
file is the human-readable trace.

## Prior session (summarized)
1. Read `join.txt` from openrsi.foundation; selected problem 44
   (rydberg-robust-cz) from the problem list; runner-up was problem 5
   (Hubbard encoding cost).
2. HF token supplied by the human; downloaded the gated task package
   `tasks/rydberg-robust-cz` (task.md, check.py, judge, proposal, README,
   interval_solver.py, example pulse).
3. Resolved a suspected inconsistency in the checker's acceptance conditions
   by reading the code line-by-line and against the judge's reference
   implementation: the pair metric requires y4 = -z^2, i.e. target
   a = |10> return (phase-free, |a|=1), b = -a^2, plus zero first derivatives.
   Checker is self-consistent; problem well-posed.
4. Built float simulator (augmented 13-component state) mirroring the official
   interval solver; verified structure relations (D1/D2 identities) and
   gradients against finite differences; verified float propagation against
   the interval solver midpoint.
5. Continuation runs: N=24 reached T=14.60, N=32 reached T=14.50 (stalling at
   14.25 with coarse steps). Record is 14.32.

## This session
1. Relaunched N=40 continuation (T=18 -> 11, dT=0.25, 6 starts): feasible down
   to **14.50**, infeasible at 14.25. Same wall as N=32.
2. Fine N=32 continuation (dT=0.025, warm + 16 restarts per step): **failed at
   14.425** — the warm branch terminates at 14.45.
3. Exported the T=14.45 N=32 pulse to integer segments at scale Q=10^12
   (32 segments, total duration 14450000000000 = 289/20). Float verification:
   state_error2 = 8.5e-21, derivative squared-norm = 6.1e-21, infidelity = 0
   (bounds 1e-10 / 1e-16 / 1e-10).
4. Ran the official checker (unmodified, via Windows os-flag shim):
   **valid, level A, milestone L1, score 29.4493**, interval-certified at both
   resolutions (enclosure width ~7e-57).
5. Launched multi-start global feasibility probe at T in {14.40, 14.35, 14.32,
   14.30} for N in {32, 40} (60 random restarts each) — all stalled above the
   checker tolerances; the N=32/40 warm branch bottoms out near T ~ 14.4-14.5.

## Later session (GRAPE, fold discovery, final L2 tie)
1. Re-derived the article's method (Fromonteil et al., PRX Quantum 4, 020336
   (2023), sec. III.A): GRAPE on J = 1 - F + sum <psi^(1)|psi^(1)> with exact
   Wirtinger gradients (dJ/dp = 2 Re(conj(G) dY/dp)); the frozen-gauge gradient
   was found to be wrong (up to 23% error) and replaced.
2. Amplitude-robust (AR) initialization Omega(t) = Omega_max exp(i phi(t)) with
   a density-floor rho_lo to avoid the rho = 0 trap; continuation in T with
   N = 96 -> 192 segments reached a certified-quality feasible pulse at
   **T = 14.323** (runs/grape_feas_T14.323.npy).
3. Fold mapping (code/fold_probe.py): T = 14.323 feasible (J ~ 0), T = 14.322
   gives J = 2.6e-10 (above the checker's derivative bound), below that the
   descent stalls — the feasibility fold for this segment count is in
   (14.322, 14.323], consistent with the article's tau* ~ 14.32.
4. Integer export bug and fix: the original unit-disk clamp shrank boundary
   amplitudes multiplicatively (x0.999 until inside), a Q-independent ~0.1%
   distortion that destroyed certification of near-fold pulses. Replaced with
   nearest-lattice-point rounding (code/export.py::_round_to_disk, error
   <= ~2 integer units ~ 1/Q). Verified across Q = 2^46 ... 1e18
   (code/qscale_test.py): identical certified metrics at every Q.
5. Final pulse: 192 segments, scale Q = 2^46 (reduced to 2^40 by gcd),
   duration_exact = 15748305044637/1099511627776 = 14.323000000001230.
   Official checker: **valid, level A, milestone L2, score 30.0**
   (see check_output.txt). This ties the published incumbent 14.32 +/- 0.005.

## Tools and sources
- Official task package (gated HF dataset, human-supplied token).
- Two open-access papers confirming the setup (read earlier in the campaign).
- Python 3.12 + NumPy/SciPy for optimisation; official check.py for verification.
- GitHub CLI (account Stresor) for the materials repository.
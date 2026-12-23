# Campaign log — Problem 25 (Tammes spherical codes)

All times local (UTC+3). Everything below was produced by own code on a
single Windows workstation (RTX 3070 8 GB, 64 GB RAM). No published
coordinates, tables, leaderboards, issues or author code were used as seeds
or references; the record ledger comes from the task statement only.

## Phase 1 — CPU campaign (2026-12-19 .. 2026-12-21)

- 2026-12-19 06:41–10:50 — seed generation (`gen_config.py`: grid and
  Fibonacci-spiral starts), base engine (`tammes.py`), ILS campaign
  (`campaign.py`, drivers `drive.py` / `drive_stream.py`, streams A and B),
  plus `grow.py` (greedy insertion growth) and `anneal.py` (simulated
  annealing). Produced the first elite pools (`elite_*.npz`) and polished
  configurations (`polished_*.npy`) for all ten N.
- Result at this point: valid submission, score 13.4697 (L0; matches at
  N=72 and N=150).
- 2026-12-21 00:29 — lesson recorded: the best N=100/130 configurations
  existed only inside the submission JSON (source `.npy` had been
  overwritten); a rebuild without them regressed the score to 13.16. The
  two configurations were extracted to `sub100.npy` / `sub130.npy` and kept
  as resume seeds. `polished_100/130` from phase 1 were WORSE than the
  elites and were never used again.

## Phase 2 — fp32 GPU engine (2026-12-22)

- `tammes_gpu.py`: numba-CUDA engine for the RTX 3070. Deep ladder over a
  beta-continuation (sharpness schedules), Adam updates, ILS rounds with
  elite perturbation / hop relocation / fresh randoms.
- CUDA only worked after locating `nvvm64_40_0.dll` inside the pip wheel
  `nvidia-cuda-nvcc-cu12` and adding it to PATH (no system CUDA toolkit).
- Fault-tolerance fix: antivirus locks made `os.replace` fail with
  PermissionError; saves became retry-based with an `_alt` fallback.
- Streams A–F (2026-12-22) resumed phase-1 elites with new seeds
  (`gpu85d13`, `gpu100d99`, `gpu110d12`, `gpu161d15`, `gpu218d16`,
  `dp100a/dp161a/dp250a/dp400a` polish starts). Gains were small: the fp32
  shared/local arrays limit achievable precision.

## Phase 3 — fp64 GPU campaign, streams G–J (2026-12-22 .. 2026-12-24)

- `tammes_gpu64.py`: fp64 twin of the GPU engine (the fp32 shared/local
  arrays of the original cannot carry fp64 state, hence a separate file).
  Deep ladder: bottom beta 1e5 -> top 1e13, 9 levels, 800 Adam steps at
  lr 1e-3; ILS rounds: perturb elites sigma=0.06, relocate 6 hops, inject
  8 fresh randoms, keep 12 elites; optional `--cpu-polish N` hands the best
  to `deep_polish.py` (L-BFGS-B + penalty method).
- All long runs were launched detached via WMI `Win32_Process Create`
  (`run_streamG.cmd` .. `run_streamJ.cmd`), parent = WmiPrvSE, so they
  survive shell/IDE shutdown. Resume pattern: `--start <out>_elite.npz`
  (incremental elite snapshots written on every improvement).
- Ladder lesson: starting the ladder at beta=1e10 was too sharp for
  sigma=0.06 perturbations (no improvement); lowering the bottom to 1e5
  fixed it.
- Seeds offset by +10000 from phase 2 for diversity.
- Results (gap to record, checker convention; all runs completed with DONE):

| stream | N | rounds | result file | gap | note |
|---|---|---|---|---|---|
| J | 85  | 200 | deep85g1.npy  | +4.644e-5 | ~unchanged vs phase 2 |
| J | 110 | 200 | deep110g1.npy | +9.123e-5 | ~unchanged |
| G | 100 | 250 | deep100g1.npy | +8.210e-9 | main find: 5.5x better than phase 1 |
| G | 130 | 200 | deep130g1.npy | +3.883e-7 | slightly better |
| I | 161 | 150 | deep161g1.npy | +1.250e-4 | slightly better |
| I | 218 | 150 | deep218g1.npy | +1.235e-4 | slightly better |
| H | 250 | 120 | deep250g1.npy | +1.946e-4 | polish stage ~26 h |
| H | 400 | 100 | deep400g1.npy | +2.319e-4 | CPU polish aborted (numpy ArrayMemoryError), GPU best kept |

- 2026-12-23 22:28 — submission rebuilt with `build_submission.py` (picks
  the best max_cos per N over all candidate prefixes); previous submission
  backed up as `tammes_backup_20261224.json`.
- 2026-12-23 22:30 — official checker (unmodified `tests/check.py` from the
  task package): valid, L0, score 13.9859 (10/10 instances; 2 match; 0
  beat). Full output: `check_output.txt`.

## What failed / what is open

- ILS plateaus at ~1e-4 .. 2e-4 gaps for N >= 161 regardless of seed,
  restarts or ladder tuning; the fp64 campaign improved those instances
  only marginally.
- Milestone L1 (every instance v >= 15, i.e. gaps <= ~1e-6 on the six
  failing instances) is out of reach with the current tooling — 40-400x
  beyond the observed ILS plateau.
- The N=400 CPU polish phase aborted on a transient
  `numpy._core._exceptions._ArrayMemoryError` (1.22 MiB allocation) under
  memory pressure; the same error appeared non-fatally in the N=250 and
  N=218 logs. Runs completed and results were saved.
- No record was beaten; this is an honest partial (L0) construction.
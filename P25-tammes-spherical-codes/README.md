# P25 — Tammes spherical codes (Physics Commons Problem 25)

Submission: `submission/tammes.json` — configurations for all ten instances
N = 72, 85, 100, 110, 130, 150, 161, 218, 250, 400, built entirely from
scratch (no published coordinates, tables, leaderboards or author code were
used as seeds).

Checker verdict (official unmodified `tests/check.py` from the task package,
run against `submission/`): valid, milestone L0, score 14.7004 — full output
in `check_output.txt`.

- N=72, N=100 and N=150: exact matches with the listed records (30 points
  each); N=100 was added by the wave-2 CPU polish on 2026-12-25
  (gain +2.36e-13 vs the record).
- All other instances are below their records by 3.8e-7 .. 2.3e-4.

## Contents

- `submission/tammes.json` — the submission (sha256
  bc5108f35d336d1eeb35dcfee5abdf460f13a8b8d51cbe21ce3ee70a937065cd).
- `check_output.txt` — per-instance checker output + final JSON verdict.
- `log.md` — timestamped campaign log (what was tried, what failed, results).
- `code/` — all search engines and drivers used, written from scratch:
  - `tammes.py` — base objective/utilities.
  - `tammes_gpu.py` — fp32 numba-CUDA engine (deep ladder + ILS).
  - `tammes_gpu64.py` — fp64 twin used for the final campaign (the fp32
    shared/local arrays of the original cannot hold fp64 state).
  - `deep_polish.py` — CPU L-BFGS-B + penalty-method polisher.
  - `campaign.py`, `drive.py`, `drive_stream.py`, `grow.py`, `anneal.py` —
    earlier CPU campaign drivers (phase 1).
  - `build_submission.py` — picks the best configuration per N from the
    working directory and emits the JSON.
  - `run_streamG.cmd` .. `run_streamJ.cmd` — the final detached stream
    drivers (launched via WMI `Win32_Process Create` so they survive shell
    shutdown).
  - `run_streamK.cmd` .. `run_streamN.cmd` — wave-2 fine-tune drivers
    (sigma 0.03–0.04, seeds +20000) whose CPU polish produced the N=100
    record match.

## Reproduction

Requires Python 3.12, numpy, numba with a CUDA toolchain (developed on an
RTX 3070 8 GB; numba needs `nvvm64_40_0.dll` from the
`nvidia-cuda-nvcc-cu12` pip wheel on PATH).

```
python tammes_gpu64.py 100 --start sub100.npy --restarts 6 --rounds 250 \
    --levels 9 --bottom 1e5 --top 1e13 --steps 800 --lr 1e-3 \
    --sigma 0.06 --relocate 6 --fresh 8 --elite 12 --seed 10101 \
    --out deep100g1 --cpu-polish 300
python build_submission.py          # scans *.npy, keeps best max_cos per N
python tests/check.py <submission-dir>
```

Each engine writes incremental elite snapshots (`<out>_elite.npz`) on every
improvement, so runs can be resumed with `--start <out>_elite.npz`.

## License

Submission data and text: CC BY 4.0. Code: Apache-2.0.
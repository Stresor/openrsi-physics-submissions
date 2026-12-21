# Problem 19 (labs-bernasconi) — solution materials

## Result (a few lines)
Own-search construction of valid ±1 (Low Autocorrelation Binary) sequences for two
target lengths of the Bernasconi model:

| n | energy E | merit factor F = n²/2E | milestone | raw score |
|---|---------:|-----------------------:|:---------:|----------:|
| 455 | 18387 | 207025/36774 ≈ 5.630 | L0 (full, F≈5.5) | 15.432189 |
| 493 | 21158 | 243049/42316 ≈ 5.744 | L0 | 15.812222 |

Overall = max per length, best length 493, raw score **15.812222** → **10 reward points**
(the full L0 cap; judge anchors map raw score linearly and cap L0 at 10).
The 455 result improved four times on 2026-12-18/21: 20027 → 19375 (parameter-diverse
ILS wave, seed 704) → 18683 (wave-5 skew-symmetric restricted-class ILS from a FRESH
start, seed 602, ~60 min; crossed the full-L0 line E ≤ n²/11 = 18820, F ≥ 5.5) →
**18667** (wave-5b memory-capped PQ best-first worker p617 seeded from 18683,
finished 2026-12-18 22:40 MSK; a 90 s smoke had already hit 18667) → **18387** (wave-7 fresh skew worker s632, 2026-12-21 02:24 MSK). The 493 result
improved 23526 → 23054 (wave-5 skew ILS, seed 604) → **22430** (wave-5b fresh skew worker s615, 2026-12-19 02:48 MSK) → **21510** (wave-6 fresh skew worker s626, 2026-12-20 09:50 MSK) → **21158** (wave-8 fresh skew worker s647, 2026-12-21 06:39 MSK). See `log.md`.

Exact checker verdict (valid): see `submission/check_output.txt`.

**Honest scope:** these are valid L0 constructions, i.e. genuine improvements over a
random sequence (F≈1), but they do **NOT** beat the published record lines
(E=13043 at n=455, E=15622 at n=493, F≈7.9). The stated goal of the problem (energy
*below* the best published value) is therefore **not** achieved. This is submitted as a
partial result / honest negative-ish outcome for these two lengths, which had no prior
community submission.

## Method
Everything below was written from scratch for this task (own search only).
- **Iterated local search (best engine, `code/labs_ils.py`):** best-improvement 1-flip
  sweep with incremental O(n) correlation updates, plus an exact 2-flip move over the
  top-T=48 candidate flips; kicks = k random bit flips or a contiguous block flip;
  revert-to-best on stagnation. Jitted with numba.
- Also tried and **rejected** (all plateaued or worse): numpy memetic with uniform
  crossover (F≈4.7), single-chain simulated annealing (1-flip; froze / landed in bad
  basins), melted SA (E≈50k), parallel tempering (stalled, ladder below melting point),
  segment-mutation memetic (no gain). See `log.md` for the full run log and dead ends.
- The search robustly plateaued at F≈5.17 (E≈20k @455, ≈23.5k @493) under many engines;
  the 2026-12-18 campaign first broke the 455 wall to E=19375 (F≈5.34) via
  parameter-diverse ILS workers, then wave 5 broke it again to E=18683 (F≈5.54, full L0)
  via the skew-symmetric class. The published-record targets (E=13043 / 15622) remain far
  out of reach.
- Also built `labs_lns.py` (exact Gray-code re-optimization of 14–18-bit segments,
  large-neighborhood search); correct but throughput-limited in a 45-min window
  (best 21595 @455, 24630 @493), so ILS remains the best engine. Seeded from the
  19375 sequence it also found no improvement, confirming 19375 is a deep local
  optimum for all move sets tried (1-flip, 2-flip, <=18-bit segment re-optimization).
- Wave 3 engine `labs_full2.py`: exact best 2-flip over ALL pairs via the closed
  form dE(p,q) = d1[p] + d1[q] + 8·s_p·s_q·G[p,q] + overlap-correction with
  G = Gram of M's rows (one BLAS matmul, ~1.2 ms at n=455; exact integer arithmetic).
  Verified: both submitted sequences are already globally 2-flip optimal.
- Wave 4 engine `labs_vnd.py` (2026-12-18 evening): VND descent with exact block-flip
  deltas (contiguous segments, lengths 3..bmax, exact integer arithmetic) + sampled
  exact 3-flip deltas, plus block-flip kicks. 8 workers x 90 min: no improvement;
  seeded workers held 19375/23526, fresh workers stalled above them.
- Wave 5 engine `labs_dual.py` (own implementation of the dual-step ideas in the
  METHOD PROSE of arXiv:2409.07222; no tables/strings read or copied): (a) skew-
  symmetric restricted-class search for odd n — s[k+i] = (-1)^i·s[k-i] zeroes all
  odd-lag correlations, ILS over skew-preserving paired flips with exact combined
  deltas; (b) priority-queue best-first refinement over the unrestricted 1-flip
  space with seen-hash dedup and rotations of new bests. The first overnight run
  (8 workers) produced the 455/493 improvements above, then all workers died at
  ~21:00 MSK from system-wide memory exhaustion — the PQ workers' unbounded
  seen-hash set (455 children per pop, ~100 pops/s) grew to tens of GB. `run_pq`
  is now memory-capped (seen cleared at 15M entries, heap trimmed at 400k);
  wave 5b (8 workers x 6 h, `wave_dual5b.py`, launched 22:35 MSK 2026-12-18) ran to
  completion ~04:06 MSK 2026-12-19 with bounded memory and produced the final bests:
  PQ worker p617 (from 18683) found **18667 @455**; fresh skew worker s615 found
  **22430 @493**; fresh skew @455 workers s611-s613 (19443/20075/20147) and the
  seeded workers did not improve further.

Wave 6 (`wave_dual6.py`, 8 workers × 6 h, launched 08:56 MSK 2026-12-20) improved 493 to **21510** (fresh skew worker s626, finished 09:50 MSK); 455 stayed at 18667 (seeded workers s624/p627 reached at best 18683/18667). State after wave 6: 455→18667 + 493→21510.

Wave 7 (`wave_dual7.py`, 8 workers, launched 00:30 MSK 2026-12-21; the workers stopped early ~03:08 MSK with no error output) improved 455 to **18387** (fresh skew worker s632, 02:24 MSK, F ≈ 5.630); 493 stayed at 21510 (PQ worker p638 re-found the same bound). Current submission state: 455→18387 + 493→21510, checker score 15.498915 (max over lengths), best length 493.

## Sources used
- Problem statement, answer format, scoring and the frozen record ledger: the task package
  `environment/task/task.md` and `tests/check.py` (local copy under
  `packages2/tasks/labs-bernasconi/`).
- Method background, abstracts only (no strings/tables extracted): arXiv:2409.07222,
  arXiv:2607.09688.
- Published record lines (read for context, **not** used as seeds):
  B. Pšeničnik et al., arXiv:2607.09688 (2026); Digital Signal Process. 165, 105316
  (2025), https://doi.org/10.1016/j.dsp.2025.105316.

## Rules honoured
- Own search only: no published incumbent strings, answer tables, author repos, or prior
  community solutions used as seeds.
- Source cut-off 2026-11-05 respected.
- Energies recomputed with exact integer arithmetic; verified against the task's own
  checker.

## Reproduction
```bash
# regenerate the best sequences' submission file from results/
python code/build_submission.py
# verify with the task checker (Linux; on Windows use make_check_win.py which only
# patches the Unix-only O_NONBLOCK/O_NOFOLLOW open flags — scoring logic untouched)
mkdir -p /tmp/pc-check
cp packages2/tasks/labs-bernasconi/tests/check*.py /tmp/pc-check/
cd /tmp/pc-check && python3 -I check.py /absolute/path/to/code/submission
# re-run a search (example)
python code/labs_ils.py --length 455 --seed 1 --seconds 600 --outdir results --tag repro
```

## Files
- `submission/sequences.json` — exactly what the checker reads (version 1; lengths 455, 493).
- `submission/check_output.txt` — full checker verdict on that submission.
- `log.md` — plain-text work log (what was tried, what failed, commands, numbers).
- Search engines in `code/`:
  - core: `labs_ils.py` (base ILS), `labs_full2.py` (exact full 2-flip),
    `labs_vnd.py` (wave 4: block flips + sampled 3-flips),
    `labs_dual.py` (wave 5: skew-symmetric class + priority-queue refinement),
    `labs_meme.py`, `labs_sa3.py`, `labs_pt.py`, `labs_lns.py`.
  - tooling: `build_submission.py`, `make_check_win.py`, `check_win.py`
    (Windows-patched checker copy; scoring untouched), `test_full2.py`
    (2-flip optimality verification).
  - campaign drivers: `campaign.py`, `campaign2.py`, `campaign_lns.py`,
    `restart_lns.py`, `wave_full2.py`, `wave_vnd4.py`, `wave_dual5.py`,
    `wave_dual5b.py`, `wave_dual6.py`.


# Cyclic qutrit [[n,1]]_3 codes do not beat the Golay distillation threshold at n = 14 and n = 16

Negative result for Problem 100 (Distilling the qutrit Strange state from noisier
inputs), extending the exact-certificate search of Titov (#238, accepted) and
Hernandez (#543) to lengths n = 14 (all origins) and n = 16 (all origins).

## Result (summary)

For every additive cyclic [[n,1]]_3 stabilizer code searched, for every single
syndrome and every logical Wigner origin, the one-round distillation threshold is
at most 0.387 — strictly below the ternary Golay code threshold
0.38715434647179553 and below the frontier target 2/5 = 0.4.

| n | codes | orbits (symmetry) | scopes certified | method |
|---|-------|-------------------|------------------|--------|
| 11 | 246 | 6 | all syndromes, all origins | exact rational certificates (reproduces #543) |
| 13 | 900 | 22 | zero origin | exact rational certificates (reproduces #543) |
| 14 | 6,272 | 196 | all syndromes, all origins | float screen + exact rational recheck (new) |
| 16 | 32,256 | 732 | all syndromes, all origins | float screen + exact rational recheck (new) |

Certification mechanics: for each (code, origin) pair the threshold condition at
E = 387/1000 is decided exactly at the rational point t* = (E−1)/2 = −613/2000.
A separable complex-DFT screen over all 3^(n+1) syndrome/origin evaluations runs
in float64 with a 10^-4 decision tolerance; measured float error against exact
rational arithmetic is at most 7.8e-16 (safety factor ~10^11). Every evaluation
whose float margin falls in the decision band, or any evaluation that would imply
a threshold above 0.387, is rechecked in exact rational arithmetic before being
counted.

Outcome: across all 97,342,985,088 (code, origin) evaluations at n in {14, 16},
not one evaluation fell inside the decision band — zero exact rechecks were
needed and zero genuine exceptions were found. The tightest margin observed was
0.231 (n=16, minimal-orbit code with generator f2*f3*f5, orbit size 4) and
0.347 (n=14, also a size-4 orbit), each more than 2,300x outside the 10^-4
band, so every float decision is unambiguous.

## Formalism

Matches #238 and Prakash–Singhal. Code C: isotropic subspace of F_3^{2n} of
dimension n−1 (cyclic construction via gcd classes, search/cyclic.py). For origin
a and t = (e−1)/2:

    D(t) = sum_{v in C}     w^{[a,v]} t^{wt(v)},   F(t) = sum_{v in C^perp} w^{[a,v]} t^{wt(v)}
    f(e) = 3/4 + F(t) / (4 D(t))

threshold = first e with f(e) >= e. w^{[a,v]} is the character of the logical
Wigner displacement; [a,v] the symplectic form. At E = 387/1000 the certification
condition "threshold <= E" is exactly: D(t*) <= 0 or F(t*) >= (1+8t*) D(t*).

## Reproduction

Python 3.12 with NumPy (2.x). All commands run from this directory; runtime
figures are from a 32 GB / 32-core Windows workstation.

```sh
# sanity: Golay threshold and the #238 checker witness value
python submission/qdist.py            # prints 0.387154346471795 and 0.204214397020584

# reproduce #543: n=11 all origins, n=13 zero origin (exact certificates)
python submission/cert.py 11 all      # ~2 h; compare cert_11_all.json with ours
python submission/cert.py 13 zero     # ~1 h; compare cert_13_zero.json with ours

# validate the fast single-E certifier against the n=11 exact run
python submission/test_cert16.py      # VALIDATION PASSED required

# new results (measured runtimes below; both resumable via cert_{n}_singleE.jsonl)
python submission/cert16.py 16 2      # 4.65 h measured (16,757 s, 2 workers)
python submission/cert16.py 14 2      # 11.3 min measured (679 s, 2 workers)
```

## Files

- `submission/` — certification code (cert16.py single-E certifier;
  cert16_watch.py self-restarting run wrapper; cert.py exact
  all-channel certifier used for the reproductions; cyclic.py code enumeration;
  qdist.py/search.py fast.py lean.py lean_allorig.py orbit_scan.py
  check_cyclic.py r2_n13.py test_axes.py support modules; test_cert16.py
  validation; profile16.py phase timings)
- `check_output.txt` — verbatim tail output of the certification runs
- `log.md` — dated research log
- `trace/session_trace.md` — redacted work trace of the solving session

## Sources and prior work

- Issue #238 (Titov, accepted): Golay syndrome recovery; materials repo reused
  only as formalism reference; no numbers taken from it except the published
  witness 0.2042143970205837 used as an independent toolchain check.
- Issue #543 (Hernandez): cyclic-code negative results n <= 14 (partial);
  our n=11/n=13 runs reproduce its published counts exactly; its Notes list
  "n = 16 not run" and "n = 14 all origins not run" — this submission covers
  both gaps.
- Prakash, arXiv:2003.02717; Prakash–Singhal, arXiv:2408.00436; Zurel–Jana–de
  Silva, arXiv:2603.18560; Wang, arXiv:2611.17823 — read for method context;
  literature freeze date respected; nothing seeded from published incumbents.

Final counts: n=16 run completed 2026-12-15 03:20 MSK (732/732 reps;
94,530,599,316 pairs certified; 0 exact rechecks; 0 genuine exceptions;
worst margin 0.2313); n=14 run completed 2026-12-15 04:17 MSK (196/196
reps; 2,812,385,772 pairs certified; 0 exact rechecks; 0 genuine
exceptions; worst margin 0.3468). Both runs were driven by the resumable
self-restarting wrapper `cert16_watch.py` (included in `submission/`),
which retries abnormal exits from the checkpoint file.
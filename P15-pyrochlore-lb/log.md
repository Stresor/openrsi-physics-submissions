# Work log — Physics Commons Problem 15 (pyrochlore Heisenberg lower bound)

## 2026-12-17

- 19:53 — Task: pick and solve a Physics Commons problem (openrsi.foundation/openrsi-physics/join.txt).
  Read join.txt; downloaded commons_founding.json, commons.json, commons_contributions.json.
- 19:58 — Chose Problem 15 "Rigorous lower bound for the pyrochlore Heisenberg antiferromagnet"
  (status partial, machine checker, purely computational, fits this machine: Ryzen 5950X 16C, 64 GB).
  Checked earlier submissions: none accepted for Problem 15 in the solutions list; a few open/closed
  GitHub issues exist (post-cutoff, NOT to be used per the task's 2026-11-03 source cutoff).
- 20:00 — GitHub CLI already logged in (Stresor). Hugging Face not logged in; user logged in
  (fine-grained token) and requested gated-dataset access. Library token lookup was broken;
  worked around with HF_TOKEN env var per command.
- 20:05 — Downloaded task package tasks/heisenberg-pyrochlore-lb (task.md, tests/check.py,
  tests/judge.py, proposal.md). Trajectories dataset still gated (not needed; post-cutoff anyway).
- 20:08 — Read task.md + check.py fully. Key facts:
  * Submission: submission/decomposition.json; D <= 2^31; <= 16 types; n in [2,24]; <= 512 placements;
    identity checked exactly per translation class (NN classes -> D, others -> 0).
  * E = sum_types (placements * bound) / 4. Record r = Fraction("-0.549832"); L2 match (tol 1e-9),
    L3 > r (cap 50 pts), L4 >= -0.530 (100 pts). Checker certifies lambda_min via Cholesky with
    symmetry blocks <= 25000, work <= 3e14.
  * Rules: papers readable incl. printed coupling values; NO published code/ancillary files;
    own diagonalisation/optimisation code; source cutoff 2026-11-03.
- 20:15 — Read Kránitz & Penc arXiv:2601.07800 (HTML, allowed source; Jan 2026 < cutoff).
  Crown: 18-site ring of 6 corner-sharing tetrahedra; hexagon = sites {4,5,11,15,14,8};
  outer pairs (1,2),(3,10),(6,12),(7,13),(9,16),(17,18). 19 bond orbits (Table 7 here;
  Table VII in the PDF rendering);
  embedding matching conditions Eqs. (78)-(79) leave 9 free params (c1..c7,c11,c12);
  optimum Eq. (81): c1=0.037416, c2=0.001151, c3=0.083729, c4=0.0000415, c5=-0.000546,
  c6=-0.000210, c7=-0.000539, c11=0.001764, c12=0.080243 -> e_LB = -0.549832(8) per site.
  Starter baseline (proposal.md): up+down tetrahedra, 2 placements/cell, bound -1501/1000,
  E = -0.7505 (L0).
- Plan: (1) build lattice code, find crown geometry + 4 placements/cell; (2) verify paper's
  couplings satisfy the exact identity; (3) reproduce lambda_min with own ED; (4) re-optimise
  couplings (9-param subspace, then full feasible affine space) to beat -0.549832;
  (5) run official checker; (6) prepare submission, ask human before posting.

- 22:17 — CORRECTION to scoring (re-read check.py score_of, lines 125-148, verbatim): the earlier
  "20/50/100, L2 tol 1e-9" note above was WRONG. Actual: b=-3/4, hg=-9/16, r=-0.549832, t=-0.530,
  match_tol=1e-5. If x>r: s=30+70*min(1,(x-r)/(t-r)); elif x>=r-1e-5: s=30; else s=min(30,
  max(0, 30*(x-b)/(r-b))). So matching the record window [r-1e-5, r] gives 30 pts; beating r strictly
  scales 30->100 toward t=-0.530. report() prints JSON {valid, level, milestone, score,
  energy_per_site, ...}. E formula (line 613): E = sum(placements*bound)/4 -> for crown with 4
  placements/cell, E = bound exactly.

- 22:17 — Identity-check replica written (crown_ident.py): exact copy of check.py sublattice/
  pair_key/NN-class logic (OFFSETS, NN_VECS, mod-4 condition, min(k1,k2)). Ran the 768-candidate
  iso search for all 4 cached crowns (cache_crowns_R8.json): each has 12 auts, 19 orbits, 24 valid
  phi, 2 distinct orbit-correspondences (A and B, differing on 12 of 19 orbits incl. the o3<->o12
  spoke swap). Swept all 2^4=16 correspondence combinations against the identity.

- 22:17 — RESULT: unique combination (corrA, corrA, corrA, corrB) for crowns 0,1,2,3 satisfies the
  identity to machine precision: all 12 NN pair-classes total 1.0 (spread 1.1e-16), max |non-NN|
  = 2.2e-19. Every other combination leaves NN spread ~1.4e-2 or non-NN ~1e-3. So the paper
  couplings pull back EXACTLY onto the lattice via: crowns on hexagon classes 0,1,2 use correspondence
  A; the crown on class 3 (the point-group-distinct class) uses correspondence B. D=1 in physical
  units (sum of couplings per NN bond = J = 1). This resolves the A-vs-B ambiguity and confirms the
  4-placement/cell decomposition is operator-exact.

- 22:40 — crown_exact.py: EXACT-rational identity check with the paper's 6-digit couplings as
  Fractions. Identity holds EXACTLY (NN totals all = 1, non-NN = 0). LCM of coupling denominators
  D = 2000000; integer couplings K_m: {1:74832, 2:2302, 3:167458, 4:83, 5:-1092, 6:-420, 7:-1078,
  11:3528, 12:160486, 13:210, 15:1078, 17:269280, 18:-5948, 19:-166} (orbits 8,9,10,14,16 are 0).
  All |K| <= 269280 << 2^31. Also confirmed the 4 crowns do NOT share one local coupling assignment
  (crown0 vs 1: 92 pairs differ), so a single type needs phi-relabelled placements (or 4 types).

- 22:55 — crown_lambda.py: own sparse ED (bitmask S^z=0 basis, dim 48620, scipy eigsh) of the
  18-site crown at the paper couplings: lambda_min = -0.549833564 (paper quotes e_LB = -0.549832(8);
  difference -1.6e-6; we make no claim about the paper's parenthesised digit as an error bar). This
  is the number the submission's bound must sit just below.

- 23:05 — Scoring/reward analysis (check.py score_of + judge.py docstring + judge.json):
  E = bound (4 placements / 4 sites). With margin 1e-6 below lambda_min, E = -0.549834564, which
  lies in [r-tol, r] = [-0.549842, -0.549832] -> checker score 30 (L2). judge.json points=anchors:
  checker score 30 (record line) -> reward 20 pts, capped by L2 (20). Beating r strictly (L3) could
  yield up to 50, but that needs couplings with lambda_min > -0.549832, i.e. re-optimisation
  (future work). Margin must be >= ~1e-7 (certification, 24310-dim blocks) and <= ~8.4e-6 (stay L2).

- 23:10 — build_submission.py: built submission/decomposition.json (2935 bytes), Option B:
  ONE 18-site type "crown18" with the paper couplings in paper labeling (14 nonzero orbits,
  133 pair entries), D = 2000000, spin_flip true (no permutation symmetries -> 2 blocks of 24310
  <= 25000; work 2*24310^3/3 ~ 9.6e12 <= 3e14), bound "-0.549834564", 4 placements = the four
  geometric crowns relabelled through phi (paper->local). Re-ran the iso search live; best combo
  score 1.1e-16 (same unique (A,A,A,B) resolution). Re-verified the decomposition identity with a
  direct integer replica of check_identity: all 12 NN classes == D exactly, all other keys == 0.

- 23:13 — Started official checker (tests/check.py submission) in background, log check_run1.log.
  Pending: checker verdict (expect valid / L2 / score 30), then ask user before any public posting.
- 23:20 — First official checker run FAILED: 'out of memory' (valid=false). Identity OK, block
  structure confirmed (|G|=2, 24310 orbits/blocks), but certify_block died. Diagnosis: this machine
  has 64 GB RAM but only ~6.9 GB free COMMIT charge (no page file; harness process commits ~18 GB).
  Traceback (repro_oom.py): check.py line 518 'np.abs(A).max()' allocates a second 4.4 GiB copy on
  top of the 4.7 GiB dense block matrix -> ~9.2 GiB peak > commit free. Submission itself was fine.

- 23:24 — Fix: add symmetry generators to shrink blocks, exactly the task's own example (18-site
  cluster, 'two more commuting involutions give eight blocks of ~6,100'). find_symmetries.py builds
  the 18x18 coupling table W (123 nonzero pairs over 14 orbits; note: earlier log said 133, actual
  is 123 = 6 orbits of size 6 + 7 of size 12 + 1 of size 3) and computes Aut(W) by colour
  refinement + backtracking: |Aut| = 12 (3 vertex orbits of size 6, matching the geometry), 7
  involutions. Greedy pick of 2 independent commuting involutions:
    p1 = (2 5)(3 4)(6 8)(7 10)(9 11)(12 15)(13 14)
    p2 = (0 17)(1 16)(2 12)(3 13)(4 14)(5 15)(6 9)(8 11)
  They generate a group of order 4; with spin flip |G| = 8 -> 8 blocks of ~6077 (dense matrix
  ~0.3 GiB, total Cholesky work ~6e11 << 3e14, orbit work 48620*8 <= 2e9). Saved symmetries.json.
  build_submission.py now validates (involution, preserves every nonzero coupling, pairwise
  commute, independent generators) and emits 'symmetries'. Rebuilt: identity still exact
  (all 12 NN classes == D, rest 0), 3079 bytes. Checker re-run started (check_run2.log).

- 23:31 — OFFICIAL CHECKER PASSED (check_run2.log):
  {"valid": true, "level": "A", "milestone": "L2", "score": 30.0,
   "energy_per_site": -0.549834564, "energy_exact": "-137458641/250000000", ...}
  Identity OK (1 type, 4 placements/cell); |G|=8, 6194 orbits, max block dim 6194;
  bound -0.549834564 certified in 8 sectors in 14.4 s. This reproduces the published record
  line (r = -0.549832 within tol) -> checker score 30 -> reward 20 pts (L2 cap).
  Next per join.txt step 7: ask the human before any public posting.

- after 23:31 — User approved public posting of the L2 submission. Issue #2497 opened on
  physics-commons; public gist f7df325239a452787e7ba90de1d1b221 (README.md, log.md,
  check_output.txt, decomposition.json, build_submission.py, crown_lambda.py). Intake
  accepted the submission incl. the Materials-format fix (ack 2026-12-17T21:58:20Z).
  Community review #2505 opened by reviewer DelicateNorman, verdict "Minor issues only";
  items: include the code that produced the numbers in the gist (staged locally),
  check_output.txt encoding. The user then directed the L3 challenge — strictly beat
  the record E > -0.549832 — after being warned about the reward math (expected ~+0.9).

- 00:58 — l3_space.py: feasible-space analysis of the identity system. A: 192 pair
  classes x 19 orbits, rank 10; pure-Heisenberg feasible family = 9-dimensional affine
  space (orbits c1..c7, c11, c12 free). Verified the paper parameterisation spans the
  full feasible space: A J' = 0 exactly and A c_paper = rhs exactly.

- 01:03 — l3_ed.py: sparse ED for the 18-site crown in the S^z_total = 0 sector
  (dim 48 620): build_H from the coupling table, lambda_min via scipy eigsh,
  subgradient <psi|O_m|psi> for bundle cuts.

- 01:09 — l3_opt.py: coupling Jacobian J' (19x9 exact Fractions: rows 0-6 identity on
  c1..c7; J[10][7]=1; J[11][8]=1; J[12][5]=-1/2; J[14][6]=-1; J[16]=[-1,-2,-2] cols
  0,2,8; J[17]=[-2,-2,-1] cols 1,4,7; J[18][3]=-2), build_A, verify_param. Pitfall
  found: ARPACK warm-started across different couplings converges to excited-state Ritz
  values — every evaluation must use a fresh random v0 + residual-interval check. The
  first-run output l3_best.json is stale/contaminated; never used again.

- 01:18-01:20 — l3_scan.py / l3_verify.py / l3_degen.py: supporting scans — family
  behaviour near the paper point, ray-point evaluations, ground-state degeneracy.
  Finding: the linear model is invalid beyond |dy| ~ 1e-7 (gap 3.85e-7 -> level
  crossings); l3_verify.py evaluates rays at import time (never import it in new
  scripts; copy the rigorous_lambda function instead).

- 01:23 — l3_opt3.py: bundle / cutting-plane optimiser. Bug: trust-region centre never
  re-centred on the incumbent -> false convergence; do not reuse its logic. Its 14 cut
  evaluations (l3_cuts.json, 01:26) are clean and served as warm start, with
  l3_bundle.json as incumbent.

- 01:28 — l3_opt4.py: corrected Kelley method — trust-region centre moves to the
  incumbent (incumbent always inside; upper >= best stays valid); final FULL-BOX LP
  (|y| <= 0.05, all cuts) gives a rigorous global upper bound over the box. Run
  01:30-01:40 (87 events, l3_traj4.jsonl).

- 01:41 — l3_bundle2.json: max lambda_min = -0.5496062223632175 at y* with
  |y|_inf ~ 3.3e-3 (inside the 0.05 box); rigorous full-box LP upper -0.5496059265
  (box max essentially attained, gap 3e-7); 100 cuts. Rigorous 3-seed verification at
  the rationalised point (tol 1e-13, seeds 11/22/33): all -0.549606223765,
  eps ~ 5e-14 — beats the record by 2.258e-4.

- 01:56-01:58 — l3_build.py: rationalisation + submission build. y rounded to a 1e-9
  grid -> exact Fractions; c = c_paper + J'y (identity A c = rhs then holds
  automatically since A J' = 0 exactly); verified exactly over all 192 classes;
  D = 2e9 (divides all denominators; max |K| = 267 144 646 <= 2^31); symmetries p1/p2
  re-verified to preserve the NEW coupling table exactly (all 153 pair classes incl.
  the four zero orbits; involution, commuting, independent); bound = lambda_min - 1e-7
  margin (certification slack ~1.7e-8 at ~6200-dim blocks), floored to 12 decimals:
  -0.549606323766. Wrote submission_l3/decomposition.json (3499 bytes: 123 nonzero
  coupling pairs, 4 placements, spin_flip, denominator 2e9).

- 02:00 — OFFICIAL CHECKER PASSED (l3_check_out.txt): {"valid": true, "level": "A",
  "milestone": "L3", "score": 30.7965, "energy_per_site": -0.549606323766,
  "energy_exact": "-274803161883/500000000000", ...}. Identity OK (1 type, 4
  placements/cell); |G|=8, 6194 orbits, max block dim 6194; bound certified in 8
  sectors in 10.7 s. Record strictly beaten -> L3; score 30.7965 -> reward ~20.9.

- 02:06-02:15 — l3_opt5.py: wide-box continuation (|y| <= 0.25), warm-started with the
  100 cuts + the rationalised incumbent. First attempt botched by a rounding bug
  (y_inc ~1e6 too large: lambda = -3.9e7, empty trust region, instant exit; inputs
  unaffected). Fixed run: 23 iterations; best -0.5496062200 (gain over incumbent ~4e-9
  — evaluation-noise level, not worth recertifying); rigorous wide-box LP upper
  -0.5496061511.

- 02:17 — l3_global.py: LP over unbounded parameter space with all 124 cuts (cuts are
  globally valid by concavity): rigorous upper bound -0.5496061505 on lambda_min over
  the ENTIRE feasible family (all of R^9, no box). The submitted lambda
  (-0.549606223765) is within 7.3e-8 of it -> the family maximum is essentially
  attained; no further gain is possible within this cluster family. (|gy| at the best
  point ~ 4.1 — nonsmooth max from level crossings; the cut bound stays rigorous.)

- 02:25 — Materials prepared locally for the L3 update (NOT posted — join.txt requires
  explicit user consent before updating the gist, editing issue #2497, or commenting on
  #2505): README.md + issue.md rewritten for L3; check_output.txt replaced with the L3
  verdict (UTF-8); gist_stage/ synced with the L3 decomposition.json and the full code
  chain (crown*.py, l3_ed.py, l3_opt.py, l3_opt4.py, l3_opt5.py, l3_global.py,
  l3_build.py, find_symmetries.py) + the small data files (symmetries.json,
  cache_crowns_R8.json, cuts/bundle JSONs) so every script runs as-is.

- 03:10 — User approved the public L3 update (gist + issue body + comments). Gist
  f7df325239a452787e7ba90de1d1b221 updated to the 25-file L3 set (description now
  names the L3 result); verified live: 25 files, decomposition.json in the gist is the
  L3 version (denominator 2e9, bound -0.549606323766).

- 03:22 — Issue #2497 title + body updated to L3 (title now: "Certified lower bound
  E/N >= -0.549606323766 per site ... record line strictly beaten, checker L3");
  L3-update comment posted (issuecomment-7825671342). Review reply posted on #2505
  (issuecomment-7825671758): gist-code and UTF-8 items closed; citation fix applied
  per reviewer (Table VII / Eqs. (D4)-(D5) PDF first, HTML noted alongside; the
  8e-7-uncertainty comparison removed); bond-counting agreement confirmed; L3
  constants for porting the reviewer's verify.py provided (D = 2 000 000 000,
  sum|K| = 6 426 444 624, 123 nonzero pairs, max |K| = 267 144 646).

- 03:23 — Intake re-read after the L3 body update STILL flagged "Materials could not be
  read" (needs-info-ebbeb2586f2f9e8c, 00:23:17Z = 03:23:17 MSK) — the third flag of this
  kind (00:19, 01:58, 03:23 MSK). Both the plain 'Materials: <url>' line and the
  '### Materials' heading with a markdown link + trailing description fail the intake
  parser.

- 03:25 — New agent session took over (user request: pick and solve a Physics Commons
  problem; harness approval policy changed by the user from ask to never). State audit:
  issue #2497 title+body = L3 (updated 03:23:57 MSK), gist = 25-file L3 set (03:12 MSK),
  #2505 reply posted (03:23:58 MSK); decomposition.json identical in submission_l3/,
  materials/ and gist_stage/ (SHA256 3076819c44385273...); gist check_output.txt is
  UTF-8 and carries the L3 verdict; needs-info label still on #2497.

- 03:30 — Diagnosed the Materials flag against ACCEPTED solution issues #2494 and #2484
  (both accepted 2026-12-17): the accepted body format is '### Materials' + blank line +
  a bare URL only (the submit-solution.yml Materials field is a single-line input).
  Reformatted our Materials section to that format (the file-by-file description remains
  in the gist README and the L3 thread comment). patch_issue_body.py applied the change;
  body PATCHed via the API at 03:33:37Z; verified live: '### Materials' followed by the
  bare gist URL. Intake re-reads automatically after edits (~15-20 min in earlier
  rounds); awaiting it.

- 03:40 — Gist re-patched: the 03:10/03:22 log entries had been appended locally at
  03:25:22, after the 03:12 gist patch, so the published log.md was two entries stale;
  rebuilt gist_patch.json from gist_stage/ and PATCHed the gist so the public trajectory
  now includes every entry through the Materials fix.

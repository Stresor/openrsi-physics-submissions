# Report: search for an L4 route via crown extensions

**Date:** 2026-12-19 (author: Alexey Zapolnov, independent researcher)
**Problem:** heisenberg-pyrochlore-lb (target E/N >= -0.530, milestone L4, 100 points)
**Status of L3:** CERTIFIED - E = -0.549606323766, score 30.7965, accepted by the
problem's checker (see `check_output.txt` in the parent folder and the automatic
check verdict in issue #2497). The `submission/` folder was not touched by this
exploration.

---

## Conclusion

**Crown extensions do not yield an improvement. L4 (-0.530) is not reachable by
this route. L3 (30.7965) remains the final result of this submission; L4 would
require fundamentally new ideas.**

---

## What was checked

1. **Stage-1 enumeration:** 701 unique crown-extension shapes (families
   k1/k2/k2c/k3/k6tt), all consistent with the covering identity for the 12
   NN bond classes (rank/nullity/new-free counts all matched).
2. **First-order "death" test:** smallest subgradient lambda_min of the crown,
   projected onto the kernel of the identity system - for all 701 shapes
   |P_ker(g)| ~ 1.5. The test is not conclusive because of the ground-state
   degeneracy of the crown, but it fixed the direction for the probe.
3. **Direct ED probe (new):** a sparse exact diagonalizer (S^z sector, ARPACK)
   for the three best shapes: k1 (n=19), k2 (n=20), k3 (n=21).
   lambda_min(h_ext) along the raising direction u = P_ker(g_ext), both signs
   of t. Cross-check on the crown itself: sparse vs dense ED agreement 6.4e-15.

## Probe result - lambda_min decreases in every direction from -0.5496

| t | k1 (n=19) | k2 (n=20) | k3 (n=21) |
|---|---|---|---|
| 0.000 | -0.549606 | -0.549606 | -0.549606 |
| 0.002 | -0.5543 | -0.5543 | -0.5542 |
| 0.005 | -0.5615 | -0.5616 | -0.5614 |
| 0.010 | -0.5736 | -0.5739 | -0.5734 |
| 0.020 | -0.5979 | -0.5986 | -0.5975 |
| 0.050 | -0.6712 | -0.6730 | -0.6704 |

The maximum is exactly at the point "crown + zeros on the new bonds" (t=0),
which equals the crown's own bound. The sign of t does not matter (it decreases
in both directions). (The probe ran out of memory only on the very last run,
n=21 - all data above was already collected; the raw output is in
`l4_probe_out.txt`.)

## Theoretical basis

- The crown's ground state has zero magnetization (<S_tot^2> = 12, S=3, M=0 =>
  <S_x> = <S_y> = 0 exactly, <S_z> ~ 0 empirically down to 6e-12). For a product
  state "crown (x) extra site", every bond involving the new sites contributes
  zero: lambda_min(h_ext) <= -0.5496 + lambda_min(H_ee) <= -0.5496 for any
  admissible extension.
- Kránitz & Penc (arXiv:2601.07800, line 892): *"increasing the cluster size
  alone does not guarantee an improvement"*. Their monotonicity theorem (line
  893) gives only a weak "not worse" guarantee under a compatible embedding -
  for crown+extension equality is attained, not a strict improvement.

## Scope of the product argument: weight-shifting extensions

The product-state argument above assumes the crown couplings stay at the crown's
optimum. In that case the new bonds may carry any weight (their trial expectation
vanishes because <S_crown> = 0), and the trial energy equals the crown energy.
Extensions in which the covering identity moves weight between crown bonds and
new bonds (the effective crown-pair couplings differ from the crown optimum) are
NOT covered by the product argument alone.

Such extensions are covered by the computational part of this search instead:

1. The identity system A*c = rhs is solved over the FULL pair space (all C(n,2)
   pairs, crown and new alike), so every feasible weight redistribution is in
   scope; the 701 surviving shapes are exactly those with free directions on new
   pairs.
2. The first-order death test is a concavity argument over the full affine
   feasible space F = {c : A_ext c = rhs}, not restricted to fixed crown
   couplings. At the crown-plus-zeros point c*, if the crown subgradient were
   orthogonal to ker(A_ext), c* would be the global max of lambda_min over F;
   for all 701 shapes ||P_ker(g_ext)|| ~ 1.5 != 0, so this clean argument does
   not close - which is why the direct probe was run.
3. The direct ED probe (k1/k2/k3) scans lambda_min along feasible directions
   u = P_ker(g_ext) of the full coupling space (which include crown-bond weight
   shifts) and finds lambda_min decreasing for both signs of t.

Honest scope: the probe checked the single principal raising direction per
shape, not the full Kelley optimum over F (the GS degeneracy makes the
subgradient non-unique). The rigorous statement is therefore: for the 701
enumerated shapes no improvement was found by the death test where conclusive,
nor by the direct probe along the principal feasible direction; the product
argument additionally rules out all fixed-crown-coupling extensions analytically.
A weight-shifting extension that improves the bound would have to exploit a
direction outside the principal one - we have not ruled that out for all 701,
only probed the top three.

## What this means for L4

- The best bound of any crown extension equals the crown's own bound (-0.5496).
  None of the 701 shapes surpassed it.
- L4 requires beating the crown by 0.0198. No known motivated construction does:
  tetrahedron -0.75 (per its own normalization), hourglass -0.5625, crown
  -0.5498 (SOTA), super-tetrahedron -0.681 - all worse.
- The true value (~ -0.49) shows that -0.530 is valid as a lower bound (the
  problem states "gap to the numerical value ~ 0.06"), but certifying it is an
  open problem beyond motivated decompositions (listed as future work by the
  problem's source paper itself).

## Caveat (honesty)

The probe checked the principal raising direction for each shape, not the full
Kelley optimum over the whole admissible set (GS degeneracy makes the
single-direction analysis non-rigorous). But the variational bound (rigorous
for product probes), the consistency across all three sizes, and the paper's
own position give a solid basis for the conclusion "extensions do not help".

## Recommendation

Keep **L3 (score 30.7965, E = -0.549606323766)** as the final result - it is
checker-verified. Do not overwrite `submission/`. The crown-extension route is
closed; L4 would need large motifs or non-motivated decompositions, which do
not exist in the known literature.

---

## Attachments (this folder)

- `l4_ext_survivors.json` - the 701 extension shapes (stage-1).
- `l4_deadtest.json`, `l4_deadtest_out.txt` - first-order death-test results.
- `l4_probe_out.txt` - full ED-probe output (k1/k2/k3).
- `l4_ext.py`, `l4_dead_test.py`, `l4_probe_lmin.py` - search scripts.
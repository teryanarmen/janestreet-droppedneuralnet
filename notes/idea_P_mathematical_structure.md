# Idea P: Mathematical Structure / Elegant Solution

## Hypothesis
The puzzle is designed to have an elegant mathematical solution, not a brute-force one.
The "no normalization" hint and 10K overdetermined data suggest mathematical properties
of the weights/architecture directly reveal the permutation.

## Tests Planned

### P1: Pairwise Commutativity
For each pair of blocks (a,b), compute ||chain(a,b,x) - chain(b,a,x)|| on data.
Blocks that interact strongly (don't commute) should be close in the correct ordering.
Build "non-commutativity matrix" and extract ordering constraint.

### P2: Correction Magnitude Bootstrap
Sort blocks by ||f_k(x)|| (correction magnitude). Start with raw X, compute ordering,
recompute inputs at each position, re-sort. Iterate until convergence.
Hypothesis: corrections decrease with depth (r=-0.98 gradient correlation).

### P3: Weight Deviation from Init
Measure deviation from Kaiming initialization statistics. Earlier blocks deviate more
(stronger gradients during training). Gives depth signal without data.

## Results

### P1: Pairwise Commutativity — FALSIFIED
- Distance vs non-commutativity: r=-0.036, p=0.23. NO correlation.
- Adjacent pairs mean: 0.0112, Non-adjacent: 0.0095. Ratio 1.18 — barely different.
- Near (dist≤3) vs Far (dist>10): 0.0106 vs 0.0095. No signal.
- **Conclusion:** Blocks commute approximately equally regardless of ordering distance.

### P2: Correction Magnitude — PARTIALLY INFORMATIVE
- Position vs correction norm: r=0.78, p=8.5e-11 — STRONG positive!
- But this is because ||x|| grows 6.4× through the chain (5.5 → 35.2). Corrections scale with input norm.
- Correction RATIO (||f(x)||/||x||): r=-0.13, p=0.38. No correlation with position.
- Raw X correction (position-independent): r=0.08, p=0.60. No correlation.
- **Bootstrap doesn't converge** — oscillates chaotically between MSE 0.80 and 76. Not viable.

### P3: Weight Deviation from Kaiming Init — WEAK
- Combined std deviation vs position: r=-0.25, p=0.08. Weakly negative, not significant.
- Actual weight std (0.48-0.56) is 2.5× larger than Kaiming expected (0.20). Blocks deviated heavily from init.
- No clear pattern in which positions have largest/smallest deviations.

### Partial MSE Trajectory — KEY INSIGHT
- Current solution: 26/47 transitions INCREASE partial MSE (55%)
- Random orderings: 28.6 ± 2.8 increases (60%)
- **Barely different!** Monotonic MSE is NOT discriminative between current and random orderings.
- MSE trajectory oscillates wildly: peaks at 1.56 (position 34), 2× starting MSE.
- **Idea N (monotonic MSE constraint) is fundamentally flawed:** 1D LastLayer bottleneck means partial MSE only sees 1/48 dimensions of state. Correct solution CAN have non-monotonic partial MSE because blocks optimize the full 48D state, not just the 1D projection.

### Growth Curve
- ||x|| grows 5.5 → 35.2 (6.4×) through the chain
- Smoothness (std of norm diffs): 0.66 for current vs 1.00 ± 0.32 for random
- Current is smoother than random (1.5 std below mean) — weak signal

## Summary
All mathematical structure tests came back negative or weak:
- Commutativity: no signal
- Correction magnitude: confounded by ||x|| growth
- Kaiming deviation: not significant
- Bootstrap: diverges
- Monotonic MSE: not a valid constraint (1D bottleneck)

The "elegant solution" to this puzzle is probably not about weight statistics or trajectory properties.
It may involve the training convergence conditions (d(Loss)/d(params) = 0) or something
we haven't thought of yet.

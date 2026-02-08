## What I'm testing

**Idea K: Differentiable Relaxation**

Represent block assignment as continuous doubly-stochastic matrices (via Sinkhorn projection), then optimize with backprop through the full 48-block chain. This is the only approach that uses gradient information — every other method tried so far is zero-order (evaluate MSE, compare).

**Key idea:** Two 48×48 parameter matrices (log_A for inp assignment, log_B for out assignment). Sinkhorn projects these to doubly-stochastic matrices. The forward pass uses weighted combinations of weight matrices at each position. MSE loss backprops through the entire chain, giving gradients that say "at position P, moving weight toward piece J would decrease the loss."

**Design choices:**
- Initialize from current best solution (MSE=0.392) with logit=5.0 at correct positions
- Temperature annealing: tau 0.5 → 0.05 (sharp start, getting sharper)
- Adam optimizer, lr=0.01, gradient clipping
- Subsample 2000 rows for training, validate on full 10K periodically
- Round to permutation via Hungarian algorithm for hard evaluation

**Why this might work:**
- The discrete landscape is flat (1-opt local minimum). The continuous landscape might have a smooth path to the global optimum.
- Gradients flow through residual connections (skip paths prevent vanishing gradients).
- Even if the soft forward pass is imperfect, the gradient direction should be approximately correct near a permutation.

**Why this might fail:**
- Soft weight mixing is NOT equivalent to discrete assignment (ReLU nonlinearity). The soft MSE might optimize in ways that don't help the hard MSE.
- Temperature tuning is delicate — too high = meaningless blurred computation, too low = vanishing gradients.
- 48-block chain might amplify gradient noise for early positions.

## Script
`scripts/differentiable_relaxation.py`

## Results

### Differentiable relaxation (FAILED)
Soft Sinkhorn assignment matrices, backprop through 48-block chain.
- Init tau=0.5 (sharp): gradients tiny (0.0001), no movement. Assignment already saturated.
- As optimizer runs: soft MSE drops (0.40→0.26) but hard MSE EXPLODES (0.39→5-9).
  The optimizer exploits weight mixing — weighted averages of weight matrices through
  ReLU produce outputs that don't correspond to any real permutation.
- Tried tau=2.0 and tau=5.0 starts: same result. Converges back to original solution.
- **Conclusion: Soft weight mixing is fundamentally incompatible with ReLU nonlinearity.**
  The continuous relaxation landscape is disconnected from the discrete one.

### First-order decomposition (FAILED)
Tested whether ordering is recoverable from first-order approximation:
`output ≈ L(X) + Σ_k L(f_k(X))` (order-independent, depends only on pairing).
- Corrections are 28% of X (mean) — far too large for linearization.
- First-order MSE = 4.64 vs actual 0.39 (12× worse). Useless.
- Hungarian matching on contribution matrix: agrees on only 5/48 pairings with current solution.
- Second-order interaction analysis: tournament ordering MSE=1.48, net-early MSE=1.75. Also useless.
- **Conclusion: The model is deeply nonlinear. No decomposition shortcut exists.**

### 3-cycle verification (NOISE)
Verified 5 block 3-cycle moves found by lns_solver.py on 500-row subsample:
All 5 were noise on full 10K data (deltas: +0.009, +0.008, +0.001, +0.008, +0.004).
500 rows is too noisy — use 2000+ or verify improvements on full data.

### Window K=5 search (SUCCESS — new best!)
K=5 window search (120 perms/window) on full 10K data from the 0.3907 solution:
- K=3: 0 improvements (already optimal)
- K=4: 0 improvements (already optimal)
- **K=5: 8 improvements, MSE 0.3907 → 0.3826**
- Relocation: 2 more improvements, 0.3826 → 0.3820
- **Total: 0.3907 → 0.3820 (new best)**

Moves found:
1. window(6) perm=(3,4,0,2,1): 0.3907→0.3902
2. window(11) perm=(0,1,4,2,3): 0.3902→0.3895
3. window(10) perm=(2,3,0,4,1): 0.3895→0.3876
4. window(34) perm=(0,2,4,3,1): 0.3876→0.3851
5. window(37) perm=(0,1,2,4,3): 0.3851→0.3842
6. window(34) perm=(0,1,3,4,2): 0.3842→0.3839
7. window(0) perm=(1,0,2,3,4): 0.3839→0.3837
8. window(37) perm=(1,2,4,0,3): 0.3837→0.3826
9. relocate 37→44: 0.3826→0.3824
10. relocate 13→17: 0.3824→0.3820

Script was interrupted before Cycle 2 (K=3,4,5 again) and K=6. More improvements likely remain.

## What this means
- **K=5 finds improvements that K≤4, 3-cycles, and relocation all miss.** The solution was
  simultaneously optimal for K≤4 windows, all 3-cycles, and all relocations, but NOT for K=5.
- **Larger windows = richer neighborhoods.** K=5 has 120 permutations (vs 24 for K=4),
  including double-swaps and other coordinated moves unreachable by smaller operators.
- **The pattern continues:** each larger K will likely find more improvements.
  K=6 (720 perms/window) should find moves K=5 can't. But the gains diminish and
  compute time grows factorially.
- **Still far from MSE=0.** At this rate (incremental local search), we're asymptoting
  to ~0.35-0.37. The correct solution is probably not reachable by local search alone.

## What to try next
- **Run K=6 window search** from the 0.3820 solution. 720 perms/window, ~30K evals per round.
  Feasible but slow (~30 min per round on full data).
- **GPU acceleration** would help: 10K × 48 × 96 matrix ops are ideal for GPU.
  Could enable K=7+ or much faster K=6 iterations.
- **The "elegant solution" is NOT local search.** The puzzle likely requires a structural
  insight about the weights/architecture, not better optimization. Local search is useful
  for incrementally improving, but won't reach MSE=0.

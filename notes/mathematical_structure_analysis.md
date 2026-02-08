## What I tested

**Deep mathematical structure analysis + gradient-based block assignment + differentiable relaxation prototype.**

Scripts: `scripts/math_analysis.py`, `scripts/gradient_analysis.py`

## Results

### 1. Last Layer (piece 85)
- W_last: shape (1,48), norm=0.388, 22 positive / 26 negative weights
- Top features by magnitude: 30 (-0.139), 20 (-0.118), 31 (-0.113), 47 (+0.107)
- Bottom features: 40 (+0.003), 11 (+0.004) — nearly zero contribution
- b_last ≈ 0 (essentially no bias)

### 2. Linear vs Nonlinear decomposition
- **Linear model (pred regressed on X): R²=0.502, MSE=0.420**
- Zero-block model (W_last@X + b_last): MSE=0.775
- **The model is highly nonlinear** — 50% of pred variance comes from blocks
- Nonlinear residual std = 0.648 vs pred std = 0.919 (ratio 0.71)

### 3. Current solution (MSE=0.392) per-block analysis
- **MSE trajectory is wildly non-monotonic: 24/47 transitions INCREASE MSE**
- Worst jumps: block 44 (+0.49), block 37 (+0.44), block 30 (+0.26)
- In correct solution, each block should decrease MSE (it was trained at its position)
- **This means ~50% of consecutive block pairs are in wrong relative order**
- Correction norms: 1.5 (early) → 8.5 (late), strongly correlated with position (r=0.81)
- State norms grow: 5.5 → 36, ratio correction/state ≈ 0.2 (roughly constant)

### 4. No blocks are purely harmful
- Removing any single block makes MSE worse
- Most critical blocks: 27 (+0.234 if removed), 37 (+0.187), 45 (+0.164)

### 5. Weight matrix statistics
- Inp pieces: weight norm [6.1, 7.2], max SVD [1.47, 2.33], bias norm [0.85, 1.59]
- Out pieces: weight norm [3.4, 6.3], max SVD [0.95, 2.29], bias norm [0.15, 0.36]
- **Out bias norms are much smaller than inp bias norms** (10x difference)

### 6. Correlations with position (current solution)
- Correction norm: r=0.81 (strong — later blocks make bigger corrections)
- Out bias norm: r=0.28 (weak)
- Inp bias norm: r=0.11 (negligible)
- Inp×out weight norm product: r=0.25 (weak)

### 7. Per-sample error analysis (Idea L)
- Error distribution: mean=0.392, median=0.188, max=6.12
- **Error is diffuse, not concentrated in outliers:**
  - Top 1% samples → 8.6% of error
  - Top 10% → 43.6%
  - Top 50% → 92.4%
- Signed error correlations with input features all < 0.12 (weak)
- This suggests systematic ordering errors, not a few catastrophic misplacements

### 8. Jacobian analysis
- Mean Jacobian has correlation 0.23 with W_last — blocks heavily reshape gradients
- Top Jacobian features (23, 1, 16, 32) differ from top W_last features (30, 20, 31, 47)

### 9. Chain compatibility (weight-space adjacency)
- trace(W_inp_next @ W_out) for adjacent blocks: -0.47 ± 1.65
- Random pairs: -0.21 ± 1.24
- **Separation: -0.21 sigma — essentially random. No useful chain signal in weights.**

### 10. Activation rates
- Inp pieces on raw X: range [0.334, 0.518], mean 0.476
- After block 0: range [0.349, 0.485], mean 0.452 (slightly compressed)

### 11. Gradient-based block assignment (NOVEL)
- Computed ∂MSE/∂x_m at every position m, then measured alignment of each block's correction with -∇MSE
- **47/48 positions have "wrong" block by gradient alignment** — dominated by a few "universal" blocks (19, 28, 46)
- This is the same "dominant pair" phenomenon as partial scoring — gradient is 1D-like due to LastLayer
- Hungarian assignment from gradient alignment: MSE=16.56 (catastrophically wrong)
- **Gradient alignment does NOT discriminate blocks — it measures LastLayer sensitivity, not block correctness**
- 22/48 blocks push in wrong direction (negative inner product with -∇MSE)

### 12. Differentiable relaxation prototype
- Sinkhorn-projected soft permutation, Adam optimizer, 30 steps, 500 samples
- Tau annealed 2.0→0.1, initialized near current best (diagonal logits=10)
- **Converged back to identity permutation (0 blocks moved)**
- Best soft MSE: 0.376 on subsample, but hard extraction = same permutation, MSE=0.392 on full data
- The continuous landscape around current solution IS ALSO a local minimum
- **Needs: (a) much more steps, (b) lower initial temperature, (c) GPU for tractable compute**

### 13. Per-position gradient sensitivity
- Gradient norm is STRONGLY anti-correlated with position (r=-0.98)
- Early positions (0-10): ||∇|| ≈ 0.0004, Late positions (40-47): ||∇|| ≈ 0.0002
- Errors at early positions propagate through entire chain → most sensitive
- **Implication: if we could fix early positions, the rest might follow**

### 14. Data distribution
- X: mean=-0.125, std=0.790, roughly standard normal
- pred: mean=0.021, std=0.919
- true: mean=0.011, std=0.958
- pred-true: mean=0.010, std=0.326, correlation=0.941

## What this means

1. **The current solution is far worse than it looks.** MSE=0.39 sounds close, but the MSE trajectory reveals ~50% of transitions go the wrong way. Many blocks are at wrong positions. This is not a few misplacements — it's a deeply flawed ordering.

2. **Weight-space signals are exhausted.** Chain compatibility, spectral norms, bias norms, activation rates — all tested, all essentially random. The puzzle cannot be solved from weight matrices alone (at least not with pairwise signals). Only full-chain evaluation with data discriminates.

3. **Gradient-based approaches need GPU.** The differentiable relaxation is promising in theory (it uses gradient info that discrete search can't access), but 30 steps on CPU was insufficient — it couldn't escape the local minimum. With GPU, 1000+ steps at higher resolution (2000+ samples) might work.

4. **The problem is information-rich.** 10K samples, 394 bits of entropy — massively overdetermined. The data contains the solution. Our algorithms just can't extract it efficiently.

5. **Early positions matter most.** Gradient sensitivity drops 2x from position 0 to position 47 (r=-0.98). Fixing the prefix is more impactful than fixing the suffix.

## What to try next

### High-priority (proven signal exists, needs better algorithm)
- **Backward peeling with multi-context validation** — test each position's block across 20+ random prefixes. Blocks that are consistently best across diverse contexts are likely correct. Build certainty from the end backward. Can produce "constraint facts" that survive across agents.
- **Differentiable relaxation on GPU** — 500+ steps, 2000+ samples, aggressive temperature annealing. The continuous landscape might have routes around the discrete local minimum.

### Medium-priority (novel angle)
- **Monotonic MSE constraint** — In the correct solution, MSE should decrease at every position. Use this as a hard constraint or penalty in search. Reject orderings where >5 transitions increase MSE.
- **Beam search from scratch with full-suffix scoring** — Don't optimize from 0.39, build fresh. Beam width K=50-100, evaluate all candidates using full-chain scoring. The 0.39 solution's suffix provides a "warm" evaluator.

### Low-priority (speculative)
- **Cross-agent constraint accumulation** — Maintain a `constraints.json` with CERTAIN/IMPOSSIBLE/PLAUSIBLE entries per position. Each agent run adds evidence. Search space shrinks over time. See CLAUDE.md for design.

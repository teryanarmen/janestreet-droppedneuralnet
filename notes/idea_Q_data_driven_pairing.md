# Idea Q: Data-Driven Pairing

## Status: Complete (negative result)

## Hypothesis
Previous pairing attempts used weight-space signals (spectral norm, Frobenius, SVD alignment)
which were all ~random. But we never tried the simplest data-driven approach: run actual data
through every (inp_i, out_j) candidate pair and measure correction statistics.

Hypothesis: pairing should have a clean signal since it's a structural property of the blocks.

## Scripts
- `scripts/data_driven_pairing.py` — v1: simple correction statistics
- `scripts/data_driven_pairing_v2.py` — v2: 14 metrics (effective matrix, PCA, bias, etc.)
- `scripts/data_driven_pairing_v3.py` — v3: activation projection, Gram alignment, SA over pairings
- `scripts/linear_pairing.py` — linear contribution matching (v_ij = W_last @ W_out @ W_inp)
- `scripts/fresh_sa_fast.py` — multi-start SA with pairing+ordering from random

## What was tested (ALL ~random, Cohen's d ≈ 0)

### v1: Simple correction statistics on raw X
- correction_norm, correction_std, correction_mean_abs, correction_to_input, correction_x_corr
- Best: 3/48 Hungarian matches (random chance ≈ 1)

### v2: Comprehensive metrics
- Effective matrix (W_out @ diag(mean_mask) @ W_inp): nuclear, spectral, rank, condition, trace
- Correction PCA / effective rank
- Zero-input response: ||W_out @ ReLU(b_inp) + b_out||
- Subspace alignment (SVD of W_inp vs W_out in hidden space)
- Bias compatibility (cosine, projection residual)
- Activation-weight correlation
- Reconstruction coherence (block + LastLayer vs pred)
- Best: eff_trace_abs 5/48 matches, mean_rank 20.4 (random = 24)

### v3: Theoretically-motivated approaches
- Activation space projection (do W_out rows lie in span of ReLU(W_inp @ X)?): 4/48, random
- Hidden-space Gram alignment: 5/48, random
- Weight/bias norm correlation: r=0.09 (weight), r=0.20 (bias)
- **SA over pairings (fixed ordering)**: 0 improvements from current solution (local min)
- **SA over pairings (random start, fixed ordering)**: converges to MSE=0.472, 2/48 matches

### Linear contribution matching
- v_ij = W_last @ W_out_j @ W_inp_i → dot product with target: 3/48 matches
- Linear model R² = -15,021 (catastrophically bad — model is HIGHLY nonlinear)
- Current solution's v_sum vs target: z-score = -0.14 (indistinguishable from random)

### Multi-start SA (random pairing + ordering)
- 4 runs (3 random, 1 from current): all converge to DIFFERENT pairings (0-2 overlap)
- 0 consensus pairs across runs
- Random starts reach MSE ~0.42-0.47 (full data), worse than current 0.382
- Pairing landscape is FLAT with many local minima

## Key findings

1. **No static metric discriminates correct pairings.** All 20+ metrics tested give Cohen's d < 0.4 (negligible effect). The pairing relationship is invisible in weight statistics, correction statistics, spectral properties, activation patterns, and linear approximations.

2. **The model is catastrophically nonlinear.** R² of linear model = -15,021. Linear approximation is useless. Any metric that assumes linearity will fail.

3. **SA can't find correct pairing from random.** The landscape has many local minima with similar MSE (~0.4-0.5). Different starts → completely different pairings → no consensus.

4. **Current solution IS a local minimum for pairing swaps** (given its ordering). SA from current with pairing-only mutations: 0 improvements.

5. **Full-suffix scoring (prefix + block + suffix + LastLayer) IS discriminative** (mean rank 7/2304 from earlier work), but it's self-reinforcing — it only confirms the current solution, can't escape it.

## What "pairing is easy" likely means

NOT a static metric. Probably means one of:
- Given correct ordering, pairing is trivially determined by full-chain scoring
- A backward-building approach (from position 47 where suffix = just LastLayer) naturally solves pairing
- Alternating optimization (fix pairing → SA ordering → fix ordering → update pairing) converges
- The correct pairing is close to ANY SA local minimum's pairing (they're mostly right, just a few swaps needed)

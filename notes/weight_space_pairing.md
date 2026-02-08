# Weight-Space Structural Signals for Pairing

## Hypothesis
During backprop training, correct (inp, out) pairs develop correlated weight structure
because gradients flow through the same hidden activations. This creates weight-space
signals that are intrinsic to the matrices — no input data needed.

## Key Insight (vs prior work)
ALL previous pairing signals either:
- Used scalar summaries (norms, traces) → too lossy
- Used activations on raw X (position 0) → wrong input distribution

This test uses the full 96D weight structure:
- Row norms of W_inp vs column norms of W_out (co-adapted neuron importance)
- SVD alignment (shared subspace structure)
- Bias-predicted dead neurons vs W_out column norms
- Canonical correlation between weight subspaces

## Why weight-space signals should work
1. Dead neuron alignment: if ReLU neuron k is dead, ∂L/∂W_inp[k,:] = 0 AND ∂L/∂W_out[:,k] = 0. Both stop updating → correlated small norms.
2. Importance alignment: important neurons get large gradients to both layers → correlated large norms.
3. SVD: the effective linear map W_out @ ReLU(W_inp) means W_out's column space must be adapted to W_inp's row space.

## Signals Tested
1. Pearson correlation between W_inp row norms and W_out column norms
2. Spearman rank correlation of the same
3. SVD subspace alignment (top-k principal angles)
4. Bias dead neuron prediction → W_out column norm correlation
5. Canonical correlation between W_inp and W_out.T

## Results

**All signals weakly above random, not discriminative enough for pairing.**

| Signal | Mean Rank | #Rank0 | #Top5 | #Top10 |
|--------|-----------|--------|-------|--------|
| row_col_pearson | 21.0 | 6 | 9 | 14 |
| row_col_spearman | 20.7 | 4 | 8 | 15 |
| svd_align_k10 | 20.3 | 3 | 6 | 10 |
| bias_dead_neuron | 21.9 | 0 | 4 | 12 |
| cca_k10 | 20.8 | 2 | 8 | 12 |
| product_trace | **19.7** | **5** | **12** | **16** |
| product_rank | 22.4 | 1 | 5 | 11 |
| row_col_cosine | **20.0** | **5** | **11** | **16** |
| abs_row_col_cosine | 22.6 | 5 | 7 | 11 |

Random baseline: mean rank = 23.5/48.

Best signals (product_trace, row_col_cosine) share the same 5 rank-0 pairs:
(16,83), (50,66), (3,53), (5,21), (68,47). These might be genuinely correct.

## Conclusion

Weight-space structural signals (96D) are slightly better than scalar summaries
(norms, traces) but still far too weak for reliable pairing. The co-adaptation
signal exists but is swamped by noise. This confirms:

1. The pairing signal is entangled with position (blocks adapted to specific input distributions)
2. Position-independent weight-space signals cannot solve pairing in isolation
3. Need data-dependent methods that account for position, or a fundamentally different approach

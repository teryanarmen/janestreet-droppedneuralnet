# Idea S: Gradient Convergence Scoring

## Status: In Progress

## Hypothesis
At training convergence, ∂Loss/∂params ≈ 0 for ALL parameters. If we evaluate this gradient under different permutations:
- **Correct permutation:** gradients ≈ 0 (training converged)
- **Wrong permutation:** gradients ≠ 0 (blocks see wrong input distributions)

This gives:
1. **Per-block misplacement signal:** blocks with large ||∂L/∂W_k|| are probably at wrong positions
2. **Pairing signal:** correct (inp_k, out_k) pair satisfies joint gradient condition; wrong pair doesn't
3. **Global scoring:** total gradient norm as objective (minimize to find correct permutation)

Key: uses `true` column (training target), not `pred`. The model was trained to minimize MSE(output, true), so at convergence the gradient of this loss should be ~0.

## Why this is novel
- All previous approaches used MSE(output, pred) as objective — this is just the forward loss
- Gradient convergence exploits the TRAINING condition, which is orthogonal to forward loss
- "No normalization" makes this work: without normalization, gradients depend on position-specific input distributions

## Stopping Criteria
- If gradient norms are similar for correct vs random permutations → signal doesn't exist, stop
- If per-block gradient variance is low → can't discriminate, stop
- 30 min hard time limit for diagnostics

## Script
`scripts/gradient_convergence.py`

## Results
Pending.

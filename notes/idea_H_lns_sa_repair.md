# Idea H (v2): LNS with SA Repair

## Status: In Progress

## Hypothesis
LNS with greedy repair failed because greedy reconstructs the same local min. SA repair can explore beyond the local minimum. With large enough destroy sizes (10-25 blocks) and long enough SA repair (2000+ iters), LNS can escape the 0.382 basin by simultaneously perturbing ordering AND pairing.

## Key differences from v1 (idea_H_lns.md)
- Skip 3-cycle phase entirely (already tested: 0 improvements from 0.382)
- Longer SA repair: 2000 iters (vs 500)
- Larger destroy sizes: 8-25 blocks (vs 5-20)
- More LNS iterations: 500 (vs 200)
- 3000 samples for screening, full 10K for verification
- Fix position tracking bug (destroyed positions shift after relocations)
- Multiple SA repair attempts per destroy (pick best)

## Stopping Criteria
- 15 minute hard time limit
- Stop if 100 consecutive LNS iterations with 0 improvement

## Script
`scripts/lns_sa_repair.py`

## Results

### v1 (no actual destruction): 0 improvements in 40 iterations
- Bug: SA started from unperturbed solution, just biased mutations toward "destroyed" positions
- Effectively just biased SA, not real LNS

### v2 (with actual destruction): 0 improvements in 40 iterations
- Fixed: actually shuffle/perturb destroyed positions before SA repair
- Still no improvements — SA with 500 iters on 1000 samples couldn't recover from perturbation
- Fundamental issue: 500 SA iters too few to recover from K=8-10 perturbation AND find improvement

### Superseded by Idea S
- Cosine pairing discovery (Idea S) solved pairing, making LNS obsolete
- With correct pairings, simple ordering SA reaches MSE=0 in 5 minutes

## What this means
LNS with SA repair was targeting the wrong problem. The bottleneck was pairing (43/48 wrong), not ordering. No amount of local search can fix fundamentally wrong pairings. The correct approach was the structural one: cosine(W_inp.T, W_out).

## What to try next
N/A — puzzle solved.

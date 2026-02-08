# Idea R: Alternating Optimization (Decouple Pairing + Ordering)

## Status: In Progress

## Hypothesis
Our SA searches pairing + ordering jointly, getting stuck at MSE ~0.38. Pairing is the easy part — once solved, ordering-only SA converges rapidly. Decoupling the two problems via alternating optimization may break through.

## Approach
1. Phase A: Freeze pairings → ordering-only SA (block swaps + relocation)
2. Phase B: Freeze ordering → exhaustive re-pairing sweep (all out-swaps, inp-swaps)
3. Repeat until no improvement in a full A+B round

## Stopping Criteria
- 20 minute hard time limit
- Stop if full A+B round yields 0 improvements
- Phase A: max 5 min or 3000 iters with no improvement

## Script
`scripts/alternating_opt.py`

## Results
Pending.

# Idea T: Multi-Start Fast Ordering SA with Cosine Pairings

## Status: In Progress

## Hypothesis
Transpose-cosine pairing (Idea S) found 48/48 uncontested pairings at 5-9 sigma. With correct pairings, the ordering problem should be solvable by aggressive SA. The In Progress SA uses 10K data (slow) and few starts. This approach uses:
1. Subsampled data (2000 samples) for ~5x faster iterations
2. Multiple random starts (10+) with shorter runs (2 min each)
3. Greedy-insert initial ordering (place each block at best position in chain)
4. Final verification on full 10K data
5. Temperature calibration per start

Key differences from In Progress Idea S:
- Many short runs vs few long runs (breadth over depth)
- Greedy-insert starting point (not oracle greedy which scores only via LastLayer)
- Subsample for speed, verify on full data

## Stopping Criteria
- If any start reaches MSE < 0.05 → pairing + ordering solved
- If best across all starts is MSE > 0.3 → pairings may be wrong, investigate
- 30 min hard time limit

## Script
`scripts/multistart_cosine_ordering.py`

## Results
Pending.

## What this means
Pending.

## What to try next
Pending.

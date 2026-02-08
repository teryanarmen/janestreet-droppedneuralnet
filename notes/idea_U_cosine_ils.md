# Idea U: ILS Ordering with Fixed Cosine Pairings

## Status: In Progress

## Hypothesis
Transpose-cosine pairings (Idea S) give 48/48 correct pairings at 5-9 sigma. With pairings fixed, ordering is a pure permutation problem on 48 elements. ILS (Iterated Local Search = jump + optimize) should work well:
1. Optimize: SA to find local minimum
2. Jump: random perturbation (adaptive strength)
3. Repeat from new point, track global best

Key additions over existing SA scripts:
- Adaptive perturbation strength (increases when stuck)
- Reset to global best when stuck for multiple rounds
- Multiple diverse initializations (greedy insert, correction magnitude sort)
- Or-opt moves in SA (relocate segments of 2-3 blocks)

## Stopping Criteria
- MSE < 0.02: pairings + ordering solved
- MSE > 0.3 after full run: pairings likely wrong
- 20 min hard time limit

## Script
`scripts/cosine_ils.py`

## Results
Pending.

## What this means
Pending.

## What to try next
Pending.

# Hybrid ACO + SA with Alternating Re-pairing

## Status: In Progress

## Hypothesis
SA is perturbative (modifies existing solution) and gets trapped. ACO is constructive (builds from scratch) and explores diverse orderings via pheromone-guided construction. Combined with alternating re-pairing (decouple pairing from ordering) and SA local search, this should explore the solution space more broadly.

## Approach
1. **ACO construction**: 20 ants build orderings position-by-position using pheromone trails
2. **SA local search**: Short SA (300 iters) on best ant's ordering (swaps + relocations + reversals)
3. **Re-pairing sweep**: Out-swaps to optimize pairings for the ordering (random fast + periodic exhaustive)
4. **Pheromone update**: MMAS variant - evaporate + deposit from elite ants + global best
5. **Stagnation reset**: When stuck for 5+ iters, reinitialize pheromone

Ant mix: 60% pheromone-guided, 25% perturbers (best + random swaps), 15% random explorers.

## Key Design Choices
- Pheromone indexed by block position (stable under out-swaps)
- Out-swap only re-pairing (keeps block identity stable for pheromone)
- MMAS bounds prevent premature convergence
- When new best found: reset base_blocks + pheromone

## Stopping Criteria
- 25 minute hard time limit
- Stop if no improvement for 15+ iterations

## Script
`scripts/aco_alternating.py`

## Results
Pending.

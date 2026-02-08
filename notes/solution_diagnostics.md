## What I'm testing

Diagnosing the structure of the local minimum at MSE~0.44. Trying to understand:
1. Which blocks are likely wrong (sensitive to replacement)?
2. Is the solution locally optimal for all single swaps?
3. Do any coordinated 2-block swaps improve MSE?

## Approach
- Per-position sensitivity: for each position, try all alternative inp/out assignments
- MSE attribution: remove each block (replace with identity), measure MSE change
- Coordinated swaps: try all pairs of block swaps
- Compare the current best solution's blocks with oracle greedy's blocks — where do they agree/disagree?

## Script
`scripts/diagnose_solution.py`

## Results
(Pending)

## What this means
(Pending)

## What to try next
(Pending)

## What I tested

**Prefix-cached steepest descent** starting from MSE=0.440 (sa_solver solution).

Each round: exhaustively evaluate ALL 3×C(48,2) = 3384 possible single swaps (block_swap, inp_swap, out_swap). Pick the single best improving swap. Apply it, recompute prefix, repeat.

Prefix caching: maintain activations at each block boundary. When evaluating a swap at position i, only recompute from position i onward (~24 blocks on average vs full 48).

## Results

**12 improving rounds, MSE 0.440 → 0.406 (39 minutes):**

| Round | Move | MSE | Delta |
|-------|------|-----|-------|
| 0 | out_swap(32,44) | 0.430 | -0.010 |
| 1 | block_swap(5,41) | 0.424 | -0.006 |
| 2 | block_swap(9,11) | 0.416 | -0.008 |
| 3 | block_swap(33,34) | 0.414 | -0.002 |
| 4 | block_swap(11,12) | 0.413 | -0.001 |
| 5 | block_swap(19,20) | 0.412 | -0.001 |
| 6 | block_swap(5,8) | 0.411 | -0.001 |
| 7 | block_swap(7,8) | 0.410 | -0.001 |
| 8 | block_swap(41,42) | 0.409 | -0.000 |
| 9 | block_swap(38,39) | 0.409 | -0.001 |
| 10 | block_swap(4,5) | 0.407 | -0.002 |
| 11 | block_swap(11,15) | 0.406 | -0.000 |

Run was stopped before convergence (another agent's window search already reached 0.396).

## What this means

1. **Pairings are mostly correct at MSE=0.44.** Only 1/12 improving moves was a pairing change (out_swap in round 0). The other 11 were block ordering swaps. This strongly suggests the SA solver's pairing mutations found mostly correct pairings.

2. **Ordering has ~12 single-swap improvements available.** Many are adjacent swaps (positions 4↔5, 7↔8, 11↔12, 33↔34, 38↔39, 41↔42), suggesting the ordering is *almost* right with some adjacent pairs flipped.

3. **Single swaps plateau at ~0.40.** Window search (K≤5 multi-block reorderings) reached 0.396, showing that coordinated multi-block moves find improvements that single swaps cannot. The gap (0.406 vs 0.396) quantifies the value of coordinated moves.

4. **Prefix caching works but steepest descent is slow.** 170s per round for 3384 evaluations on 10K rows. SA with prefix caching would be faster per iteration (single evaluation vs exhaustive) but less directed.

## What to try next

- **SA→window search cycling** would combine SA's ability to escape local minima with window search's ability to exploit. Script written (`scripts/sa_escape.py`) but not yet run.
- **Subsampled steepest descent** (2K rows) would be 5x faster per round. Good for quick passes.
- **Focus SA moves on ordering, not pairing.** Since pairings are ~correct, SA could be 90% block swaps + 10% pairing mutations. This focuses exploration where the remaining error lies.

## Scripts
- `scripts/optimized_sa.py` — steepest descent + SA with prefix caching (steepest descent only ran)
- `scripts/sa_escape.py` — SA→window search cycling (written, not run)
- `scripts/greedy_insert_sa.py` — duplicates sa_solver.py, can be deleted

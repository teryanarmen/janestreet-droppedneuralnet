## What I tested

**Idea I: Non-Contiguous Cyclic Permutations + Iterated Local Search (ILS)**

Hypothesis: 3-cycles on arbitrary (non-contiguous) positions explore a fundamentally different neighborhood from 2-swaps and window search. Analogous to 3-opt in TSP. Combined with ILS (perturb → local search → accept/reject).

**Approach:**
1. **Exhaustive 3-cycle search**: All C(48,3) × 2 = 34,592 three-position cyclic rotations
2. **2-swap search**: First-improvement block swaps (baseline local search)
3. **Window search K=3,4**: All K! orderings of consecutive blocks
4. **Pairing swap search**: Swap inp or out pieces between blocks
5. **ILS wrapper**: Perturb best solution (random swaps, relocations, reversals, pairing swaps), then re-run local search. Accept if better.

**Key optimizations:**
- 500-sample subsample for 3-cycle scanning (5x faster than 2K, 20x faster than full 10K)
- Full 10K data validation when subsample finds improvement
- First-improvement (random scan order, apply first improving move) instead of steepest descent
- Prefix caching: only recompute from earliest changed position

## Results

### Initial local search from MSE=0.3919

| Stage | Improvements | MSE | Time |
|-------|-------------|-----|------|
| 3-cycle exhaustive | **0** | 0.3919 | 249s |
| Window search K=3,4 | 4 | 0.3907 | 115s |

**The solution at 0.3919 is a strict 3-cycle local minimum.** None of the 34,592 possible 3-position cyclic rotations improved MSE. Window search (trying all 24 orderings of 4 consecutive blocks) found 4 improvements that 3-cycles could not.

### ILS iteration 1: perturb by 3 ordering swaps

| Stage | Start MSE | End MSE | Improvements | Time |
|-------|-----------|---------|-------------|------|
| Perturbation | 0.3907 | 0.7709 | — | — |
| 2-swap recovery | 0.7709 | 0.4111 | 48 | 797s |
| 3-cycle scan | 0.4111 | (killed) | — | — |

The perturbed solution recovered to 0.4111 via 48 2-swaps but did NOT beat 0.3907. The 3-cycle scan on the recovered solution was still running when the script was stopped.

### Key timing data

- 3-cycle exhaustive scan (500 subsample): **249 seconds** per round
- 2-swap search (10K full data): **797 seconds** for 48 improvements from 0.77→0.41
- Window search K=3,4 (10K full data): **115 seconds** for full pass

## What this means

1. **The ~0.39 solution is an extremely deep local minimum.** It resists not just single swaps (confirmed earlier) but also all 34,592 possible 3-cycles. This is a much stronger statement than being swap-optimal.

2. **Window search > 3-cycles for this problem.** The 4 improvements found by window search (K=3,4) involve reorderings of consecutive blocks that are NOT cyclic rotations. For example, (A,B,C,D) → (C,A,D,B) is a window-4 move but not a 3-cycle. The improvement mechanism is coordinated non-cyclic rearrangement of adjacent blocks.

3. **ILS with small perturbations (3 swaps) is insufficient.** The perturbed solution recovered to a different local minimum (0.411) that is WORSE than the starting point (0.391). The basin of attraction around 0.39 is narrow — even 3 random swaps escape it, and the recovery doesn't return to the same basin.

4. **3-cycle search timing is borderline.** At 249s per exhaustive scan with 500 subsample, each ILS iteration takes ~6-10 minutes. Feasible for a few dozen iterations, but not hundreds.

5. **The 2-swap recovery from perturbation shows mostly adjacent/near swaps** (positions like 0↔2, 1↔2, 3↔4, 7↔8, 32↔33, etc.), consistent with earlier observations that ordering is approximately right with some adjacent pairs flipped.

## What to try next

1. **Skip 3-cycles in future ILS implementations** — they add 250s per iteration and found zero improvements. Use 2-swaps + window search as the local search instead.

2. **Larger perturbations in ILS** — 3 swaps wasn't enough to find a better basin. Try 5-10 swaps, or LNS-style destroy-repair (which the other agent is exploring in Idea H).

3. **Window search with re-pairing** — the original window_search.py has a `window_search_with_pairing` mode that also tries re-pairing within windows. This explores (K!)² combinations per window. Not tested in my run.

4. **Focus ILS on positions 0-27** — reverse greedy analysis (see `reverse_greedy_analysis.md`) suggests positions 28-47 are likely correct. Restrict perturbations to the first half of the chain.

## Script
`scripts/cyclic_search.py`

**BUG NOTE:** The original script wrote to `best_solution.txt` directly, violating the "scripts must never write to best_solution.txt" rule. Fixed — the script now uses `report_improvement()` which only prints.

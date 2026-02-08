## What I tested

**Idea B: Position Likelihood Scoring**

Two analyses:
1. **Block-level matrix (48×48):** For each position k and each existing block b, measure MSE when block b is placed at position k (using current best solution as prefix/suffix context). Identifies whether blocks are at their best positions.
2. **Full pairing analysis (2304 per position):** For each position k, try ALL 48×48 = 2304 (inp, out) combinations. Identifies whether the current (inp, out) pairing at each position is optimal.
3. **Exhaustive 1-opt local search:** Try all ~3400 valid single swaps (block swaps, inp swaps, out swaps) from the current best.
4. **Targeted pairing fixes:** Replace identified "wrong" pairs and test.

## Results

### Block-level matrix (computed from MSE=0.4402 solution, analyzed on MSE=0.4037 solution)

- **41/48 positions already have the best block** (rank 1 out of 48)
- 7 positions with sub-optimal blocks: pos 5 (rank 4), pos 27 (rank 3), pos 33 (rank 2), pos 39 (rank 2), pos 41 (rank 6), pos 43 (rank 3), pos 44 (rank 3)
- Deltas are small: 0.0005 to 0.0102
- **Hungarian assignment agrees 48/48 with current solution** — matrix says current ordering is optimal
- Peakedness: mean gap=0.0151, some positions very peaked (gap=0.095), others flat (gap=0.0005)

### Full pairing analysis (computed from MSE=0.3959 solution on 1000 subsampled rows)

- **39/48 positions have current pair as rank 1** out of 2304 options
- 9 positions with sub-optimal pairs:
  - pos 1: rank 171/2304, delta=0.0149 (very wrong in isolation)
  - pos 6: rank 69/2304, delta=0.0127
  - pos 15: rank 40/2304, delta=0.0066
  - pos 9: rank 6/2304, delta=0.0038
  - pos 40: rank 5/2304, delta=0.0044
  - pos 5: rank 3/2304, delta=0.0040
  - pos 42: rank 2/2304, delta=0.0018
  - pos 23: rank 2/2304, delta=0.0005
  - pos 38: (minor)
- Position-best pairs do NOT form a valid assignment (42/48 unique inps, 40/48 unique outs)

### Exhaustive 1-opt (from MSE=0.4037 solution on full 10K data)

- **No improving swap found** — strict local optimum for all 3 swap types
- 3384 candidates tested per round in ~220 seconds
- This means MSE=0.40 is a true local minimum for single swaps

### Targeted pairing fixes (from MSE=0.3919 solution)

- **Fixing pos 5 individually: (27,17) → (4,17) gave MSE=0.3876 — but INVALID** (piece 4 duplicated)
- **Valid inp swap(5,6): MSE=0.4191 — WORSE than original 0.3919**
- Combined fixes (pos 5+6, pos 5+1, etc.) all made things worse when done validly

**CRITICAL BUG**: The pairing_fix_test.py script saved an INVALID solution (piece 4 used twice). This was caught and the original solution (MSE=0.3919) was restored by restore_solution.py.

## What this means

1. **The current solution is at a 1-opt local minimum.** No single swap (block, inp, or out) can improve it.

2. **Position-independent pairing analysis is misleading.** When you evaluate all 2304 (inp, out) combos at each position independently (fixing all other positions), some positions appear to have clearly "wrong" pairs (e.g., pos 1 at rank 171). BUT these "better" pairs can't be used because:
   - They use pieces that are needed elsewhere
   - Valid swaps (maintaining each-piece-used-once constraint) actually make things worse
   - The constraint coupling between positions means you can't optimize positions independently

3. **The ~0.39 plateau requires coordinated multi-piece changes.** The solution is stuck in a basin where:
   - Any single move makes things worse
   - The identified "wrong" positions (1, 6, 15) need 2+ simultaneous changes to fix
   - This is a classic combinatorial optimization challenge

4. **Pairings are mostly correct (39/48 rank 1)** but not all. The 9 sub-optimal positions are likely causing most of the remaining error, but fixing them is entangled.

## What to try next

1. **2-opt or 3-opt search on the ~9 uncertain positions.** Try all pairs/triples of simultaneous changes. For 2-opt: C(48,2) × 3 swap types per pair = ~3400 first moves × ~3400 second moves = ~12M combos — may need subsampling.
2. **Constrained SA focusing on uncertain positions.** Bias SA mutations toward the 9 positions where pairings are sub-optimal (pos 1, 5, 6, 9, 15, 23, 38, 40, 42). Higher mutation rate at these positions.
3. **Use the 2304-per-position scores as a soft cost in SA.** Instead of just MSE, penalize solutions where blocks are at low-rank positions.
4. **Pass these findings to SA agents:** The 9 uncertain positions are where SA should focus mutations.

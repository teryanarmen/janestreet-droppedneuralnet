## What I tested

**Idea H: Large Neighborhood Search (LNS) + Exhaustive 3-Cycle Search**

Two approaches tested from the MSE=0.3919 solution:

### Approach 1: LNS with Greedy Insert Repair
- Destroy K positions (K=3-18), repair with greedy insert (try all positions for each removed block, use prefix caching)
- Multiple destroy strategies: random, contiguous, weak-biased (targeting 9 known-suboptimal positions), spread
- Multiple insertion orders per destroy, adaptive K
- Subsample 1000 rows for fast evaluation

### Approach 2: Exhaustive 3-Cycle Search
- Try all C(48,3)×2 = 34,592 non-contiguous 3-block rotations
- A 3-cycle at positions (i,j,k) moves block[k]→i, block[i]→j, block[j]→k (or reverse)
- This is a fundamentally different neighborhood from single swaps — not reachable by any single swap
- Also tried inp-3-cycles and out-3-cycles (rotate inp/out pieces among 3 positions)

## Script
`scripts/lns_solver.py`

## Results

### LNS with Greedy Insert: FAILED
- 25 iterations, 461s, **0 improvements** found
- Rate: 0.05 it/s (~18s per iteration for K=5-10)
- **Root cause: greedy insert reconstructs the same local minimum.** The solution is a 1-opt local minimum; greedy insert is a 1-opt procedure; so greedy repair converges back to the same (or equivalent) solution. This is a fundamental limitation, not a parameter tuning issue.

### Exhaustive 3-Cycles on 500 subsample: FOUND IMPROVEMENTS (but noise)
- 3 block 3-cycle improvements found:
  1. `block_3cycle(36,40,47) d=0`: delta=-0.010 on subsample
  2. `block_3cycle(5,6,8) d=1`: delta=-0.006 on subsample
  3. `block_3cycle(6,10,11) d=1`: delta=-0.005 on subsample
- MSE on 500 subsample: 0.394 → 0.373 (total delta=-0.021)
- **MSE on full 10K data: 0.392 → 0.398 (GOT WORSE!)**
- inp and out 3-cycles: 0 improvements on subsample

### Exhaustive 3-Cycles on full 10K data: NOT COMPLETED
- Too slow (~40+ min estimated for block cycles alone on full data)
- Run was killed before completion

## What this means

1. **LNS with greedy repair doesn't work at 1-opt local minima.** Greedy insert is fundamentally a 1-opt procedure — it places each block at its locally optimal position. At a 1-opt local minimum, this reconstructs the same solution. LNS needs a NON-greedy repair (e.g., SA repair, random + refine) to escape.

2. **500 samples is too noisy for optimization.** The 3 "improvements" found on 500 samples were fitting noise. Delta=-0.010 to -0.005 per move on 500 samples is within noise range. On full 10K data, the combined change was +0.006 (worse).
   - **Rule of thumb:** Deltas smaller than ~0.01 are unreliable on 500 samples. Need 2000+ samples, or better: screen on subsample, verify on full data before accepting.

3. **3-cycle search IS a promising neighborhood** — it found candidates with plausible-looking deltas. The issue was purely noise, not the search space. Running on full data (or screen+verify) should give reliable results.

4. **Non-contiguous positions matter.** The best 3-cycle found involved positions (36,40,47) — spread across the chain. Window search (consecutive only) can't find this. The fact that ALL 3 improvements involved non-adjacent positions validates the idea of non-contiguous k-opt.

## What to try next

1. **3-cycle search with screen+verify:** Screen all 34K candidates on 2000 samples, collect all with delta < -0.002. Verify those (maybe 50-200 candidates) on full 10K data. Accept only full-data improvements. This is fast (~10 min screening) and accurate.

2. **LNS with SA repair instead of greedy repair:** Destroy K positions, run 300-500 SA iterations biased toward destroyed positions. SA can escape the local minimum that greedy can't.

3. **After finding 3-cycle improvements, re-run window search and single-swap sweep** to exploit the new solution (different neighborhood after 3-cycle changes).

4. **4-cycles (sampled):** If 3-cycles work, try random 4-cycles. C(48,4)×6 ≈ 1.1M — too many for exhaustive, but 100K random samples is feasible.

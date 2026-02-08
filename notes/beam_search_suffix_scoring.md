## What I'm testing

**Beam search with suffix-augmented scoring — building the chain from scratch.**

The key insight: full-suffix scoring is highly discriminative (mean rank 7/2304) but partial scoring (prefix + LastLayer) is useless. Oracle greedy uses partial scoring and gets trapped.

**Approach:** Build the chain forward, position by position. At each position k, evaluate each candidate block using the FULL chain:
  prefix[0..k-1] + candidate[k] + suffix[k+1..47] + LastLayer

The suffix comes from the current best solution's remaining blocks (in their current relative order, minus any already placed in the prefix). This provides a rich 48D evaluation instead of a misleading 1D projection.

**Why this should work:**
1. Early positions (most sensitive, r=-0.98) get the longest suffix → most accurate evaluation
2. Full suffix scoring is proven discriminative: 33/48 blocks rank #1 among 2304 alternatives
3. Beam width > 1 avoids greedy traps that sank oracle greedy

**Why this might fail:**
1. The suffix is from the current solution (MSE=0.39), which is wrong. Bad suffix → bad evaluation.
2. As the beam builds a different prefix, the suffix becomes increasingly inappropriate.
3. The evaluation double-counts blocks (or excludes them inconsistently).

**Design:**
- Phase 1: Re-ordering only (keep current pairings, search over 48! orderings)
- Phase 2: If re-ordering helps, try re-pairing too
- B=10-20 beam width, 2000 samples, verify on full 10K
- Greedy (B=1) first as a quick sanity check

## Script
`scripts/beam_search_suffix.py`

## Results

### Forward Beam Search (B=20, N=2000)
- MSE = 0.497 (WORSE than current 0.391)
- 16/48 positions differ from current solution
- The fixed suffix biases evaluation toward the current solution
- Early positions (0-11) mostly follow current, then diverge as suffix becomes inappropriate
- MSE climbs badly in late positions (0.40 → 0.51)

### Backward Beam Search (B=20, N=2000)
- MSE = 0.391 — EXACTLY the current solution (0/48 differ)
- Perfectly reconstructed the current ordering
- The fixed prefix gives the backward search no reason to deviate

### Hybrid (forward prefix + backward suffix)
- Only 2 valid splits, both worse than current

### Key Finding
**The suffix/prefix from the current solution strongly biases beam search toward itself.** The blocks at each position were co-optimized, so they score best when evaluated against their neighbors. This is a fundamental limitation of any evaluation that uses the current solution as reference.

## What this means
(Pending)

## What to try next
(Pending)

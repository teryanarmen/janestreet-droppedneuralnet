## What I'm testing

**Idea A: Constraint Elimination + Idea B: Position Likelihood Scoring (combined).**

Compute multiple signals for all 2304 (inp, out) pairs to discriminate correct from incorrect pairings. Test three levels of evaluation:
1. Position-independent signals (norms, variance, activation rates)
2. Position-dependent partial scoring (prefix + block + LastLayer, no suffix)
3. Position-dependent FULL chain scoring (prefix + block + SA suffix + LastLayer)

## Scripts
- `scripts/constraint_elimination.py` — position-0 signal analysis (Phase 1)
- `scripts/constraint_pos_scoring.py` — partial scoring at all positions (Phase 2)
- `scripts/full_suffix_scoring.py` — full chain scoring at all positions (Phase 3)

## Results

### Phase 1: Position-0 signals (constraint_elimination.py) — 5s

**All position-0 signals are useless for pairing discrimination.**

SA partner rank distribution (1=best, random=24.5):

| Signal | Mean rank | Top-1 | Top-5 | Top-10 |
|--------|-----------|-------|-------|--------|
| Position-0 MSE | 21.9 | 2/48 | 5/48 | 14/48 |
| Correction magnitude (lower) | 25.0 | 1/48 | 5/48 | 9/48 |
| Correction magnitude (median) | 24.0 | 1/48 | 5/48 | 9/48 |
| Output variance ratio | 27.4 | 1/48 | 5/48 | 9/48 |
| Spectral norm | 26.4 | 1/48 | 3/48 | 7/48 |
| Frobenius norm | 25.7 | 1/48 | 6/48 | 7/48 |

All signals ≈ random. Cross-referencing eliminates correct pairs — at threshold ≤ 20, only 1/48 SA partners survive. **ReLU alive fraction:** no correlation with position (r = -0.020).

### Phase 2: Partial scoring — prefix + block + LastLayer (constraint_pos_scoring.py) — 120s

**Partial scoring is dominated by artifact pairs.** Pair (81,93) is "best" at 27/48 positions. LastLayer's 1D projection makes many 48D states look equally good.

- SA pair mean rank: 913/2304 (≈ random)
- Only 2/48 SA pairs in top-10 (positions 46-47 where suffix ≈ nothing)
- Hungarian reorder: MSE = 0.895 — WORSE than SA (0.440)
- Best pair per position: only 10/48 unique inp, 8/48 unique out. Zero SA agreement.

### Phase 3: Full suffix scoring — prefix + block + SA_suffix + LastLayer (full_suffix_scoring.py) — 25min

Ran on the 0.408 SA solution (the best available when this script started; current best is now 0.396 from window_search). 1000-row subsample for speed.

**Full suffix scoring is HIGHLY discriminative. This is the key finding.**

| Metric | Value |
|--------|-------|
| SA pairs ranked #1 at their position | **33/48** (69%) |
| SA pairs in top-10 | **43/48** (90%) |
| SA pair mean rank | **7**/2304 |
| Total potential improvement | 0.085 |
| Hungarian reorder pairs moved | 0/48 |

The 15 non-rank-1 positions (sorted by gap):

| Pos | SA pair | Rank | Best alternative | Gap |
|-----|---------|------|-----------------|-----|
| 1 | (61,40) | 125 | (58,83) | 0.018 |
| 6 | (0,67) | 49 | (64,66) | 0.013 |
| 16 | (87,92) | 55 | (1,70) | 0.009 |
| 9 | (77,36) | 10 | (91,17) | 0.008 |
| 11 | (14,26) | 15 | (48,46) | 0.008 |
| 4 | (27,17) | 15 | (61,96) | 0.008 |
| 47 | (13,11) | 5 | (15,38) | 0.006 |
| 7 | (35,19) | 6 | (42,26) | 0.005 |
| 23 | (3,53) | 7 | (35,53) | 0.004 |
| 45 | (39,29) | 3 | (61,21) | 0.003 |
| 21 | (45,30) | 2 | (91,80) | 0.002 |
| 5 | (81,12) | 5 | (27,8) | 0.002 |
| 38 | (58,89) | 3 | (41,80) | 0.000 |
| 43 | (41,82) | 2 | (16,20) | 0.000 |
| 29 | (88,79) | 2 | (77,52) | 0.000 |

**Best pair per position (unconstrained):** 39/48 unique inps, 36/48 unique outs. 33/48 agree with SA (the rank-1 positions). 8 inp conflicts, 11 out conflicts among non-rank-1 positions.

## What this means

### The hierarchy of scoring methods matters enormously

| Method | SA pair mean rank | # rank-1 | Discriminative? |
|--------|------------------|----------|-----------------|
| Position-0 signals | ~25/48 | 1-2/48 | NO |
| Partial scoring (no suffix) | 913/2304 | 0/48 | NO |
| **Full suffix scoring** | **7/2304** | **33/48** | **YES** |

**The suffix is critical.** Without it, the 1D LastLayer bottleneck makes scoring useless. With it, the full 48-block chain creates enough constraint to strongly identify correct pairs.

### The SA solution is at a deep local optimum

33/48 pairs are ALREADY globally optimal among all 2304 alternatives at their position. The remaining 15 have small gaps (max 0.018, total 0.085). Hungarian reorder moves 0 pairs. This means:

1. The solution can't be improved by single-position changes alone
2. Improvements require coordinated multi-position changes (which is what window_search does: 0.408 → 0.396)
3. The SA pairings are likely ~69% correct

### The gap to MSE ≈ 0 requires escaping the basin

Current best: 0.396. Target: ~0. The full suffix scoring shows only 0.085 total potential from single-position improvements. The remaining ~0.31 MSE requires changing MULTIPLE positions simultaneously. This is consistent with the window_search finding improvements that single-swap methods miss.

### Phase 4: Reverse Greedy (scripts/reverse_greedy.py) — 15min

Build chain from position 47 backward. Use SA prefix for context at each step.

**Result: MSE = 0.984 — WORSE than SA (0.396).** Classic reverse greedy trap.

Key observations:
- Positions 47-28: 18/20 matched SA. Pos 47 chose (5,38) vs SA's (13,11), improving MSE from 0.396 to 0.392. Pos 41 chose (1,33), MSE 0.392.
- Position 27: first major divergence. MSE jumped 0.392 → 0.455 and never recovered.
- Positions 0-27: 2/28 matched SA. MSE degraded to 0.984.
- **The suffix (positions 28-47) is solidly correct. The prefix (0-27) is the uncertain region.**

The greedy trap works in both directions: once a wrong choice is locked in, subsequent choices are forced into suboptimal assignments. Greedy approaches (forward or backward) can only work when they have accurate context for the unchosen part of the chain.

## What to try next

1. **Differentiable relaxation (Idea K):** Represent assignment as continuous matrix, optimize with gradient descent through the full 48-block chain. Uses gradient information (not just MSE values) to guide search. Fundamentally different from all search-based approaches tried so far. Could bypass discrete local minima.

2. **Per-sample error analysis (Idea L):** Quick diagnostic — if error is concentrated in a subset of samples, the pattern might reveal which blocks are wrong.

3. **Use reverse greedy's confident suffix with LNS (Idea H):** Fix positions 28-47 (high confidence from reverse greedy + SA agreement), run LNS on positions 0-27 only. Cuts search space by >50%.

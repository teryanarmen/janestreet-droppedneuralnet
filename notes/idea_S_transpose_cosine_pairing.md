# Idea S: Transpose-Cosine Pairing

## Status: In Progress

## Discovery

**cosine(W_inp.T, W_out) is a clean, unambiguous pairing signal.**

For each (inp, out) pair candidate, compute the cosine similarity between the transpose of the inp weight matrix (96x48 -> 48x96) and the out weight matrix (48x96). Correct pairs have strong negative cosine (~-0.27 to -0.44), while incorrect pairs cluster near 0.

### Why it works (geometric intuition)

In a residual block `x + W_out @ ReLU(W_inp @ x)`, the inp projects 48D -> 96D (hidden) and out projects 96D -> 48D (back). During training with small learning rate, the correction `W_out @ ReLU(W_inp @ x)` stays small relative to x. The output weight learns to "invert" or "complement" the input weight — projecting back down from hidden space. This means W_out approximates -alpha * W_inp.T (negative because the correction is small and the skip connection dominates). The negative cosine signature is exactly this relationship.

## Results

### Signal strength
- Background: mean=-0.01, std=0.05
- Matched pairs: mean=-0.32, range [-0.44, -0.27]
- **Every pair is 5-9 sigma from background**
- Strongest: inp 43 <-> out 34, cosine=-0.4388

### Matching quality
- **48/48 uncontested greedy matches** — every inp's best out is unique, no competition
- **Greedy = Hungarian = 48/48** — perfect agreement
- All 48 pairs have |cosine| > 0.27

### Comparison with current solution
- **Only 5/48 overlap with current solution's pairings**
- Current solution has 43 wrong pairings (explains MSE 0.38 plateau)

### MSE evaluation (preliminary)
- Hungarian pairing + current ordering: MSE=0.814 (ordering was optimized for old pairings)
- Hungarian pairing + random ordering: MSE=0.66-0.81
- SA on ordering with new pairings: running (target: <0.1 if pairings correct)

## The 48 Hungarian pairs

```
(inp, out): cosine
(43, 34): -0.4388    (69, 89): -0.4145    (81,  8): -0.3816
(65, 22): -0.4225    (27, 76): -0.3904    ( 5, 21): -0.3668
(62, 79): -0.3656    (77, 32): -0.3598    (64, 70): -0.3520
(28, 12): -0.3644    (41, 92): -0.3576    (94, 96): -0.3499
(48,  9): -0.3383    ( 4, 17): -0.3348    (37,  6): -0.3199
(23, 46): -0.3360    ( 1, 40): -0.3309    (87, 71): -0.3199
(50, 66): -0.3191    (86, 57): -0.3169    (88, 54): -0.3091
(45, 19): -0.3178    (56, 30): -0.3137    (49, 72): -0.3091
(16, 83): -0.3140    (74, 90): -0.3105    (15, 67): -0.3074
(58, 78): -0.3063    (14, 33): -0.3028    (42, 55): -0.3016
(39, 38): -0.3006    (44, 82): -0.2979    (10, 20): -0.2972
(91, 29): -0.2962    (35, 24): -0.2931    ( 0, 75): -0.2966
(73, 11): -0.2955    (68, 47): -0.2837    (95, 26): -0.2927
(31, 36): -0.2949    (60, 93): -0.2833    ( 3, 53): -0.2918
(13,  7): -0.2779    (59, 52): -0.2738    ( 2, 51): -0.2917
(84, 63): -0.2754    (61, 80): -0.2705
```

## Falsification Results

### Permutation test — PASSED (Z=-43.8, p=0)
- Hungarian mean cosine: -0.3237
- Random pairing: mean=-0.01, std=0.0072
- Z-score: -43.8 (p ≈ 0, 0/10,000 random pairings came close)
- Best random pairing: -0.0685 (still 4x weaker than true matching)
- Separation ratio: 32x

### Distribution separation — PERFECT
- Correct pairs: mean=-0.3237, std=0.0385
- Incorrect pairs: mean=-0.0032, std=0.0172
- Cohen's d: -18.6 (previous best metric had d < 0.4)
- **Clean separation**: weakest correct (-0.2705) vs strongest incorrect (-0.0592) — no overlap
- Gap (2nd-1st per row): min=0.22, mean=0.28, max=0.41. Every pair is unambiguous.

### 5 overlapping pairs with current solution
- (3, 53): cos=-0.3039
- (5, 21): cos=-0.3668
- (16, 83): cos=-0.3167
- (50, 66): cos=-0.3191
- (68, 47): cos=-0.2837
These span the full range of cosine strengths — no pattern to which survive.

### SA ordering result — CONFIRMED (MSE=0.000429)
- SA from greedy start: 0.811 → **0.000429** in 10 min (7874 iters, 164 improvements)
- Trajectory: 0.81 → 0.37 (2.5 min) → 0.017 (5.7 min) → 0.00043 (10 min)
- Still improving at cutoff — more SA time will push lower
- **Pairings are definitively correct.** 0.00043 is 800x better than old best (0.34).
- Second SA from random start still running

## Script
`scripts/transpose_cosine_sa.py`

## What this means
1. **Pairing is SOLVED.** cosine(W_inp.T, W_out) gives the correct 48 pairings with perfect separation.
2. **The old solution had 43/48 wrong pairings** — this was the bottleneck all along.
3. **Ordering-only SA converges rapidly** once pairings are fixed.
4. **More SA time / window search will push MSE to ~0 or very close.**

## What to try next
- Run longer SA (30+ min) or multiple restarts to push MSE toward 0
- Window search K=5+ on the new ordering
- Local search refinement (relocation sweeps)

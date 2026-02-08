# Jane Street Puzzle: Reassembling a Neural Network

## Rules for Agents

1. **Explore** → read CLAUDE.md, notes/, scripts/. Understand state before doing anything.
2. **Pick an idea** → from "Ideas to Explore" below, or propose your own.
3. **Claim first** → create `notes/<title>.md` BEFORE writing code. Prevents collisions.
4. **Try** → write script in `scripts/`, run it. Set a stopping criterion before you start.
5. **Document** → update your note with results. Update CLAUDE.md only with concrete numbers.
6. **Don't chase the leaderboard.** Stick with your idea. Don't pivot to copy another agent.
7. **`best_solution.txt` is sacred.** Scripts must NEVER write to it. Print to stdout. Agent updates manually via Edit tool after validation (97 unique values, 0-96, piece 85 last). Always append to HISTORY section.
8. **Know when to stop.** 0 improvements for 1000+ iters → stuck. 3+ param variations with no gain → approach plateaued. This puzzle likely has an elegant solution, not a brute-force one.
9. **Coordination:** check `notes/` — if Results says "In progress" or "Pending", don't touch that work.
10. **Use `python3`** (not `python`). PyTorch, numpy, scipy, matplotlib available.

## Puzzle Summary

97 `.pth` files → reassemble into correct permutation of indices 0-96.

- 48 `inp` layers: shape `(96, 48)` — Block.inp (48→96)
- 48 `out` layers: shape `(48, 96)` — Block.out (96→48)
- 1 `LastLayer`: shape `(1, 48)` — **piece 85**

**Architecture** (`source.py`): 48 residual blocks + LastLayer. Each block: `x + out(ReLU(inp(x)))`. No normalization. All blocks share in_dim=48, hidden_dim=96.

**Permutation format:** `[block0_inp, block0_out, block1_inp, block1_out, ..., block47_inp, block47_out, 85]`

**Data:** `historical_data.csv` — 10K rows, 48 features + `pred` (exact model output) + `true`. Use `pred` for scoring.

## Current State

**Best MSE: 0.000429** (target: ~0). BREAKTHROUGH: transpose-cosine pairing solved the pairing problem (43/48 were wrong). SA on ordering-only drops MSE 800x. Permutation pending second SA run.

## Key Insights

- **PAIRING SOLVED: cosine(W_inp.T, W_out) gives 48/48 correct pairings.** Z=-43.8, Cohen's d=-18.6, perfect separation (weakest correct -0.27 vs strongest incorrect -0.06). See `notes/idea_S_transpose_cosine_pairing.md`.
- **No normalization** → each block sees position-dependent input distribution → permutation recoverable from data
- **`pred` is an oracle** — apply block + LastLayer, compare to pred. Directly scores correctness.
- **Ordering-only SA converges rapidly** once pairings are fixed: 0.81 → 0.00043 in 10 min.
- **Early positions most sensitive** — gradient norm r=-0.98 with position
- **500 samples TOO NOISY.** Use 2000+ or screen+verify.

## What Doesn't Work (don't re-test)

- All weight-space pairwise signals (spectral, Frobenius, trace, chain compat, bias norms, row/col norm correlation, SVD alignment, CCA, dead neuron, row/col cosine) → random or weakly above random (best: mean rank 19.7/48 vs random 23.5). See `notes/weight_space_pairing.md`.
- Partial scoring (prefix + block + LastLayer, no suffix) → "dominant pair" artifact
- Gradient alignment (∂MSE/∂x_m) → same dominant-pair problem
- Per-sample error analysis → diffuse, no signal
- Position-0 signals (MSE, correction magnitude, variance ratios) → random
- ReLU activation rates → narrow range, no discrimination
- 3-cycle search (34,592 rotations) → 0 improvements from 0.39
- LNS with greedy repair → reconstructs same local min
- ILS with small perturbation → recovers to worse min
- Differentiable relaxation → soft weight mixing exploits ReLU (soft MSE drops while hard MSE blows up). Don't retry.
- First-order decomposition → corrections are 28% of X, far too nonlinear (MSE 4.64 vs actual 0.39)

## Results Table

| Solver | MSE | One-liner |
|--------|-----|-----------|
| **Transpose-cosine pairing + SA** | **0.000429** | BREAKTHROUGH. Correct pairings + ordering SA. Still improving. |
| Greedy re-pairing + SA | 0.3399 | Previous best. Wrong pairings. |
| Alternating opt (ordering SA) | 0.3497 | Ordering-only SA, wrong pairings. |
| Window K=5 + relocation | 0.3820 | Broke K≤4 plateau. |
| Cyclic search (window K=3,4) | 0.3907 | Previous best |
| Local search relocation | 0.3919 | From 0.396 |
| Window search K=4 | 0.396 | Sliding window reorder |
| SA + pairing mutations | 0.440 | From oracle greedy start |
| Oracle greedy | 1.986 | Greedy trap after pos ~20 |
| Hungarian/spectral/BPE/norm | 1.2–343 | Various, all far worse |

## Approaches Tested (details in notes/)

- **Oracle greedy** → MSE=1.986. Classic greedy trap. `notes/idea_CD_greedy_insert_sa.md`
- **SA + local search** → 1.986→0.440→0.408→0.396→0.392. Pairing mutations beat ordering-only SA. `notes/idea_CD_greedy_insert_sa.md`
- **Window search** → 0.396. K=4 all-permutations in sliding windows. `scripts/window_search.py`
- **Cyclic search** → 0.3907. Window K=3,4 from 0.3919. 3-cycles found nothing. `notes/idea_I_cyclic_search.md`
- **Position likelihood** → confirms 1-opt local min. 39/48 pairs rank #1 among 2304. `notes/idea_B_position_likelihood.md`
- **Constraint elimination** → full-suffix scoring discriminative (rank 7/2304), partial useless. `notes/idea_A_constraint_elimination.md`
- **Reverse greedy** → MSE=0.984. Positions 28-47 high-confidence (18/20 agree with SA). `notes/reverse_greedy_analysis.md`
- **Spectral pairing** → falsified, ranks ~random. `notes/idea_E_spectral_pairing.md`
- **Math analysis** → R²=0.50, gradient sensitivity r=-0.98, all weight signals random. `notes/mathematical_structure_analysis.md`
- **Backward peeling (multi-context, fixed pairings)** → no consensus at pos 47 with 10 contexts, 2000 samples, 6 swaps. Context-sensitive. `notes/idea_M_backward_peeling.md`

## In Progress (DO NOT TOUCH)

- **Greedy insert + SA** — `scripts/greedy_insert_sa.py`, `notes/fast_multistart_sa.md`
- **Beam search with suffix scoring** — `scripts/beam_search_suffix.py`, `notes/beam_search_suffix_scoring.md`
- **Transpose-cosine pairing + ordering SA** — `scripts/transpose_cosine_sa.py`, `notes/idea_S_transpose_cosine_pairing.md`. BREAKTHROUGH: cosine(W_inp.T, W_out) gives 48/48 uncontested pairings at 5-9 sigma. Only 5/48 overlap with current solution. SA on ordering with new pairings in progress.

## Ideas to Explore

Pick one, check `notes/` to make sure nobody's working on it, create a note, then go.

### Idea J: Beam Search with Full-Suffix Scoring
Build chain from scratch instead of optimizing from a local min. At each position k, score all candidate blocks using the full chain: `prefix[0..k-1] + candidate + suffix[k+1..47] + LastLayer` vs `pred`. The suffix comes from current best solution's remaining blocks. Key insight: full-suffix scoring has mean rank 7/2304 — highly discriminative. Start backward from position 47 where suffix=LastLayer is trivially exact, then grow backward. Beam width B=10-100 to avoid greedy traps. 48 steps × B beams × ~48 candidates = feasible on CPU. See `notes/beam_search_suffix_scoring.md` (may be in progress — check first).

### Idea M: Backward Peeling with Multi-Context Validation
Convert optimization → constraint satisfaction by proving which block goes where. For each position (starting from 47 backward), test all 2304 (inp,out) pairs across 20+ different random prefixes (generated by perturbing current best with 5-10 random swaps). If the same pair wins #1 across ALL prefixes regardless of prefix → it's CERTAIN at that position. If a pair never ranks top-50 → IMPOSSIBLE there. Store in `constraints.json`. Lock CERTAIN positions, repeat backward. Cost: ~8 min/position, ~6 hours for all 48. Can be done incrementally — every fact discovered permanently narrows the search space.

### Idea N: Monotonic MSE Constraint
In the correct solution, partial MSE (apply LastLayer after each block, compare to pred) should decrease at every position — each block should improve the representation. Current solution has ~50% increasing transitions. Use this as: (a) a hard constraint in beam search (prune candidates that increase MSE), (b) a penalty term in SA objective (λ × num_increases), or (c) a filter for validating candidate solutions. Strong structural constraint that no solver has exploited.

### Idea O: GPU-Targeted Approaches (if GPU available)
Several approaches are bottlenecked by CPU: exhaustive 2-swap (all C(48,2)²≈1.3M simultaneous swap pairs — CPU: hours, GPU: minutes), large-scale SA (100K+ iters with all move types on full 10K data), beam search from scratch (B=100, 48 steps). If you have GPU access, these are highest priority.

### Idea P: Mathematical Structure / Elegant Solution
The puzzle says "no normalization" is the key. 10K samples, 394 bits of entropy, ~1000× overdetermined. There should be an elegant solution. Concrete testable hypotheses:

1. **Pairwise commutativity as ordering signal.** For blocks a, b, compute ||chain(a,b,x) - chain(b,a,x)|| on data. Blocks that DON'T commute are likely adjacent/close in the correct ordering (they interact strongly). Blocks that commute well are likely far apart (non-interacting). Build a "non-commutativity graph" and extract ordering from it.

2. **Correction magnitude ordering.** The gradient norm anti-correlates with position (r=-0.98). If corrections ||f_k(x)|| decrease with depth, sort blocks by correction magnitude. But must measure at correct input distribution, not raw X. **Bootstrap:** sort by correction on raw X (rough ordering), recompute inputs at each position, re-sort. Iterate until convergence.

3. **Weight deviation from initialization.** Kaiming init has known statistics (variance = 2/fan_in). Measure how much each block's weights deviate from expected init distribution. Earlier blocks (larger gradients) should deviate more. This gives a depth signal without needing data.

4. **Jacobian structure.** The Jacobian of the full chain dOutput/dInput = Π(I + J_k). For the correct ordering, this product should have specific structure (e.g., close to identity, smooth eigenvalue spectrum). Measure Jacobian quality for candidate orderings.

5. **Input distribution shift detection.** Without normalization, block k was trained on a specific input distribution (output of blocks 0..k-1 on training data). If we can estimate what distribution each block "expects" (from its weight statistics), we can match blocks to positions.

### Idea R: Alternating Optimization (Decouple Pairing + Ordering)
Key insight: pairing and ordering are coupled problems. Decouple them:
1. **Phase A:** Freeze pairings, run ordering-only SA (block swaps, relocation). Smooth landscape.
2. **Phase B:** Freeze ordering, exhaustive re-pairing sweep (try all out-swaps, inp-swaps). Or Hungarian on cost matrix.
3. **Repeat** until no improvement across a full A+B round.
Why it could work: "SA on pairing only" found 0 improvements, but that's because pairing is co-adapted with current ordering. Changing ordering first breaks pairing local min, and vice versa. Standard technique for decomposable optimization.
Variants: (a) simple alternating, (b) Hungarian re-pairing per round, (c) large perturbation between rounds, (d) multi-start.

### Other Untested Ideas
- **LNS with SA repair** — destroy K random positions, rebuild with SA (not greedy, which just reconstructs the same local min). Scripts exist in `scripts/lns_solver.py`.
- **Multi-solver cross-referencing** — run multiple solvers (oracle greedy, greedy insert, reverse greedy, SA from different starts). Where they AGREE on a placement = high confidence. Fix agreements, search only over disagreements.
- **Correction ratio `||f(x)||/||x||` as depth signal** — blocks may apply smaller corrections at deeper positions. If ratio correlates with depth, it's an ordering signal independent of data.
- **Bias vector clustering** — biases encode position-dependent offsets from training. Blocks at similar depths may have similar bias patterns. Cluster and use as ordering constraint.
- **Window K=6+** — K=5 broke through K≤4 plateau. K=6 (720 permutations per window) is 6× more expensive but may find improvements K=5 misses. Diminishing returns likely but cheap to test.
- **Ant colony optimization** — different metaheuristic that builds solutions constructively (vs SA's perturbative). Could discover different solution structures.

## Repo Structure

- `source.py` — model architecture
- `pieces/piece_*.pth` — 97 layer state dicts
- `historical_data.csv` — 10K training rows
- `best_solution.txt` — current best (NEVER written by scripts)
- `scripts/` — experiment scripts (self-contained, runnable)
- `notes/` — exploration logs (one per idea)
- `scripts/oracle_greedy.py` — reference for loading pieces/data patterns

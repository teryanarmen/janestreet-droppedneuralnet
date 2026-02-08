# Plan: Puzzle Visualization & Solver Notebook

## Context
Jane Street puzzle: a 97-piece neural network (48 residual Blocks × 2 linear layers + 1 LastLayer) has been disassembled into individual `nn.Linear` layers. We need to find the correct permutation (ordering of piece indices 0–96) that reconstructs the original model. We have historical data with inputs (48 features) and the model's original predictions (`pred` column) to verify against.

**Key facts:**
- 48 pieces are `inp` layers (weight shape `96×48`, i.e. 48→96)
- 48 pieces are `out` layers (weight shape `48×96`, i.e. 96→48)
- 1 piece is the `LastLayer` (weight shape `1×48`, piece 85)
- Each Block = 1 `inp` + ReLU + 1 `out`, with a residual skip connection
- The correct sequence is: [Block₁.inp, Block₁.out, Block₂.inp, Block₂.out, ..., Block₄₈.inp, Block₄₈.out, LastLayer]
- Files: `pieces/piece_0.pth` – `piece_96.pth`, `historical_data.csv`, `source.py`

## Deliverable
A single Jupyter notebook: `solve.ipynb`

## Notebook Structure

### Cell 0: Setup & Data Loading
- Import torch, numpy, matplotlib, csv
- Load all 97 pieces, classify into `inp_pieces`, `out_pieces`, `last_piece`
- Load historical data → X (10k×48), pred, true arrays

### Section 1: Weight Fingerprints
**Goal:** Visualize per-piece statistics that may correlate with position in the chain.

- **Cell 1a:** Compute stats for every piece: Frobenius norm, bias norm, weight std, singular value spectrum (max, min, condition number)
- **Cell 1b:** Bar charts of inp pieces sorted by norm, out pieces sorted by norm (annotated with piece IDs)
- **Cell 1c:** Singular value spectra overlaid — color-coded by norm rank to see if norm correlates with spectral shape
- **Cell 1d:** Scatter: norm vs bias norm, norm vs condition number — labeled with piece IDs

### Section 2: Pairwise Compatibility Scores
**Goal:** For every (inp_i, out_j) pair, measure how well they function as a Block.

- **Cell 2a:** Define compatibility metric — feed a batch of historical X through `residual + out(ReLU(inp(x)))` and measure:
  - Output variance (should stay close to input variance for a stable residual)
  - MSE between input and output (small = stable residual)
  - Could also measure: how much the residual correction magnitude is relative to the input
- **Cell 2b:** Compute 48×48 compatibility matrix
- **Cell 2c:** Heatmap of the compatibility matrix (with piece ID labels)
- **Cell 2d:** For each inp piece, show its top-3 most compatible out pieces (and vice versa). Highlight cases where the best match is unambiguous (one clear winner)

### Section 3: Activation Flow Probing
**Goal:** Identify which pieces are early vs late in the chain by feeding raw data through them.

- **Cell 3a:** For each inp piece, feed raw X through it, apply ReLU, measure: output mean, std, % dead neurons (fraction of outputs ≤ 0 before ReLU)
- **Cell 3b:** Rank inp pieces by "how well they handle raw input" — pieces that produce reasonable activations on raw data are likely early
- **Cell 3c:** Iterative probing: take the best first-layer candidate, run X through it (as a full Block with its best-matched out piece), then probe which inp piece works best on that transformed data → builds an approximate ordering

### Section 4: BPE-Style Greedy Solver
**Goal:** Build the full permutation by iteratively merging the best pairs.

- **Cell 4a:** Algorithm:
  1. Start with 48 inp units and 48 out units
  2. Compute pairwise compatibility for all (inp, out) pairs → form 48 Blocks by greedy matching (Hungarian algorithm or greedy best-match)
  3. Now we have 48 Blocks. Compute pairwise "chainability" — for blocks A and B, feed X through A then B and measure stability
  4. Greedily merge adjacent blocks (BPE-style): find the pair that works best together, merge into a unit, repeat until we have one chain
- **Cell 4b:** Run the solver, output the candidate permutation
- **Cell 4c:** Verify by running the full chain on historical X and comparing to `pred` column (MSE / correlation)

### Section 5: Norm-Based Ordering Solver
**Goal:** Use weight statistics alone to guess the ordering.

- **Cell 5a:** Hypothesis: earlier blocks have larger norms. Sort blocks (from Section 4's pairing) by average weight norm
- **Cell 5b:** Verify against `pred`

### Section 6: Activation-Based Sequential Solver
**Goal:** Build the chain one layer at a time by probing which piece works best next.

- **Cell 6a:** Start with raw X. For each of the 48 Blocks, run X through it and measure output quality (variance stability, no explosion/collapse)
- **Cell 6b:** Pick the best Block for position 1. Update X by running through that Block. Repeat for positions 2–48
- **Cell 6c:** This is a greedy sequential approach — verify against `pred`

### Section 7: Comparison & Final Answer
- **Cell 7a:** Compare MSE/correlation of all three solver outputs vs `pred`
- **Cell 7b:** Output the best permutation as a comma-separated string

## Verification
- Run the winning permutation's full forward pass on all 10k historical inputs
- Compare output to `pred` column — should get near-zero MSE and correlation ≈ 1.0
- Format as comma-separated indices for submission

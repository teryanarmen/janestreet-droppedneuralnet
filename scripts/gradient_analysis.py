"""Gradient-based block analysis.

Novel approach: use backpropagation through the current solution to compute
the desired direction of change at each intermediate state. Then compare
this to what each candidate block actually does. Blocks whose corrections
align with the gradient are "correct" for that position.

Also explores: differentiable relaxation prototype, per-position gradient
sensitivity analysis, and block-position compatibility via gradient alignment.
"""

import torch
import torch.nn.functional as F
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    inp_pieces = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_pieces = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, inp_pieces, out_pieces, last_piece

def load_data():
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred

def block_forward(x, W_inp, b_inp, W_out, b_out):
    h = F.linear(x, W_inp, b_inp)
    h = F.relu(h)
    h = F.linear(h, W_out, b_out)
    return x + h

pieces, inp_pieces, out_pieces, last_piece = load_pieces()
X_full, pred_full = load_data()

# Subsample for speed
N = 2000
X = X_full[:N]
pred = pred_full[:N]

W_last = pieces[last_piece]['weight']
b_last = pieces[last_piece]['bias']

best_perm_str = "86,32,61,40,16,83,50,66,81,12,27,17,4,96,64,8,31,24,77,36,1,90,18,63,0,67,15,46,35,19,87,92,14,26,42,6,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,28,75,10,72,37,22,58,89,95,80,44,70,41,82,23,57,69,71,84,51,39,29,68,47,13,11,85"
best_perm = list(map(int, best_perm_str.split(',')))

# Extract current pairings
current_pairs = []
for pos in range(48):
    inp_idx = best_perm[2 * pos]
    out_idx = best_perm[2 * pos + 1]
    current_pairs.append((inp_idx, out_idx))

# =====================================================================
# PART 1: GRADIENT ANALYSIS
# Compute gradient of MSE w.r.t. intermediate states
# =====================================================================
print("=" * 70)
print("PART 1: GRADIENT-BASED BLOCK ASSIGNMENT ANALYSIS")
print("=" * 70)

# Forward pass with gradient tracking
# We need gradients at each intermediate state x_m
x_states = []
x = X.clone().requires_grad_(False)
x_states.append(x.clone())

# First, compute forward pass and cache states
with torch.no_grad():
    for pos in range(48):
        inp_idx, out_idx = current_pairs[pos]
        x = block_forward(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'],
                         pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x_states.append(x.clone())

# Now, for each position, compute gradient ∂MSE/∂x_m
# MSE = mean((W_last @ x_48 + b_last - pred)^2)
# We compute this by running the suffix from position m
print("\nComputing gradient at each intermediate state...")

grad_norms = []
grad_alignment_scores = {}  # (position, block_idx) -> alignment score

for m in range(48):
    # Run suffix from position m to get final output
    x_m = x_states[m].clone().requires_grad_(True)
    x = x_m
    for pos in range(m, 48):
        inp_idx, out_idx = current_pairs[pos]
        x = block_forward(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'],
                         pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    output = F.linear(x, W_last, b_last).squeeze(-1)
    mse = ((output - pred) ** 2).mean()
    mse.backward()

    grad = x_m.grad  # shape (N, 48) — gradient ∂MSE/∂x_m
    grad_norm = grad.norm(dim=1).mean().item()
    grad_norms.append(grad_norm)

    if m < 5 or m >= 43:
        print(f"  Position {m:2d}: ||∂MSE/∂x_m|| = {grad_norm:.6f}")
    elif m == 5:
        print(f"  ... (positions 5-42 omitted)")

    # For each candidate block, compute its correction at x_m
    # and measure alignment with the negative gradient (desired direction)
    neg_grad = -grad  # direction that decreases MSE

    with torch.no_grad():
        for block_idx in range(48):
            inp_idx, out_idx = current_pairs[block_idx]
            correction = block_forward(x_states[m], pieces[inp_idx]['weight'],
                                      pieces[inp_idx]['bias'],
                                      pieces[out_idx]['weight'],
                                      pieces[out_idx]['bias']) - x_states[m]

            # Cosine similarity between correction and negative gradient
            cos_sim = F.cosine_similarity(correction, neg_grad, dim=1).mean().item()
            # Inner product (magnitude-weighted alignment)
            inner_prod = (correction * neg_grad).sum(dim=1).mean().item()

            grad_alignment_scores[(m, block_idx)] = {
                'cos_sim': cos_sim,
                'inner_prod': inner_prod,
            }

# Analyze: for each position, which block has the best gradient alignment?
print("\nGradient alignment analysis:")
print("For each position, which block's correction best aligns with -∇MSE?")
print("(Current block is shown with '*')")
print()

mismatches = 0
for m in range(48):
    # Rank blocks by inner product at position m
    block_scores = [(b, grad_alignment_scores[(m, b)]['inner_prod'])
                    for b in range(48)]
    block_scores.sort(key=lambda x: x[1], reverse=True)

    best_block = block_scores[0][0]
    current_rank = [i for i, (b, _) in enumerate(block_scores) if b == m][0] + 1

    if current_rank != 1:
        mismatches += 1

    if m < 10 or m >= 40 or current_rank > 5:
        marker = " ***MISMATCH***" if current_rank > 3 else ""
        print(f"  Position {m:2d}: best=block {best_block:2d} (ip={block_scores[0][1]:+.6f}), "
              f"current=block {m:2d} (rank {current_rank}, ip={grad_alignment_scores[(m, m)]['inner_prod']:+.6f}){marker}")

print(f"\n  Mismatches (current block not rank 1): {mismatches}/48")

# =====================================================================
# PART 2: COSINE SIMILARITY MATRIX — block-position compatibility
# =====================================================================
print("\n" + "=" * 70)
print("PART 2: GRADIENT-BASED COMPATIBILITY MATRIX")
print("=" * 70)

# Build a 48x48 matrix where entry (m, k) = gradient alignment of block k at position m
compat_matrix = np.zeros((48, 48))
for m in range(48):
    for k in range(48):
        compat_matrix[m, k] = grad_alignment_scores[(m, k)]['inner_prod']

# For each position, rank blocks by compatibility
print("\nGradient alignment ranks (which block should go where?):")
from scipy.optimize import linear_sum_assignment

# Hungarian algorithm: find optimal assignment maximizing total alignment
cost_matrix = -compat_matrix  # negate for minimization
row_ind, col_ind = linear_sum_assignment(cost_matrix)

print(f"Hungarian optimal assignment (maximize gradient alignment):")
hungarian_pairs = list(zip(row_ind, col_ind))
agreement = sum(1 for m, k in hungarian_pairs if m == k)
print(f"  Agreement with current ordering: {agreement}/48")
print(f"  Total alignment (Hungarian): {compat_matrix[row_ind, col_ind].sum():.4f}")
print(f"  Total alignment (current):    {sum(compat_matrix[m, m] for m in range(48)):.4f}")

# Show the reassignment
if agreement < 48:
    print(f"\n  Proposed reassignments:")
    for m, k in hungarian_pairs:
        if m != k:
            current_score = compat_matrix[m, m]
            proposed_score = compat_matrix[m, k]
            print(f"    Position {m:2d}: current block {m:2d} (score={current_score:+.4f}) "
                  f"→ block {k:2d} (score={proposed_score:+.4f})")

# =====================================================================
# PART 3: EVALUATE THE HUNGARIAN REORDERING
# =====================================================================
print("\n" + "=" * 70)
print("PART 3: EVALUATE HUNGARIAN GRADIENT-ALIGNED ORDERING")
print("=" * 70)

# Build new permutation from Hungarian assignment
new_ordering = [0] * 48
for m, k in hungarian_pairs:
    new_ordering[m] = k

new_perm = []
for pos in range(48):
    block_idx = new_ordering[pos]
    inp_idx, out_idx = current_pairs[block_idx]
    new_perm.append(inp_idx)
    new_perm.append(out_idx)
new_perm.append(last_piece)

# Evaluate on full data
with torch.no_grad():
    x = X_full.clone()
    for pos in range(48):
        inp_idx = new_perm[2 * pos]
        out_idx = new_perm[2 * pos + 1]
        x = block_forward(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'],
                         pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    output = F.linear(x, W_last, b_last).squeeze(-1)
    new_mse = ((output - pred_full) ** 2).mean().item()

print(f"Current best MSE:           {0.3919:.6f}")
print(f"Gradient-aligned MSE:       {new_mse:.6f}")
print(f"Improvement:                {0.3919 - new_mse:+.6f}")

if new_mse < 0.3919:
    print(f"\n*** IMPROVEMENT FOUND! ***")
    print(f"New permutation: {','.join(map(str, new_perm))}")

# =====================================================================
# PART 4: IDENTIFY BLOCKS WITH WRONG GRADIENT DIRECTION
# =====================================================================
print("\n" + "=" * 70)
print("PART 4: BLOCKS PUSHING IN WRONG DIRECTION")
print("=" * 70)

# A block is "pushing wrong" if its correction has NEGATIVE inner product
# with the negative gradient (i.e., it's increasing MSE at its position)
print("Blocks whose correction opposes the gradient direction:")
wrong_direction = []
for m in range(48):
    ip = grad_alignment_scores[(m, m)]['inner_prod']
    cos = grad_alignment_scores[(m, m)]['cos_sim']
    if ip > 0:  # positive inner product with -grad means decreasing MSE
        status = "GOOD"
    else:
        status = "BAD"
        wrong_direction.append(m)
    if status == "BAD" or m < 5 or m >= 43:
        print(f"  Block {m:2d} at position {m:2d}: inner_prod={ip:+.6f}, "
              f"cos_sim={cos:+.4f} [{status}]")

print(f"\nBlocks pushing wrong: {len(wrong_direction)}/48")
if wrong_direction:
    print(f"Indices: {wrong_direction}")

# =====================================================================
# PART 5: DIFFERENTIABLE RELAXATION PROTOTYPE
# =====================================================================
print("\n" + "=" * 70)
print("PART 5: DIFFERENTIABLE RELAXATION (ordering only)")
print("=" * 70)

def sinkhorn(log_alpha, n_iter=20, tau=1.0):
    """Sinkhorn normalization to get doubly stochastic matrix."""
    log_alpha = log_alpha / tau
    for _ in range(n_iter):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=0, keepdim=True)
    return torch.exp(log_alpha)

def soft_forward(X, pairs, log_alpha, tau=1.0, n_sinkhorn=20):
    """Forward pass with soft permutation for ordering."""
    P = sinkhorn(log_alpha, n_sinkhorn, tau)  # (48, 48) doubly stochastic
    # P[k, m] = probability that block k goes at position m
    # At position m: correction = Σ_k P[k, m] * f_k(x_m)

    x = X
    for m in range(48):
        weights = P[:, m]  # (48,) — weight for each block at position m

        # Compute weighted correction
        total_correction = torch.zeros_like(x)
        for k in range(48):
            if weights[k].item() < 1e-6:
                continue  # skip negligible contributions
            inp_idx, out_idx = pairs[k]
            h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
            h = F.relu(h)
            correction = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
            total_correction = total_correction + weights[k] * correction

        x = x + total_correction

    return F.linear(x, W_last, b_last).squeeze(-1)

# Initialize log_alpha near current solution (identity permutation after reindexing)
# Block k is currently at position k
log_alpha = torch.zeros(48, 48, requires_grad=True)
# Set diagonal to large value to start near current solution
with torch.no_grad():
    log_alpha.data = torch.eye(48) * 10.0  # strong bias toward current ordering

# Use a small subset for speed
N_sub = 500
X_sub = X_full[:N_sub]
pred_sub = pred_full[:N_sub]

optimizer = torch.optim.Adam([log_alpha], lr=0.1)

print(f"Running differentiable relaxation on {N_sub} samples...")
print(f"Starting from current best solution (identity permutation)...")

tau_start = 2.0
tau_end = 0.1
n_steps = 30  # Quick prototype

best_diff_mse = float('inf')
best_log_alpha = None

for step in range(n_steps):
    tau = tau_start * (tau_end / tau_start) ** (step / max(1, n_steps - 1))
    optimizer.zero_grad()

    output = soft_forward(X_sub, current_pairs, log_alpha, tau=tau, n_sinkhorn=15)
    loss = ((output - pred_sub) ** 2).mean()
    loss.backward()

    optimizer.step()

    mse_val = loss.item()
    if mse_val < best_diff_mse:
        best_diff_mse = mse_val
        best_log_alpha = log_alpha.data.clone()

    if step % 5 == 0:
        P = sinkhorn(log_alpha.data, 20, tau)
        max_per_row = P.max(dim=1).values.mean().item()
        print(f"  Step {step:3d}: tau={tau:.3f}, MSE={mse_val:.6f}, "
              f"mean_max_weight={max_per_row:.3f}")

# Extract hard permutation from best soft solution
print(f"\nBest soft MSE: {best_diff_mse:.6f}")
P_final = sinkhorn(best_log_alpha, 50, tau_end)
hard_perm = P_final.argmax(dim=1).numpy()  # For each block k, which position m?

# Check if it's a valid permutation
is_valid_perm = len(set(hard_perm)) == 48
print(f"Valid permutation: {is_valid_perm}")

if is_valid_perm:
    # Build the actual permutation
    # hard_perm[k] = m means block k goes at position m
    inv_perm = [0] * 48
    for k, m in enumerate(hard_perm):
        inv_perm[m] = k

    diff_perm = []
    for pos in range(48):
        block_idx = inv_perm[pos]
        inp_idx, out_idx = current_pairs[block_idx]
        diff_perm.append(inp_idx)
        diff_perm.append(out_idx)
    diff_perm.append(last_piece)

    with torch.no_grad():
        x = X_full.clone()
        for pos in range(48):
            inp_idx = diff_perm[2 * pos]
            out_idx = diff_perm[2 * pos + 1]
            x = block_forward(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'],
                             pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        output = F.linear(x, W_last, b_last).squeeze(-1)
        diff_mse_full = ((output - pred_full) ** 2).mean().item()

    print(f"Hard permutation MSE (full data): {diff_mse_full:.6f}")
    print(f"Current best MSE:                 {0.3919:.6f}")

    changes = sum(1 for k in range(48) if hard_perm[k] != k)
    print(f"Blocks moved: {changes}/48")
else:
    print("Soft solution didn't converge to a valid permutation")
    print(f"Number of unique positions assigned: {len(set(hard_perm))}")

# =====================================================================
# PART 6: PER-POSITION CONTRIBUTION TO FINAL ERROR
# =====================================================================
print("\n" + "=" * 70)
print("PART 6: PER-POSITION ERROR CONTRIBUTION (gradient magnitude)")
print("=" * 70)

# The gradient norm at each position tells us how sensitive the final MSE
# is to changes at that position. Large gradient = this position matters a lot.
print("Gradient norm by position (sensitivity of MSE to state changes):")
print("Positions with high gradient norm are where changes matter most.")
print()

sorted_by_grad = sorted(enumerate(grad_norms), key=lambda x: x[1], reverse=True)
print("Top 10 most sensitive positions:")
for rank, (pos, gnorm) in enumerate(sorted_by_grad[:10]):
    print(f"  Position {pos:2d}: ||∇MSE|| = {gnorm:.6f}")

print("\nBottom 5 least sensitive positions:")
for pos, gnorm in sorted_by_grad[-5:]:
    print(f"  Position {pos:2d}: ||∇MSE|| = {gnorm:.6f}")

# Correlation between gradient norm and position
pos_range = np.arange(48)
corr = np.corrcoef(pos_range, grad_norms)[0, 1]
print(f"\nCorrelation(position, gradient_norm): {corr:.4f}")
print("(Negative = later positions are less sensitive, which is expected)")

# =====================================================================
# PART 7: EXPLORE PAIRING VIA GRADIENT
# =====================================================================
print("\n" + "=" * 70)
print("PART 7: PAIRING ANALYSIS VIA GRADIENT")
print("=" * 70)

# For each position, try all 2304 (inp, out) combinations and score by
# gradient alignment. Compare with current pairing.
print("For each position, scoring ALL 2304 (inp, out) pairs by gradient alignment...")
print("(Using cached gradients from Part 1)")
print()

# Compute corrections for ALL (inp, out) pairs at each position
# This is expensive, so we only do a few key positions
key_positions = [pos for pos, _ in sorted_by_grad[:8]]  # Top 8 most sensitive
print(f"Analyzing positions: {key_positions}")

for m in key_positions:
    # Get the negative gradient at position m
    x_m = x_states[m].clone().requires_grad_(True)
    x = x_m
    for pos in range(m, 48):
        inp_idx, out_idx = current_pairs[pos]
        x = block_forward(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'],
                         pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    output = F.linear(x, W_last, b_last).squeeze(-1)
    mse_val = ((output - pred) ** 2).mean()
    mse_val.backward()
    neg_grad = -x_m.grad  # (N, 48)

    # Try all (inp, out) pairs
    pair_scores = []
    with torch.no_grad():
        for inp_idx in inp_pieces:
            h = F.linear(x_states[m], pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
            h = F.relu(h)
            for out_idx in out_pieces:
                correction = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
                ip = (correction * neg_grad).sum(dim=1).mean().item()
                pair_scores.append((inp_idx, out_idx, ip))

    pair_scores.sort(key=lambda x: x[2], reverse=True)

    # Find current pair's rank
    current_inp, current_out = current_pairs[m]
    current_rank = next(i for i, (inp, out, _) in enumerate(pair_scores)
                       if inp == current_inp and out == current_out) + 1

    print(f"\n  Position {m:2d} (current: inp={current_inp}, out={current_out}):")
    print(f"    Current pair rank: {current_rank}/2304")
    print(f"    Top 3 pairs by gradient alignment:")
    for i, (inp, out, score) in enumerate(pair_scores[:3]):
        is_current = " (CURRENT)" if inp == current_inp and out == current_out else ""
        print(f"      {i+1}. inp={inp:2d}, out={out:2d}: score={score:+.6f}{is_current}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

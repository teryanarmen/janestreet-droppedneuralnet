"""Gradient norm analysis for block position assignment.

Novel approach: exploit training convergence. The model was trained to minimize
MSE(output, true). At convergence, the gradient of this loss w.r.t. each block's
weights is ~zero when the block is at its correct position. At wrong positions,
the gradient should be non-zero.

This uses `true` (ground truth) as target, NOT `pred` (model output).
All previous approaches used `pred`.

Also: first-order approximation test to check how much ordering matters,
and second-order interaction matrix.

Usage: python3 scripts/gradient_order_analysis.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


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
        header = next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    true = torch.tensor(data[:, 49])
    return X, pred, true


def parse_current_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                return list(map(int, line.split(":")[1].strip().split(",")))
    raise ValueError("No permutation found")


def main():
    print("=== Gradient & Order Analysis ===\n")
    t_total = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_all, pred_all, true_all = load_data()
    current_perm = parse_current_solution()

    block_pairs = []
    for i in range(48):
        block_pairs.append((current_perm[2 * i], current_perm[2 * i + 1]))

    W_last = pieces[last_piece]['weight']
    b_last = pieces[last_piece]['bias']

    # Subsample for speed
    N = 1000
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_all), N, replace=False)
    X = X_all[sub_idx]
    pred = pred_all[sub_idx]
    true = true_all[sub_idx]

    # ============================================================
    # Analysis 1: First-Order Approximation
    # ============================================================
    print("--- Analysis 1: First-Order Approximation ---")
    print("Does ordering matter? If first-order approx is close to pred,")
    print("then ordering only affects second-order terms.\n")

    with torch.no_grad():
        # Zeroth order: just X through LastLayer
        out_0 = F.linear(X, W_last, b_last).squeeze(-1)
        mse_0 = ((out_0 - pred) ** 2).mean().item()
        print(f"  Zero-th order (X -> LastLayer): MSE = {mse_0:.6f}")

        # First order: X + sum of all corrections (on raw X)
        total_correction = torch.zeros_like(X)
        for inp_idx, out_idx in block_pairs:
            h = F.relu(F.linear(X, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            correction = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
            total_correction += correction

        out_1 = F.linear(X + total_correction, W_last, b_last).squeeze(-1)
        mse_1 = ((out_1 - pred) ** 2).mean().item()
        print(f"  First order (X + Σ corrections): MSE = {mse_1:.6f}")

        # Current solution
        x = X.clone()
        for inp_idx, out_idx in block_pairs:
            h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        out_curr = F.linear(x, W_last, b_last).squeeze(-1)
        mse_curr = ((out_curr - pred) ** 2).mean().item()
        print(f"  Current solution (48 blocks): MSE = {mse_curr:.6f}")

        mse_true = ((out_curr - true) ** 2).mean().item()
        print(f"  Current solution vs true: MSE = {mse_true:.6f}")

        # How much of the prediction comes from first-order?
        corr_01 = torch.corrcoef(torch.stack([out_1, pred]))[0, 1].item()
        corr_0 = torch.corrcoef(torch.stack([out_0, pred]))[0, 1].item()
        print(f"  Correlation with pred: zero={corr_0:.4f}, first={corr_01:.4f}")

        # Per-block first-order contributions
        print(f"\n  Per-block first-order MSE contributions:")
        contributions = []
        for bi, (inp_idx, out_idx) in enumerate(block_pairs):
            h = F.relu(F.linear(X, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            correction = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
            delta_out = F.linear(correction, W_last, b_last).squeeze(-1)
            magnitude = delta_out.abs().mean().item()
            contributions.append((bi, magnitude))
        contributions.sort(key=lambda x: -x[1])
        for bi, mag in contributions[:10]:
            print(f"    Block {bi:2d}: |δ_output| = {mag:.4f}")
        print(f"    ... (48 total)")

    # ============================================================
    # Analysis 2: Gradient Norm Matrix (using `true` as target)
    # ============================================================
    print(f"\n--- Analysis 2: Gradient Norm Matrix (target=true) ---")
    print("For each block b at each position k, compute gradient of")
    print("MSE(output, true) w.r.t. block b's weights.\n")

    # Precompute prefix states (no grad)
    with torch.no_grad():
        prefix_states = [X.clone()]
        x = X.clone()
        for bi in range(48):
            inp_idx, out_idx = block_pairs[bi]
            h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
            prefix_states.append(x.clone())

    grad_norm_matrix = np.zeros((48, 48))  # [block_b, position_k]
    mse_matrix = np.zeros((48, 48))

    for k in range(48):
        t0 = time.time()
        x_prefix = prefix_states[k].detach()

        for b in range(48):
            inp_idx, out_idx = block_pairs[b]

            # Clone weights with grad tracking
            W_inp = pieces[inp_idx]['weight'].detach().clone().requires_grad_(True)
            b_inp = pieces[inp_idx]['bias'].detach().clone().requires_grad_(True)
            W_out = pieces[out_idx]['weight'].detach().clone().requires_grad_(True)
            b_out = pieces[out_idx]['bias'].detach().clone().requires_grad_(True)

            # Forward through block b (with grad)
            x = x_prefix.clone()
            h = F.relu(F.linear(x, W_inp, b_inp))
            x = x + F.linear(h, W_out, b_out)

            # Forward through suffix (current solution's blocks k+1..47)
            for sk in range(k + 1, 48):
                s_inp, s_out = block_pairs[sk]
                h = F.relu(F.linear(x, pieces[s_inp]['weight'], pieces[s_inp]['bias']))
                x = x + F.linear(h, pieces[s_out]['weight'], pieces[s_out]['bias'])

            # Output + Loss (vs true!)
            output = F.linear(x, W_last, b_last).squeeze(-1)
            loss = ((output - true) ** 2).mean()

            # Record MSE
            mse_matrix[b, k] = loss.item()

            # Backward
            loss.backward()

            # Gradient norm
            gn = 0.0
            for p in [W_inp, b_inp, W_out, b_out]:
                if p.grad is not None:
                    gn += p.grad.norm().item() ** 2
            grad_norm_matrix[b, k] = np.sqrt(gn)

        elapsed = time.time() - t0
        if k % 8 == 0 or k == 47:
            print(f"  Position {k:2d} done ({elapsed:.1f}s)")

    # ============================================================
    # Analysis 3: Interpret the gradient norm matrix
    # ============================================================
    print(f"\n--- Analysis 3: Gradient Norm Matrix Interpretation ---")

    # For each block, find the position with minimum gradient norm
    print("\nBlock -> Best position (min grad norm) vs current position:")
    n_agree = 0
    for b in range(48):
        best_k = np.argmin(grad_norm_matrix[b])
        current_k = b  # In current solution, block b is at position b
        agree = "✓" if best_k == current_k else "✗"
        if best_k == current_k:
            n_agree += 1
        grad_at_current = grad_norm_matrix[b, current_k]
        grad_at_best = grad_norm_matrix[b, best_k]
        if best_k != current_k:
            print(f"  Block {b:2d}: best_pos={best_k:2d} (grad={grad_at_best:.4f}) "
                  f"current_pos={current_k:2d} (grad={grad_at_current:.4f}) {agree}")
    print(f"\n  Agreement: {n_agree}/48 blocks at min-gradient position")

    # For each position, find the block with minimum gradient norm
    print("\nPosition -> Best block (min grad norm) vs current block:")
    n_pos_agree = 0
    for k in range(48):
        best_b = np.argmin(grad_norm_matrix[:, k])
        current_b = k
        if best_b == current_b:
            n_pos_agree += 1
    print(f"  Agreement: {n_pos_agree}/48 positions have min-gradient block = current block")

    # Rank of current block at each position (by gradient norm)
    ranks_grad = []
    ranks_mse = []
    for k in range(48):
        sorted_by_grad = np.argsort(grad_norm_matrix[:, k])
        rank_grad = np.where(sorted_by_grad == k)[0][0]
        ranks_grad.append(rank_grad)

        sorted_by_mse = np.argsort(mse_matrix[:, k])
        rank_mse = np.where(sorted_by_mse == k)[0][0]
        ranks_mse.append(rank_mse)

    print(f"\n  Current block rank distribution (0=best, 47=worst):")
    print(f"    By gradient norm: mean={np.mean(ranks_grad):.1f}, "
          f"median={np.median(ranks_grad):.0f}, "
          f"rank-1: {sum(1 for r in ranks_grad if r == 0)}/48")
    print(f"    By MSE(true):     mean={np.mean(ranks_mse):.1f}, "
          f"median={np.median(ranks_mse):.0f}, "
          f"rank-1: {sum(1 for r in ranks_mse if r == 0)}/48")

    # Hungarian algorithm on gradient norm matrix
    from scipy.optimize import linear_sum_assignment
    row_ind, col_ind = linear_sum_assignment(grad_norm_matrix)
    hungarian_grad_order = list(col_ind)
    n_hungarian_agree = sum(1 for b, k in enumerate(hungarian_grad_order) if b == k)
    print(f"\n  Hungarian (min total grad norm): {n_hungarian_agree}/48 agree with current")

    # Evaluate the Hungarian assignment
    with torch.no_grad():
        x = X_all.clone()
        for k in range(48):
            bi = row_ind[k]  # block assigned to position col_ind[k]
            # Actually, linear_sum_assignment minimizes sum of cost[i, j]
            # row_ind[i] = i (block i), col_ind[i] = position for block i
            pass

        # Build the ordering: position k gets block hungarian_order[k]
        # We need the inverse: for each position k, which block?
        pos_to_block = [0] * 48
        for b, k in zip(row_ind, col_ind):
            pos_to_block[k] = b

        x = X_all.clone()
        for k in range(48):
            bi = pos_to_block[k]
            inp_idx, out_idx = block_pairs[bi]
            h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        out = F.linear(x, W_last, b_last).squeeze(-1)
        hungarian_mse = ((out - pred_all) ** 2).mean().item()

    print(f"  Hungarian ordering MSE (vs pred): {hungarian_mse:.6f}")
    print(f"  Hungarian ordering: {pos_to_block}")

    # Also try Hungarian on MSE matrix
    row_ind2, col_ind2 = linear_sum_assignment(mse_matrix)
    pos_to_block2 = [0] * 48
    for b, k in zip(row_ind2, col_ind2):
        pos_to_block2[k] = b

    with torch.no_grad():
        x = X_all.clone()
        for k in range(48):
            bi = pos_to_block2[k]
            inp_idx, out_idx = block_pairs[bi]
            h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        out = F.linear(x, W_last, b_last).squeeze(-1)
        hungarian_mse2 = ((out - pred_all) ** 2).mean().item()

    n_agree2 = sum(1 for b, k in zip(row_ind2, col_ind2) if b == k)
    print(f"\n  Hungarian (min total MSE[true]): {n_agree2}/48 agree with current")
    print(f"  Hungarian MSE(true) ordering MSE (vs pred): {hungarian_mse2:.6f}")

    # ============================================================
    # Analysis 4: Correlation between grad norm and position error
    # ============================================================
    print(f"\n--- Analysis 4: Grad norm vs position quality ---")
    # For the current solution, compute gradient norms on the diagonal
    diag_grads = [grad_norm_matrix[b, b] for b in range(48)]
    diag_mses = [mse_matrix[b, b] for b in range(48)]

    # What's the gradient norm if we use `pred` instead of `true`?
    print(f"  Diagonal grad norms (current block at current position):")
    print(f"    Mean: {np.mean(diag_grads):.4f}, Std: {np.std(diag_grads):.4f}")
    print(f"    Min: {np.min(diag_grads):.4f}, Max: {np.max(diag_grads):.4f}")

    # Correlation between diagonal gradient and position
    positions = np.arange(48)
    corr_grad_pos = np.corrcoef(positions, diag_grads)[0, 1]
    print(f"    Correlation(position, grad_norm): {corr_grad_pos:.4f}")

    # Compare: for each block, is the diagonal (current position) the min-grad position?
    diag_is_min = sum(1 for b in range(48) if np.argmin(grad_norm_matrix[b]) == b)
    print(f"    Diagonal is min grad: {diag_is_min}/48")

    # ============================================================
    # Analysis 5: Greedy assignment by gradient norm
    # ============================================================
    print(f"\n--- Analysis 5: Greedy ordering by gradient norm ---")

    # Greedy: for each position 0..47, pick the block with lowest gradient
    # norm among remaining blocks
    used = set()
    greedy_order = []
    for k in range(48):
        best_b = None
        best_gn = float('inf')
        for b in range(48):
            if b not in used and grad_norm_matrix[b, k] < best_gn:
                best_gn = grad_norm_matrix[b, k]
                best_b = b
        greedy_order.append(best_b)
        used.add(best_b)

    with torch.no_grad():
        x = X_all.clone()
        for bi in greedy_order:
            inp_idx, out_idx = block_pairs[bi]
            h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
            x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        out = F.linear(x, W_last, b_last).squeeze(-1)
        greedy_mse = ((out - pred_all) ** 2).mean().item()

    n_greedy_agree = sum(1 for i, b in enumerate(greedy_order) if b == i)
    print(f"  Greedy order: {greedy_order}")
    print(f"  Greedy MSE (vs pred): {greedy_mse:.6f}")
    print(f"  Agreement with current: {n_greedy_agree}/48")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Current solution MSE (vs pred): {mse_curr:.6f}")
    print(f"First-order approx MSE:         {mse_1:.6f}")
    print(f"Hungarian (grad norm) MSE:       {hungarian_mse:.6f}")
    print(f"Hungarian (MSE true) MSE:        {hungarian_mse2:.6f}")
    print(f"Greedy (grad norm) MSE:          {greedy_mse:.6f}")
    print(f"\nTotal time: {time.time() - t_total:.0f}s")


if __name__ == "__main__":
    main()

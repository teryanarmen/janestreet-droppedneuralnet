#!/usr/bin/env python3
"""Idea B: Position Likelihood Scoring.

For each block and each position in the chain, measure how well that block
functions at that position (using the current best solution as context).
Produces a 48x48 MSE matrix that can be used as a cost matrix for Hungarian
assignment, as a diagnostic, or as soft constraints for SA.

Usage: python3 scripts/position_likelihood.py
"""

import sys
import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import os
import time

# Unbuffered output
print = lambda *args, **kwargs: (sys.stdout.write(' '.join(map(str, args)) + kwargs.get('end', '\n')), sys.stdout.flush())

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location="cpu", weights_only=True)
        pieces[i] = sd
    inp_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (96, 48))
    out_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (48, 96))
    last_id = [i for i, sd in pieces.items() if sd["weight"].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_id


def load_data():
    import csv
    with open(CSV_PATH, "r") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_best_solution():
    with open(BEST_PATH, "r") as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]
    return pairs, mse


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]["weight"], pieces[inp_idx]["bias"])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]["weight"], pieces[out_idx]["bias"])
    return x + h


def compute_prefix(X, pairs, pieces):
    """Compute prefix activations: prefix[k] = activation after blocks 0..k-1."""
    prefix = [None] * (len(pairs) + 1)
    prefix[0] = X
    for k in range(len(pairs)):
        prefix[k + 1] = block_forward(prefix[k], pieces, pairs[k][0], pairs[k][1])
    return prefix


@torch.no_grad()
def compute_position_likelihood_matrix(pairs, pieces, last_id, X, pred):
    """Compute 48x48 MSE matrix: entry (b, k) = MSE when block b is at position k."""
    last_sd = pieces[last_id]
    n = len(pairs)
    prefix = compute_prefix(X, pairs, pieces)
    mse_matrix = np.zeros((n, n))

    for pos in range(n):
        x_at = prefix[pos]
        for b in range(n):
            inp_i, out_i = pairs[b]
            x_after = block_forward(x_at, pieces, inp_i, out_i)
            x = x_after
            for k in range(pos + 1, n):
                x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
            out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
            mse_matrix[b, pos] = ((out - pred) ** 2).mean().item()
        if (pos + 1) % 8 == 0:
            print(f"  Position {pos + 1}/48 done")

    return mse_matrix


@torch.no_grad()
def evaluate_pairs(pairs, pieces, last_id, X, pred):
    last_sd = pieces[last_id]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def iterative_1opt(pairs, pieces, last_id, X, pred, max_rounds=10):
    """1-opt: exhaustively try all swaps, take best improvement per round."""
    print("\n=== Iterative 1-opt Local Search ===")
    current_pairs = list(pairs)
    current_mse = evaluate_pairs(current_pairs, pieces, last_id, X, pred)
    print(f"  Starting MSE: {current_mse:.6f}")
    last_sd = pieces[last_id]

    for rnd in range(max_rounds):
        t_rnd = time.time()
        best_improvement = 0
        best_move = None
        best_new_pairs = None

        prefix = compute_prefix(X, current_pairs, pieces)

        # Evaluate a candidate swap, recomputing only from position min_pos
        def try_swap(test_pairs, min_pos):
            x = prefix[min_pos]
            for k in range(min_pos, 48):
                x = block_forward(x, pieces, test_pairs[k][0], test_pairs[k][1])
            out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
            return ((out - pred) ** 2).mean().item()

        # Block swaps (ordering)
        for i in range(48):
            for j in range(i + 1, 48):
                tp = list(current_pairs)
                tp[i], tp[j] = tp[j], tp[i]
                new_mse = try_swap(tp, i)
                improvement = current_mse - new_mse
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_move = f"swap_block({i},{j})"
                    best_new_pairs = tp

        # Inp swaps (pairing)
        for i in range(48):
            for j in range(i + 1, 48):
                tp = list(current_pairs)
                tp[i] = (current_pairs[j][0], current_pairs[i][1])
                tp[j] = (current_pairs[i][0], current_pairs[j][1])
                new_mse = try_swap(tp, i)
                improvement = current_mse - new_mse
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_move = f"swap_inp({i},{j})"
                    best_new_pairs = tp

        # Out swaps (pairing)
        for i in range(48):
            for j in range(i + 1, 48):
                tp = list(current_pairs)
                tp[i] = (current_pairs[i][0], current_pairs[j][1])
                tp[j] = (current_pairs[j][0], current_pairs[i][1])
                new_mse = try_swap(tp, i)
                improvement = current_mse - new_mse
                if improvement > best_improvement:
                    best_improvement = improvement
                    best_move = f"swap_out({i},{j})"
                    best_new_pairs = tp

        elapsed = time.time() - t_rnd
        if best_improvement > 1e-8:
            current_pairs = best_new_pairs
            current_mse = current_mse - best_improvement
            print(f"  Round {rnd + 1}: {best_move}, improvement={best_improvement:.6f}, "
                  f"MSE={current_mse:.6f} ({elapsed:.1f}s)")
        else:
            print(f"  Round {rnd + 1}: no improvement found — local optimum ({elapsed:.1f}s)")
            break

    return current_pairs, current_mse


def analyze_and_report(mse_matrix, pairs, pieces, last_id, X, pred):
    """Analyze the 48x48 block-level MSE matrix and report findings."""
    n = mse_matrix.shape[0]

    print("\n=== Block-Level Position Likelihood Analysis ===\n")

    # Diagonal = current solution's MSE at each position
    diag = np.array([mse_matrix[b, b] for b in range(n)])
    print(f"Current solution MSE per position (diagonal of matrix):")
    print(f"  Mean: {diag.mean():.4f}, Std: {diag.std():.4f}")
    print(f"  Range: [{diag.min():.4f}, {diag.max():.4f}]")

    # For each position: rank of current block among all 48 candidates
    ranks = []
    for pos in range(n):
        col = mse_matrix[:, pos]
        rank = (col < col[pos]).sum() + 1
        ranks.append(rank)
    ranks = np.array(ranks)
    print(f"\nCurrent block's rank at its position (1=best):")
    print(f"  Mean rank: {ranks.mean():.1f}, Median: {np.median(ranks):.0f}")
    print(f"  Rank 1 (already best): {(ranks == 1).sum()}/48")
    print(f"  Rank <=3: {(ranks <= 3).sum()}/48")
    print(f"  Rank <=5: {(ranks <= 5).sum()}/48")
    print(f"  Rank >10: {(ranks > 10).sum()}/48")

    # Best block per position
    best_per_pos = np.argmin(mse_matrix, axis=0)
    best_mse_per_pos = np.min(mse_matrix, axis=0)
    n_agree = (best_per_pos == np.arange(n)).sum()
    print(f"\nBest block per position agrees with current: {n_agree}/48")

    # Best position per block
    best_pos_per_block = np.argmin(mse_matrix, axis=1)
    n_agree_block = (best_pos_per_block == np.arange(n)).sum()
    print(f"Best position per block agrees with current: {n_agree_block}/48")

    # Mutual best: block b is best for position b AND position b is best for block b
    mutual_best = 0
    for b in range(n):
        if best_per_pos[b] == b and best_pos_per_block[b] == b:
            mutual_best += 1
    print(f"Mutual best (block best for pos AND pos best for block): {mutual_best}/48")

    # Positions where current is NOT rank 1
    print(f"\nPositions where current block is NOT the best:")
    for pos in range(n):
        if ranks[pos] > 1:
            best_b = best_per_pos[pos]
            print(f"  pos {pos:>2d}: rank={ranks[pos]:>2d}, current MSE={mse_matrix[pos, pos]:.4f}, "
                  f"best=block {best_b:>2d} (MSE={best_mse_per_pos[pos]:.4f}, "
                  f"delta={mse_matrix[pos, pos] - best_mse_per_pos[pos]:.4f})")

    # Peakedness: gap between best and 2nd-best
    gaps = []
    for pos in range(n):
        sorted_col = np.sort(mse_matrix[:, pos])
        gaps.append(sorted_col[1] - sorted_col[0])
    gaps = np.array(gaps)
    print(f"\nPeakedness (gap between 1st and 2nd best block per position):")
    print(f"  Mean gap: {gaps.mean():.4f}, Std: {gaps.std():.4f}")
    print(f"  Min gap: {gaps.min():.6f} (pos {gaps.argmin()} — most ambiguous)")
    print(f"  Max gap: {gaps.max():.4f} (pos {gaps.argmax()} — most certain)")

    # Hungarian assignment
    print("\n=== Hungarian Assignment (minimize total MSE) ===")
    row_ind, col_ind = linear_sum_assignment(mse_matrix)
    mapping = {c: r for r, c in zip(row_ind, col_ind)}  # pos -> block_idx
    hungarian_pairs = [pairs[mapping[pos]] for pos in range(n)]

    n_hungarian_agree = sum(1 for r, c in zip(row_ind, col_ind) if r == c)
    print(f"  Agrees with current: {n_hungarian_agree}/48")
    print(f"  Hungarian total: {mse_matrix[row_ind, col_ind].sum():.4f}")
    print(f"  Current total: {sum(mse_matrix[b, b] for b in range(n)):.4f}")

    # Disagreements
    print(f"  Disagreements:")
    for r, c in zip(row_ind, col_ind):
        if r != c:
            print(f"    pos {c:>2d}: Hungarian says block {r:>2d} "
                  f"(MSE {mse_matrix[r, c]:.4f} vs current {mse_matrix[c, c]:.4f})")

    # Evaluate Hungarian solution
    hungarian_mse = evaluate_pairs(hungarian_pairs, pieces, last_id, X, pred)
    print(f"\n  Hungarian full-chain MSE: {hungarian_mse:.6f}")

    return hungarian_pairs, hungarian_mse, ranks


def save_if_best(pairs, mse, last_id, method):
    current_best = float('inf')
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
    if mse < current_best:
        perm = []
        for inp_idx, out_idx in pairs:
            perm.append(inp_idx)
            perm.append(out_idx)
        perm.append(last_id)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** NEW BEST: MSE={mse:.6f} ({method})")
        return True
    return False


def main():
    t0 = time.time()
    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, LastLayer={last_id}")
    print(f"Data: {len(X)} rows x {X.shape[1]} features")

    current_pairs, current_mse = load_best_solution()
    print(f"Current best: MSE={current_mse:.6f}")

    verified_mse = evaluate_pairs(current_pairs, pieces, last_id, X, pred)
    print(f"Verified MSE: {verified_mse:.6f}")

    # ─── Step 1: Compute or load block-level position likelihood matrix ───
    matrix_path = os.path.join(ROOT, "position_likelihood_matrix.npy")
    if os.path.exists(matrix_path):
        print(f"\nLoading existing matrix from {matrix_path}")
        block_mse_matrix = np.load(matrix_path)
        # Verify it matches current solution by checking diagonal
        # (If best_solution changed, matrix is stale)
        print(f"  Matrix shape: {block_mse_matrix.shape}")
    else:
        print("\n=== Step 1: Computing Block-Level Position Likelihood Matrix ===")
        t1 = time.time()
        block_mse_matrix = compute_position_likelihood_matrix(
            current_pairs, pieces, last_id, X, pred)
        np.save(matrix_path, block_mse_matrix)
        print(f"  Computed and saved in {time.time() - t1:.1f}s")

    # ─── Step 2: Analyze matrix ───
    hungarian_pairs, hungarian_mse, position_ranks = analyze_and_report(
        block_mse_matrix, current_pairs, pieces, last_id, X, pred)
    save_if_best(hungarian_pairs, hungarian_mse, last_id, "pos_likelihood_hungarian")

    # ─── Step 3: 1-opt local search from current best ───
    # Use subsampled data for speed, verify on full data
    print("\n=== Step 3: 1-opt Local Search (full data) ===")
    t3 = time.time()
    opt_pairs, opt_mse = iterative_1opt(current_pairs, pieces, last_id, X, pred)
    print(f"  1-opt result: MSE={opt_mse:.6f} ({time.time() - t3:.1f}s)")
    saved = save_if_best(opt_pairs, opt_mse, last_id, "pos_likelihood_1opt")

    # ─── Step 4: If Hungarian differs, try 1-opt from Hungarian ───
    if hungarian_mse < verified_mse * 2:  # Only if Hungarian is reasonable
        print("\n=== Step 4: 1-opt from Hungarian reordering ===")
        t4 = time.time()
        hun_opt, hun_opt_mse = iterative_1opt(hungarian_pairs, pieces, last_id, X, pred)
        print(f"  Hungarian + 1-opt: MSE={hun_opt_mse:.6f} ({time.time() - t4:.1f}s)")
        save_if_best(hun_opt, hun_opt_mse, last_id, "pos_likelihood_hungarian_1opt")

    # ─── Step 5: Recompute matrix from best found solution if it changed ───
    final_pairs = opt_pairs if opt_mse <= hungarian_mse else hungarian_pairs
    final_mse = min(opt_mse, hungarian_mse)
    if final_mse < verified_mse - 0.001:
        print(f"\n=== Step 5: Recomputing matrix from improved solution ===")
        block_mse_matrix2 = compute_position_likelihood_matrix(
            final_pairs, pieces, last_id, X, pred)
        np.save(matrix_path, block_mse_matrix2)
        _, hungarian_mse2, _ = analyze_and_report(
            block_mse_matrix2, final_pairs, pieces, last_id, X, pred)

    total = time.time() - t0
    print(f"\n=== Done ({total:.0f}s total) ===")


if __name__ == "__main__":
    main()

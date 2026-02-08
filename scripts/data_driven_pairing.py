"""Data-Driven Pairing — solve inp/out matching using correction statistics.

For each of the 48×48 = 2,304 candidate (inp_i, out_j) pairs, computes
data-driven statistics on the correction out(ReLU(inp(x))). Uses these
to build cost matrices and solves the assignment problem via Hungarian algorithm.

Does NOT write to best_solution.txt. Prints results to stdout.

Usage: python3 scripts/data_driven_pairing.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
from scipy.optimize import linear_sum_assignment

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
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def load_current_pairing():
    """Load current best solution's pairing for comparison."""
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                break
    # Extract pairs: (perm[0], perm[1]), (perm[2], perm[3]), ...
    pairs = set()
    for k in range(0, len(perm) - 1, 2):
        pairs.add((perm[k], perm[k+1]))
    return pairs


@torch.no_grad()
def compute_all_pair_stats(X, pieces, inp_pieces, out_pieces):
    """Compute correction statistics for all 2304 (inp, out) pairs."""
    n_inp = len(inp_pieces)
    n_out = len(out_pieces)
    N = X.shape[0]

    # Pre-compute all inp activations: ReLU(inp(x))
    print("Pre-computing inp activations...")
    inp_activations = {}
    for i, inp_idx in enumerate(inp_pieces):
        h = F.linear(X, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h_relu = F.relu(h)
        inp_activations[inp_idx] = h_relu
        # Also store pre-ReLU for activation fraction
        inp_activations[f"{inp_idx}_pre"] = h

    # Metrics: 48×48 cost matrices
    correction_norm = np.zeros((n_inp, n_out))        # mean ||correction||²
    correction_std = np.zeros((n_inp, n_out))          # std of ||correction|| across samples
    correction_mean_abs = np.zeros((n_inp, n_out))     # mean |correction| element-wise
    relu_frac = np.zeros((n_inp, n_out))               # fraction of ReLU activations
    correction_to_input = np.zeros((n_inp, n_out))     # ||correction|| / ||x||
    correction_x_corr = np.zeros((n_inp, n_out))       # correlation of correction with x
    correction_rank_approx = np.zeros((n_inp, n_out))  # effective rank of correction matrix

    x_norms = torch.norm(X, dim=1)  # (N,)

    print("Computing pair statistics...")
    for i, inp_idx in enumerate(inp_pieces):
        h_relu = inp_activations[inp_idx]
        h_pre = inp_activations[f"{inp_idx}_pre"]

        # ReLU activation fraction for this inp (averaged over samples)
        act_frac = (h_pre > 0).float().mean().item()

        for j, out_idx in enumerate(out_pieces):
            # Correction: out(ReLU(inp(x)))
            corr = F.linear(h_relu, pieces[out_idx]['weight'], pieces[out_idx]['bias'])

            # 1. Correction norm (mean squared norm)
            corr_norms = torch.norm(corr, dim=1)  # (N,)
            correction_norm[i, j] = (corr_norms ** 2).mean().item()

            # 2. Std of correction norms
            correction_std[i, j] = corr_norms.std().item()

            # 3. Mean absolute correction (element-wise)
            correction_mean_abs[i, j] = corr.abs().mean().item()

            # 4. ReLU activation fraction
            relu_frac[i, j] = act_frac  # same for all out_j given inp_i

            # 5. Correction-to-input ratio
            ratio = corr_norms / (x_norms + 1e-8)
            correction_to_input[i, j] = ratio.mean().item()

            # 6. Correlation between correction and x
            # Flatten and compute Pearson correlation
            corr_flat = corr.mean(dim=0)  # average correction vector (48,)
            x_flat = X.mean(dim=0)  # average x vector (48,)
            corr_centered = corr_flat - corr_flat.mean()
            x_centered = x_flat - x_flat.mean()
            denom = (corr_centered.norm() * x_centered.norm() + 1e-8)
            correction_x_corr[i, j] = (corr_centered @ x_centered / denom).item()

        if (i + 1) % 10 == 0:
            print(f"  {i+1}/{n_inp} inp pieces done")

    metrics = {
        'correction_norm': correction_norm,
        'correction_std': correction_std,
        'correction_mean_abs': correction_mean_abs,
        'correction_to_input': correction_to_input,
        'correction_x_corr': correction_x_corr,
    }
    return metrics


def evaluate_metric(name, cost_matrix, inp_pieces, out_pieces, current_pairs, minimize=True):
    """Run Hungarian algorithm and compare to current solution."""
    n = len(inp_pieces)

    if minimize:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)

    hungarian_pairs = set()
    for r, c in zip(row_ind, col_ind):
        hungarian_pairs.add((inp_pieces[r], out_pieces[c]))

    overlap = hungarian_pairs & current_pairs
    n_match = len(overlap)

    # Also compute rank of each current pair within the metric
    ranks = []
    for inp_idx, out_idx in current_pairs:
        i = inp_pieces.index(inp_idx)
        j = out_pieces.index(out_idx)
        val = cost_matrix[i, j]
        if minimize:
            rank = (cost_matrix[i, :] < val).sum() + 1
        else:
            rank = (cost_matrix[i, :] > val).sum() + 1
        ranks.append(rank)

    mean_rank = np.mean(ranks)
    n_rank1 = sum(1 for r in ranks if r == 1)

    print(f"\n{'='*60}")
    print(f"Metric: {name} ({'minimize' if minimize else 'maximize'})")
    print(f"  Hungarian matches current: {n_match}/48")
    print(f"  Mean rank of current pairs: {mean_rank:.1f}/48")
    print(f"  #Rank-1 (current pair is best): {n_rank1}/48")
    print(f"  Cost matrix range: [{cost_matrix.min():.4f}, {cost_matrix.max():.4f}]")

    # Show separation: compare correct vs incorrect pair distributions
    correct_vals = []
    incorrect_vals = []
    for i, inp_idx in enumerate(inp_pieces):
        for j, out_idx in enumerate(out_pieces):
            if (inp_idx, out_idx) in current_pairs:
                correct_vals.append(cost_matrix[i, j])
            else:
                incorrect_vals.append(cost_matrix[i, j])

    correct_vals = np.array(correct_vals)
    incorrect_vals = np.array(incorrect_vals)
    print(f"  Correct pairs:   mean={correct_vals.mean():.4f}, std={correct_vals.std():.4f}")
    print(f"  Incorrect pairs: mean={incorrect_vals.mean():.4f}, std={incorrect_vals.std():.4f}")

    # Effect size (Cohen's d)
    pooled_std = np.sqrt((correct_vals.std()**2 + incorrect_vals.std()**2) / 2)
    if pooled_std > 0:
        cohens_d = (correct_vals.mean() - incorrect_vals.mean()) / pooled_std
        print(f"  Cohen's d: {cohens_d:.3f} (>0.8 is large effect)")

    return hungarian_pairs, n_match, mean_rank


@torch.no_grad()
def main():
    print("=== Data-Driven Pairing Analysis ===\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    current_pairs = load_current_pairing()

    print(f"inp pieces: {len(inp_pieces)}, out pieces: {len(out_pieces)}")
    print(f"Data: {X.shape[0]} samples × {X.shape[1]} features")
    print(f"Current solution has {len(current_pairs)} pairs")

    # Compute all statistics
    metrics = compute_all_pair_stats(X, pieces, inp_pieces, out_pieces)

    # Evaluate each metric
    results = {}
    for name, matrix in metrics.items():
        # Try both minimize and maximize
        _, n_min, rank_min = evaluate_metric(
            f"{name} (min)", matrix, inp_pieces, out_pieces, current_pairs, minimize=True)
        _, n_max, rank_max = evaluate_metric(
            f"{name} (max)", matrix, inp_pieces, out_pieces, current_pairs, minimize=False)
        results[name] = {
            'min_match': n_min, 'min_rank': rank_min,
            'max_match': n_max, 'max_rank': rank_max,
        }

    # Summary table
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'Metric':<25} {'Min Match':>10} {'Min Rank':>10} {'Max Match':>10} {'Max Rank':>10}")
    print("-" * 65)
    for name, r in results.items():
        print(f"{name:<25} {r['min_match']:>10}/48 {r['min_rank']:>10.1f} "
              f"{r['max_match']:>10}/48 {r['max_rank']:>10.1f}")

    # Find best metric
    best_name = max(results, key=lambda k: max(results[k]['min_match'], results[k]['max_match']))
    best_dir = 'min' if results[best_name]['min_match'] >= results[best_name]['max_match'] else 'max'
    best_match = results[best_name][f'{best_dir}_match']
    print(f"\nBest metric: {best_name} ({best_dir}), {best_match}/48 matches with current solution")

    # If best metric is strong, print the full pairing
    if best_match >= 30:
        matrix = metrics[best_name]
        minimize = (best_dir == 'min')
        if minimize:
            row_ind, col_ind = linear_sum_assignment(matrix)
        else:
            row_ind, col_ind = linear_sum_assignment(-matrix)

        print(f"\nHungarian optimal pairing ({best_name}, {best_dir}):")
        for r, c in zip(row_ind, col_ind):
            inp_idx = inp_pieces[r]
            out_idx = out_pieces[c]
            marker = "✓" if (inp_idx, out_idx) in current_pairs else "✗"
            print(f"  {marker} inp={inp_idx:>2d}, out={out_idx:>2d}  (cost={matrix[r,c]:.4f})")


if __name__ == "__main__":
    main()

"""Data-Driven Pairing v2 — comprehensive metric search.

Tests many more metrics for inp/out pairing:
1. Effective matrix spectral properties (using data-dependent ReLU masks)
2. Correction PCA / effective rank
3. Zero-input response
4. Subspace alignment (SVD of inp vs out in hidden space)
5. Bias-derived metrics
6. Correction coherence across samples

Does NOT write to best_solution.txt.

Usage: python3 scripts/data_driven_pairing_v2.py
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
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                break
    pairs = set()
    for k in range(0, len(perm) - 1, 2):
        pairs.add((perm[k], perm[k+1]))
    return pairs


def evaluate_metric(name, cost_matrix, inp_pieces, out_pieces, current_pairs, minimize=True):
    """Run Hungarian and compare to current solution. Returns match count."""
    if minimize:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)

    hungarian_pairs = set()
    for r, c in zip(row_ind, col_ind):
        hungarian_pairs.add((inp_pieces[r], out_pieces[c]))

    overlap = hungarian_pairs & current_pairs
    n_match = len(overlap)

    # Rank of current pairs
    ranks = []
    for inp_idx, out_idx in current_pairs:
        i = inp_pieces.index(inp_idx)
        j = out_pieces.index(out_idx)
        val = cost_matrix[i, j]
        if minimize:
            rank = int((cost_matrix[i, :] < val).sum()) + 1
        else:
            rank = int((cost_matrix[i, :] > val).sum()) + 1
        ranks.append(rank)

    mean_rank = np.mean(ranks)
    n_rank1 = sum(1 for r in ranks if r == 1)

    # Cohen's d
    correct_vals, incorrect_vals = [], []
    for i, inp_idx in enumerate(inp_pieces):
        for j, out_idx in enumerate(out_pieces):
            if (inp_idx, out_idx) in current_pairs:
                correct_vals.append(cost_matrix[i, j])
            else:
                incorrect_vals.append(cost_matrix[i, j])
    correct_vals = np.array(correct_vals)
    incorrect_vals = np.array(incorrect_vals)
    pooled_std = np.sqrt((correct_vals.std()**2 + incorrect_vals.std()**2) / 2)
    cohens_d = (correct_vals.mean() - incorrect_vals.mean()) / (pooled_std + 1e-10)

    return n_match, mean_rank, n_rank1, cohens_d, hungarian_pairs


@torch.no_grad()
def main():
    print("=== Data-Driven Pairing v2 — Comprehensive Metric Search ===\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    current_pairs = load_current_pairing()
    N = X.shape[0]
    n_inp, n_out = len(inp_pieces), len(out_pieces)

    # Use subset for expensive computations
    X_sub = X[:2000]

    # Pre-compute activations and weights
    print("Pre-computing activations...")
    inp_weights = {}
    inp_biases = {}
    out_weights = {}
    out_biases = {}
    inp_acts = {}  # ReLU(inp(X))
    inp_masks = {}  # mean activation mask

    for inp_idx in inp_pieces:
        W = pieces[inp_idx]['weight']  # (96, 48)
        b = pieces[inp_idx]['bias']    # (96,)
        inp_weights[inp_idx] = W
        inp_biases[inp_idx] = b
        h = X_sub @ W.T + b  # (N, 96)
        mask = (h > 0).float()
        inp_acts[inp_idx] = F.relu(h)
        inp_masks[inp_idx] = mask.mean(dim=0)  # (96,) average activation rate

    for out_idx in out_pieces:
        W = pieces[out_idx]['weight']  # (48, 96)
        b = pieces[out_idx]['bias']    # (48,)
        out_weights[out_idx] = W
        out_biases[out_idx] = b

    # ============================================================
    # METRIC 1: Effective matrix spectral properties
    # M = W_out @ diag(mean_mask) @ W_inp  (48x48)
    # ============================================================
    print("\nComputing effective matrix metrics...")
    eff_nuclear = np.zeros((n_inp, n_out))
    eff_spectral = np.zeros((n_inp, n_out))
    eff_rank = np.zeros((n_inp, n_out))
    eff_condition = np.zeros((n_inp, n_out))
    eff_trace_abs = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        W_inp = inp_weights[inp_idx]  # (96, 48)
        mask = inp_masks[inp_idx]     # (96,)
        # Masked inp: diag(mask) @ W_inp = mask[:, None] * W_inp
        masked_inp = mask[:, None] * W_inp  # (96, 48)

        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]  # (48, 96)
            M = W_out @ masked_inp  # (48, 48)
            sv = torch.linalg.svdvals(M)

            eff_nuclear[i, j] = sv.sum().item()
            eff_spectral[i, j] = sv[0].item()
            # Effective rank: exp(entropy of normalized sv²)
            sv_sq = sv ** 2
            p = sv_sq / (sv_sq.sum() + 1e-10)
            entropy = -(p * torch.log(p + 1e-10)).sum()
            eff_rank[i, j] = torch.exp(entropy).item()
            eff_condition[i, j] = (sv[0] / (sv[-1] + 1e-10)).item()
            eff_trace_abs[i, j] = M.abs().trace().item()

    # ============================================================
    # METRIC 2: Correction PCA / effective rank on data
    # ============================================================
    print("Computing correction effective rank...")
    corr_eff_rank = np.zeros((n_inp, n_out))
    corr_top1_var = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        acts = inp_acts[inp_idx]  # (N, 96)
        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]
            b_out = out_biases[out_idx]
            corr = acts @ W_out.T + b_out  # (N, 48)
            # Center
            corr_centered = corr - corr.mean(dim=0, keepdim=True)
            # Singular values of correction matrix
            sv = torch.linalg.svdvals(corr_centered)
            sv_sq = sv ** 2
            p = sv_sq / (sv_sq.sum() + 1e-10)
            entropy = -(p * torch.log(p + 1e-10)).sum()
            corr_eff_rank[i, j] = torch.exp(entropy).item()
            corr_top1_var[i, j] = (sv_sq[0] / (sv_sq.sum() + 1e-10)).item()

        if (i + 1) % 12 == 0:
            print(f"  {i+1}/{n_inp}")

    # ============================================================
    # METRIC 3: Zero-input response
    # δ(0) = W_out @ ReLU(b_inp) + b_out
    # ============================================================
    print("Computing zero-input responses...")
    zero_corr_norm = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        b_inp = inp_biases[inp_idx]
        h0 = F.relu(b_inp)  # (96,)
        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]
            b_out = out_biases[out_idx]
            delta0 = W_out @ h0 + b_out  # (48,)
            zero_corr_norm[i, j] = delta0.norm().item()

    # ============================================================
    # METRIC 4: Subspace alignment (hidden space)
    # SVD of W_inp (96×48): left singular vectors U1 span hidden space
    # SVD of W_out^T (96×48): left singular vectors U2 span hidden space
    # Alignment = ||U1^T @ U2||_F / sqrt(k1 * k2) for top-k
    # ============================================================
    print("Computing subspace alignment...")
    subspace_align_full = np.zeros((n_inp, n_out))
    subspace_align_top10 = np.zeros((n_inp, n_out))

    # Pre-compute SVDs
    inp_U = {}
    out_U = {}
    for inp_idx in inp_pieces:
        U, _, _ = torch.linalg.svd(inp_weights[inp_idx], full_matrices=False)  # U: (96, 48)
        inp_U[inp_idx] = U
    for out_idx in out_pieces:
        # W_out is (48, 96), so W_out^T is (96, 48)
        U, _, _ = torch.linalg.svd(out_weights[out_idx].T, full_matrices=False)  # U: (96, 48)
        out_U[out_idx] = U

    for i, inp_idx in enumerate(inp_pieces):
        U1 = inp_U[inp_idx]  # (96, 48)
        for j, out_idx in enumerate(out_pieces):
            U2 = out_U[out_idx]  # (96, 48)
            # Full alignment
            G = U1.T @ U2  # (48, 48)
            subspace_align_full[i, j] = (G ** 2).sum().item() / 48.0
            # Top-10 alignment
            G10 = U1[:, :10].T @ U2[:, :10]  # (10, 10)
            subspace_align_top10[i, j] = (G10 ** 2).sum().item() / 10.0

    # ============================================================
    # METRIC 5: Bias compatibility
    # ============================================================
    print("Computing bias metrics...")
    bias_dot = np.zeros((n_inp, n_out))  # b_out^T @ mean_correction_direction
    bias_inp_norm = np.zeros((n_inp, n_out))
    bias_out_projected = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        b_inp = inp_biases[inp_idx]  # (96,)
        relu_b = F.relu(b_inp)       # (96,)
        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]  # (48, 96)
            b_out = out_biases[out_idx]   # (48,)

            # How much of b_out is "explained" by W_out @ ReLU(b_inp)?
            proj = W_out @ relu_b  # (48,)
            if proj.norm() > 1e-8:
                cosine = (proj @ b_out) / (proj.norm() * b_out.norm() + 1e-10)
                bias_dot[i, j] = cosine.item()
            bias_inp_norm[i, j] = relu_b.norm().item()

            # Residual of b_out after projecting onto W_out column space
            # (how much of b_out can't be explained by W_out)
            U_out, _, _ = torch.linalg.svd(W_out, full_matrices=False)
            proj_b = U_out @ (U_out.T @ b_out)
            residual = (b_out - proj_b).norm().item()
            bias_out_projected[i, j] = residual

    # ============================================================
    # METRIC 6: Activation-weighted column norm alignment
    # For correct pair: columns of W_out with high activation should have larger norms
    # ============================================================
    print("Computing activation-weight alignment...")
    act_weight_corr = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        act_rate = inp_masks[inp_idx]  # (96,) activation rates
        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]  # (48, 96)
            col_norms = W_out.norm(dim=0)  # (96,) column norms
            # Correlation between activation rate and column norm
            ar = act_rate - act_rate.mean()
            cn = col_norms - col_norms.mean()
            corr = (ar @ cn) / (ar.norm() * cn.norm() + 1e-10)
            act_weight_corr[i, j] = corr.item()

    # ============================================================
    # METRIC 7: Reconstruction coherence
    # Apply block (x + correction), apply LastLayer, measure spread
    # vs applying LastLayer directly. Correct pairs should reduce spread.
    # ============================================================
    print("Computing reconstruction coherence...")
    last_W = pieces[last_piece]['weight']  # (1, 48)
    last_b = pieces[last_piece]['bias']    # (1,)
    baseline_pred = (X_sub @ last_W.T + last_b).squeeze(-1)  # (N,)
    baseline_mse = ((baseline_pred - pred[:2000]) ** 2).mean().item()

    recon_mse_improve = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        acts = inp_acts[inp_idx]  # (N, 96)
        for j, out_idx in enumerate(out_pieces):
            W_out = out_weights[out_idx]
            b_out = out_biases[out_idx]
            corr = acts @ W_out.T + b_out
            x_new = X_sub + corr
            new_pred = (x_new @ last_W.T + last_b).squeeze(-1)
            mse = ((new_pred - pred[:2000]) ** 2).mean().item()
            recon_mse_improve[i, j] = baseline_mse - mse  # positive = improvement

        if (i + 1) % 12 == 0:
            print(f"  {i+1}/{n_inp}")

    # ============================================================
    # Evaluate all metrics
    # ============================================================
    all_metrics = {
        'eff_nuclear': (eff_nuclear, True),
        'eff_spectral': (eff_spectral, True),
        'eff_rank': (eff_rank, True),
        'eff_condition': (eff_condition, True),
        'eff_trace_abs': (eff_trace_abs, True),
        'corr_eff_rank': (corr_eff_rank, True),
        'corr_top1_var': (corr_top1_var, True),
        'zero_corr_norm': (zero_corr_norm, True),
        'subspace_align_full': (subspace_align_full, True),
        'subspace_align_top10': (subspace_align_top10, True),
        'bias_dot': (bias_dot, True),
        'bias_out_projected': (bias_out_projected, True),
        'act_weight_corr': (act_weight_corr, True),
        'recon_mse_improve': (recon_mse_improve, False),  # maximize = minimize is False
    }

    print(f"\n{'='*80}")
    print(f"{'Metric':<25} {'Min':>6} {'Rank':>6} {'#R1':>4} {'d':>7}  |  "
          f"{'Max':>6} {'Rank':>6} {'#R1':>4} {'d':>7}")
    print("-" * 80)

    best_match = 0
    best_name = ""
    best_pairs = None

    for name, (matrix, _) in all_metrics.items():
        n_min, rank_min, r1_min, d_min, pairs_min = evaluate_metric(
            name, matrix, inp_pieces, out_pieces, current_pairs, minimize=True)
        n_max, rank_max, r1_max, d_max, pairs_max = evaluate_metric(
            name, matrix, inp_pieces, out_pieces, current_pairs, minimize=False)

        print(f"{name:<25} {n_min:>5}/48 {rank_min:>5.1f} {r1_min:>4} {d_min:>+7.3f}  |  "
              f"{n_max:>5}/48 {rank_max:>5.1f} {r1_max:>4} {d_max:>+7.3f}")

        for n, pairs in [(n_min, pairs_min), (n_max, pairs_max)]:
            if n > best_match:
                best_match = n
                best_name = name
                best_pairs = pairs

    print(f"\nBest overall: {best_name} with {best_match}/48 matches")

    # ============================================================
    # Also try COMBINED metrics (multiply cost matrices)
    # ============================================================
    print(f"\n{'='*80}")
    print("Combined metrics (element-wise product of normalized matrices)...")

    # Normalize each matrix to [0,1]
    def normalize(m):
        mn, mx = m.min(), m.max()
        if mx - mn < 1e-10:
            return np.zeros_like(m)
        return (m - mn) / (mx - mn)

    # Try a few promising combinations
    combos = [
        ('eff_nuclear * corr_eff_rank', 'eff_nuclear', 'corr_eff_rank'),
        ('eff_spectral * subspace_full', 'eff_spectral', 'subspace_align_full'),
        ('zero_norm * act_corr', 'zero_corr_norm', 'act_weight_corr'),
        ('recon * eff_nuclear', 'recon_mse_improve', 'eff_nuclear'),
    ]

    for combo_name, m1_name, m2_name in combos:
        m1 = normalize(all_metrics[m1_name][0])
        m2 = normalize(all_metrics[m2_name][0])
        combined = m1 * m2

        n_min, rank_min, r1_min, d_min, _ = evaluate_metric(
            combo_name, combined, inp_pieces, out_pieces, current_pairs, minimize=True)
        n_max, rank_max, r1_max, d_max, _ = evaluate_metric(
            combo_name, combined, inp_pieces, out_pieces, current_pairs, minimize=False)

        print(f"{combo_name:<35} min:{n_min}/48 r={rank_min:.1f}  |  max:{n_max}/48 r={rank_max:.1f}")

    # ============================================================
    # Print the "recon_mse_improve" pairing (most promising conceptually)
    # ============================================================
    print(f"\n{'='*80}")
    print("Detailed: recon_mse_improve (maximize) — best pair per inp:")
    matrix = recon_mse_improve
    for i, inp_idx in enumerate(inp_pieces):
        row = matrix[i, :]
        best_j = np.argmax(row)
        best_out = out_pieces[best_j]
        best_val = row[best_j]

        # Find current pair's rank
        for j, out_idx in enumerate(out_pieces):
            if (inp_idx, out_idx) in current_pairs:
                curr_val = row[j]
                curr_rank = int((row > curr_val).sum()) + 1
                marker = "✓" if j == best_j else " "
                print(f"  {marker} inp={inp_idx:>2d}: best_out={best_out:>2d} ({best_val:+.4f}), "
                      f"current_out={out_idx:>2d} rank={curr_rank}/48 ({curr_val:+.4f})")
                break


if __name__ == "__main__":
    main()

"""Linear contribution matching for pairing.

In the linear approximation (ignoring ReLU), each block contributes:
  M_{ij} = W_out_j @ W_inp_i  (48x48 matrix)

The full model is approximately:
  pred ≈ W_last @ (I + Σ M_k) @ x + bias_terms

We can estimate the target sum of M's from the data, then find
the pairing that best matches it.

Also tries: direct contribution through LastLayer:
  v_{ij} = W_last @ W_out_j @ W_inp_i  (1x48 vector)

The pairing that maximizes Σ (target · v_{ij}) is a linear assignment problem.

Does NOT write to best_solution.txt.

Usage: python3 scripts/linear_pairing.py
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


def load_current_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                break
    pairs = set()
    for k in range(0, len(perm) - 1, 2):
        pairs.add((perm[k], perm[k+1]))
    return perm, pairs


def evaluate(name, cost_matrix, inp_pieces, out_pieces, current_pairs, minimize=True):
    if minimize:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    hung_pairs = set()
    for r, c in zip(row_ind, col_ind):
        hung_pairs.add((inp_pieces[r], out_pieces[c]))
    n_match = len(hung_pairs & current_pairs)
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
    return n_match, np.mean(ranks), sum(1 for r in ranks if r == 1), hung_pairs


@torch.no_grad()
def main():
    print("=== Linear Contribution Matching ===\n", flush=True)

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    _, current_pairs = load_current_solution()
    N = X.shape[0]
    n_inp, n_out = len(inp_pieces), len(out_pieces)

    W_last = pieces[last_piece]['weight']  # (1, 48)
    b_last = pieces[last_piece]['bias']    # (1,)

    # ============================================================
    # 1. Estimate target linear model
    # pred ≈ W_eff @ x + b_eff
    # ============================================================
    # Add bias column
    X_aug = torch.cat([X, torch.ones(N, 1)], dim=1)  # (N, 49)
    # Least squares: W_eff @ X_aug^T ≈ pred
    solution = torch.linalg.lstsq(X_aug, pred.unsqueeze(1))
    W_eff = solution.solution.squeeze()  # (49,)
    W_target = W_eff[:48]  # (48,)
    b_target = W_eff[48]

    # Residual after identity (W_last @ x) part
    identity_pred = (X @ W_last.T + b_last).squeeze(-1)
    residual = pred - identity_pred  # (N,)
    R2_identity = 1 - (residual ** 2).sum() / ((pred - pred.mean()) ** 2).sum()
    print(f"R² of identity (just LastLayer): {R2_identity:.4f}")
    print(f"R² of linear model: {1 - ((pred - X_aug @ W_eff.unsqueeze(1)).squeeze() ** 2).sum() / ((pred - pred.mean()) ** 2).sum():.4f}")

    # The blocks' contribution target:
    # pred = W_last @ (x + Σ δ_k) + b_last
    # pred - W_last @ x - b_last = W_last @ Σ δ_k
    # residual = W_last @ Σ δ_k
    # We want: W_last @ Σ (W_out_j @ W_inp_i) @ x ≈ residual (in linear approx)
    # i.e., v_sum @ x ≈ residual, where v_sum = W_last @ Σ M_k (1×48)

    # Estimate v_sum from data
    v_target = torch.linalg.lstsq(X, residual.unsqueeze(1)).solution.squeeze()  # (48,)
    print(f"Target v_sum norm: {v_target.norm():.4f}")
    print(f"W_last: {W_last.squeeze()[:5]}...")

    # ============================================================
    # 2. Compute v_{ij} = W_last @ W_out_j @ W_inp_i for all pairs
    # ============================================================
    print("\nComputing linear contributions...", flush=True)

    # v_{ij} is (48,) for each pair
    v_matrix = torch.zeros(n_inp, n_out, 48)  # (48, 48, 48)
    for i, inp_idx in enumerate(inp_pieces):
        W_inp = pieces[inp_idx]['weight']  # (96, 48)
        for j, out_idx in enumerate(out_pieces):
            W_out = pieces[out_idx]['weight']  # (48, 96)
            # v_{ij} = W_last @ W_out @ W_inp -> (1, 48) @ (48, 96) @ (96, 48) = (1, 48)
            v = (W_last @ W_out @ W_inp).squeeze()  # (48,)
            v_matrix[i, j] = v

    # ============================================================
    # 3. Linear assignment: maximize Σ (v_target · v_{ij})
    # ============================================================
    # Cost matrix: dot product of each v_{ij} with v_target
    dot_products = (v_matrix * v_target.unsqueeze(0).unsqueeze(0)).sum(dim=2)  # (n_inp, n_out)
    dot_np = dot_products.numpy()

    n_match, mean_rank, n_r1, hung_pairs = evaluate(
        "dot(v_target, v_ij)", dot_np, inp_pieces, out_pieces, current_pairs, minimize=False)
    print(f"\ndot(v_target, v_ij) maximize: {n_match}/48 match, rank={mean_rank:.1f}, #R1={n_r1}")

    n_match2, mean_rank2, n_r12, _ = evaluate(
        "dot(v_target, v_ij)", dot_np, inp_pieces, out_pieces, current_pairs, minimize=True)
    print(f"dot(v_target, v_ij) minimize: {n_match2}/48 match, rank={mean_rank2:.1f}, #R1={n_r12}")

    # ============================================================
    # 4. Alternative: use ||v_{ij}|| as cost (bigger = more contribution)
    # ============================================================
    v_norms = v_matrix.norm(dim=2).numpy()  # (n_inp, n_out)
    n_match, mean_rank, n_r1, _ = evaluate(
        "||v_ij||", v_norms, inp_pieces, out_pieces, current_pairs, minimize=True)
    print(f"\n||v_ij|| minimize: {n_match}/48 match, rank={mean_rank:.1f}, #R1={n_r1}")
    n_match, mean_rank, n_r1, _ = evaluate(
        "||v_ij||", v_norms, inp_pieces, out_pieces, current_pairs, minimize=False)
    print(f"||v_ij|| maximize: {n_match}/48 match, rank={mean_rank:.1f}, #R1={n_r1}")

    # ============================================================
    # 5. Use data-dependent: v_ij(x) = W_last @ W_out @ ReLU(W_inp @ x + b_inp) + bias
    # Score: correlation of Σ v_ij(x) with residual across samples
    # ============================================================
    print("\nComputing data-dependent contributions...", flush=True)
    X_sub = X[:2000]
    pred_sub = pred[:2000]
    residual_sub = pred_sub - (X_sub @ W_last.T + b_last).squeeze(-1)

    # For each (inp_i, out_j), compute the contribution through LastLayer
    contrib_corr = np.zeros((n_inp, n_out))
    contrib_mse = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        W_inp = pieces[inp_idx]['weight']
        b_inp = pieces[inp_idx]['bias']
        h = F.relu(X_sub @ W_inp.T + b_inp)  # (N, 96)

        for j, out_idx in enumerate(out_pieces):
            W_out = pieces[out_idx]['weight']
            b_out = pieces[out_idx]['bias']
            corr = h @ W_out.T + b_out  # (N, 48) correction
            # Contribution through LastLayer
            contrib = (corr @ W_last.T).squeeze(-1)  # (N,)

            # Correlation with residual
            c = torch.corrcoef(torch.stack([contrib, residual_sub]))[0, 1].item()
            contrib_corr[i, j] = c if not np.isnan(c) else 0

            # MSE: |contrib - residual|² (how well this single block explains the residual)
            contrib_mse[i, j] = ((contrib - residual_sub) ** 2).mean().item()

        if (i + 1) % 12 == 0:
            print(f"  {i+1}/{n_inp}", flush=True)

    n_match, mean_rank, n_r1, _ = evaluate(
        "contrib_corr", contrib_corr, inp_pieces, out_pieces, current_pairs, minimize=False)
    print(f"\ncontrib_corr maximize: {n_match}/48 match, rank={mean_rank:.1f}, #R1={n_r1}")

    n_match, mean_rank, n_r1, _ = evaluate(
        "contrib_mse", contrib_mse, inp_pieces, out_pieces, current_pairs, minimize=True)
    print(f"contrib_mse minimize: {n_match}/48 match, rank={mean_rank:.1f}, #R1={n_r1}")

    # ============================================================
    # 6. QAP-style: find pairing where Σ v_{ij} is closest to v_target
    # Use greedy: pick the pair whose v_{ij} is most aligned with remaining target
    # ============================================================
    print("\n=== Greedy QAP: match Σ v_{ij} to v_target ===", flush=True)
    remaining_target = v_target.clone()
    available_inp = list(range(n_inp))
    available_out = list(range(n_out))
    greedy_pairs = []

    for step in range(48):
        best_score = -float('inf')
        best_i, best_j = -1, -1
        for i in available_inp:
            for j in available_out:
                # Score: how much of the remaining target does this pair explain?
                score = (v_matrix[i, j] @ remaining_target).item()
                if score > best_score:
                    best_score = score
                    best_i, best_j = i, j

        pair = (inp_pieces[best_i], out_pieces[best_j])
        greedy_pairs.append(pair)
        remaining_target -= v_matrix[best_i, best_j]
        available_inp.remove(best_i)
        available_out.remove(best_j)

    greedy_set = set(greedy_pairs)
    n_match = len(greedy_set & current_pairs)
    print(f"  Greedy QAP: {n_match}/48 match with current")
    print(f"  Remaining target norm: {remaining_target.norm():.4f} (was {v_target.norm():.4f})")

    # ============================================================
    # 7. Check: what's the sum of v_ij for the CURRENT solution?
    # ============================================================
    print("\n=== Current solution's linear contribution ===", flush=True)
    v_sum_current = torch.zeros(48)
    for inp_idx, out_idx in current_pairs:
        i = inp_pieces.index(inp_idx)
        j = out_pieces.index(out_idx)
        v_sum_current += v_matrix[i, j]

    cos_sim = F.cosine_similarity(v_sum_current.unsqueeze(0), v_target.unsqueeze(0)).item()
    print(f"  Current v_sum norm: {v_sum_current.norm():.4f}")
    print(f"  Target v_sum norm: {v_target.norm():.4f}")
    print(f"  Cosine similarity: {cos_sim:.4f}")
    print(f"  ||current - target||: {(v_sum_current - v_target).norm():.4f}")

    # Compare to random pairings
    import random
    random.seed(42)
    rand_dists = []
    for _ in range(1000):
        shuffled_out = list(range(n_out))
        random.shuffle(shuffled_out)
        v_sum_rand = torch.zeros(48)
        for i in range(48):
            v_sum_rand += v_matrix[i, shuffled_out[i]]
        rand_dists.append((v_sum_rand - v_target).norm().item())

    curr_dist = (v_sum_current - v_target).norm().item()
    print(f"  Random pairing ||v_sum - target||: {np.mean(rand_dists):.4f} ± {np.std(rand_dists):.4f}")
    print(f"  Current pairing ||v_sum - target||: {curr_dist:.4f}")
    print(f"  Z-score: {(curr_dist - np.mean(rand_dists)) / np.std(rand_dists):.2f}")


if __name__ == "__main__":
    main()

"""Data-Driven Pairing v3 — Activation space projection + structural checks.

Key idea: During training, the rows of W_out are updated proportionally to
the activations of inp: W_out ∝ Σ (∂L/∂δ) @ relu(inp(x))^T. So for the
correct pair, W_out's rows should lie in the SPAN of inp's activation space.
For incorrect pairs, the projection residual should be larger.

Also checks: piece index patterns, hidden-space Gram alignment, and
a brute-force validation of specific candidate pairings via full-chain MSE.

Does NOT write to best_solution.txt.

Usage: python3 scripts/data_driven_pairing_v3.py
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


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def run_full_model(x, permutation, pieces):
    for k in range(0, len(permutation) - 1, 2):
        x = block_forward(x, pieces, permutation[k], permutation[k + 1])
    last_sd = pieces[permutation[-1]]
    return F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)


def evaluate_metric(name, cost_matrix, inp_pieces, out_pieces, current_pairs, minimize=True):
    if minimize:
        row_ind, col_ind = linear_sum_assignment(cost_matrix)
    else:
        row_ind, col_ind = linear_sum_assignment(-cost_matrix)
    hungarian_pairs = set()
    for r, c in zip(row_ind, col_ind):
        hungarian_pairs.add((inp_pieces[r], out_pieces[c]))
    overlap = hungarian_pairs & current_pairs
    n_match = len(overlap)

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

    return n_match, np.mean(ranks), sum(1 for r in ranks if r == 1), hungarian_pairs


@torch.no_grad()
def main():
    print("=== Data-Driven Pairing v3 ===\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    perm, current_pairs = load_current_solution()
    N = X.shape[0]
    n_inp, n_out = len(inp_pieces), len(out_pieces)

    # ============================================================
    # 0. Check piece index structure
    # ============================================================
    print("=== Piece Index Analysis ===")
    print(f"inp pieces: {inp_pieces}")
    print(f"out pieces: {out_pieces}")
    print(f"LastLayer: piece {last_piece}")
    print(f"All indices: {sorted(inp_pieces + out_pieces + [last_piece])}")

    # Check if consecutive pairs match
    print("\nCurrent solution pairs (sorted by inp):")
    sorted_pairs = sorted(current_pairs, key=lambda p: p[0])
    for inp_idx, out_idx in sorted_pairs:
        print(f"  inp={inp_idx:>2d} ↔ out={out_idx:>2d}  (sum={inp_idx+out_idx}, diff={inp_idx-out_idx})")

    # ============================================================
    # 1. Activation Space Projection
    # For each (inp_i, out_j): how well do W_out_j's rows lie in the
    # activation space of inp_i?
    # ============================================================
    print("\n=== Activation Space Projection ===")
    X_sub = X[:3000]

    act_proj_residual = np.zeros((n_inp, n_out))
    act_proj_residual_k10 = np.zeros((n_inp, n_out))
    act_proj_residual_k20 = np.zeros((n_inp, n_out))

    for i, inp_idx in enumerate(inp_pieces):
        W_inp = pieces[inp_idx]['weight']  # (96, 48)
        b_inp = pieces[inp_idx]['bias']    # (96,)

        # Compute activations
        A = F.relu(X_sub @ W_inp.T + b_inp)  # (N, 96)

        # SVD of activation matrix to get principal components
        # A = U @ S @ V^T, where V (96 x 96) are the principal directions
        _, S, Vt = torch.linalg.svd(A, full_matrices=False)  # Vt: (min(N,96), 96)

        for j, out_idx in enumerate(out_pieces):
            W_out = pieces[out_idx]['weight']  # (48, 96)
            # Each row of W_out is a 96-dim vector
            # Project onto activation space using all components
            # Full projection: residual = ||W_out - W_out @ V @ V^T||_F
            # where V = Vt.T (96 x k)

            # Full rank projection (all components)
            proj_full = W_out @ Vt.T @ Vt  # (48, 96)
            residual_full = (W_out - proj_full).norm().item()
            act_proj_residual[i, j] = residual_full

            # Top-10 components
            Vt_k10 = Vt[:10, :]  # (10, 96)
            proj_k10 = W_out @ Vt_k10.T @ Vt_k10
            residual_k10 = (W_out - proj_k10).norm().item()
            act_proj_residual_k10[i, j] = residual_k10

            # Top-20 components
            Vt_k20 = Vt[:20, :]
            proj_k20 = W_out @ Vt_k20.T @ Vt_k20
            residual_k20 = (W_out - proj_k20).norm().item()
            act_proj_residual_k20[i, j] = residual_k20

        if (i + 1) % 12 == 0:
            print(f"  {i+1}/{n_inp}")

    for name, mat in [('act_proj_full', act_proj_residual),
                       ('act_proj_k10', act_proj_residual_k10),
                       ('act_proj_k20', act_proj_residual_k20)]:
        n_match, mean_rank, n_r1, _ = evaluate_metric(
            name, mat, inp_pieces, out_pieces, current_pairs, minimize=True)
        print(f"  {name}: {n_match}/48 match, mean_rank={mean_rank:.1f}, #R1={n_r1}")

    # ============================================================
    # 2. Hidden-space Gram alignment
    # H_inp = W_inp @ W_inp^T (96×96), H_out = W_out^T @ W_out (96×96)
    # For correct pair, both describe structure in same hidden space
    # ============================================================
    print("\n=== Hidden-Space Gram Alignment ===")
    gram_align = np.zeros((n_inp, n_out))
    gram_frob = np.zeros((n_inp, n_out))

    inp_grams = {}
    out_grams = {}
    for inp_idx in inp_pieces:
        W = pieces[inp_idx]['weight']  # (96, 48)
        inp_grams[inp_idx] = W @ W.T  # (96, 96)
    for out_idx in out_pieces:
        W = pieces[out_idx]['weight']  # (48, 96)
        out_grams[out_idx] = W.T @ W  # (96, 96)

    for i, inp_idx in enumerate(inp_pieces):
        G1 = inp_grams[inp_idx]
        G1_norm = G1.norm()
        for j, out_idx in enumerate(out_pieces):
            G2 = out_grams[out_idx]
            # Kernel alignment
            gram_align[i, j] = (G1 * G2).sum().item() / (G1_norm * G2.norm() + 1e-10)
            # Frobenius distance
            gram_frob[i, j] = (G1 - G2).norm().item()

    for name, mat, minim in [('gram_align', gram_align, False),
                              ('gram_frob', gram_frob, True)]:
        n_match, mean_rank, n_r1, _ = evaluate_metric(
            name, mat, inp_pieces, out_pieces, current_pairs, minimize=minim)
        print(f"  {name}: {n_match}/48 match, mean_rank={mean_rank:.1f}, #R1={n_r1}")

    # ============================================================
    # 3. Weight norm correlation
    # Pieces in the same block may have correlated norms
    # ============================================================
    print("\n=== Weight/Bias Norm Analysis ===")
    inp_w_norms = {}
    inp_b_norms = {}
    out_w_norms = {}
    out_b_norms = {}

    for inp_idx in inp_pieces:
        inp_w_norms[inp_idx] = pieces[inp_idx]['weight'].norm().item()
        inp_b_norms[inp_idx] = pieces[inp_idx]['bias'].norm().item()
    for out_idx in out_pieces:
        out_w_norms[out_idx] = pieces[out_idx]['weight'].norm().item()
        out_b_norms[out_idx] = pieces[out_idx]['bias'].norm().item()

    print("  Weight norms (inp):", [f"{inp_w_norms[i]:.2f}" for i in inp_pieces[:5]], "...")
    print("  Weight norms (out):", [f"{out_w_norms[i]:.2f}" for i in out_pieces[:5]], "...")
    print("  Bias norms (inp):  ", [f"{inp_b_norms[i]:.2f}" for i in inp_pieces[:5]], "...")
    print("  Bias norms (out):  ", [f"{out_b_norms[i]:.2f}" for i in out_pieces[:5]], "...")

    # For current pairs, check correlation
    inp_norms_ordered = [inp_w_norms[p[0]] for p in sorted_pairs]
    out_norms_ordered = [out_w_norms[p[1]] for p in sorted_pairs]
    corr = np.corrcoef(inp_norms_ordered, out_norms_ordered)[0, 1]
    print(f"  Weight norm correlation (current pairs): {corr:.4f}")

    inp_bnorms = [inp_b_norms[p[0]] for p in sorted_pairs]
    out_bnorms = [out_b_norms[p[1]] for p in sorted_pairs]
    bcorr = np.corrcoef(inp_bnorms, out_bnorms)[0, 1]
    print(f"  Bias norm correlation (current pairs): {bcorr:.4f}")

    # Try matching by norm difference
    norm_diff = np.zeros((n_inp, n_out))
    for i, inp_idx in enumerate(inp_pieces):
        for j, out_idx in enumerate(out_pieces):
            # Normalize by expected norm ratio (inp has 48*96 params, out has 96*48)
            norm_diff[i, j] = abs(inp_w_norms[inp_idx] - out_w_norms[out_idx])

    n_match, mean_rank, n_r1, _ = evaluate_metric(
        'norm_diff', norm_diff, inp_pieces, out_pieces, current_pairs, minimize=True)
    print(f"  norm_diff (min): {n_match}/48 match, mean_rank={mean_rank:.1f}, #R1={n_r1}")

    # ============================================================
    # 4. Full-chain validation of Hungarian pairings
    # Take the best Hungarian pairing, build a permutation with current ordering,
    # and compute actual MSE
    # ============================================================
    print("\n=== Full-Chain Validation ===")

    # Get all Hungarian pairings from best metrics
    all_metrics = {
        'act_proj_k20': (act_proj_residual_k20, True),
        'gram_align': (gram_align, False),
        'gram_frob': (gram_frob, True),
        'norm_diff': (norm_diff, True),
    }

    # Current solution ordering (which block position maps to which pair)
    current_block_order = []
    for k in range(0, len(perm) - 1, 2):
        current_block_order.append((perm[k], perm[k+1]))

    # Try each Hungarian pairing with current ordering structure
    # Map: for each position in current solution, keep the ordering
    # but replace the pairing
    for name, (matrix, minim) in all_metrics.items():
        if minim:
            row_ind, col_ind = linear_sum_assignment(matrix)
        else:
            row_ind, col_ind = linear_sum_assignment(-matrix)

        hung_pairs = {}
        for r, c in zip(row_ind, col_ind):
            hung_pairs[inp_pieces[r]] = out_pieces[c]

        # Build new permutation: keep ordering, change pairing
        new_perm = []
        for inp_idx, out_idx in current_block_order:
            new_out = hung_pairs.get(inp_idx, out_idx)
            new_perm.append(inp_idx)
            new_perm.append(new_out)
        new_perm.append(last_piece)

        output = run_full_model(X, new_perm, pieces)
        mse = ((output - pred) ** 2).mean().item()
        print(f"  {name} pairing + current ordering: MSE = {mse:.4f}")

    # Also test: random pairing (as baseline)
    import random
    random.seed(42)
    rand_out = list(out_pieces)
    random.shuffle(rand_out)
    rand_perm = []
    for k, (inp_idx, _) in enumerate(current_block_order):
        rand_perm.append(inp_idx)
        rand_perm.append(rand_out[k])
    rand_perm.append(last_piece)
    output = run_full_model(X, rand_perm, pieces)
    mse = ((output - pred) ** 2).mean().item()
    print(f"  random pairing + current ordering: MSE = {mse:.4f}")

    # Current solution MSE
    output = run_full_model(X, perm, pieces)
    mse = ((output - pred) ** 2).mean().item()
    print(f"  current solution: MSE = {mse:.4f}")

    # ============================================================
    # 5. SA over pairings only (fixed ordering)
    # Quick SA: only swap which out goes with which inp, keep block positions fixed
    # ============================================================
    print("\n=== SA Over Pairings Only (fixed ordering) ===")
    print("  Running 10K iterations of pairing-only SA...")

    # Start from current solution
    # current_block_order = [(inp_0, out_0), (inp_1, out_1), ...]
    best_out_assignment = [out_idx for _, out_idx in current_block_order]
    inp_order = [inp_idx for inp_idx, _ in current_block_order]

    def build_perm(inp_order, out_assign):
        p = []
        for inp_idx, out_idx in zip(inp_order, out_assign):
            p.append(inp_idx)
            p.append(out_idx)
        p.append(last_piece)
        return p

    def compute_mse_fast(perm):
        output = run_full_model(X[:2000], perm, pieces)
        return ((output - pred[:2000]) ** 2).mean().item()

    current_out = list(best_out_assignment)
    current_mse = compute_mse_fast(build_perm(inp_order, current_out))
    best_mse = current_mse
    best_out = list(current_out)

    n_iters = 10000
    t_start, t_end = 0.5, 0.001
    n_improve = 0

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / n_iters)

        # Swap out assignments between two random positions
        a, b = random.sample(range(48), 2)
        current_out[a], current_out[b] = current_out[b], current_out[a]

        new_mse = compute_mse_fast(build_perm(inp_order, current_out))
        delta = new_mse - current_mse

        if delta < 0 or random.random() < np.exp(-delta / t):
            current_mse = new_mse
            if current_mse < best_mse:
                best_mse = current_mse
                best_out = list(current_out)
                n_improve += 1
                if n_improve <= 20 or n_improve % 50 == 0:
                    print(f"    iter {it}: MSE={best_mse:.6f} (improve #{n_improve})")
        else:
            current_out[a], current_out[b] = current_out[b], current_out[a]

    print(f"  Final: MSE={best_mse:.6f} ({n_improve} improvements)")
    print(f"  Pairings changed: {sum(1 for a, b in zip(best_out_assignment, best_out) if a != b)}/48")

    # Verify on full data
    full_mse = ((run_full_model(X, build_perm(inp_order, best_out), pieces) - pred) ** 2).mean().item()
    print(f"  Verified on full data: MSE={full_mse:.6f}")

    # Show changed pairs
    print("\n  Changed pairs:")
    for k, (old, new) in enumerate(zip(best_out_assignment, best_out)):
        if old != new:
            print(f"    pos {k}: inp={inp_order[k]}, out: {old} → {new}")

    # ============================================================
    # 6. SA over pairings from RANDOM start
    # ============================================================
    print("\n=== SA Over Pairings from Random Start ===")
    random.seed(123)
    current_out = list(out_pieces)
    random.shuffle(current_out)
    current_mse = compute_mse_fast(build_perm(inp_order, current_out))
    best_mse_rand = current_mse
    best_out_rand = list(current_out)
    n_improve = 0

    print(f"  Random start MSE: {current_mse:.4f}")

    for it in range(20000):
        t = 2.0 * (0.001 / 2.0) ** (it / 20000)

        a, b = random.sample(range(48), 2)
        current_out[a], current_out[b] = current_out[b], current_out[a]

        new_mse = compute_mse_fast(build_perm(inp_order, current_out))
        delta = new_mse - current_mse

        if delta < 0 or random.random() < np.exp(-delta / t):
            current_mse = new_mse
            if current_mse < best_mse_rand:
                best_mse_rand = current_mse
                best_out_rand = list(current_out)
                n_improve += 1
                if n_improve <= 10 or n_improve % 100 == 0:
                    print(f"    iter {it}: MSE={best_mse_rand:.6f} (improve #{n_improve})")
        else:
            current_out[a], current_out[b] = current_out[b], current_out[a]

    print(f"  Final: MSE={best_mse_rand:.6f} ({n_improve} improvements)")
    print(f"  Matches with current solution: "
          f"{sum(1 for a, b in zip(best_out_rand, best_out_assignment) if a == b)}/48")

    full_mse = ((run_full_model(X, build_perm(inp_order, best_out_rand), pieces) - pred) ** 2).mean().item()
    print(f"  Verified on full data: MSE={full_mse:.6f}")


if __name__ == "__main__":
    main()

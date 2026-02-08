"""Idea E: Spectral Pairing — test whether ||W_out @ W_inp|| discriminates correct pairings.

Computes spectral and Frobenius norms of W_out @ W_inp for all 2304 (inp, out) combos.
Checks if oracle greedy's pairings have systematically smaller norms.
If discriminative, uses Hungarian algorithm to find optimal pairing and evaluates MSE.

Usage: python3 scripts/spectral_pairing.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from scipy.optimize import linear_sum_assignment
import os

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
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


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


def compute_mse(output, pred):
    return ((output - pred) ** 2).mean().item()


def load_oracle_greedy_pairings():
    """Load pairings from best_solution.txt (oracle greedy result)."""
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                break
    # Extract (inp, out) pairs
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k + 1]))
    return pairs, perm


def save_solution(permutation, mse, method):
    current_best = float('inf')
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
    if mse < current_best:
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, permutation))}\n")
        print(f"  NEW BEST! Saved to {BEST_PATH} (MSE={mse:.6f})")


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()

    print(f"=== Spectral Pairing Analysis ===")
    print(f"  {len(inp_pieces)} inp pieces, {len(out_pieces)} out pieces, last=piece {last_piece}")

    # ─── Step 1: Compute norm matrices ───
    print(f"\n--- Step 1: Computing norm matrices for all {len(inp_pieces)*len(out_pieces)} (inp,out) combos ---")

    n = len(inp_pieces)
    spectral_matrix = np.zeros((n, n))
    frobenius_matrix = np.zeros((n, n))

    for i, inp_idx in enumerate(inp_pieces):
        W_inp = pieces[inp_idx]['weight']  # (96, 48)
        for j, out_idx in enumerate(out_pieces):
            W_out = pieces[out_idx]['weight']  # (48, 96)
            product = W_out @ W_inp  # (48, 48)
            spectral_matrix[i, j] = torch.linalg.norm(product, ord=2).item()
            frobenius_matrix[i, j] = torch.linalg.norm(product, ord='fro').item()

    print(f"  Spectral norms: min={spectral_matrix.min():.4f}, max={spectral_matrix.max():.4f}, "
          f"mean={spectral_matrix.mean():.4f}, std={spectral_matrix.std():.4f}")
    print(f"  Frobenius norms: min={frobenius_matrix.min():.4f}, max={frobenius_matrix.max():.4f}, "
          f"mean={frobenius_matrix.mean():.4f}, std={frobenius_matrix.std():.4f}")

    # ─── Step 2: Check oracle greedy's pairings ───
    print(f"\n--- Step 2: Checking oracle greedy's pairings against norm matrices ---")
    og_pairs, og_perm = load_oracle_greedy_pairings()
    og_spectral_norms = []
    og_frobenius_norms = []
    og_spectral_ranks = []
    og_frobenius_ranks = []

    for inp_idx, out_idx in og_pairs:
        i = inp_pieces.index(inp_idx)
        j = out_pieces.index(out_idx)
        og_spectral_norms.append(spectral_matrix[i, j])
        og_frobenius_norms.append(frobenius_matrix[i, j])
        # Rank: where does this pair fall among all 48 out options for this inp?
        row_spectral = spectral_matrix[i, :]
        row_frobenius = frobenius_matrix[i, :]
        spectral_rank = (row_spectral < spectral_matrix[i, j]).sum() + 1  # 1-indexed
        frobenius_rank = (row_frobenius < frobenius_matrix[i, j]).sum() + 1
        og_spectral_ranks.append(spectral_rank)
        og_frobenius_ranks.append(frobenius_rank)

    og_spectral_norms = np.array(og_spectral_norms)
    og_frobenius_norms = np.array(og_frobenius_norms)
    og_spectral_ranks = np.array(og_spectral_ranks)
    og_frobenius_ranks = np.array(og_frobenius_ranks)

    print(f"  Oracle greedy spectral norms: mean={og_spectral_norms.mean():.4f}, "
          f"std={og_spectral_norms.std():.4f}")
    print(f"  All combos spectral norms:    mean={spectral_matrix.mean():.4f}, "
          f"std={spectral_matrix.std():.4f}")
    print(f"  Oracle greedy Frobenius norms: mean={og_frobenius_norms.mean():.4f}, "
          f"std={og_frobenius_norms.std():.4f}")
    print(f"  All combos Frobenius norms:    mean={frobenius_matrix.mean():.4f}, "
          f"std={frobenius_matrix.std():.4f}")
    print(f"\n  Oracle greedy spectral ranks (1=smallest out of 48): "
          f"mean={og_spectral_ranks.mean():.1f}, median={np.median(og_spectral_ranks):.0f}")
    print(f"  Oracle greedy Frobenius ranks: "
          f"mean={og_frobenius_ranks.mean():.1f}, median={np.median(og_frobenius_ranks):.0f}")
    print(f"  Expected random rank: 24.5")
    print(f"  Spectral rank distribution: {np.bincount(og_spectral_ranks.astype(int), minlength=49)[1:]}")
    print(f"  Frobenius rank distribution: {np.bincount(og_frobenius_ranks.astype(int), minlength=49)[1:]}")

    # How many OG pairs are rank 1 (smallest norm)?
    n_spectral_rank1 = (og_spectral_ranks == 1).sum()
    n_frobenius_rank1 = (og_frobenius_ranks == 1).sum()
    n_spectral_top5 = (og_spectral_ranks <= 5).sum()
    n_frobenius_top5 = (og_frobenius_ranks <= 5).sum()
    print(f"\n  OG pairs at spectral rank 1: {n_spectral_rank1}/48")
    print(f"  OG pairs in spectral top 5:  {n_spectral_top5}/48")
    print(f"  OG pairs at Frobenius rank 1: {n_frobenius_rank1}/48")
    print(f"  OG pairs in Frobenius top 5:  {n_frobenius_top5}/48")

    # ─── Step 3: Hungarian matching on spectral norms ───
    print(f"\n--- Step 3: Hungarian matching (minimize total spectral norm) ---")
    row_ind, col_ind = linear_sum_assignment(spectral_matrix)
    hungarian_spectral_pairs = [(inp_pieces[r], out_pieces[c]) for r, c in zip(row_ind, col_ind)]
    hungarian_spectral_total = spectral_matrix[row_ind, col_ind].sum()
    print(f"  Total spectral norm (Hungarian): {hungarian_spectral_total:.4f}")
    print(f"  Total spectral norm (OG greedy): {og_spectral_norms.sum():.4f}")

    # How many pairings agree with oracle greedy?
    og_pair_set = set(og_pairs)
    hs_pair_set = set(hungarian_spectral_pairs)
    agreement = len(og_pair_set & hs_pair_set)
    print(f"  Pairings agreeing with oracle greedy: {agreement}/48")

    # ─── Step 4: Hungarian matching on Frobenius norms ───
    print(f"\n--- Step 4: Hungarian matching (minimize total Frobenius norm) ---")
    row_ind_f, col_ind_f = linear_sum_assignment(frobenius_matrix)
    hungarian_frob_pairs = [(inp_pieces[r], out_pieces[c]) for r, c in zip(row_ind_f, col_ind_f)]
    hungarian_frob_total = frobenius_matrix[row_ind_f, col_ind_f].sum()
    print(f"  Total Frobenius norm (Hungarian): {hungarian_frob_total:.4f}")
    print(f"  Total Frobenius norm (OG greedy): {og_frobenius_norms.sum():.4f}")

    hf_pair_set = set(hungarian_frob_pairs)
    agreement_f = len(og_pair_set & hf_pair_set)
    agreement_sf = len(hs_pair_set & hf_pair_set)
    print(f"  Pairings agreeing with oracle greedy: {agreement_f}/48")
    print(f"  Spectral-Hungarian vs Frobenius-Hungarian agreement: {agreement_sf}/48")

    # ─── Step 5: Evaluate Hungarian pairings with oracle greedy ordering ───
    print(f"\n--- Step 5: Evaluate Hungarian pairings ---")
    last_sd = pieces[last_piece]

    # Use oracle greedy ordering but with Hungarian spectral pairings
    # For each OG position, find if the inp piece got a different out partner
    # Strategy: just try a simple ordering of the hungarian pairs
    # First, evaluate the Hungarian spectral pairs in the order oracle greedy used their inp pieces
    def evaluate_pairs_in_og_order(pairs_list, label):
        """Evaluate a set of pairs using oracle greedy's inp ordering."""
        og_inp_order = [p[0] for p in og_pairs]
        pair_dict = {p[0]: p[1] for p in pairs_list}

        permutation = []
        for inp_idx in og_inp_order:
            out_idx = pair_dict[inp_idx]
            permutation.append(inp_idx)
            permutation.append(out_idx)
        permutation.append(last_piece)

        output = run_full_model(X, permutation, pieces)
        mse = compute_mse(output, pred)
        print(f"  {label} (OG inp order): MSE = {mse:.6f}")
        return permutation, mse

    perm_hs, mse_hs = evaluate_pairs_in_og_order(hungarian_spectral_pairs, "Hungarian spectral")
    perm_hf, mse_hf = evaluate_pairs_in_og_order(hungarian_frob_pairs, "Hungarian Frobenius")

    # Also try: for each pair set, find the best ordering by oracle greedy method
    # (Too expensive for full search, but we can try sorting by spectral norm)
    def evaluate_pairs_sorted_by_norm(pairs_list, norm_matrix, label):
        """Sort pairs by their norm (ascending) and evaluate."""
        pair_norms = []
        for inp_idx, out_idx in pairs_list:
            i = inp_pieces.index(inp_idx)
            j = out_pieces.index(out_idx)
            pair_norms.append((norm_matrix[i, j], inp_idx, out_idx))
        pair_norms.sort()

        permutation = []
        for _, inp_idx, out_idx in pair_norms:
            permutation.append(inp_idx)
            permutation.append(out_idx)
        permutation.append(last_piece)

        output = run_full_model(X, permutation, pieces)
        mse = compute_mse(output, pred)
        print(f"  {label} (sorted by norm): MSE = {mse:.6f}")
        return permutation, mse

    perm_hs2, mse_hs2 = evaluate_pairs_sorted_by_norm(
        hungarian_spectral_pairs, spectral_matrix, "Hungarian spectral")
    perm_hf2, mse_hf2 = evaluate_pairs_sorted_by_norm(
        hungarian_frob_pairs, frobenius_matrix, "Hungarian Frobenius")

    # ─── Step 6: Position-independent pairing test ───
    # For each (inp, out) pair, apply as the FIRST block, then LastLayer, measure MSE
    # This tests "how well does this pair work at position 0?"
    print(f"\n--- Step 6: Position-0 MSE for all 2304 combos ---")
    pos0_mse_matrix = np.zeros((n, n))
    for i, inp_idx in enumerate(inp_pieces):
        for j, out_idx in enumerate(out_pieces):
            x_after = block_forward(X, pieces, inp_idx, out_idx)
            output = F.linear(x_after, last_sd['weight'], last_sd['bias']).squeeze(-1)
            pos0_mse_matrix[i, j] = ((output - pred) ** 2).mean().item()

    print(f"  Position-0 MSE: min={pos0_mse_matrix.min():.4f}, max={pos0_mse_matrix.max():.4f}, "
          f"mean={pos0_mse_matrix.mean():.4f}")

    # Check OG first pair's rank in position-0 MSE
    og_pos0_ranks = []
    for idx, (inp_idx, out_idx) in enumerate(og_pairs):
        i = inp_pieces.index(inp_idx)
        j = out_pieces.index(out_idx)
        row = pos0_mse_matrix[i, :]
        rank = (row < pos0_mse_matrix[i, j]).sum() + 1
        og_pos0_ranks.append(rank)
    og_pos0_ranks = np.array(og_pos0_ranks)
    print(f"  OG pair position-0 MSE ranks: mean={og_pos0_ranks.mean():.1f}, "
          f"median={np.median(og_pos0_ranks):.0f}")
    print(f"  OG pair[0] position-0 MSE rank: {og_pos0_ranks[0]}")

    # Hungarian on position-0 MSE
    row_ind_p0, col_ind_p0 = linear_sum_assignment(pos0_mse_matrix)
    hungarian_pos0_pairs = [(inp_pieces[r], out_pieces[c]) for r, c in zip(row_ind_p0, col_ind_p0)]
    hp0_pair_set = set(hungarian_pos0_pairs)
    agreement_p0_og = len(og_pair_set & hp0_pair_set)
    agreement_p0_hs = len(hs_pair_set & hp0_pair_set)
    print(f"  Position-0 Hungarian vs OG: {agreement_p0_og}/48 agree")
    print(f"  Position-0 Hungarian vs Spectral Hungarian: {agreement_p0_hs}/48 agree")

    perm_hp0, mse_hp0 = evaluate_pairs_in_og_order(hungarian_pos0_pairs, "Hungarian pos-0 MSE")

    # ─── Step 7: Cross-reference — pairs that BOTH spectral and pos-0 agree on ───
    print(f"\n--- Step 7: Cross-referencing signals ---")
    all_three = og_pair_set & hs_pair_set & hp0_pair_set
    spectral_and_pos0 = hs_pair_set & hp0_pair_set
    og_and_spectral = og_pair_set & hs_pair_set
    og_and_pos0 = og_pair_set & hp0_pair_set
    print(f"  All three agree: {len(all_three)}/48")
    print(f"  Spectral + Pos-0: {len(spectral_and_pos0)}/48")
    print(f"  OG + Spectral: {len(og_and_spectral)}/48")
    print(f"  OG + Pos-0: {len(og_and_pos0)}/48")

    # Save best result
    results = [
        (mse_hs, perm_hs, "spectral_hungarian_og_order"),
        (mse_hf, perm_hf, "frobenius_hungarian_og_order"),
        (mse_hs2, perm_hs2, "spectral_hungarian_norm_sorted"),
        (mse_hf2, perm_hf2, "frobenius_hungarian_norm_sorted"),
        (mse_hp0, perm_hp0, "pos0_hungarian_og_order"),
    ]
    best = min(results, key=lambda x: x[0])
    print(f"\n  Best from this experiment: MSE={best[0]:.6f} ({best[2]})")
    save_solution(best[1], best[0], best[2])

    print("\n=== Done ===")


if __name__ == "__main__":
    main()

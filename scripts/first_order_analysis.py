"""
First-order decomposition analysis for neural network reassembly.

Key insight: With residual blocks x + f_k(x), and linear LastLayer L:
    output ≈ L(X + Σ_k f_k(X)) = L(X) + Σ_k L(f_k(X))

This first-order approximation is ORDER-INDEPENDENT — it depends only
on pairings (which inp goes with which out), not on ordering.

If the first-order model is accurate, we can:
1. Determine pairings from the contribution matrix (Hungarian algorithm)
2. Determine ordering from second-order interaction terms

Usage: python3 scripts/first_order_analysis.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
DEVICE = 'cpu'


def load_pieces():
    pieces = []
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location=DEVICE, weights_only=True)
        pieces.append((sd['weight'].float(), sd['bias'].float()))
    inp_idx = sorted([i for i, (w, _) in enumerate(pieces) if w.shape == (96, 48)])
    out_idx = sorted([i for i, (w, _) in enumerate(pieces) if w.shape == (48, 96)])
    last_idx = [i for i, (w, _) in enumerate(pieces) if w.shape == (1, 48)][0]
    return pieces, inp_idx, out_idx, last_idx


def load_data():
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48], device=DEVICE)
    y = torch.tensor(data[:, 48], device=DEVICE)  # pred column
    return X, y


def forward_hard(X, pairs, pieces, last_idx):
    """Standard discrete forward pass."""
    x = X
    for inp_i, out_i in pairs:
        iw, ib = pieces[inp_i]
        ow, ob = pieces[out_i]
        x = x + F.linear(F.relu(F.linear(x, iw, ib)), ow, ob)
    lw, lb = pieces[last_idx]
    return F.linear(x, lw, lb).squeeze(-1)


def parse_current_best():
    path = os.path.join(ROOT, "best_solution.txt")
    with open(path, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                return list(map(int, line.split(":")[1].strip().split(',')))
    raise ValueError("No permutation found")


@torch.no_grad()
def main():
    print("=" * 70)
    print("FIRST-ORDER DECOMPOSITION ANALYSIS")
    print("=" * 70)

    pieces, inp_idx, out_idx, last_idx = load_pieces()
    X, y_pred = load_data()
    N = X.shape[0]

    last_w, last_b = pieces[last_idx]  # (1, 48), (1,)
    inp_id_to_j = {pid: j for j, pid in enumerate(inp_idx)}
    out_id_to_j = {pid: j for j, pid in enumerate(out_idx)}

    # Current best solution
    perm = parse_current_best()
    current_pairs = [(perm[2*p], perm[2*p+1]) for p in range(48)]

    # =========================================================
    # Part 1: How good is the first-order approximation?
    # =========================================================
    print("\n--- Part 1: First-order approximation quality ---")

    # L(X) — prediction with zero corrections
    L_X = F.linear(X, last_w, last_b).squeeze(-1)  # (N,)
    print(f"L(X) mean: {L_X.mean():.4f}, std: {L_X.std():.4f}")
    print(f"pred mean: {y_pred.mean():.4f}, std: {y_pred.std():.4f}")
    print(f"MSE(L(X), pred): {F.mse_loss(L_X, y_pred).item():.4f}")

    # Compute each block's correction f_k(X) with current pairing
    corrections = []  # list of (N, 48) tensors
    for k, (inp_i, out_j) in enumerate(current_pairs):
        iw, ib = pieces[inp_i]
        ow, ob = pieces[out_j]
        f_k = F.linear(F.relu(F.linear(X, iw, ib)), ow, ob)  # (N, 48)
        corrections.append(f_k)

    # Correction magnitudes
    correction_norms = torch.stack([c.norm(dim=1).mean() for c in corrections])
    x_norm = X.norm(dim=1).mean()
    print(f"\nX norm (mean): {x_norm:.4f}")
    print(f"Correction norms — min: {correction_norms.min():.4f}, "
          f"max: {correction_norms.max():.4f}, "
          f"mean: {correction_norms.mean():.4f}")
    print(f"Correction/X ratio — min: {(correction_norms/x_norm).min():.4f}, "
          f"max: {(correction_norms/x_norm).max():.4f}, "
          f"mean: {(correction_norms/x_norm).mean():.4f}")

    # First-order prediction: L(X) + Σ_k L(f_k(X))
    total_correction = sum(corrections)  # (N, 48)
    first_order_pred = L_X + F.linear(total_correction, last_w, torch.zeros(1)).squeeze(-1)
    first_order_mse = F.mse_loss(first_order_pred, y_pred).item()
    print(f"\nFirst-order MSE (current pairing): {first_order_mse:.6f}")

    # For comparison: actual model MSE
    actual_pred = forward_hard(X, current_pairs, pieces, last_idx)
    actual_mse = F.mse_loss(actual_pred, y_pred).item()
    print(f"Actual model MSE (current ordering): {actual_mse:.6f}")
    print(f"Ratio (first_order / actual): {first_order_mse / max(actual_mse, 1e-10):.2f}")

    # How much does the sum of corrections contribute?
    sum_L_fk = F.linear(total_correction, last_w, torch.zeros(1)).squeeze(-1)
    target = y_pred - L_X  # what the corrections need to produce
    print(f"\ntarget (pred - L(X)) — mean: {target.mean():.4f}, std: {target.std():.4f}")
    print(f"Σ L(f_k) — mean: {sum_L_fk.mean():.4f}, std: {sum_L_fk.std():.4f}")
    print(f"MSE(Σ L(f_k), target): {F.mse_loss(sum_L_fk, target).item():.6f}")

    # =========================================================
    # Part 2: Contribution matrix for all (inp, out) pairings
    # =========================================================
    print("\n--- Part 2: Contribution matrix (all 2304 pairings) ---")
    t0 = time.time()

    # For each (i, j) pair, compute s_{i,j} = L(f_{i,j}(X))
    # where f_{i,j}(x) = out_j(ReLU(inp_i(x)))
    # s_{i,j} is a scalar per sample: (N,)

    n_inp = len(inp_idx)
    n_out = len(out_idx)
    S = torch.zeros(n_inp, n_out, N)  # contribution matrix

    for i in range(n_inp):
        iw, ib = pieces[inp_idx[i]]
        h = F.relu(F.linear(X, iw, ib))  # (N, 96)
        for j in range(n_out):
            ow, ob = pieces[out_idx[j]]
            f_ij = F.linear(h, ow, ob)  # (N, 48)
            # L(f_ij) = last_w @ f_ij^T + 0 (ignore last_b, it's in L(X))
            s_ij = F.linear(f_ij, last_w, torch.zeros(1)).squeeze(-1)  # (N,)
            S[i, j] = s_ij

    print(f"Computed {n_inp}x{n_out}={n_inp*n_out} contributions in {time.time()-t0:.1f}s")

    # =========================================================
    # Part 3: Hungarian matching on contribution correlation
    # =========================================================
    print("\n--- Part 3: Hungarian matching ---")

    # Cost 1: maximize correlation with target
    # C[i,j] = ⟨target, s_{i,j}⟩ / N
    corr_matrix = torch.einsum('n,ijn->ij', target, S) / N  # (48, 48)
    print(f"Correlation matrix — min: {corr_matrix.min():.4f}, "
          f"max: {corr_matrix.max():.4f}")

    # Hungarian (maximize correlation = minimize negative)
    _, col_ind_corr = linear_sum_assignment(-corr_matrix.numpy())
    corr_pairs = [(inp_idx[i], out_idx[col_ind_corr[i]]) for i in range(48)]

    # Cost 2: minimize residual (greedy iterative)
    # For each assignment, compute: ||target - Σ s_{i,π(i)}||²
    sum_s_corr = sum(S[i, col_ind_corr[i]] for i in range(48))
    residual_mse_corr = F.mse_loss(sum_s_corr, target).item()
    first_order_mse_corr = F.mse_loss(L_X + sum_s_corr, y_pred).item()
    print(f"\nCorrelation Hungarian:")
    print(f"  First-order MSE: {first_order_mse_corr:.6f}")
    print(f"  Residual MSE (Σs vs target): {residual_mse_corr:.6f}")

    # Cost 3: minimize ||target/48 - s_{i,j}||² per position
    per_pair_target = target / 48.0
    cost_per_pair = torch.zeros(n_inp, n_out)
    for i in range(n_inp):
        for j in range(n_out):
            cost_per_pair[i, j] = F.mse_loss(S[i, j], per_pair_target).item()
    _, col_ind_perpair = linear_sum_assignment(cost_per_pair.numpy())
    perpair_pairs = [(inp_idx[i], out_idx[col_ind_perpair[i]]) for i in range(48)]
    sum_s_perpair = sum(S[i, col_ind_perpair[i]] for i in range(48))
    first_order_mse_perpair = F.mse_loss(L_X + sum_s_perpair, y_pred).item()
    print(f"\nPer-pair Hungarian (target/48):")
    print(f"  First-order MSE: {first_order_mse_perpair:.6f}")

    # Compare with current pairing
    current_inp_j = [inp_id_to_j[p[0]] for p in current_pairs]
    current_out_j = [out_id_to_j[p[1]] for p in current_pairs]
    sum_s_current = sum(S[current_inp_j[k], current_out_j[k]] for k in range(48))
    first_order_mse_current = F.mse_loss(L_X + sum_s_current, y_pred).item()

    print(f"\nCurrent pairing:")
    print(f"  First-order MSE: {first_order_mse_current:.6f}")
    print(f"  Actual model MSE: {actual_mse:.6f}")

    # =========================================================
    # Part 4: Agreement analysis
    # =========================================================
    print("\n--- Part 4: Agreement with current pairing ---")

    current_pairing_set = set(current_pairs)
    corr_pairing_set = set(corr_pairs)
    perpair_pairing_set = set(perpair_pairs)

    agree_corr = len(current_pairing_set & corr_pairing_set)
    agree_perpair = len(current_pairing_set & perpair_pairing_set)
    agree_corr_perpair = len(corr_pairing_set & perpair_pairing_set)

    print(f"Current ∩ Correlation Hungarian: {agree_corr}/48")
    print(f"Current ∩ Per-pair Hungarian: {agree_perpair}/48")
    print(f"Correlation ∩ Per-pair: {agree_corr_perpair}/48")

    # Show disagreements
    print(f"\nDisagreements (Correlation Hungarian vs Current):")
    for i in range(48):
        cp = (inp_idx[i], out_idx[current_out_j[current_inp_j.index(i)]
              if i in current_inp_j else -1])
        # Actually let me do this more carefully

    # Map: for each inp piece, what out does each method assign?
    current_map = {p[0]: p[1] for p in current_pairs}
    corr_map = {inp_idx[i]: out_idx[col_ind_corr[i]] for i in range(48)}
    perpair_map = {inp_idx[i]: out_idx[col_ind_perpair[i]] for i in range(48)}

    n_disagree = 0
    for inp_id in inp_idx:
        if current_map[inp_id] != corr_map[inp_id]:
            n_disagree += 1
            if n_disagree <= 20:
                print(f"  inp {inp_id:2d}: current->out {current_map[inp_id]:2d}, "
                      f"corr->out {corr_map[inp_id]:2d}")
    print(f"  Total disagreements: {n_disagree}/48")

    # =========================================================
    # Part 5: Evaluate Hungarian pairings in full model
    # =========================================================
    print("\n--- Part 5: Full model evaluation with Hungarian pairings ---")

    # Use current ordering but swap in new pairings
    # First, we need an ordering. Use the current ordering's position mapping.
    # Current: position p has pair current_pairs[p] = (inp_piece, out_piece)
    # For new pairing: at position p, keep the same inp_piece, change out_piece

    # Method A: Keep current ordering, change pairings
    corr_pairs_ordered = []
    for p in range(48):
        inp_piece = current_pairs[p][0]
        new_out = corr_map[inp_piece]
        corr_pairs_ordered.append((inp_piece, new_out))

    corr_actual_pred = forward_hard(X, corr_pairs_ordered, pieces, last_idx)
    corr_actual_mse = F.mse_loss(corr_actual_pred, y_pred).item()
    print(f"Correlation pairing + current ordering: MSE = {corr_actual_mse:.6f}")

    perpair_pairs_ordered = []
    for p in range(48):
        inp_piece = current_pairs[p][0]
        new_out = perpair_map[inp_piece]
        perpair_pairs_ordered.append((inp_piece, new_out))

    perpair_actual_pred = forward_hard(X, perpair_pairs_ordered, pieces, last_idx)
    perpair_actual_mse = F.mse_loss(perpair_actual_pred, y_pred).item()
    print(f"Per-pair pairing + current ordering: MSE = {perpair_actual_mse:.6f}")
    print(f"Current pairing + current ordering: MSE = {actual_mse:.6f}")

    # =========================================================
    # Part 6: Second-order interaction analysis
    # =========================================================
    print("\n--- Part 6: Second-order interaction analysis ---")

    # For each pair of blocks (j, k), compute:
    # interaction(j,k) = L(f_k(X + f_j(X))) - L(f_k(X))
    # This is the effect of block j on block k's output (when j before k)

    # This is expensive: 48*48 = 2304 evaluations
    # Each requires: f_k(X + f_j(X)) = out_k(ReLU(inp_k(X + f_j(X))))
    # Use current pairing

    print("Computing pairwise interactions (48x48)...")
    t0 = time.time()

    # Pre-compute f_k(X) for all blocks (current pairing)
    f_k_X = []  # f_k(X) for each block k, shape (N, 48)
    L_fk_X = []  # L(f_k(X)) for each block k, shape (N,)
    for k, (inp_i, out_j) in enumerate(current_pairs):
        iw, ib = pieces[inp_i]
        ow, ob = pieces[out_j]
        fk = F.linear(F.relu(F.linear(X, iw, ib)), ow, ob)
        f_k_X.append(fk)
        L_fk_X.append(F.linear(fk, last_w, torch.zeros(1)).squeeze(-1))

    # Compute interaction matrix
    # interaction[j, k] = mean(L(f_k(X + f_j(X))) - L(f_k(X)))
    # Positive means j's correction helps k produce a larger output
    interaction = torch.zeros(48, 48)
    interaction_mse_contrib = torch.zeros(48, 48)

    for j in range(48):
        X_plus_fj = X + f_k_X[j]  # X after applying block j
        for k in range(48):
            if j == k:
                continue
            inp_i, out_i = current_pairs[k]
            iw, ib = pieces[inp_i]
            ow, ob = pieces[out_i]
            fk_modified = F.linear(F.relu(F.linear(X_plus_fj, iw, ib)), ow, ob)
            L_fk_modified = F.linear(fk_modified, last_w, torch.zeros(1)).squeeze(-1)
            delta = L_fk_modified - L_fk_X[k]
            interaction[j, k] = delta.mean().item()
            # How much does this interaction help match the target?
            interaction_mse_contrib[j, k] = (delta * (target - sum_s_current)).mean().item()

    print(f"Computed in {time.time()-t0:.1f}s")

    # Asymmetry: interaction[j,k] vs interaction[k,j]
    # If j should come before k: interaction[j,k] should be "better"
    print(f"\nInteraction magnitudes:")
    print(f"  |interaction| mean: {interaction.abs().mean():.6f}")
    print(f"  |interaction| max: {interaction.abs().max():.6f}")
    print(f"  Asymmetry |I[j,k] - I[k,j]| mean: "
          f"{(interaction - interaction.T).abs().mean():.6f}")

    # Build preference matrix: prefer[j,k] > 0 means "j before k is better"
    prefer = interaction_mse_contrib - interaction_mse_contrib.T

    # Count how many current ordering choices agree with preference
    n_agree_order = 0
    n_total = 0
    for p1 in range(48):
        for p2 in range(p1+1, 48):
            # In current ordering, block at position p1 comes before block at position p2
            j = p1  # block index in current ordering
            k = p2
            if prefer[j, k] > 0:
                n_agree_order += 1
            n_total += 1
    print(f"\nOrdering agreement with preference: {n_agree_order}/{n_total} "
          f"({100*n_agree_order/n_total:.1f}%)")

    # Try tournament ordering: sort by number of "wins"
    wins = (prefer > 0).sum(dim=1).float()  # for each block, how many others prefer it before them
    order_by_wins = torch.argsort(wins, descending=True).tolist()

    # Reorder current pairs by tournament wins
    tournament_pairs = [current_pairs[i] for i in order_by_wins]
    tournament_pred = forward_hard(X, tournament_pairs, pieces, last_idx)
    tournament_mse = F.mse_loss(tournament_pred, y_pred).item()
    print(f"\nTournament ordering MSE: {tournament_mse:.6f}")
    print(f"Current ordering MSE: {actual_mse:.6f}")

    # Try ordering by total interaction contribution (how much each block benefits from being early)
    early_benefit = interaction_mse_contrib.sum(dim=1)  # sum of "helping others"
    late_benefit = interaction_mse_contrib.sum(dim=0)  # sum of "being helped by others"
    net_early = early_benefit - late_benefit  # positive = should be early
    order_by_net = torch.argsort(net_early, descending=True).tolist()

    net_pairs = [current_pairs[i] for i in order_by_net]
    net_pred = forward_hard(X, net_pairs, pieces, last_idx)
    net_mse = F.mse_loss(net_pred, y_pred).item()
    print(f"Net-early ordering MSE: {net_mse:.6f}")

    # =========================================================
    # Summary
    # =========================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)
    print(f"Correction/X ratio: {(correction_norms/x_norm).mean():.4f}")
    print(f"First-order MSE (current pairing): {first_order_mse_current:.6f}")
    print(f"First-order MSE (corr Hungarian):  {first_order_mse_corr:.6f}")
    print(f"Full model MSE (current):          {actual_mse:.6f}")
    print(f"Full model MSE (corr pairing):     {corr_actual_mse:.6f}")
    print(f"Full model MSE (tournament order):  {tournament_mse:.6f}")
    print(f"Full model MSE (net-early order):   {net_mse:.6f}")
    print(f"Pairing agreement (current vs corr): "
          f"{sum(1 for i in inp_idx if current_map[i] == corr_map[i])}/48")

    # Print the best result's permutation if it improved
    best_mse = min(actual_mse, corr_actual_mse, tournament_mse, net_mse)
    if best_mse < actual_mse:
        print(f"\n*** IMPROVEMENT FOUND: {best_mse:.6f} (was {actual_mse:.6f}) ***")
        if best_mse == corr_actual_mse:
            best_desc = "correlation pairing"
            best_p = corr_pairs_ordered
        elif best_mse == tournament_mse:
            best_desc = "tournament ordering"
            best_p = tournament_pairs
        else:
            best_desc = "net-early ordering"
            best_p = net_pairs

        perm_out = []
        for inp_i, out_i in best_p:
            perm_out.extend([inp_i, out_i])
        perm_out.append(last_idx)
        print(f"Method: {best_desc}")
        print(f"Permutation: {','.join(map(str, perm_out))}")
    else:
        print(f"\nNo improvement found (best was {actual_mse:.6f})")


if __name__ == '__main__':
    main()

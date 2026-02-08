"""Visualize and compare pairings across solutions.

Shows:
1. Current pairings vs previous pairings (which changed?)
2. For each pairing, measure quality: how much does MSE change if we swap out pieces?
3. Gradient analysis: per-block gradient norms (which blocks are "settled"?)

Usage: python3 scripts/visualize_pairings.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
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
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    true = torch.tensor(data[:, 49])
    return X, pred, true


def parse_perm(line):
    perm = list(map(int, line.strip().split(': ')[1].split(',') if ': ' in line else line.strip().split(',')))
    return perm


def perm_to_pairs(perm):
    return set((perm[2*k], perm[2*k+1]) for k in range(48))


def perm_to_blocks(perm):
    return [(perm[2*k], perm[2*k+1]) for k in range(48)]


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def compute_grad_norms(blocks, pieces, last_piece, X, true_target):
    """Per-block gradient norms."""
    block_params = []
    for inp_idx, out_idx in blocks:
        w_inp = pieces[inp_idx]['weight'].clone().requires_grad_(True)
        b_inp = pieces[inp_idx]['bias'].clone().requires_grad_(True)
        w_out = pieces[out_idx]['weight'].clone().requires_grad_(True)
        b_out = pieces[out_idx]['bias'].clone().requires_grad_(True)
        block_params.append((w_inp, b_inp, w_out, b_out))

    last_sd = pieces[last_piece]
    w_last = last_sd['weight'].clone().requires_grad_(True)
    b_last = last_sd['bias'].clone().requires_grad_(True)

    x = X.clone().detach()
    for w_inp, b_inp, w_out, b_out in block_params:
        h = F.relu(F.linear(x, w_inp, b_inp))
        x = x + F.linear(h, w_out, b_out)
    output = F.linear(x, w_last, b_last).squeeze(-1)
    loss = ((output - true_target) ** 2).mean()
    loss.backward()

    norms = []
    for w_inp, b_inp, w_out, b_out in block_params:
        total = (w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
                 w_out.grad.norm()**2 + b_out.grad.norm()**2).sqrt().item()
        norms.append(total)

    total_grad = sum(
        w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
        w_out.grad.norm()**2 + b_out.grad.norm()**2
        for w_inp, b_inp, w_out, b_out in block_params
    )
    total_grad += w_last.grad.norm()**2 + b_last.grad.norm()**2

    return norms, total_grad.sqrt().item(), loss.item()


@torch.no_grad()
def measure_pairing_stability(blocks, pieces, last_piece, X, pred):
    """For each position, measure how much MSE changes when swapping out pieces."""
    n = len(blocks)
    base_mse = fast_mse(X, blocks, pieces, last_piece, pred)

    stability = []
    for k in range(n):
        # Try swapping out piece at position k with every other position
        deltas = []
        for j in range(n):
            if j == k:
                continue
            swapped = list(blocks)
            inp_k, out_k = swapped[k]
            inp_j, out_j = swapped[j]
            swapped[k] = (inp_k, out_j)
            swapped[j] = (inp_j, out_k)
            swap_mse = fast_mse(X, swapped, pieces, last_piece, pred)
            deltas.append(swap_mse - base_mse)

        stability.append({
            'pos': k,
            'min_delta': min(deltas),  # best swap (most negative = most improving)
            'mean_delta': np.mean(deltas),
            'n_improving': sum(1 for d in deltas if d < -1e-8),
        })

    return stability


def main():
    print("=== Pairing Visualization & Analysis ===\n", flush=True)

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full, true_full = load_data()

    N = 2000
    X = X_full[:N]
    pred = pred_full[:N]
    true = true_full[:N]

    # Load current solution
    with open(BEST_PATH, 'r') as f:
        content = f.read()

    # Parse current permutation
    for line in content.split('\n'):
        if line.startswith('permutation:'):
            current_perm = parse_perm(line)
            break
    current_blocks = perm_to_blocks(current_perm)
    current_pairs = perm_to_pairs(current_perm)

    # Parse historical permutations
    historical = {}
    for line in content.split('\n'):
        if '#    permutation:' in line:
            h_perm = list(map(int, line.strip().split('permutation: ')[1].split(',')))
            h_pairs = perm_to_pairs(h_perm)
            # Find the label
            idx = content.find(line)
            # Look backward for the method line
            historical[len(historical)] = h_pairs

    # Solution #7 (K=5, MSE=0.382)
    k5_perm_str = "86,32,61,40,16,83,50,66,81,12,4,96,77,36,1,90,27,17,31,24,0,67,15,46,64,8,18,63,87,92,14,26,42,6,35,19,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,10,72,37,22,95,80,44,70,28,75,41,82,23,57,69,71,13,11,58,89,68,47,39,29,84,51,85"
    k5_perm = list(map(int, k5_perm_str.split(',')))
    k5_pairs = perm_to_pairs(k5_perm)
    k5_blocks = perm_to_blocks(k5_perm)

    # Solution #8 (alt opt, MSE=0.3497)
    altopt_perm_str = "28,75,43,76,5,21,16,83,50,66,3,53,13,11,68,47,86,32,95,80,0,67,4,96,73,54,14,26,88,79,49,78,74,20,31,24,87,92,41,82,18,63,45,30,15,46,44,70,27,17,35,19,59,7,1,90,42,6,69,71,64,8,56,25,94,93,10,72,60,33,48,34,37,22,77,36,65,55,62,38,61,40,2,9,91,52,81,12,23,57,84,51,58,89,39,29,85"
    altopt_perm = list(map(int, altopt_perm_str.split(',')))
    altopt_pairs = perm_to_pairs(altopt_perm)

    # ============================================================
    # 1. Compare pairings across solutions
    # ============================================================
    print("=== Pairing Comparison ===\n")

    print(f"K5 (MSE=0.382) pairings: {len(k5_pairs)} pairs")
    print(f"AltOpt (MSE=0.350) pairings: {len(altopt_pairs)} pairs")
    print(f"Current (MSE=0.340) pairings: {len(current_pairs)} pairs")

    k5_vs_altopt = len(k5_pairs & altopt_pairs)
    k5_vs_current = len(k5_pairs & current_pairs)
    altopt_vs_current = len(altopt_pairs & current_pairs)

    print(f"\nPairing agreement:")
    print(f"  K5 vs AltOpt:    {k5_vs_altopt}/48")
    print(f"  K5 vs Current:   {k5_vs_current}/48")
    print(f"  AltOpt vs Current: {altopt_vs_current}/48")

    # Show which pairs changed
    print(f"\nPairs in K5 but NOT in Current (changed):")
    changed_from_k5 = k5_pairs - current_pairs
    for inp_idx, out_idx in sorted(changed_from_k5):
        print(f"  ({inp_idx:>2d}, {out_idx:>2d})")
    print(f"Total changed: {len(changed_from_k5)}/48")

    print(f"\nPairs in Current but NOT in K5 (new):")
    new_in_current = current_pairs - k5_pairs
    for inp_idx, out_idx in sorted(new_in_current):
        print(f"  ({inp_idx:>2d}, {out_idx:>2d})")

    # Common across all 3
    common_all = k5_pairs & altopt_pairs & current_pairs
    print(f"\nPairs common to ALL 3 solutions: {len(common_all)}/48")
    for inp_idx, out_idx in sorted(common_all):
        print(f"  ({inp_idx:>2d}, {out_idx:>2d})")

    # ============================================================
    # 2. Pairing stability for current solution
    # ============================================================
    print(f"\n\n=== Pairing Stability (Current Solution) ===\n")

    current_mse = fast_mse(X, current_blocks, pieces, last_piece, pred)
    print(f"Current MSE (2K): {current_mse:.6f}")

    stability = measure_pairing_stability(current_blocks, pieces, last_piece, X, pred)

    print(f"\nPer-position out-swap sensitivity:")
    print(f"{'Pos':>3s} {'Pair':>12s} {'min_delta':>10s} {'mean_delta':>11s} {'n_improv':>9s}")
    for s in stability:
        k = s['pos']
        inp_idx, out_idx = current_blocks[k]
        in_common = (inp_idx, out_idx) in common_all
        marker = '*' if in_common else ' '
        print(f"{k:>3d} ({inp_idx:>2d},{out_idx:>2d}){marker} {s['min_delta']:>+10.6f} "
              f"{s['mean_delta']:>+11.6f} {s['n_improving']:>9d}")

    n_with_improving = sum(1 for s in stability if s['n_improving'] > 0)
    print(f"\nPositions with an improving out-swap: {n_with_improving}/48")
    if n_with_improving > 0:
        print("These positions have WRONG pairings!")
        for s in stability:
            if s['n_improving'] > 0:
                k = s['pos']
                print(f"  pos {k}: {s['n_improving']} improving swaps, "
                      f"best Δ={s['min_delta']:.6f}")

    # ============================================================
    # 3. Per-block gradient norms
    # ============================================================
    print(f"\n\n=== Per-Block Gradient Norms ===\n")

    grad_norms, total_grad, loss = compute_grad_norms(
        current_blocks, pieces, last_piece, X, true)

    print(f"Total gradient norm: {total_grad:.4f}, Loss (vs true): {loss:.6f}")
    print(f"\nPer-block (sorted by gradient, descending):")
    indexed = [(k, grad_norms[k], current_blocks[k]) for k in range(48)]
    indexed.sort(key=lambda x: x[1], reverse=True)
    for k, gn, (inp_idx, out_idx) in indexed[:15]:
        in_common = (inp_idx, out_idx) in common_all
        marker = '*' if in_common else ' '
        print(f"  pos {k:>2d}: ({inp_idx:>2d},{out_idx:>2d}){marker} grad_norm={gn:.4f}")
    print("  ... (showing top 15)")
    print(f"  (* = pair appears in all 3 solutions)")

    # ============================================================
    # 4. Cross-check: current pairings with K5 ordering
    # ============================================================
    print(f"\n\n=== Cross-check: Current pairings with K5 ordering ===\n")
    # Use K5's ordering but current's pairings
    # Extract the ordering from K5 (which inp,out pairs, in what order)
    # and the pairing from current

    # Actually, let's check: if we keep current pairings but use K5's ordering
    # This only makes sense if the pairings are the same... they're not all the same.
    # Let's just compare MSEs of different combos.

    k5_mse = fast_mse(X, k5_blocks, pieces, last_piece, pred)
    current_mse_check = fast_mse(X, current_blocks, pieces, last_piece, pred)
    print(f"K5 solution MSE (2K): {k5_mse:.6f}")
    print(f"Current solution MSE (2K): {current_mse_check:.6f}")

    print(f"\nTotal time: {time.time():.0f}s")


if __name__ == "__main__":
    main()

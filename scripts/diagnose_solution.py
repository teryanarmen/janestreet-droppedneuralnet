"""Diagnose the current best solution to understand why we're stuck.

Tests:
1. Per-position sensitivity: try all alternative inp/out at each position
2. MSE attribution: remove each block, measure impact
3. Per-block MSE contribution: measure running MSE after each block
4. All single block swaps: is the solution locally optimal?
5. All single inp swaps + all single out swaps

Usage: python3 scripts/diagnose_solution.py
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
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[k], perm[k + 1]) for k in range(0, len(perm) - 1, 2)]
    return pairs, mse


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def compute_prefix(X, pairs, pieces):
    """Compute prefix activations: prefix[k] = activation after k blocks."""
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefix.append(x)
    return prefix


def compute_mse_from_prefix_k(prefix_k, pairs_from_k, pieces, last_sd, pred):
    """Compute MSE starting from prefix[k], running blocks from position k onward."""
    x = prefix_k
    for inp_idx, out_idx in pairs_from_k:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]

    pairs, base_mse = load_solution()
    print(f"=== Solution Diagnostics ===")
    print(f"  Current best MSE: {base_mse:.6f}")
    print(f"  Last piece: {last_piece}")
    print(f"  Pairs: {pairs[:5]} ... ({len(pairs)} total)")

    # Precompute prefix activations
    prefix = compute_prefix(X, pairs, pieces)

    # ─── Test 1: Running MSE after each block ───
    print(f"\n--- Test 1: Running MSE after each block ---")
    for k in range(48):
        out = F.linear(prefix[k + 1], last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse_at_k = ((out - pred) ** 2).mean().item()
        inp_idx, out_idx = pairs[k]
        # Also compute correction magnitude
        correction = prefix[k + 1] - prefix[k]
        corr_norm = correction.norm(dim=1).mean().item()
        x_norm = prefix[k].norm(dim=1).mean().item()
        ratio = corr_norm / x_norm if x_norm > 0 else float('inf')
        print(f"  Block {k:>2d} (inp={inp_idx:>2d}, out={out_idx:>2d}): "
              f"MSE={mse_at_k:.6f}  |f(x)|/|x|={ratio:.4f}  |f(x)|={corr_norm:.4f}")

    # ─── Test 2: Remove each block (skip it) ───
    print(f"\n--- Test 2: Impact of removing each block ---")
    removal_impacts = []
    for k in range(48):
        # Skip block k: connect prefix[k] directly to blocks k+1..47
        remaining = pairs[k + 1:]
        mse_without = compute_mse_from_prefix_k(prefix[k], remaining, pieces, last_sd, pred)
        impact = mse_without - base_mse
        removal_impacts.append((k, impact, pairs[k]))
        print(f"  Remove block {k:>2d} (inp={pairs[k][0]:>2d}, out={pairs[k][1]:>2d}): "
              f"MSE={mse_without:.6f}  (delta={impact:+.6f})")

    # Sort by impact
    removal_impacts.sort(key=lambda x: x[1])
    print(f"\n  Blocks that HELP most (removing hurts):")
    for k, impact, pair in removal_impacts[-5:]:
        print(f"    Block {k}: delta={impact:+.6f} (inp={pair[0]}, out={pair[1]})")
    print(f"  Blocks that HURT most (removing helps):")
    for k, impact, pair in removal_impacts[:5]:
        print(f"    Block {k}: delta={impact:+.6f} (inp={pair[0]}, out={pair[1]})")

    # ─── Test 3: All single block swaps ───
    print(f"\n--- Test 3: All single block swaps ({48*47//2} swaps) ---")
    t0 = time.time()
    best_swap = None
    best_swap_mse = base_mse
    n_improving = 0

    for i in range(48):
        for j in range(i + 1, 48):
            # Swap blocks i and j
            new_pairs = list(pairs)
            new_pairs[i], new_pairs[j] = new_pairs[j], new_pairs[i]
            # Recompute from position i
            mse = compute_mse_from_prefix_k(prefix[i], new_pairs[i:], pieces, last_sd, pred)
            if mse < base_mse:
                n_improving += 1
            if mse < best_swap_mse:
                best_swap_mse = mse
                best_swap = (i, j, "block_swap")

    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Improving swaps: {n_improving}/{48*47//2}")
    if best_swap:
        print(f"  Best block swap: positions {best_swap[0]},{best_swap[1]} → "
              f"MSE={best_swap_mse:.6f} (delta={best_swap_mse-base_mse:+.6f})")
    else:
        print(f"  No improving block swaps found — locally optimal for block swaps.")

    # ─── Test 4: All single inp swaps ───
    print(f"\n--- Test 4: All single inp swaps ({48*47//2} swaps) ---")
    t0 = time.time()
    best_inp_swap = None
    best_inp_mse = base_mse
    n_improving_inp = 0

    for i in range(48):
        for j in range(i + 1, 48):
            # Swap inp layers between blocks i and j
            new_pairs = list(pairs)
            new_pairs[i] = (pairs[j][0], pairs[i][1])
            new_pairs[j] = (pairs[i][0], pairs[j][1])
            start = min(i, j)
            mse = compute_mse_from_prefix_k(prefix[start], new_pairs[start:], pieces, last_sd, pred)
            if mse < base_mse:
                n_improving_inp += 1
            if mse < best_inp_mse:
                best_inp_mse = mse
                best_inp_swap = (i, j, "inp_swap")

    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Improving inp swaps: {n_improving_inp}/{48*47//2}")
    if best_inp_swap:
        print(f"  Best inp swap: positions {best_inp_swap[0]},{best_inp_swap[1]} → "
              f"MSE={best_inp_mse:.6f} (delta={best_inp_mse-base_mse:+.6f})")
    else:
        print(f"  No improving inp swaps — locally optimal for inp swaps.")

    # ─── Test 5: All single out swaps ───
    print(f"\n--- Test 5: All single out swaps ({48*47//2} swaps) ---")
    t0 = time.time()
    best_out_swap = None
    best_out_mse = base_mse
    n_improving_out = 0

    for i in range(48):
        for j in range(i + 1, 48):
            # Swap out layers between blocks i and j
            new_pairs = list(pairs)
            new_pairs[i] = (pairs[i][0], pairs[j][1])
            new_pairs[j] = (pairs[j][0], pairs[i][1])
            start = min(i, j)
            mse = compute_mse_from_prefix_k(prefix[start], new_pairs[start:], pieces, last_sd, pred)
            if mse < base_mse:
                n_improving_out += 1
            if mse < best_out_mse:
                best_out_mse = mse
                best_out_swap = (i, j, "out_swap")

    print(f"  Time: {time.time()-t0:.1f}s")
    print(f"  Improving out swaps: {n_improving_out}/{48*47//2}")
    if best_out_swap:
        print(f"  Best out swap: positions {best_out_swap[0]},{best_out_swap[1]} → "
              f"MSE={best_out_mse:.6f} (delta={best_out_mse-base_mse:+.6f})")
    else:
        print(f"  No improving out swaps — locally optimal for out swaps.")

    # ─── Test 6: Best of all single moves ───
    print(f"\n--- Test 6: Summary of single-move landscape ---")
    all_bests = []
    if best_swap and best_swap_mse < base_mse:
        all_bests.append((best_swap_mse, best_swap))
    if best_inp_swap and best_inp_mse < base_mse:
        all_bests.append((best_inp_mse, best_inp_swap))
    if best_out_swap and best_out_mse < base_mse:
        all_bests.append((best_out_mse, best_out_swap))

    if all_bests:
        all_bests.sort()
        print(f"  {len(all_bests)} improving single-move types found:")
        for mse, (i, j, move_type) in all_bests:
            print(f"    {move_type} ({i},{j}): MSE={mse:.6f} (delta={mse-base_mse:+.6f})")
        print(f"\n  The solution is NOT locally optimal! SA should have found these.")
        print(f"  This suggests the SA either hasn't run enough or has a bug.")
    else:
        print(f"  Solution IS locally optimal for all single swaps.")
        print(f"  To improve, need coordinated multi-block moves.")

    # ─── Test 7: Correction ratio analysis ───
    print(f"\n--- Test 7: Correction ratio analysis ---")
    ratios = []
    for k in range(48):
        correction = prefix[k + 1] - prefix[k]
        corr_norm = correction.norm(dim=1).mean().item()
        x_norm = prefix[k].norm(dim=1).mean().item()
        ratios.append(corr_norm / x_norm if x_norm > 0 else 0)
    ratios = np.array(ratios)
    print(f"  Mean correction ratio: {ratios.mean():.4f}")
    print(f"  Std correction ratio: {ratios.std():.4f}")
    print(f"  Max correction ratio: {ratios.max():.4f} (block {ratios.argmax()})")
    print(f"  Min correction ratio: {ratios.min():.4f} (block {ratios.argmin()})")

    # Check if ratios decrease with position (expected for well-ordered chain)
    first_half = ratios[:24].mean()
    second_half = ratios[24:].mean()
    print(f"  First half mean: {first_half:.4f}, Second half mean: {second_half:.4f}")
    correlation = np.corrcoef(np.arange(48), ratios)[0, 1]
    print(f"  Correlation(position, ratio): {correlation:.4f}")

    print("\n=== Done ===")


if __name__ == "__main__":
    main()

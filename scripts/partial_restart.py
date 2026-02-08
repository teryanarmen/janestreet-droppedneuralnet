"""Partial restart: remove weakly-placed blocks and re-insert at optimal positions.

Strategy:
1. Identify N blocks with smallest removal impact (least well-placed)
2. Remove them from the chain
3. Re-insert one by one at the best position (greedy insert)
4. Repeat with different N values

This allows coordinated multi-block moves that SA's single swaps can't achieve.

Usage: python3 scripts/partial_restart.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import random
import itertools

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


def full_mse(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def compute_removal_impacts(X, pairs, pieces, last_sd, pred, base_mse):
    """Compute MSE impact of removing each block."""
    impacts = []
    # Precompute prefix
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefix.append(x)

    for k in range(len(pairs)):
        # Skip block k
        x = prefix[k]
        for j in range(k + 1, len(pairs)):
            x = block_forward(x, pieces, pairs[j][0], pairs[j][1])
        out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((out - pred) ** 2).mean().item()
        impacts.append((k, mse - base_mse, pairs[k]))
    return impacts


def greedy_reinsert(skeleton_pairs, blocks_to_insert, pieces, last_sd, X, pred):
    """Re-insert removed blocks one by one at optimal positions."""
    pairs = list(skeleton_pairs)

    for block in blocks_to_insert:
        best_mse = float('inf')
        best_pos = None

        for pos in range(len(pairs) + 1):
            test_pairs = pairs[:pos] + [block] + pairs[pos:]
            mse = full_mse(X, test_pairs, pieces, last_sd, pred)
            if mse < best_mse:
                best_mse = mse
                best_pos = pos

        pairs = pairs[:best_pos] + [block] + pairs[best_pos:]

    return pairs, full_mse(X, pairs, pieces, last_sd, pred)


def save_if_best(pairs, mse, last_piece, method):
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
        perm.append(last_piece)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** SAVED new best: MSE={mse:.6f} (was {current_best:.6f})")
        return True
    return False


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]

    pairs, base_mse = load_solution()
    print(f"=== Partial Restart Solver ===")
    print(f"  Starting MSE: {base_mse:.6f}")

    # Compute removal impacts
    print(f"\n--- Computing removal impacts ---")
    impacts = compute_removal_impacts(X, pairs, pieces, last_sd, pred, base_mse)
    impacts.sort(key=lambda x: x[1])  # Sort by impact (least impactful first)

    print(f"  5 least impactful blocks:")
    for k, impact, pair in impacts[:5]:
        print(f"    Block {k} (inp={pair[0]}, out={pair[1]}): removal delta={impact:+.6f}")

    # Strategy 1: Remove N least-impactful blocks and re-insert
    print(f"\n--- Strategy 1: Remove least-impactful, re-insert ---")
    overall_best_mse = base_mse
    overall_best_pairs = list(pairs)

    for n_remove in [2, 3, 4, 5, 6, 8, 10, 12, 15]:
        t0 = time.time()
        blocks_to_remove = [impacts[i] for i in range(n_remove)]
        remove_indices = set(b[0] for b in blocks_to_remove)
        removed_blocks = [b[2] for b in blocks_to_remove]

        # Build skeleton (keep blocks not being removed)
        skeleton = [p for i, p in enumerate(pairs) if i not in remove_indices]

        # Re-insert removed blocks
        new_pairs, new_mse = greedy_reinsert(skeleton, removed_blocks, pieces, last_sd, X, pred)
        elapsed = time.time() - t0

        improved = "IMPROVED!" if new_mse < base_mse else ""
        print(f"  N={n_remove:>2d}: MSE={new_mse:.6f} (delta={new_mse-base_mse:+.6f}) "
              f"[{elapsed:.1f}s] {improved}")

        if new_mse < overall_best_mse:
            overall_best_mse = new_mse
            overall_best_pairs = list(new_pairs)

    # Strategy 2: Remove N MOST impactful blocks (they're in critical positions,
    # maybe they'd work even better in different positions)
    print(f"\n--- Strategy 2: Remove most-impactful, re-insert ---")
    for n_remove in [2, 3, 4, 5]:
        t0 = time.time()
        blocks_to_remove = [impacts[-(i + 1)] for i in range(n_remove)]
        remove_indices = set(b[0] for b in blocks_to_remove)
        removed_blocks = [b[2] for b in blocks_to_remove]

        skeleton = [p for i, p in enumerate(pairs) if i not in remove_indices]
        new_pairs, new_mse = greedy_reinsert(skeleton, removed_blocks, pieces, last_sd, X, pred)
        elapsed = time.time() - t0

        improved = "IMPROVED!" if new_mse < base_mse else ""
        print(f"  N={n_remove:>2d}: MSE={new_mse:.6f} (delta={new_mse-base_mse:+.6f}) "
              f"[{elapsed:.1f}s] {improved}")

        if new_mse < overall_best_mse:
            overall_best_mse = new_mse
            overall_best_pairs = list(new_pairs)

    # Strategy 3: Remove blocks from specific MSE "trouble spots"
    # (where running MSE increases most)
    print(f"\n--- Strategy 3: Remove from MSE trouble spots ---")
    # Compute running MSE
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefix.append(x)

    running_mse = []
    for k in range(48):
        out = F.linear(prefix[k + 1], last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((out - pred) ** 2).mean().item()
        running_mse.append(mse)

    # Find blocks where running MSE increases (these blocks are making things worse)
    mse_deltas = []
    for k in range(1, 48):
        delta = running_mse[k] - running_mse[k - 1]
        mse_deltas.append((k, delta, pairs[k]))

    mse_deltas.sort(key=lambda x: x[1], reverse=True)  # Biggest increases first
    print(f"  Blocks causing biggest MSE increases:")
    for k, delta, pair in mse_deltas[:8]:
        print(f"    Block {k} (inp={pair[0]}, out={pair[1]}): running MSE delta={delta:+.6f}")

    # Remove the top MSE-increasing blocks
    for n_remove in [3, 5, 8]:
        t0 = time.time()
        remove_indices = set(b[0] for b in mse_deltas[:n_remove])
        removed_blocks = [pairs[i] for i in sorted(remove_indices)]
        skeleton = [p for i, p in enumerate(pairs) if i not in remove_indices]

        new_pairs, new_mse = greedy_reinsert(skeleton, removed_blocks, pieces, last_sd, X, pred)
        elapsed = time.time() - t0

        improved = "IMPROVED!" if new_mse < base_mse else ""
        print(f"  N={n_remove:>2d} (MSE-increasing): MSE={new_mse:.6f} "
              f"(delta={new_mse-base_mse:+.6f}) [{elapsed:.1f}s] {improved}")

        if new_mse < overall_best_mse:
            overall_best_mse = new_mse
            overall_best_pairs = list(new_pairs)

    # Strategy 4: Random subsets (try different groups of blocks to remove)
    print(f"\n--- Strategy 4: Random subset removal (20 trials, N=5) ---")
    random.seed(42)
    for trial in range(20):
        remove_indices = set(random.sample(range(48), 5))
        removed_blocks = [pairs[i] for i in sorted(remove_indices)]
        skeleton = [p for i, p in enumerate(pairs) if i not in remove_indices]

        new_pairs, new_mse = greedy_reinsert(skeleton, removed_blocks, pieces, last_sd, X, pred)

        if new_mse < overall_best_mse:
            overall_best_mse = new_mse
            overall_best_pairs = list(new_pairs)
            print(f"    Trial {trial}: MSE={new_mse:.6f} IMPROVED! "
                  f"(removed positions {sorted(remove_indices)})")

    # Save best
    print(f"\n--- Results ---")
    print(f"  Starting MSE: {base_mse:.6f}")
    print(f"  Best achieved: {overall_best_mse:.6f} (delta={overall_best_mse-base_mse:+.6f})")

    if overall_best_mse < base_mse:
        saved = save_if_best(overall_best_pairs, overall_best_mse, last_piece, "partial_restart")
        if saved:
            # Run iteratively — use new solution as base and repeat
            print(f"\n--- Iterating on improved solution ---")
            for iteration in range(5):
                impacts2 = compute_removal_impacts(
                    X, overall_best_pairs, pieces, last_sd, pred, overall_best_mse)
                impacts2.sort(key=lambda x: x[1])

                improved_this_iter = False
                for n_remove in [2, 3, 5, 8]:
                    blocks_to_remove = [impacts2[i] for i in range(n_remove)]
                    remove_indices = set(b[0] for b in blocks_to_remove)
                    removed_blocks = [b[2] for b in blocks_to_remove]
                    skeleton = [p for i, p in enumerate(overall_best_pairs)
                                if i not in remove_indices]
                    new_pairs, new_mse = greedy_reinsert(
                        skeleton, removed_blocks, pieces, last_sd, X, pred)

                    if new_mse < overall_best_mse:
                        overall_best_mse = new_mse
                        overall_best_pairs = list(new_pairs)
                        improved_this_iter = True
                        print(f"  Iter {iteration}, N={n_remove}: MSE={new_mse:.6f}")
                        save_if_best(overall_best_pairs, overall_best_mse,
                                     last_piece, "partial_restart")

                if not improved_this_iter:
                    print(f"  Iter {iteration}: no improvement, stopping.")
                    break

    print(f"\n=== Final best: {overall_best_mse:.6f} ===")


if __name__ == "__main__":
    main()

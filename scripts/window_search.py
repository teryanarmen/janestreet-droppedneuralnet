"""Exhaustive window search: try all permutations within sliding windows.

For each window of K consecutive blocks, try all K! orderings.
This finds coordinated multi-block moves that single-swap SA can't.

With K=5: 120 orderings per window, 44 windows = 5,280 evaluations (trivial)
With K=6: 720 orderings per window, 43 windows = 30,960 evaluations (fast)

Uses prefix caching: only recompute from window start onward.
Iterates: apply best improvement, recompute, repeat until convergence.

Usage: python3 scripts/window_search.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import itertools
import math as _math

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
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefix.append(x)
    return prefix


def compute_suffix_mse(x_start, pairs_suffix, pieces, last_sd, pred):
    """Run blocks from x_start through suffix pairs, then LastLayer, return MSE."""
    x = x_start
    for inp_idx, out_idx in pairs_suffix:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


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
def window_search_pass(pairs, pieces, last_sd, X, pred, window_size, prefix=None):
    """One pass of sliding window search over all positions.
    Returns (improved_pairs, mse, n_improvements)."""
    current_pairs = list(pairs)
    if prefix is None:
        prefix = compute_prefix(X, current_pairs, pieces)

    n_improvements = 0
    current_mse = compute_suffix_mse(prefix[0], current_pairs, pieces, last_sd, pred)

    for start in range(48 - window_size + 1):
        window_blocks = current_pairs[start:start + window_size]
        suffix_after = current_pairs[start + window_size:]
        x_at_start = prefix[start]

        best_local_mse = current_mse
        best_local_perm = None

        # Try all permutations of the window
        for perm_indices in itertools.permutations(range(window_size)):
            reordered = [window_blocks[i] for i in perm_indices]
            test_suffix = reordered + suffix_after
            mse = compute_suffix_mse(x_at_start, test_suffix, pieces, last_sd, pred)

            if mse < best_local_mse:
                best_local_mse = mse
                best_local_perm = perm_indices

        if best_local_perm is not None:
            # Apply the improvement
            reordered = [window_blocks[i] for i in best_local_perm]
            current_pairs[start:start + window_size] = reordered
            # Recompute prefix from start onward
            x = prefix[start]
            for k in range(start, 48):
                x = block_forward(x, pieces, current_pairs[k][0], current_pairs[k][1])
                prefix[k + 1] = x
            current_mse = best_local_mse
            n_improvements += 1

    return current_pairs, current_mse, n_improvements


@torch.no_grad()
def window_search_with_pairing(pairs, pieces, last_sd, X, pred, window_size):
    """Window search that also tries re-pairing within the window.
    For K blocks: try all K! orderings × all K! inp assignments = (K!)^2 combos.
    """
    current_pairs = list(pairs)
    prefix = compute_prefix(X, current_pairs, pieces)
    current_mse = compute_suffix_mse(prefix[0], current_pairs, pieces, last_sd, pred)

    n_improvements = 0

    for start in range(48 - window_size + 1):
        window_blocks = current_pairs[start:start + window_size]
        suffix_after = current_pairs[start + window_size:]
        x_at_start = prefix[start]

        # Extract inp and out pieces from window
        window_inps = [b[0] for b in window_blocks]
        window_outs = [b[1] for b in window_blocks]

        best_local_mse = current_mse
        best_combo = None

        # Try all orderings × all inp pairings
        # (fixing out ordering, varying inp assignment and block order)
        for order_perm in itertools.permutations(range(window_size)):
            ordered_outs = [window_outs[i] for i in order_perm]
            for inp_perm in itertools.permutations(range(window_size)):
                reordered_pairs = [(window_inps[inp_perm[k]], ordered_outs[k])
                                   for k in range(window_size)]
                test_suffix = reordered_pairs + suffix_after
                mse = compute_suffix_mse(x_at_start, test_suffix, pieces, last_sd, pred)

                if mse < best_local_mse:
                    best_local_mse = mse
                    best_combo = reordered_pairs

        if best_combo is not None:
            current_pairs[start:start + window_size] = best_combo
            x = prefix[start]
            for k in range(start, 48):
                x = block_forward(x, pieces, current_pairs[k][0], current_pairs[k][1])
                prefix[k + 1] = x
            current_mse = best_local_mse
            n_improvements += 1

    return current_pairs, current_mse, n_improvements


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]

    pairs, base_mse = load_solution()
    print(f"=== Exhaustive Window Search ===")
    print(f"  Starting MSE: {base_mse:.6f}")

    current_pairs = list(pairs)
    current_mse = base_mse

    # Phase 1: Order-only window search with increasing window sizes
    for window_size in [3, 4, 5, 6]:
        print(f"\n--- Window size {window_size} (order only, {window_size}! = "
              f"{_math.factorial(window_size)} perms/window) ---")

        total_improvements = 0
        for iteration in range(10):  # Repeat passes until convergence
            t0 = time.time()
            current_pairs, current_mse, n_imp = window_search_pass(
                current_pairs, pieces, last_sd, X, pred, window_size)
            elapsed = time.time() - t0

            total_improvements += n_imp
            print(f"  Pass {iteration}: MSE={current_mse:.6f} "
                  f"({n_imp} improvements, {elapsed:.1f}s)")

            if n_imp == 0:
                break

        if total_improvements > 0:
            print(f"  Total improvements: {total_improvements}")
            save_if_best(current_pairs, current_mse, last_piece,
                         f"window_search_k{window_size}")

    # Phase 2: Window search with re-pairing (much more expensive)
    # Only for small windows due to (K!)^2 complexity
    for window_size in [2, 3]:
        combos = _math.factorial(window_size) ** 2
        print(f"\n--- Window size {window_size} (with re-pairing, "
              f"{combos} combos/window) ---")

        for iteration in range(10):
            t0 = time.time()
            current_pairs, current_mse, n_imp = window_search_with_pairing(
                current_pairs, pieces, last_sd, X, pred, window_size)
            elapsed = time.time() - t0

            print(f"  Pass {iteration}: MSE={current_mse:.6f} "
                  f"({n_imp} improvements, {elapsed:.1f}s)")

            if n_imp == 0:
                break

        save_if_best(current_pairs, current_mse, last_piece,
                     f"window_search_pair_k{window_size}")

    # Phase 3: Non-contiguous window search
    # Instead of consecutive positions, try all pairs of 2 non-adjacent blocks
    # with both ordering AND pairing changes
    print(f"\n--- Non-contiguous pair search (all pairs × all combos) ---")
    t0 = time.time()
    prefix = compute_prefix(X, current_pairs, pieces)
    n_improvements = 0

    for iteration in range(10):
        improved_this_round = False
        for i in range(48):
            for j in range(i + 2, 48):  # Skip adjacent (already covered)
                # Try all 4 combos: swap blocks, swap inp, swap out, swap both
                original_i = current_pairs[i]
                original_j = current_pairs[j]

                candidates = [
                    # (new_i, new_j, label)
                    (original_j, original_i, "block_swap"),
                    ((original_j[0], original_i[1]), (original_i[0], original_j[1]), "inp_swap"),
                    ((original_i[0], original_j[1]), (original_j[0], original_i[1]), "out_swap"),
                    ((original_j[0], original_j[1]), (original_i[0], original_i[1]), "both_swap"),
                ]

                for new_i, new_j, label in candidates:
                    test_pairs = list(current_pairs)
                    test_pairs[i] = new_i
                    test_pairs[j] = new_j

                    # Recompute from min(i, j) = i
                    x = prefix[i]
                    for k in range(i, 48):
                        x = block_forward(x, pieces, test_pairs[k][0], test_pairs[k][1])
                    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
                    mse = ((out - pred) ** 2).mean().item()

                    if mse < current_mse:
                        current_pairs = test_pairs
                        current_mse = mse
                        # Update prefix
                        x = prefix[i]
                        for k in range(i, 48):
                            x = block_forward(x, pieces, current_pairs[k][0],
                                              current_pairs[k][1])
                            prefix[k + 1] = x
                        n_improvements += 1
                        improved_this_round = True
                        if n_improvements <= 20:
                            print(f"    {label} ({i},{j}): MSE={mse:.6f}")

        if not improved_this_round:
            break
        print(f"  Iteration {iteration}: MSE={current_mse:.6f} "
              f"(total improvements: {n_improvements})")

    elapsed = time.time() - t0
    print(f"  Non-contiguous: {n_improvements} improvements, {elapsed:.1f}s")
    save_if_best(current_pairs, current_mse, last_piece, "window_search_noncontig")

    print(f"\n=== Final MSE: {current_mse:.6f} ===")
    print(f"  Started at: {base_mse:.6f}")
    print(f"  Improvement: {base_mse - current_mse:.6f}")


if __name__ == "__main__":
    main()

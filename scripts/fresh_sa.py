"""Fresh SA from random start — both pairing and ordering mutations.

Tests whether SA from a completely random start (random pairing + random ordering)
can find a fundamentally different basin than the current solution.

Previous SA always started from oracle greedy. This starts from random.

Does NOT write to best_solution.txt. Prints results to stdout.

Usage: python3 scripts/fresh_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import random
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


@torch.no_grad()
def compute_mse(X, pred, blocks, pieces, last_piece):
    """Compute MSE for a given block ordering."""
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    output = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((output - pred) ** 2).mean().item()


def sa_run(X, pred, pieces, inp_pieces, out_pieces, last_piece,
           init_blocks=None, n_iters=50000, t_start=1.0, t_end=0.0001, seed=42):
    """Run SA with both pairing and ordering mutations."""
    random.seed(seed)
    np.random.seed(seed)

    N_samples = min(3000, X.shape[0])
    X_sub = X[:N_samples]
    pred_sub = pred[:N_samples]

    # Initialize
    if init_blocks is None:
        # Random pairing + random ordering
        inp_list = list(inp_pieces)
        out_list = list(out_pieces)
        random.shuffle(inp_list)
        random.shuffle(out_list)
        blocks = list(zip(inp_list, out_list))
    else:
        blocks = [tuple(b) for b in init_blocks]

    current_mse = compute_mse(X_sub, pred_sub, blocks, pieces, last_piece)
    best_mse = current_mse
    best_blocks = list(blocks)

    print(f"  Initial MSE: {current_mse:.6f}")
    n_improve = 0
    n_accept = 0

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / n_iters)

        # Choose mutation type
        r = random.random()
        if r < 0.35:
            # Block swap (swap two blocks in ordering)
            a, b = random.sample(range(48), 2)
            blocks[a], blocks[b] = blocks[b], blocks[a]
            undo = lambda: (blocks.__setitem__(a, blocks[b]),
                           blocks.__setitem__(b, blocks[a]))
            # Actually easier:
            new_mse = compute_mse(X_sub, pred_sub, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a], blocks[b] = blocks[b], blocks[a]

        elif r < 0.55:
            # Swap inp between two blocks
            a, b = random.sample(range(48), 2)
            old_a, old_b = blocks[a], blocks[b]
            blocks[a] = (old_b[0], old_a[1])
            blocks[b] = (old_a[0], old_b[1])
            new_mse = compute_mse(X_sub, pred_sub, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a] = old_a
                blocks[b] = old_b

        elif r < 0.75:
            # Swap out between two blocks
            a, b = random.sample(range(48), 2)
            old_a, old_b = blocks[a], blocks[b]
            blocks[a] = (old_a[0], old_b[1])
            blocks[b] = (old_b[0], old_a[1])
            new_mse = compute_mse(X_sub, pred_sub, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a] = old_a
                blocks[b] = old_b

        else:
            # Relocation: move block from pos a to pos b
            a = random.randint(0, 47)
            b = random.randint(0, 47)
            if a != b:
                block = blocks.pop(a)
                blocks.insert(b, block)
                new_mse = compute_mse(X_sub, pred_sub, blocks, pieces, last_piece)
                delta = new_mse - current_mse
                if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                    current_mse = new_mse
                    n_accept += 1
                    if current_mse < best_mse:
                        best_mse = current_mse
                        best_blocks = list(blocks)
                        n_improve += 1
                else:
                    blocks.pop(b)
                    blocks.insert(a, block)

        if (it + 1) % 5000 == 0:
            rate = n_accept / (it + 1)
            print(f"    iter {it+1}: best_mse={best_mse:.6f}, curr={current_mse:.6f}, "
                  f"t={t:.6f}, accept_rate={rate:.3f}")

    return best_blocks, best_mse


@torch.no_grad()
def main():
    print("=== Fresh SA from Random Start ===\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    current_perm, current_pairs = load_current_solution()

    # Extract current blocks
    current_blocks = []
    for k in range(0, len(current_perm) - 1, 2):
        current_blocks.append((current_perm[k], current_perm[k+1]))

    # Run 1: Fresh SA from random
    print("Run 1: Random start, 50K iters")
    t0 = time.time()
    blocks1, mse1 = sa_run(X, pred, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=None, n_iters=50000, t_start=2.0, t_end=0.0001, seed=42)
    t1 = time.time()
    print(f"  Result: MSE={mse1:.6f} ({t1-t0:.1f}s)")

    # Verify on full data
    full_mse1 = compute_mse(X, pred, blocks1, pieces, last_piece)
    print(f"  Full data MSE: {full_mse1:.6f}")

    # Compare pairings
    found_pairs = set(blocks1)
    pair_matches = len(found_pairs & current_pairs)
    print(f"  Pairing matches with current: {pair_matches}/48")

    # Run 2: Another random start
    print("\nRun 2: Different random start, 50K iters")
    t0 = time.time()
    blocks2, mse2 = sa_run(X, pred, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=None, n_iters=50000, t_start=2.0, t_end=0.0001, seed=123)
    t1 = time.time()
    print(f"  Result: MSE={mse2:.6f} ({t1-t0:.1f}s)")
    full_mse2 = compute_mse(X, pred, blocks2, pieces, last_piece)
    print(f"  Full data MSE: {full_mse2:.6f}")

    found_pairs2 = set(blocks2)
    pair_matches2 = len(found_pairs2 & current_pairs)
    pair_matches_12 = len(found_pairs & found_pairs2)
    print(f"  Pairing matches with current: {pair_matches2}/48")
    print(f"  Pairing matches between runs 1&2: {pair_matches_12}/48")

    # Run 3: Start from current solution (for reference)
    print("\nRun 3: Current solution start, 50K iters")
    t0 = time.time()
    blocks3, mse3 = sa_run(X, pred, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=current_blocks, n_iters=50000,
                            t_start=0.1, t_end=0.0001, seed=42)
    t1 = time.time()
    print(f"  Result: MSE={mse3:.6f} ({t1-t0:.1f}s)")
    full_mse3 = compute_mse(X, pred, blocks3, pieces, last_piece)
    print(f"  Full data MSE: {full_mse3:.6f}")

    found_pairs3 = set(blocks3)
    pair_matches3 = len(found_pairs3 & current_pairs)
    print(f"  Pairing matches with current: {pair_matches3}/48")

    # Cross-comparison of all 3 runs
    print("\n=== Cross-Comparison ===")
    for name, pairs in [("Run 1", found_pairs), ("Run 2", found_pairs2), ("Run 3", found_pairs3)]:
        for name2, pairs2 in [("Run 1", found_pairs), ("Run 2", found_pairs2),
                               ("Run 3", found_pairs3), ("Current", current_pairs)]:
            if name != name2:
                matches = len(pairs & pairs2)
                print(f"  {name} vs {name2}: {matches}/48 pairs match")

    # Best overall
    results = [(full_mse1, blocks1, "Run 1"), (full_mse2, blocks2, "Run 2"),
               (full_mse3, blocks3, "Run 3")]
    results.sort()
    print(f"\n=== Best Result: {results[0][2]} MSE={results[0][0]:.6f} ===")

    best_blocks = results[0][1]
    perm = []
    for inp_idx, out_idx in best_blocks:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    print(f"permutation: {','.join(map(str, perm))}")


if __name__ == "__main__":
    main()

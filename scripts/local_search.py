"""Targeted local search with smarter mutations.

Instead of random SA mutations, systematically try:
1. Full sweep: for each position, try swapping with every other position
2. Pairing sweep: for each position, try all 48 out pieces (change pairing)
3. Relocation: remove block from pos i, insert at pos j
4. 3-opt: cyclic rotation of 3 blocks

Then follow up with SA at very low temperature for fine-tuning.

Usage: python3 scripts/local_search.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import random
import math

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


def fast_mse(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse_val = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse_val = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k+1]))
    return pairs, perm[-1], mse_val


def save_solution(pairs, mse, last_piece, method):
    # Read current best to avoid overwriting a better solution from another process
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
                    if mse >= current_best:
                        return
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    with open(BEST_PATH, 'w') as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, perm))}\n")
    print(f"  ** Saved: MSE={mse:.6f}")


@torch.no_grad()
def swap_sweep(pairs, pieces, last_sd, X, pred):
    """Try swapping every pair of positions. O(48^2) evaluations per sweep."""
    n = len(pairs)
    current_mse = fast_mse(X, pairs, pieces, last_sd, pred)
    improved = True
    total_improvements = 0

    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                candidate = list(pairs)
                candidate[i], candidate[j] = candidate[j], candidate[i]
                m = fast_mse(X, candidate, pieces, last_sd, pred)
                if m < current_mse - 1e-8:
                    pairs = candidate
                    current_mse = m
                    improved = True
                    total_improvements += 1
                    print(f"    swap ({i},{j}): MSE={m:.6f}")

    print(f"  Swap sweep: {total_improvements} improvements, MSE={current_mse:.6f}")
    return pairs, current_mse


@torch.no_grad()
def pairing_sweep(pairs, pieces, out_pieces, last_sd, X, pred):
    """For each position, try changing its out piece to every possible out piece.
    When changing out at position i, must also swap with whoever currently has that out."""
    n = len(pairs)
    current_mse = fast_mse(X, pairs, pieces, last_sd, pred)
    improved = True
    total_improvements = 0

    while improved:
        improved = False
        for i in range(n):
            inp_i, out_i = pairs[i]
            for j in range(n):
                if i == j:
                    continue
                # Try swapping out pieces between positions i and j
                inp_j, out_j = pairs[j]
                candidate = list(pairs)
                candidate[i] = (inp_i, out_j)
                candidate[j] = (inp_j, out_i)
                m = fast_mse(X, candidate, pieces, last_sd, pred)
                if m < current_mse - 1e-8:
                    pairs = candidate
                    current_mse = m
                    improved = True
                    total_improvements += 1
                    print(f"    out_swap ({i},{j}): MSE={m:.6f}")

            # Also try swapping inp pieces
            for j in range(n):
                if i == j:
                    continue
                inp_j, out_j = pairs[j]
                candidate = list(pairs)
                candidate[i] = (inp_j, pairs[i][1])
                candidate[j] = (pairs[i][0], out_j)
                m = fast_mse(X, candidate, pieces, last_sd, pred)
                if m < current_mse - 1e-8:
                    pairs = candidate
                    current_mse = m
                    improved = True
                    total_improvements += 1
                    print(f"    inp_swap ({i},{j}): MSE={m:.6f}")

    print(f"  Pairing sweep: {total_improvements} improvements, MSE={current_mse:.6f}")
    return pairs, current_mse


@torch.no_grad()
def relocation_sweep(pairs, pieces, last_sd, X, pred):
    """Try removing each block and inserting at every other position."""
    n = len(pairs)
    current_mse = fast_mse(X, pairs, pieces, last_sd, pred)
    improved = True
    total_improvements = 0

    while improved:
        improved = False
        for i in range(n):
            block = pairs[i]
            remaining = pairs[:i] + pairs[i+1:]
            for j in range(n):  # n positions in remaining (including end)
                if j == i:
                    continue
                candidate = remaining[:j] + [block] + remaining[j:]
                m = fast_mse(X, candidate, pieces, last_sd, pred)
                if m < current_mse - 1e-8:
                    pairs = candidate
                    current_mse = m
                    improved = True
                    total_improvements += 1
                    print(f"    relocate {i}->{j}: MSE={m:.6f}")
                    break  # restart inner loop since pairs changed
            if improved:
                break  # restart outer loop

    print(f"  Relocation sweep: {total_improvements} improvements, MSE={current_mse:.6f}")
    return pairs, current_mse


@torch.no_grad()
def sa_fine_tune(pairs, pieces, last_piece, X, pred, n_iters=5000):
    """SA at very low temperature for fine-tuning."""
    random.seed(999)
    last_sd = pieces[last_piece]
    out_pieces = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])

    current_pairs = list(pairs)
    current_mse = fast_mse(X, current_pairs, pieces, last_sd, pred)
    best_pairs = list(current_pairs)
    best_mse = current_mse

    t_start = 0.01
    t_end = 0.000001

    print(f"\n=== SA Fine-Tune ({n_iters} iters, T={t_start}→{t_end}) ===")
    print(f"  Initial MSE: {current_mse:.6f}")

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / max(n_iters - 1, 1))

        move_type = random.random()
        candidate = list(current_pairs)

        if move_type < 0.35:
            # Swap two blocks
            i, j = random.sample(range(48), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif move_type < 0.55:
            # Swap inp
            i, j = random.sample(range(48), 2)
            candidate[i] = (candidate[j][0], candidate[i][1])
            candidate[j] = (current_pairs[i][0], candidate[j][1])
        elif move_type < 0.75:
            # Swap out
            i, j = random.sample(range(48), 2)
            candidate[i] = (candidate[i][0], candidate[j][1])
            candidate[j] = (candidate[j][0], current_pairs[i][1])
        elif move_type < 0.90:
            # Relocate: move one block to a random new position
            i = random.randint(0, 47)
            block = candidate.pop(i)
            j = random.randint(0, 46)
            candidate.insert(j, block)
        else:
            # Reverse a short subsequence (2-5 blocks)
            length = random.randint(2, 5)
            i = random.randint(0, 48 - length)
            candidate[i:i+length] = reversed(candidate[i:i+length])

        cand_mse = fast_mse(X, candidate, pieces, last_sd, pred)
        delta = cand_mse - current_mse

        if delta < 0 or random.random() < math.exp(-delta / max(t, 1e-10)):
            current_pairs = candidate
            current_mse = cand_mse
            if current_mse < best_mse:
                best_pairs = list(current_pairs)
                best_mse = current_mse
                print(f"  new best: {best_mse:.6f}")

        if (it + 1) % 1000 == 0:
            print(f"  [{it+1:>5d}] best={best_mse:.6f}  T={t:.8f}", flush=True)

    print(f"  Final best MSE: {best_mse:.6f}")
    return best_pairs, best_mse


if __name__ == "__main__":
    print("=== Targeted Local Search ===\n")
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]
    pairs, _, init_mse = load_solution()

    print(f"Starting MSE: {init_mse:.6f}\n")

    # Round 1: Swap sweep (ordering)
    print("--- Swap Sweep ---")
    pairs, mse = swap_sweep(pairs, pieces, last_sd, X, pred)
    if mse < init_mse:
        save_solution(pairs, mse, last_piece, "local_search_swap")

    # Round 2: Pairing sweep
    print("\n--- Pairing Sweep ---")
    pairs, mse = pairing_sweep(pairs, pieces, out_pieces, last_sd, X, pred)
    if mse < init_mse:
        save_solution(pairs, mse, last_piece, "local_search_pairing")

    # Round 3: Relocation sweep
    print("\n--- Relocation Sweep ---")
    pairs, mse = relocation_sweep(pairs, pieces, last_sd, X, pred)
    if mse < init_mse:
        save_solution(pairs, mse, last_piece, "local_search_relocation")

    # Iterate sweeps until convergence
    prev_mse = float('inf')
    iteration = 0
    while mse < prev_mse - 1e-6:
        iteration += 1
        prev_mse = mse
        print(f"\n=== Iteration {iteration} ===")

        print("--- Swap Sweep ---")
        pairs, mse = swap_sweep(pairs, pieces, last_sd, X, pred)

        print("--- Pairing Sweep ---")
        pairs, mse = pairing_sweep(pairs, pieces, out_pieces, last_sd, X, pred)

        print("--- Relocation Sweep ---")
        pairs, mse = relocation_sweep(pairs, pieces, last_sd, X, pred)

        save_solution(pairs, mse, last_piece, "local_search")

    # Round 4: SA fine-tune
    pairs, mse = sa_fine_tune(pairs, pieces, last_piece, X, pred, n_iters=10000)
    save_solution(pairs, mse, last_piece, "local_search_sa")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")
    print(f"Final MSE: {mse:.6f}")

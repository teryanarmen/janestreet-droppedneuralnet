"""Transpose-Cosine Pairing + Ordering-Only SA.

Discovery: cosine(W_inp.T, W_out) gives a clean, unambiguous pairing signal.
All 48 pairs are 5-9 sigma from background, with zero competition (greedy=Hungarian).
This script fixes those pairings and runs SA on ordering only.

NEVER writes to best_solution.txt. Prints results to stdout.
Usage: python3 scripts/transpose_cosine_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import os
import time
import math
import random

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
    inp_ids = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_ids = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_piece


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


def compute_hungarian_pairing(pieces, inp_ids, out_ids):
    """Compute pairing via transpose-cosine Hungarian matching."""
    n = len(inp_ids)
    cos_matrix = np.zeros((n, n))
    for ii, inp_id in enumerate(inp_ids):
        w_inp = pieces[inp_id]['weight'].numpy()
        for oi, out_id in enumerate(out_ids):
            w_out = pieces[out_id]['weight'].numpy()
            cos = np.dot(w_inp.T.flatten(), w_out.flatten()) / (
                norm(w_inp.T.flatten()) * norm(w_out.flatten()))
            cos_matrix[ii, oi] = cos

    row_ind, col_ind = linear_sum_assignment(cos_matrix)
    pairs = [(inp_ids[r], out_ids[c]) for r, c in zip(row_ind, col_ind)]
    cosines = [cos_matrix[r, c] for r, c in zip(row_ind, col_ind)]

    print(f"Hungarian pairing: mean cosine={np.mean(cosines):.4f}, "
          f"min={min(cosines):.4f}, max={max(cosines):.4f}")
    print(f"All 48 uncontested: {all(np.argmin(cos_matrix[r]) == c for r, c in zip(row_ind, col_ind))}")
    return pairs


@torch.no_grad()
def compute_mse(blocks, pieces, last_piece, X, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def ordering_sa(blocks, pieces, last_piece, X, pred, time_limit=600, seed=42):
    """SA on block ordering only (pairings fixed)."""
    rng = random.Random(seed)
    n = len(blocks)
    current = list(blocks)
    current_mse = compute_mse(current, pieces, last_piece, X, pred)
    best = list(current)
    best_mse = current_mse

    t_start = 0.1
    t_end = 1e-5

    start_time = time.time()
    iters = 0
    improvements = 0
    no_improve_count = 0
    last_print = start_time

    print(f"SA start: MSE={current_mse:.6f}, T={t_start}, time_limit={time_limit}s")

    while True:
        elapsed = time.time() - start_time
        if elapsed > time_limit:
            break

        frac = min(elapsed / time_limit, 1.0)
        T = t_start * (t_end / t_start) ** frac

        candidate = list(current)
        move_type = rng.random()

        if move_type < 0.5:
            # Block swap
            i, j = rng.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif move_type < 0.85:
            # Relocation
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = candidate.pop(i)
                candidate.insert(j, block)
        else:
            # Reverse a subsequence
            i, j = sorted(rng.sample(range(n), 2))
            candidate[i:j+1] = reversed(candidate[i:j+1])

        cand_mse = compute_mse(candidate, pieces, last_piece, X, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
            current = candidate
            current_mse = cand_mse
            no_improve_count = 0

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1
                print(f"  iter {iters}: MSE={best_mse:.6f} (T={T:.6f}, "
                      f"elapsed={elapsed:.1f}s, move={'swap' if move_type<0.5 else 'reloc' if move_type<0.85 else 'rev'})")
        else:
            no_improve_count += 1

        iters += 1

        # Periodic status
        now = time.time()
        if now - last_print > 30:
            print(f"  [status] iter {iters}: current={current_mse:.6f}, "
                  f"best={best_mse:.6f}, T={T:.6f}, elapsed={elapsed:.1f}s")
            last_print = now

    elapsed = time.time() - start_time
    print(f"SA done: {iters} iters, {improvements} improvements, "
          f"{elapsed:.1f}s, best MSE={best_mse:.6f}")
    return best, best_mse


def blocks_to_perm(blocks, last_piece):
    perm = []
    for inp_idx, out_idx in blocks:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return perm


def main():
    print("=== Transpose-Cosine Pairing + Ordering SA ===\n")

    pieces, inp_ids, out_ids, last_piece = load_pieces()
    X, pred = load_data()
    print(f"Data: {len(X)} samples, last_piece={last_piece}")

    # Step 1: Compute pairing
    hungarian_pairs = compute_hungarian_pairing(pieces, inp_ids, out_ids)

    # Step 2: Try multiple starting orderings
    # 2a: Random shuffle
    blocks = list(hungarian_pairs)
    random.Random(42).shuffle(blocks)
    initial_mse = compute_mse(blocks, pieces, last_piece, X, pred)
    print(f"\nRandom ordering MSE: {initial_mse:.6f}")

    # 2b: Oracle greedy with fixed pairing
    print("\nBuilding oracle greedy ordering...")
    remaining = list(hungarian_pairs)
    chain = []
    x = X.clone()
    last_sd = pieces[last_piece]

    with torch.no_grad():
        for pos in range(48):
            best_mse_pos = float('inf')
            best_pair = None
            best_x = None
            for pair in remaining:
                inp_idx, out_idx = pair
                h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
                h = F.relu(h)
                block_out = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
                pred_cand = F.linear(block_out, last_sd['weight'], last_sd['bias']).squeeze(-1)
                mse = ((pred_cand - pred) ** 2).mean().item()
                if mse < best_mse_pos:
                    best_mse_pos = mse
                    best_pair = pair
                    best_x = block_out
            chain.append(best_pair)
            remaining.remove(best_pair)
            x = best_x
            if pos % 12 == 0 or pos == 47:
                print(f"  pos {pos:>2d}: inp={best_pair[0]:>2d}, out={best_pair[1]:>2d}, MSE={best_mse_pos:.6f}")

    greedy_mse = compute_mse(chain, pieces, last_piece, X, pred)
    print(f"Oracle greedy MSE: {greedy_mse:.6f}")

    # Step 3: SA from greedy start (10 minutes)
    print("\n--- SA from greedy start (10 min) ---")
    best_blocks_1, best_mse_1 = ordering_sa(
        chain, pieces, last_piece, X, pred, time_limit=600, seed=42
    )

    # Step 4: SA from random start (5 minutes)
    print("\n--- SA from random start (5 min) ---")
    random_blocks = list(hungarian_pairs)
    random.Random(123).shuffle(random_blocks)
    best_blocks_2, best_mse_2 = ordering_sa(
        random_blocks, pieces, last_piece, X, pred, time_limit=300, seed=123
    )

    # Pick the best
    if best_mse_1 <= best_mse_2:
        final_blocks, final_mse = best_blocks_1, best_mse_1
        print(f"\nBest from greedy start: {final_mse:.6f}")
    else:
        final_blocks, final_mse = best_blocks_2, best_mse_2
        print(f"\nBest from random start: {final_mse:.6f}")

    # Output
    final_perm = blocks_to_perm(final_blocks, last_piece)
    print(f"\n{'='*60}")
    print(f"Final MSE: {final_mse:.6f}")
    print(f"permutation: {','.join(map(str, final_perm))}")

    # Verify
    vals = sorted(final_perm)
    assert vals == list(range(97)), f"Invalid: {len(set(final_perm))} unique"
    assert final_perm[-1] == 85, f"Last={final_perm[-1]}, expected 85"
    print("Verified: 97 unique values 0-96, piece 85 last.")


if __name__ == "__main__":
    main()

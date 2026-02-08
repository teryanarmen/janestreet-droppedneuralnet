"""Alternating Optimization: decouple pairing from ordering.

Phase A: Freeze pairings, SA on block ordering only (swaps + relocation).
Phase B: Freeze ordering, exhaustive re-pairing sweep (all out-swaps, inp-swaps).
Repeat until no improvement.

Hard time limit: 20 minutes. Prints best solution to stdout.
NEVER writes to best_solution.txt.

Usage: python3 scripts/alternating_opt.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import math
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")

TOTAL_TIME_LIMIT = 20 * 60  # 20 minutes
PHASE_A_TIME_LIMIT = 5 * 60  # 5 minutes per Phase A round
PHASE_A_NO_IMPROVE_LIMIT = 3000  # iters without improvement
N_SAMPLES = 3000  # subsample size for speed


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


def load_best_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                return list(map(int, line.strip().split(': ')[1].split(',')))
    raise ValueError("No permutation found in best_solution.txt")


def perm_to_blocks(perm):
    """Convert flat permutation to list of (inp_idx, out_idx) blocks."""
    blocks = []
    for i in range(0, len(perm) - 1, 2):
        blocks.append((perm[i], perm[i + 1]))
    return blocks


def blocks_to_perm(blocks, last_piece):
    """Convert list of (inp_idx, out_idx) blocks to flat permutation."""
    perm = []
    for inp_idx, out_idx in blocks:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return perm


@torch.no_grad()
def compute_mse(blocks, pieces, last_piece, X, pred):
    """Compute MSE for a given block ordering."""
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def compute_mse_full(blocks, pieces, last_piece, X_full, pred_full):
    """Compute MSE on full 10K data for validation."""
    x = X_full.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred_full) ** 2).mean().item()


def phase_a_ordering_sa(blocks, pieces, last_piece, X, pred, time_limit, rng):
    """Phase A: ordering-only SA. Only swap/relocate entire blocks."""
    n = len(blocks)
    current = list(blocks)
    current_mse = compute_mse(current, pieces, last_piece, X, pred)
    best = list(current)
    best_mse = current_mse

    # SA params
    t_start = 0.05
    t_end = 0.0001

    start_time = time.time()
    iters = 0
    improvements = 0
    no_improve_count = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed > time_limit:
            break
        if no_improve_count > PHASE_A_NO_IMPROVE_LIMIT:
            break

        # Temperature: linear decay over time
        frac = min(elapsed / time_limit, 1.0)
        T = t_start * (t_end / t_start) ** frac

        # Pick move type
        move_type = rng.random()
        candidate = list(current)

        if move_type < 0.6:
            # Block swap
            i, j = rng.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
            # Relocation: move block from pos i to pos j
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = candidate.pop(i)
                candidate.insert(j, block)

        cand_mse = compute_mse(candidate, pieces, last_piece, X, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / T):
            current = candidate
            current_mse = cand_mse
            no_improve_count = 0

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1
                print(f"    [Phase A] iter {iters}: MSE={best_mse:.6f} "
                      f"(T={T:.5f}, elapsed={elapsed:.1f}s)")
        else:
            no_improve_count += 1

        iters += 1

    elapsed = time.time() - start_time
    print(f"  Phase A done: {iters} iters, {improvements} improvements, "
          f"{elapsed:.1f}s, best MSE={best_mse:.6f}")
    return best, best_mse, improvements


def phase_b_repairing(blocks, pieces, last_piece, X, pred):
    """Phase B: exhaustive re-pairing sweep. Try all out-swaps and inp-swaps."""
    n = len(blocks)
    current = list(blocks)
    current_mse = compute_mse(current, pieces, last_piece, X, pred)
    improvements = 0

    start_time = time.time()

    # Sweep 1: out-swaps (swap out pieces between positions i and j)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                candidate = list(current)
                inp_i, out_i = candidate[i]
                inp_j, out_j = candidate[j]
                candidate[i] = (inp_i, out_j)
                candidate[j] = (inp_j, out_i)

                cand_mse = compute_mse(candidate, pieces, last_piece, X, pred)
                if cand_mse < current_mse - 1e-8:
                    current = candidate
                    current_mse = cand_mse
                    improvements += 1
                    improved = True
                    print(f"    [Phase B] out-swap ({i},{j}): MSE={current_mse:.6f}")

    # Sweep 2: inp-swaps (swap inp pieces between positions i and j)
    improved = True
    while improved:
        improved = False
        for i in range(n):
            for j in range(i + 1, n):
                candidate = list(current)
                inp_i, out_i = candidate[i]
                inp_j, out_j = candidate[j]
                candidate[i] = (inp_j, out_i)
                candidate[j] = (inp_i, out_j)

                cand_mse = compute_mse(candidate, pieces, last_piece, X, pred)
                if cand_mse < current_mse - 1e-8:
                    current = candidate
                    current_mse = cand_mse
                    improvements += 1
                    improved = True
                    print(f"    [Phase B] inp-swap ({i},{j}): MSE={current_mse:.6f}")

    elapsed = time.time() - start_time
    print(f"  Phase B done: {improvements} improvements, {elapsed:.1f}s, "
          f"best MSE={current_mse:.6f}")
    return current, current_mse, improvements


def main():
    print("=== Alternating Optimization ===")
    print(f"Time limit: {TOTAL_TIME_LIMIT/60:.0f} min")
    print()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()

    # Subsample for speed
    rng = random.Random(42)
    np_rng = np.random.default_rng(42)
    idx = np_rng.choice(len(X_full), size=min(N_SAMPLES, len(X_full)), replace=False)
    X = X_full[idx]
    pred = pred_full[idx]
    print(f"Using {len(X)} samples (of {len(X_full)})")

    # Load starting solution
    perm = load_best_solution()
    blocks = perm_to_blocks(perm)

    initial_mse = compute_mse(blocks, pieces, last_piece, X, pred)
    initial_mse_full = compute_mse_full(blocks, pieces, last_piece, X_full, pred_full)
    print(f"Starting MSE: {initial_mse:.6f} (subsample), {initial_mse_full:.6f} (full)")
    print()

    best_blocks = list(blocks)
    best_mse = initial_mse
    global_start = time.time()
    round_num = 0

    while True:
        elapsed = time.time() - global_start
        if elapsed > TOTAL_TIME_LIMIT:
            print(f"\nTime limit reached ({TOTAL_TIME_LIMIT/60:.0f} min)")
            break

        round_num += 1
        remaining = TOTAL_TIME_LIMIT - elapsed
        phase_a_time = min(PHASE_A_TIME_LIMIT, remaining * 0.8)

        print(f"--- Round {round_num} (elapsed: {elapsed:.0f}s, remaining: {remaining:.0f}s) ---")

        # Phase A: ordering SA
        blocks_a, mse_a, impr_a = phase_a_ordering_sa(
            best_blocks, pieces, last_piece, X, pred, phase_a_time, rng
        )

        # Phase B: re-pairing sweep
        blocks_b, mse_b, impr_b = phase_b_repairing(
            blocks_a, pieces, last_piece, X, pred
        )

        total_improvements = impr_a + impr_b
        print(f"  Round {round_num} total: {total_improvements} improvements, "
              f"MSE: {best_mse:.6f} → {mse_b:.6f}")

        if mse_b < best_mse - 1e-8:
            best_blocks = blocks_b
            best_mse = mse_b
            # Validate on full data
            full_mse = compute_mse_full(best_blocks, pieces, last_piece, X_full, pred_full)
            print(f"  ** New best! Subsample MSE={best_mse:.6f}, Full MSE={full_mse:.6f}")
        else:
            print(f"  No improvement this round. Stopping.")
            break

        print()

    # Final validation
    final_mse = compute_mse_full(best_blocks, pieces, last_piece, X_full, pred_full)
    final_perm = blocks_to_perm(best_blocks, last_piece)

    print(f"\n{'='*60}")
    print(f"Final MSE (full 10K): {final_mse:.6f}")
    print(f"Starting MSE was: {initial_mse_full:.6f}")
    print(f"Improvement: {initial_mse_full - final_mse:.6f}")
    print(f"permutation: {','.join(map(str, final_perm))}")
    print(f"Total time: {time.time() - global_start:.1f}s")

    # Verify solution validity
    vals = sorted(final_perm)
    assert vals == list(range(97)), f"Invalid permutation! {len(set(final_perm))} unique values"
    assert final_perm[-1] == 85, f"Last element should be 85, got {final_perm[-1]}"
    print("Solution verified: 97 unique values 0-96, piece 85 last.")


if __name__ == "__main__":
    main()

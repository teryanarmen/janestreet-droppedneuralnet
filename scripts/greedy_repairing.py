"""Greedy Forward Re-pairing: reassign all out pieces from scratch.

Different from pairwise out-swaps (which found 0 improvements).
This reassigns ALL out pieces greedily position-by-position:
  For position 0: try all 48 out pieces, pick best, lock it.
  For position 1: try remaining 47 out pieces, pick best, lock it.
  ... etc.

Then does the same for inp pieces. Then alternates with ordering SA.

The key difference: pairwise swaps test ONE swap at a time and get stuck.
Full reassignment can make many simultaneous changes.

NEVER writes to best_solution.txt.

Usage: python3 scripts/greedy_repairing.py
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

TOTAL_TIME_LIMIT = 20 * 60
N_SAMPLES = 3000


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
    raise ValueError("No permutation found")


def perm_to_blocks(perm):
    return [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]


def blocks_to_perm(blocks, last_piece):
    perm = []
    for inp_idx, out_idx in blocks:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return perm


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


@torch.no_grad()
def compute_prefix(blocks, pieces, X, up_to):
    """Compute chain output up to position `up_to` (exclusive)."""
    x = X.clone()
    for k in range(up_to):
        inp_idx, out_idx = blocks[k]
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x


@torch.no_grad()
def compute_suffix_mse(x_at_k, blocks_from_k, pieces, last_piece, pred):
    """Given activations at position k, run blocks from k onward + LastLayer."""
    x = x_at_k.clone()
    for inp_idx, out_idx in blocks_from_k:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def greedy_out_reassign(blocks, pieces, last_piece, X, pred):
    """Reassign all out pieces greedily, forward pass.

    For each position, try all remaining out pieces, pick the one
    that minimizes full-chain MSE (with suffix from current solution).
    """
    n = len(blocks)
    inps = [b[0] for b in blocks]
    outs = [b[1] for b in blocks]
    remaining_outs = list(outs)  # pool of available out pieces
    new_blocks = list(blocks)  # will be updated as we go

    improvements = 0
    start = time.time()

    for pos in range(n):
        # Compute prefix up to this position
        x_at_pos = compute_prefix(new_blocks, pieces, X, pos)

        best_mse = float('inf')
        best_out = None

        for out_candidate in remaining_outs:
            # Build trial block at this position
            trial_blocks = list(new_blocks)
            trial_blocks[pos] = (inps[pos], out_candidate)

            # For positions after this one, use original remaining assignments
            # (we only optimize pos, keep suffix as-is from new_blocks)
            # Actually, compute from pos forward using the trial block + remaining suffix
            suffix_blocks = [trial_blocks[pos]] + list(new_blocks[pos + 1:])
            mse = compute_suffix_mse(x_at_pos, suffix_blocks, pieces, last_piece, pred)

            if mse < best_mse:
                best_mse = mse
                best_out = out_candidate

        old_out = new_blocks[pos][1]
        if best_out != old_out:
            # Swap: put best_out at this position, put old_out back in the pool
            # Find where best_out currently is and swap
            for other_pos in range(pos + 1, n):
                if new_blocks[other_pos][1] == best_out:
                    new_blocks[other_pos] = (new_blocks[other_pos][0], old_out)
                    break
            new_blocks[pos] = (inps[pos], best_out)
            remaining_outs.remove(best_out)
            remaining_outs.append(old_out)  # old_out goes back to pool (now at other_pos)
            remaining_outs.remove(old_out)  # but it's been assigned to other_pos, remove from pool
            # Actually, we need to track this differently...
            improvements += 1
            print(f"    pos {pos}: out {old_out} → {best_out}, MSE={best_mse:.6f}")
        else:
            remaining_outs.remove(best_out)

    elapsed = time.time() - start
    final_mse = compute_mse(new_blocks, pieces, last_piece, X, pred)
    print(f"  Greedy out-reassign: {improvements} changes, {elapsed:.1f}s, MSE={final_mse:.6f}")
    return new_blocks, final_mse, improvements


@torch.no_grad()
def greedy_inp_reassign(blocks, pieces, last_piece, X, pred):
    """Reassign all inp pieces greedily, forward pass."""
    n = len(blocks)
    inps = [b[0] for b in blocks]
    outs = [b[1] for b in blocks]
    remaining_inps = list(inps)
    new_blocks = list(blocks)

    improvements = 0
    start = time.time()

    for pos in range(n):
        x_at_pos = compute_prefix(new_blocks, pieces, X, pos)

        best_mse = float('inf')
        best_inp = None

        for inp_candidate in remaining_inps:
            trial_blocks = list(new_blocks)
            trial_blocks[pos] = (inp_candidate, outs[pos])
            suffix_blocks = [trial_blocks[pos]] + list(new_blocks[pos + 1:])
            mse = compute_suffix_mse(x_at_pos, suffix_blocks, pieces, last_piece, pred)

            if mse < best_mse:
                best_mse = mse
                best_inp = inp_candidate

        old_inp = new_blocks[pos][0]
        if best_inp != old_inp:
            for other_pos in range(pos + 1, n):
                if new_blocks[other_pos][0] == best_inp:
                    new_blocks[other_pos] = (old_inp, new_blocks[other_pos][1])
                    break
            new_blocks[pos] = (best_inp, outs[pos])
            remaining_inps.remove(best_inp)
            improvements += 1
            print(f"    pos {pos}: inp {old_inp} → {best_inp}, MSE={best_mse:.6f}")
        else:
            remaining_inps.remove(best_inp)

    elapsed = time.time() - start
    final_mse = compute_mse(new_blocks, pieces, last_piece, X, pred)
    print(f"  Greedy inp-reassign: {improvements} changes, {elapsed:.1f}s, MSE={final_mse:.6f}")
    return new_blocks, final_mse, improvements


def ordering_sa(blocks, pieces, last_piece, X, pred, time_limit, rng):
    """Quick ordering-only SA."""
    n = len(blocks)
    current = list(blocks)
    current_mse = compute_mse(current, pieces, last_piece, X, pred)
    best = list(current)
    best_mse = current_mse

    t_start, t_end = 0.05, 0.0001
    start_time = time.time()
    iters = 0
    improvements = 0
    no_improve = 0

    while True:
        elapsed = time.time() - start_time
        if elapsed > time_limit or no_improve > 3000:
            break

        frac = min(elapsed / time_limit, 1.0)
        T = t_start * (t_end / t_start) ** frac

        candidate = list(current)
        if rng.random() < 0.6:
            i, j = rng.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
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
            no_improve = 0
            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1
                print(f"    [SA] iter {iters}: MSE={best_mse:.6f} (T={T:.5f})")
        else:
            no_improve += 1
        iters += 1

    print(f"  SA: {iters} iters, {improvements} improvements, {time.time()-start_time:.1f}s")
    return best, best_mse, improvements


def main():
    print("=== Greedy Re-pairing + SA ===")
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()

    np_rng = np.random.default_rng(42)
    idx = np_rng.choice(len(X_full), size=min(N_SAMPLES, len(X_full)), replace=False)
    X = X_full[idx]
    pred = pred_full[idx]
    print(f"Using {len(X)} samples")

    perm = load_best_solution()
    blocks = perm_to_blocks(perm)
    rng = random.Random(42)

    initial_mse = compute_mse(blocks, pieces, last_piece, X, pred)
    initial_full = compute_mse(blocks, pieces, last_piece, X_full, pred_full)
    print(f"Starting MSE: {initial_mse:.6f} (sub), {initial_full:.6f} (full)\n")

    best_blocks = list(blocks)
    best_mse = initial_mse
    global_start = time.time()

    for round_num in range(1, 20):
        elapsed = time.time() - global_start
        if elapsed > TOTAL_TIME_LIMIT:
            break

        remaining = TOTAL_TIME_LIMIT - elapsed
        print(f"--- Round {round_num} ({elapsed:.0f}s elapsed, {remaining:.0f}s remaining) ---")

        # Step 1: Greedy out-reassignment
        blocks_1, mse_1, impr_1 = greedy_out_reassign(
            best_blocks, pieces, last_piece, X, pred)

        # Step 2: Greedy inp-reassignment
        blocks_2, mse_2, impr_2 = greedy_inp_reassign(
            blocks_1, pieces, last_piece, X, pred)

        # Step 3: Ordering SA
        sa_time = min(180, (TOTAL_TIME_LIMIT - (time.time() - global_start)) * 0.7)
        if sa_time > 10:
            blocks_3, mse_3, impr_3 = ordering_sa(
                blocks_2, pieces, last_piece, X, pred, sa_time, rng)
        else:
            blocks_3, mse_3, impr_3 = blocks_2, mse_2, 0

        total_impr = impr_1 + impr_2 + impr_3
        print(f"  Round total: {total_impr} improvements, MSE: {best_mse:.6f} → {mse_3:.6f}")

        if mse_3 < best_mse - 1e-8:
            best_blocks = blocks_3
            best_mse = mse_3
            full_mse = compute_mse(best_blocks, pieces, last_piece, X_full, pred_full)
            print(f"  ** New best! Sub={best_mse:.6f}, Full={full_mse:.6f}")
        else:
            print("  No improvement. Stopping.")
            break
        print()

    final_mse = compute_mse(best_blocks, pieces, last_piece, X_full, pred_full)
    final_perm = blocks_to_perm(best_blocks, last_piece)

    print(f"\n{'='*60}")
    print(f"Final MSE (full 10K): {final_mse:.6f}")
    print(f"Starting MSE was: {initial_full:.6f}")
    print(f"Improvement: {initial_full - final_mse:.6f}")
    print(f"permutation: {','.join(map(str, final_perm))}")

    vals = sorted(final_perm)
    assert vals == list(range(97)), "Invalid permutation!"
    assert final_perm[-1] == 85
    print("Solution verified.")


if __name__ == "__main__":
    main()

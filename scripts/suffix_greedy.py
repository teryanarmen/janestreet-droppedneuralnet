"""Greedy builder with full-suffix scoring.

For each position 0→47, tests all remaining (inp, out) pairs using:
  prefix (already chosen blocks) + candidate block + suffix (remaining from best solution) + LastLayer

Unlike oracle_greedy.py which uses partial scoring (block + LastLayer only),
this uses FULL suffix scoring which has mean rank 7/2304 (highly discriminative).

Does NOT write to best_solution.txt. Prints results to stdout.

Usage: python3 scripts/suffix_greedy.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
import sys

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
    blocks = []
    for k in range(0, len(perm) - 1, 2):
        blocks.append((perm[k], perm[k+1]))
    return perm, blocks


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


@torch.no_grad()
def apply_suffix(x, pieces, suffix_blocks, last_piece):
    """Apply suffix blocks + LastLayer."""
    for inp_idx, out_idx in suffix_blocks:
        x = block_forward(x, pieces, inp_idx, out_idx)
    return F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)


@torch.no_grad()
def main():
    print("=== Greedy Builder with Full-Suffix Scoring ===\n", flush=True)

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    current_perm, current_blocks = load_current_solution()

    N_samples = 2000  # Use 2000 samples (enough signal, not too slow)
    X_sub = X[:N_samples]
    pred_sub = pred[:N_samples]

    # Current solution MSE for reference
    x_ref = X_sub.clone()
    for inp_idx, out_idx in current_blocks:
        x_ref = block_forward(x_ref, pieces, inp_idx, out_idx)
    ref_output = F.linear(x_ref, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    ref_mse = ((ref_output - pred_sub) ** 2).mean().item()
    print(f"Current solution MSE (2K): {ref_mse:.6f}\n", flush=True)

    # Strategy: Build solution greedily.
    # For each position k, the suffix = remaining blocks from current solution
    # (in their current order, filling positions k+1..47).
    # We test all available (inp, out) pairs at position k.

    remaining_inp = set(inp_pieces)
    remaining_out = set(out_pieces)
    chosen_blocks = []
    x = X_sub.clone()

    t_start = time.time()

    for pos in range(48):
        best_mse = float('inf')
        best_pair = None
        best_x = None

        # Suffix: blocks at positions pos+1..47 from current solution
        # These are the blocks NOT yet chosen, in the current solution's order
        suffix_blocks = []
        for blk in current_blocks:
            if blk[0] in remaining_inp and blk[1] in remaining_out:
                # This block hasn't been chosen yet
                suffix_blocks.append(blk)
        # Remove the first suffix block (it will be replaced by the candidate)
        # Actually, suffix = all remaining blocks except the one we're choosing now
        # Since we're choosing position `pos`, the suffix should be the remaining blocks
        # that come AFTER position pos in some order.
        # Simple approach: use remaining blocks (excluding candidate) in current solution order
        # as suffix.

        n_cands = len(remaining_inp) * len(remaining_out)

        # Pre-compute ReLU activations for remaining inp pieces
        inp_activations = {}
        for inp_idx in remaining_inp:
            h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
            inp_activations[inp_idx] = F.relu(h)

        for inp_idx in remaining_inp:
            h_relu = inp_activations[inp_idx]

            for out_idx in remaining_out:
                # Apply candidate block
                corr = F.linear(h_relu, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
                x_after_block = x + corr

                # Apply suffix: remaining blocks (excluding this candidate) in current order
                suffix = [(i, o) for i, o in suffix_blocks
                          if i != inp_idx and o != out_idx]

                output = apply_suffix(x_after_block, pieces, suffix, last_piece)
                mse = ((output - pred_sub) ** 2).mean().item()

                if mse < best_mse:
                    best_mse = mse
                    best_pair = (inp_idx, out_idx)
                    best_x = x_after_block

        inp_idx, out_idx = best_pair
        chosen_blocks.append(best_pair)
        remaining_inp.remove(inp_idx)
        remaining_out.remove(out_idx)
        # Remove this pair from suffix_blocks
        current_blocks = [b for b in current_blocks if b != best_pair]
        x = best_x

        elapsed = time.time() - t_start
        in_current = best_pair in set((p[0], p[1]) for p in load_current_solution()[1])
        marker = "✓" if in_current else "✗"
        print(f"  pos {pos:>2d}: {marker} inp={inp_idx:>2d}, out={out_idx:>2d}, "
              f"MSE={best_mse:.6f} ({n_cands} cands, {elapsed:.1f}s)", flush=True)

    # Build final permutation
    perm = []
    for inp_idx, out_idx in chosen_blocks:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)

    # Verify MSE
    x_final = X_sub.clone()
    for inp_idx, out_idx in chosen_blocks:
        x_final = block_forward(x_final, pieces, inp_idx, out_idx)
    output = F.linear(x_final, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    final_mse = ((output - pred_sub) ** 2).mean().item()

    # Also on full data
    x_full = X.clone()
    for inp_idx, out_idx in chosen_blocks:
        x_full = block_forward(x_full, pieces, inp_idx, out_idx)
    output_full = F.linear(x_full, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    full_mse = ((output_full - pred) ** 2).mean().item()

    print(f"\n{'='*60}", flush=True)
    print(f"Final MSE (2K): {final_mse:.6f}", flush=True)
    print(f"Final MSE (full): {full_mse:.6f}", flush=True)
    print(f"Time: {time.time() - t_start:.1f}s", flush=True)

    # Count pairing matches with current solution
    _, orig_blocks = load_current_solution()
    orig_pairs = set(orig_blocks)
    new_pairs = set(chosen_blocks)
    n_match = len(new_pairs & orig_pairs)
    print(f"Pairing matches with current: {n_match}/48", flush=True)

    print(f"\npermutation: {','.join(map(str, perm))}", flush=True)


if __name__ == "__main__":
    main()

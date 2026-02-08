#!/usr/bin/env python3
"""Reverse Greedy: Build the chain from position 47 backward to 0.

Insight from full suffix scoring: at position 47 (last block), there's NO suffix,
so the full-chain evaluation is exact. We can reliably identify the correct last
block. Then fix position 47 and identify position 46, etc.

At each step k (47, 46, ..., 0):
  - The suffix (positions k+1..47) is already determined (correct!)
  - For each candidate pair: compute prefix_so_far + candidate + known_suffix + LastLayer
  - Pick the pair that minimizes MSE

The prefix_so_far is the problem: we don't know blocks 0..k-1 yet. Options:
  A) Use raw data X as prefix (ignore that earlier blocks transform it)
  B) Use SA solution's prefix as approximation
  C) Try multiple prefix initializations

Option A is simplest and avoids circular dependency. The hypothesis is that the
residual structure (x + correction, correction << x) means the raw data is a
reasonable approximation, especially for later positions where the cumulative
transform is larger but the block correction is smaller.

Usage: python3 scripts/reverse_greedy.py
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
    inp_ids = sorted(i for i, sd in pieces.items() if sd['weight'].shape == (96, 48))
    out_ids = sorted(i for i, sd in pieces.items() if sd['weight'].shape == (48, 96))
    last_id = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_id


def load_data():
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_sa_pairings():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse_val = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse_val = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i+1]) for i in range(0, len(perm)-1, 2)]
    return pairs, mse_val


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def full_chain_mse(X, pairs, pieces, last_id, pred):
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']
    x = X
    for inp_i, out_i in pairs:
        x = block_forward(x, pieces, inp_i, out_i)
    out = F.linear(x, last_w, last_b).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def reverse_greedy_with_sa_prefix(pieces, inp_ids, out_ids, last_id, X, pred, sa_pairs):
    """Build chain from position 47 backward. Use SA prefix for positions not yet determined."""
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']

    used_inp = set()
    used_out = set()
    result_pairs = [None] * 48  # result_pairs[pos] = (inp, out)

    # Precompute SA prefixes
    sa_prefix = [None] * 49
    sa_prefix[0] = X
    for k in range(48):
        sa_prefix[k+1] = block_forward(sa_prefix[k], pieces, sa_pairs[k][0], sa_pairs[k][1])

    t0 = time.time()

    for step in range(48):
        pos = 47 - step  # position we're filling (47, 46, ..., 0)

        avail_inp = [i for i in inp_ids if i not in used_inp]
        avail_out = [o for o in out_ids if o not in used_out]

        # Prefix: use SA's prefix up to pos (blocks 0..pos-1)
        x_at_pos = sa_prefix[pos]

        # Suffix: use already-determined blocks (positions pos+1..47)
        suffix_pairs = [result_pairs[k] for k in range(pos + 1, 48)]

        best_mse = float('inf')
        best_pair = None

        for inp_i in avail_inp:
            h = F.relu(F.linear(x_at_pos, pieces[inp_i]['weight'], pieces[inp_i]['bias']))

            for out_i in avail_out:
                # Apply candidate at pos
                x = x_at_pos + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])

                # Run determined suffix
                for sp_inp, sp_out in suffix_pairs:
                    x = block_forward(x, pieces, sp_inp, sp_out)

                # LastLayer
                out = F.linear(x, last_w, last_b).squeeze(-1)
                mse = ((out - pred) ** 2).mean().item()

                if mse < best_mse:
                    best_mse = mse
                    best_pair = (inp_i, out_i)

        result_pairs[pos] = best_pair
        used_inp.add(best_pair[0])
        used_out.add(best_pair[1])

        # How does the chosen pair compare to SA's pair at this position?
        sa_match = "MATCH" if best_pair == sa_pairs[pos] else "diff"

        elapsed = time.time() - t0
        n_cands = len(avail_inp) * len(avail_out)
        print(f"  pos {pos:>2d}: ({best_pair[0]:>2d},{best_pair[1]:>2d}) "
              f"MSE={best_mse:.6f} [{sa_match}] ({n_cands} cands, {elapsed:.0f}s)",
              flush=True)

    return result_pairs


@torch.no_grad()
def reverse_greedy_raw_prefix(pieces, inp_ids, out_ids, last_id, X, pred):
    """Build chain from position 47 backward. Use RAW X as prefix (no transformation)."""
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']

    used_inp = set()
    used_out = set()
    result_pairs = [None] * 48

    t0 = time.time()

    for step in range(48):
        pos = 47 - step

        avail_inp = [i for i in inp_ids if i not in used_inp]
        avail_out = [o for o in out_ids if o not in used_out]

        # Use raw X as prefix (ignore blocks 0..pos-1)
        x_at_pos = X

        # Suffix: already-determined blocks
        suffix_pairs = [result_pairs[k] for k in range(pos + 1, 48)]

        best_mse = float('inf')
        best_pair = None

        for inp_i in avail_inp:
            h = F.relu(F.linear(x_at_pos, pieces[inp_i]['weight'], pieces[inp_i]['bias']))

            for out_i in avail_out:
                x = x_at_pos + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])

                for sp_inp, sp_out in suffix_pairs:
                    x = block_forward(x, pieces, sp_inp, sp_out)

                out = F.linear(x, last_w, last_b).squeeze(-1)
                mse = ((out - pred) ** 2).mean().item()

                if mse < best_mse:
                    best_mse = mse
                    best_pair = (inp_i, out_i)

        result_pairs[pos] = best_pair
        used_inp.add(best_pair[0])
        used_out.add(best_pair[1])

        elapsed = time.time() - t0
        print(f"  pos {pos:>2d}: ({best_pair[0]:>2d},{best_pair[1]:>2d}) "
              f"MSE={best_mse:.6f} ({elapsed:.0f}s)", flush=True)

    return result_pairs


def save_if_best(pairs, last_id, mse, method):
    best_mse = float('inf')
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    best_mse = float(line.split(":")[1].strip())
    if mse < best_mse:
        perm = []
        for inp_i, out_i in pairs:
            perm.append(inp_i)
            perm.append(out_i)
        perm.append(last_id)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** NEW BEST: MSE={mse:.6f}")
        return True
    print(f"  (Not better than {best_mse:.6f})")
    return False


def main():
    print("=== Reverse Greedy Solver ===\n")
    t_total = time.time()

    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    sa_pairs, sa_mse = load_sa_pairings()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, last={last_id}")
    print(f"Data: {X.shape[0]} rows, SA MSE={sa_mse:.6f}")

    # Approach 1: Reverse greedy with SA prefix
    print("\n" + "="*60)
    print("Approach 1: Reverse greedy with SA prefix")
    print("="*60)
    pairs_sa = reverse_greedy_with_sa_prefix(
        pieces, inp_ids, out_ids, last_id, X, pred, sa_pairs)

    mse_sa = full_chain_mse(X, pairs_sa, pieces, last_id, pred)
    print(f"\n  Full chain MSE: {mse_sa:.6f}")

    # Count matches with SA
    n_match = sum(1 for i in range(48) if pairs_sa[i] == sa_pairs[i])
    print(f"  Matches with SA: {n_match}/48")
    save_if_best(pairs_sa, last_id, mse_sa, "reverse_greedy_sa_prefix")

    # Approach 2: Reverse greedy with raw X prefix
    print("\n" + "="*60)
    print("Approach 2: Reverse greedy with raw X prefix")
    print("="*60)
    pairs_raw = reverse_greedy_raw_prefix(
        pieces, inp_ids, out_ids, last_id, X, pred)

    mse_raw = full_chain_mse(X, pairs_raw, pieces, last_id, pred)
    print(f"\n  Full chain MSE: {mse_raw:.6f}")
    n_match_raw = sum(1 for i in range(48) if pairs_raw[i] == sa_pairs[i])
    print(f"  Matches with SA: {n_match_raw}/48")
    save_if_best(pairs_raw, last_id, mse_raw, "reverse_greedy_raw_prefix")

    # Compare the two approaches
    print("\n" + "="*60)
    print("Comparison")
    print("="*60)
    n_agree = sum(1 for i in range(48) if pairs_sa[i] == pairs_raw[i])
    print(f"  SA-prefix vs raw-prefix agreement: {n_agree}/48")
    print(f"  SA-prefix MSE: {mse_sa:.6f}")
    print(f"  Raw-prefix MSE: {mse_raw:.6f}")
    print(f"  SA solution MSE: {sa_mse:.6f}")

    print(f"\nTotal time: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()

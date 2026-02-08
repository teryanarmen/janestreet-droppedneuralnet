#!/usr/bin/env python3
"""Pairing Diagnosis: Are the current (inp, out) pairings correct?

For each position in the current best solution, try ALL 2304 (inp, out) combinations
(not just the 48 existing blocks). This reveals whether the pairing at each position
is optimal or if a different pairing would work better.

Uses subsampled data (1000 rows) for speed, then validates key findings on full data.

Usage: python3 scripts/pairing_diagnosis.py
"""

import sys
import torch
import torch.nn.functional as F
import numpy as np
import os
import time

print = lambda *args, **kwargs: (sys.stdout.write(' '.join(map(str, args)) + kwargs.get('end', '\n')), sys.stdout.flush())

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location="cpu", weights_only=True)
        pieces[i] = sd
    inp_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (96, 48))
    out_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (48, 96))
    last_id = [i for i, sd in pieces.items() if sd["weight"].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_id


def load_data():
    import csv
    with open(CSV_PATH, "r") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_best_solution():
    with open(BEST_PATH, "r") as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]
    return pairs, mse


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]["weight"], pieces[inp_idx]["bias"])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]["weight"], pieces[out_idx]["bias"])
    return x + h


def compute_prefix(X, pairs, pieces):
    prefix = [None] * (len(pairs) + 1)
    prefix[0] = X
    for k in range(len(pairs)):
        prefix[k + 1] = block_forward(prefix[k], pieces, pairs[k][0], pairs[k][1])
    return prefix


@torch.no_grad()
def full_pairing_analysis(pairs, pieces, inp_ids, out_ids, last_id, X, pred):
    """For each position, try all 2304 (inp, out) combos and rank current pair."""
    last_sd = pieces[last_id]
    n = len(pairs)
    prefix = compute_prefix(X, pairs, pieces)

    # For each position, store: best MSE, current MSE, rank of current pair
    results = []

    for pos in range(n):
        t_pos = time.time()
        x_at = prefix[pos]
        current_inp, current_out = pairs[pos]

        mses = {}  # (inp_i, out_i) -> MSE
        for inp_i in inp_ids:
            h = F.relu(F.linear(x_at, pieces[inp_i]["weight"], pieces[inp_i]["bias"]))
            for out_i in out_ids:
                x_after = x_at + F.linear(h, pieces[out_i]["weight"], pieces[out_i]["bias"])
                # Run suffix
                x = x_after
                for k in range(pos + 1, n):
                    x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
                out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
                mses[(inp_i, out_i)] = ((out - pred) ** 2).mean().item()

        current_mse = mses[(current_inp, current_out)]
        sorted_pairs = sorted(mses.items(), key=lambda x: x[1])
        best_pair, best_mse = sorted_pairs[0]
        rank = sum(1 for _, m in mses.items() if m < current_mse) + 1

        # Top 5 pairings
        top5 = sorted_pairs[:5]

        elapsed = time.time() - t_pos
        results.append({
            'pos': pos,
            'current_pair': (current_inp, current_out),
            'current_mse': current_mse,
            'best_pair': best_pair,
            'best_mse': best_mse,
            'rank': rank,
            'total_combos': len(mses),
            'top5': top5,
            'elapsed': elapsed,
        })

        # Compact per-position output
        marker = " *" if rank > 1 else ""
        print(f"  pos {pos:>2d}: rank {rank:>4d}/2304, "
              f"current=({current_inp:>2d},{current_out:>2d}) MSE={current_mse:.4f}, "
              f"best=({best_pair[0]:>2d},{best_pair[1]:>2d}) MSE={best_mse:.4f}, "
              f"delta={current_mse - best_mse:.4f} ({elapsed:.1f}s){marker}")

    return results


@torch.no_grad()
def focused_multiswap(pairs, pieces, last_id, X, pred, uncertain_positions):
    """Try all permutations of blocks at uncertain positions."""
    from itertools import permutations

    last_sd = pieces[last_id]
    n_uncertain = len(uncertain_positions)
    print(f"\n=== Focused Multi-swap on {n_uncertain} uncertain positions ===")
    print(f"  Positions: {uncertain_positions}")

    if n_uncertain > 8:
        print(f"  Too many uncertain positions ({n_uncertain}), skipping exhaustive search")
        return pairs, evaluate_pairs_mse(pairs, pieces, last_id, X, pred)

    # Get blocks currently at those positions
    uncertain_blocks = [pairs[p] for p in uncertain_positions]
    n_perms = 1
    for i in range(1, n_uncertain + 1):
        n_perms *= i
    print(f"  {n_uncertain}! = {n_perms} permutations to try")

    best_mse = float('inf')
    best_perm_blocks = None
    n_tried = 0

    for perm in permutations(range(n_uncertain)):
        test_pairs = list(pairs)
        for idx, p in enumerate(perm):
            test_pairs[uncertain_positions[idx]] = uncertain_blocks[p]

        mse = evaluate_pairs_mse(test_pairs, pieces, last_id, X, pred)
        if mse < best_mse:
            best_mse = mse
            best_perm_blocks = perm

        n_tried += 1
        if n_tried % 1000 == 0:
            print(f"    {n_tried}/{n_perms}: best so far = {best_mse:.6f}")

    # Build the best solution
    best_pairs = list(pairs)
    for idx, p in enumerate(best_perm_blocks):
        best_pairs[uncertain_positions[idx]] = uncertain_blocks[p]

    print(f"  Best permutation: {best_perm_blocks}")
    print(f"  Best MSE: {best_mse:.6f}")
    return best_pairs, best_mse


def evaluate_pairs_mse(pairs, pieces, last_id, X, pred):
    last_sd = pieces[last_id]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def save_if_best(pairs, mse, last_id, method):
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
        perm.append(last_id)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** NEW BEST: MSE={mse:.6f} ({method})")
        return True
    return False


def main():
    t0 = time.time()
    pieces, inp_ids, out_ids, last_id = load_pieces()
    X_full, pred_full = load_data()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, LastLayer={last_id}")
    print(f"Data: {len(X_full)} rows x {X_full.shape[1]} features")

    current_pairs, current_mse = load_best_solution()
    print(f"Current best: MSE={current_mse:.6f}")

    # Subsample for speed
    torch.manual_seed(42)
    idx = torch.randperm(len(X_full))[:1000]
    X = X_full[idx]
    pred = pred_full[idx]
    print(f"Using 1000 subsampled rows for pairing analysis")

    # Verify subsample MSE
    sub_mse = evaluate_pairs_mse(current_pairs, pieces, last_id, X, pred)
    full_mse = evaluate_pairs_mse(current_pairs, pieces, last_id, X_full, pred_full)
    print(f"Subsample MSE: {sub_mse:.6f}, Full MSE: {full_mse:.6f}")

    # ─── Step 1: Full pairing analysis at each position (subsampled) ───
    print(f"\n=== Full Pairing Analysis (2304 combos per position, 1000 rows) ===")
    results = full_pairing_analysis(current_pairs, pieces, inp_ids, out_ids, last_id, X, pred)

    # ─── Step 2: Summary ───
    print(f"\n=== Summary ===")
    ranks = [r['rank'] for r in results]
    print(f"Current pair rank distribution across positions:")
    print(f"  Rank 1: {sum(1 for r in ranks if r == 1)}/48")
    print(f"  Rank <=5: {sum(1 for r in ranks if r <= 5)}/48")
    print(f"  Rank <=10: {sum(1 for r in ranks if r <= 10)}/48")
    print(f"  Rank <=50: {sum(1 for r in ranks if r <= 50)}/48")
    print(f"  Rank >100: {sum(1 for r in ranks if r > 100)}/48")
    print(f"  Mean rank: {np.mean(ranks):.1f}, Median: {np.median(ranks):.0f}")

    # Positions with bad ranks (current pair is far from optimal)
    bad_positions = [r for r in results if r['rank'] > 10]
    if bad_positions:
        print(f"\nPositions with rank > 10 ({len(bad_positions)}):")
        for r in sorted(bad_positions, key=lambda x: -x['rank']):
            print(f"  pos {r['pos']:>2d}: rank={r['rank']}, "
                  f"current=({r['current_pair'][0]},{r['current_pair'][1]}), "
                  f"best=({r['best_pair'][0]},{r['best_pair'][1]})")
            for pair, mse in r['top5']:
                marker = " <-- current" if pair == r['current_pair'] else ""
                print(f"    ({pair[0]:>2d},{pair[1]:>2d}): MSE={mse:.4f}{marker}")

    # ─── Step 3: Check if best pairs at each position are consistent ───
    # (i.e., do the best pairs form a valid assignment — each inp and out used once?)
    print(f"\n=== Consistency check: do position-best pairs form a valid assignment? ===")
    best_inps = [r['best_pair'][0] for r in results]
    best_outs = [r['best_pair'][1] for r in results]
    inp_unique = len(set(best_inps))
    out_unique = len(set(best_outs))
    print(f"  Unique inp pieces in position-best: {inp_unique}/48")
    print(f"  Unique out pieces in position-best: {out_unique}/48")

    if inp_unique == 48 and out_unique == 48:
        print(f"  Valid assignment! Testing it...")
        best_pairs = [r['best_pair'] for r in results]
        test_mse = evaluate_pairs_mse(best_pairs, pieces, last_id, X_full, pred_full)
        print(f"  Position-best assignment MSE (full data): {test_mse:.6f}")
        save_if_best(best_pairs, test_mse, last_id, "pairing_diagnosis_position_best")
    else:
        print(f"  NOT a valid assignment (duplicates). Need Hungarian.")
        # Build cost matrix: position × (inp, out) pair
        # For Hungarian, we need square matrix. Map each (inp, out) to a pair index.
        # But with 2304 options and 48 slots, standard Hungarian doesn't apply directly.
        # Instead, look at what the position-best results suggest.

    # ─── Step 4: If ranks are mostly 1, try multi-swap on uncertain positions ───
    uncertain = [r['pos'] for r in results if r['rank'] > 1]
    if uncertain and len(uncertain) <= 8:
        print(f"\n=== Focused multi-swap on {len(uncertain)} uncertain positions ===")
        multi_pairs, multi_mse = focused_multiswap(
            current_pairs, pieces, last_id, X_full, pred_full, uncertain)
        save_if_best(multi_pairs, multi_mse, last_id, "pairing_diagnosis_multiswap")

    # ─── Step 5: Validate top findings on full data ───
    # For the worst-ranked positions, try replacing with the position-best pair
    # and see if it actually helps on full data
    print(f"\n=== Targeted replacements (full data validation) ===")
    for r in sorted(results, key=lambda x: -x['rank'])[:10]:
        if r['rank'] == 1:
            continue
        pos = r['pos']
        test_pairs = list(current_pairs)
        test_pairs[pos] = r['best_pair']
        test_mse = evaluate_pairs_mse(test_pairs, pieces, last_id, X_full, pred_full)
        delta = full_mse - test_mse
        marker = " BETTER!" if delta > 0.001 else ""
        print(f"  pos {pos:>2d}: replace ({r['current_pair'][0]},{r['current_pair'][1]}) "
              f"with ({r['best_pair'][0]},{r['best_pair'][1]}): "
              f"MSE={test_mse:.6f} (delta={delta:+.6f}){marker}")

    total = time.time() - t0
    print(f"\n=== Done ({total:.0f}s total) ===")


if __name__ == "__main__":
    main()

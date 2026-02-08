#!/usr/bin/env python3
"""Constraint Elimination + Position Likelihood (Ideas A+B combined).

Key finding from constraint_elimination.py: Position-0 signals can't discriminate
pairings (all ~random). The problem is evaluating pairs out of context.

This script evaluates all 2304 (inp, out) pairs at every position using the SA
chain's prefix as context. At each position k:
  1. Compute prefix = SA blocks 0..k-1 applied to X
  2. For each of 2304 pairs: apply block + LastLayer → compare to pred
  3. This gives position-dependent MSE scores

Then cross-reference: for each position, which pairs score well? Do good pairs
at adjacent positions share structure? Can we narrow the search space?

Usage: python3 scripts/constraint_pos_scoring.py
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


@torch.no_grad()
def compute_position_scores(sa_pairs, pieces, inp_ids, out_ids, last_id, X, pred):
    """
    For each position k (0..47), compute MSE for all 2304 (inp, out) pairs.
    Uses SA prefix for context, then candidate_block + LastLayer → MSE.

    Returns: scores[position, inp_idx, out_idx] = MSE
    """
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']
    n_pos = 48
    n_inp = len(inp_ids)
    n_out = len(out_ids)

    scores = np.zeros((n_pos, n_inp, n_out))

    # Compute SA prefixes
    prefix = [None] * (n_pos + 1)
    prefix[0] = X
    for k in range(n_pos):
        inp_i, out_i = sa_pairs[k]
        prefix[k+1] = block_forward(prefix[k], pieces, inp_i, out_i)

    t0 = time.time()
    for pos in range(n_pos):
        x_at_pos = prefix[pos]

        for ii, inp_i in enumerate(inp_ids):
            # Forward through inp + ReLU (shared across out partners)
            h = F.relu(F.linear(x_at_pos, pieces[inp_i]['weight'], pieces[inp_i]['bias']))

            for oi, out_i in enumerate(out_ids):
                # Block output
                block_out = x_at_pos + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
                # LastLayer
                pred_out = F.linear(block_out, last_w, last_b).squeeze(-1)
                scores[pos, ii, oi] = ((pred_out - pred) ** 2).mean().item()

        if (pos + 1) % 8 == 0:
            elapsed = time.time() - t0
            rate = (pos + 1) / elapsed
            remaining = (n_pos - pos - 1) / rate
            print(f"  {pos+1}/{n_pos} positions done ({elapsed:.0f}s, ~{remaining:.0f}s left)")

    print(f"All position scores computed in {time.time()-t0:.0f}s")
    return scores


def analyze_per_position(scores, sa_pairs, inp_ids, out_ids):
    """For each position, check where SA's pair ranks among all 2304 combos."""
    n_pos = len(sa_pairs)
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    print("\n=== Per-Position Analysis: SA pair rank among 2304 combos ===")
    sa_ranks = []
    sa_inp_ranks = []
    sa_out_ranks = []

    for pos in range(n_pos):
        sa_inp, sa_out = sa_pairs[pos]
        sa_ii = inp_to_idx[sa_inp]
        sa_oi = out_to_idx[sa_out]
        sa_score = scores[pos, sa_ii, sa_oi]

        # Rank among all 2304
        flat = scores[pos].flatten()
        rank = (flat < sa_score).sum() + 1

        # Rank of SA's inp among all inp (marginalizing over out)
        # = best MSE achievable with this inp at this position
        inp_best = scores[pos, sa_ii, :].min()
        inp_rank = (scores[pos, :, :].min(axis=1) < inp_best).sum() + 1

        # Rank of SA's out among all out (marginalizing over inp)
        out_best = scores[pos, :, sa_oi].min()
        out_rank = (scores[pos, :, :].min(axis=0) < out_best).sum() + 1

        sa_ranks.append(rank)
        sa_inp_ranks.append(inp_rank)
        sa_out_ranks.append(out_rank)

        # Best pair at this position
        best_ii, best_oi = np.unravel_index(scores[pos].argmin(), scores[pos].shape)
        best_inp, best_out = inp_ids[best_ii], out_ids[best_oi]
        best_score = scores[pos].min()

        if pos < 5 or pos >= 43 or pos % 10 == 0:
            print(f"  pos {pos:>2d}: SA=({sa_inp:>2d},{sa_out:>2d}) rank={rank:>4d}/2304 "
                  f"MSE={sa_score:.4f}, best=({best_inp:>2d},{best_out:>2d}) "
                  f"MSE={best_score:.4f}, gap={sa_score-best_score:.4f}"
                  f"  [inp_rank={inp_rank}/48, out_rank={out_rank}/48]")

    sa_ranks = np.array(sa_ranks)
    sa_inp_ranks = np.array(sa_inp_ranks)
    sa_out_ranks = np.array(sa_out_ranks)

    print(f"\n  Summary: SA pair rank (1=best of 2304):")
    print(f"    Mean: {sa_ranks.mean():.0f}  Median: {np.median(sa_ranks):.0f}")
    print(f"    #1: {(sa_ranks==1).sum()}/48  Top-10: {(sa_ranks<=10).sum()}/48  "
          f"Top-50: {(sa_ranks<=50).sum()}/48  Top-100: {(sa_ranks<=100).sum()}/48")

    print(f"  SA inp rank (1=best of 48):")
    print(f"    Mean: {sa_inp_ranks.mean():.1f}  #1: {(sa_inp_ranks==1).sum()}/48  "
          f"Top-5: {(sa_inp_ranks<=5).sum()}/48  Top-10: {(sa_inp_ranks<=10).sum()}/48")

    print(f"  SA out rank (1=best of 48):")
    print(f"    Mean: {sa_out_ranks.mean():.1f}  #1: {(sa_out_ranks==1).sum()}/48  "
          f"Top-5: {(sa_out_ranks<=5).sum()}/48  Top-10: {(sa_out_ranks<=10).sum()}/48")

    return sa_ranks, sa_inp_ranks, sa_out_ranks


def analyze_best_pair_per_position(scores, sa_pairs, inp_ids, out_ids):
    """Find the globally best pair at each position. Check for consistency
    (does the same pair win at adjacent positions? do pairs conflict?)."""

    n_pos = len(sa_pairs)
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    print("\n=== Best Pair per Position (unconstrained) ===")
    best_pairs_per_pos = []
    for pos in range(n_pos):
        best_ii, best_oi = np.unravel_index(scores[pos].argmin(), scores[pos].shape)
        best_pairs_per_pos.append((inp_ids[best_ii], out_ids[best_oi]))

    # Check for conflicts: same inp or out used at multiple positions
    inp_usage = {}
    out_usage = {}
    for pos, (inp_i, out_i) in enumerate(best_pairs_per_pos):
        inp_usage.setdefault(inp_i, []).append(pos)
        out_usage.setdefault(out_i, []).append(pos)

    inp_conflicts = {k: v for k, v in inp_usage.items() if len(v) > 1}
    out_conflicts = {k: v for k, v in out_usage.items() if len(v) > 1}
    unique_inps = len(set(p[0] for p in best_pairs_per_pos))
    unique_outs = len(set(p[1] for p in best_pairs_per_pos))

    print(f"  Unique inp pieces used: {unique_inps}/48")
    print(f"  Unique out pieces used: {unique_outs}/48")
    print(f"  Inp conflicts (same piece best at multiple positions): {len(inp_conflicts)}")
    print(f"  Out conflicts: {len(out_conflicts)}")

    if inp_conflicts:
        print(f"  Inp conflict details:")
        for inp_i, positions in sorted(inp_conflicts.items()):
            print(f"    inp {inp_i}: best at positions {positions}")
    if out_conflicts:
        print(f"  Out conflict details:")
        for out_i, positions in sorted(out_conflicts.items()):
            print(f"    out {out_i}: best at positions {positions}")

    # Agreement with SA
    n_agree_pair = sum(1 for pos in range(n_pos)
                       if best_pairs_per_pos[pos] == sa_pairs[pos])
    n_agree_inp = sum(1 for pos in range(n_pos)
                      if best_pairs_per_pos[pos][0] == sa_pairs[pos][0])
    n_agree_out = sum(1 for pos in range(n_pos)
                      if best_pairs_per_pos[pos][1] == sa_pairs[pos][1])
    print(f"\n  Agreement with SA solution:")
    print(f"    Full pair: {n_agree_pair}/48")
    print(f"    Inp only:  {n_agree_inp}/48")
    print(f"    Out only:  {n_agree_out}/48")

    return best_pairs_per_pos


def analyze_elimination(scores, sa_pairs, inp_ids, out_ids):
    """Position-dependent constraint elimination.

    For each position, compute the top-K pairs. Then cross-reference across
    positions: which (inp, out) pairs appear in the top-K at SOME position?
    This is the set of "plausible at any position" pairs.
    """
    n_pos = len(sa_pairs)
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    print("\n=== Position-Dependent Constraint Elimination ===")

    for K in [10, 25, 50, 100, 200]:
        plausible_pairs = set()
        sa_pair_plausible = 0

        for pos in range(n_pos):
            flat = scores[pos].flatten()
            top_k_indices = np.argsort(flat)[:K]

            for idx in top_k_indices:
                ii = idx // len(out_ids)
                oi = idx % len(out_ids)
                plausible_pairs.add((inp_ids[ii], out_ids[oi]))

            # Check if SA pair is in top-K at this position
            sa_inp, sa_out = sa_pairs[pos]
            sa_ii = inp_to_idx[sa_inp]
            sa_oi = out_to_idx[sa_out]
            sa_flat_idx = sa_ii * len(out_ids) + sa_oi
            if sa_flat_idx in top_k_indices:
                sa_pair_plausible += 1

        # How many unique inp and out pieces appear in plausible pairs?
        plausible_inps = set(p[0] for p in plausible_pairs)
        plausible_outs = set(p[1] for p in plausible_pairs)

        print(f"\n  Top-{K} per position:")
        print(f"    Total plausible pairs: {len(plausible_pairs)}/2304 "
              f"({100*len(plausible_pairs)/2304:.0f}%)")
        print(f"    Plausible inp pieces: {len(plausible_inps)}/48")
        print(f"    Plausible out pieces: {len(plausible_outs)}/48")
        print(f"    SA pairs in their position's top-{K}: {sa_pair_plausible}/48")

    # For each inp piece: across all positions, what are the "plausible" out partners?
    print("\n=== Per-Inp Plausible Partners (top-50 per position) ===")
    K = 50
    inp_plausible_outs = {inp_i: set() for inp_i in inp_ids}

    for pos in range(n_pos):
        flat = scores[pos].flatten()
        top_k_indices = np.argsort(flat)[:K]
        for idx in top_k_indices:
            ii = idx // len(out_ids)
            oi = idx % len(out_ids)
            inp_plausible_outs[inp_ids[ii]].add(out_ids[oi])

    counts = [len(v) for v in inp_plausible_outs.values()]
    print(f"  Plausible out partners per inp:")
    print(f"    Min: {min(counts)}  Mean: {np.mean(counts):.1f}  Max: {max(counts)}")

    # Check: does SA's partner appear in the plausible set?
    sa_in_plausible = 0
    for pos, (sa_inp, sa_out) in enumerate(sa_pairs):
        if sa_out in inp_plausible_outs[sa_inp]:
            sa_in_plausible += 1
    print(f"  SA partner in plausible set: {sa_in_plausible}/48")

    # Narrowest constraints (fewest plausible partners)
    narrowest = sorted([(inp_i, len(outs)) for inp_i, outs in inp_plausible_outs.items()],
                       key=lambda x: x[1])
    print(f"\n  Narrowest constraints (inp → # plausible outs):")
    for inp_i, count in narrowest[:10]:
        sa_out = {inp: out for inp, out in sa_pairs}[inp_i]
        in_set = "Y" if sa_out in inp_plausible_outs[inp_i] else "N"
        print(f"    inp {inp_i:>2d}: {count} plausible outs (SA out={sa_out}, in set: {in_set})")


def build_constrained_solution(scores, sa_pairs, inp_ids, out_ids, last_id, pieces, X, pred):
    """Use position scores to build a solution via Hungarian on aggregated costs.

    For each (inp, out) pair, find its best position (minimum MSE). Use this as
    a "pair quality" score. Then assign pairs to positions using Hungarian.
    """
    from scipy.optimize import linear_sum_assignment

    n_pos = 48
    n_inp = len(inp_ids)
    n_out = len(out_ids)
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    print("\n=== Building Solution from Position Scores ===")

    # Strategy: for each SA pair, find its optimal position via the score matrix
    # This is a 48x48 assignment problem (pair → position)
    sa_pair_pos_costs = np.zeros((n_pos, n_pos))  # [pair_idx, position]
    for pair_idx, (inp_i, out_i) in enumerate(sa_pairs):
        ii = inp_to_idx[inp_i]
        oi = out_to_idx[out_i]
        for pos in range(n_pos):
            sa_pair_pos_costs[pair_idx, pos] = scores[pos, ii, oi]

    # Hungarian assignment: pair → position
    row_ind, col_ind = linear_sum_assignment(sa_pair_pos_costs)
    reordered_pairs = [None] * n_pos
    for pair_idx, pos in zip(row_ind, col_ind):
        reordered_pairs[pos] = sa_pairs[pair_idx]

    # Evaluate
    last_sd = pieces[last_id]
    x = X
    for inp_i, out_i in reordered_pairs:
        x = block_forward(x, pieces, inp_i, out_i)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    hungarian_mse = ((out - pred) ** 2).mean().item()

    print(f"  Hungarian reorder (SA pairs, optimal positions): MSE={hungarian_mse:.6f}")

    # Compare to SA
    n_moved = sum(1 for i in range(n_pos) if reordered_pairs[i] != sa_pairs[i])
    print(f"  Pairs moved: {n_moved}/48")

    # Save if best
    best_mse = float('inf')
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    best_mse = float(line.split(":")[1].strip())

    if hungarian_mse < best_mse:
        perm = []
        for inp_i, out_i in reordered_pairs:
            perm.append(inp_i)
            perm.append(out_i)
        perm.append(last_id)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {hungarian_mse}\n")
            f.write(f"method: constraint_pos_hungarian\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** NEW BEST: MSE={hungarian_mse:.6f}")
    else:
        print(f"  (Not better than current best {best_mse:.6f})")

    return reordered_pairs, hungarian_mse


def main():
    print("=== Constraint Elimination + Position Scoring (Ideas A+B) ===\n")
    t_total = time.time()

    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    sa_pairs, sa_mse = load_sa_pairings()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, last={last_id}")
    print(f"Data: {X.shape[0]} rows, SA pairs: {len(sa_pairs)} (MSE={sa_mse:.6f})")

    # Compute position-dependent scores
    print("\n" + "="*60)
    print("Computing position-dependent scores (48 pos × 2304 pairs)...")
    print("="*60)
    scores = compute_position_scores(sa_pairs, pieces, inp_ids, out_ids, last_id, X, pred)

    # Save for reuse
    np.save(os.path.join(ROOT, "position_scores.npy"), scores)
    print(f"Saved scores to position_scores.npy ({scores.shape})")

    # Analyze
    print("\n" + "="*60)
    print("ANALYSIS")
    print("="*60)

    sa_ranks, sa_inp_ranks, sa_out_ranks = analyze_per_position(
        scores, sa_pairs, inp_ids, out_ids)

    analyze_best_pair_per_position(scores, sa_pairs, inp_ids, out_ids)

    analyze_elimination(scores, sa_pairs, inp_ids, out_ids)

    # Build solution
    build_constrained_solution(scores, sa_pairs, inp_ids, out_ids,
                                last_id, pieces, X, pred)

    print(f"\nTotal time: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()

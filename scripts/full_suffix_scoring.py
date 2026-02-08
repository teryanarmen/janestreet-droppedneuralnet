#!/usr/bin/env python3
"""Full Suffix Scoring: evaluate pairs with FULL chain (prefix + candidate + SA suffix).

The partial scoring (prefix + block + LastLayer) was shown to be misleading —
it ignores the suffix and is dominated by artifact pairs.

This script evaluates each candidate pair with the FULL chain by using the SA
solution's suffix. For position k, candidate c:
  score = MSE(LastLayer(suffix(candidate_block(prefix[k]))), pred)

This is the TRUE objective (full-chain MSE) with SA's other blocks fixed.

Uses 1000-row subsample for speed (~10x faster, ~3% noise).

Usage: python3 scripts/full_suffix_scoring.py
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
def compute_full_suffix_scores(sa_pairs, pieces, inp_ids, out_ids, last_id,
                                X, pred, subsample=1000):
    """
    For every position k and every (inp, out) pair, compute full-chain MSE:
      prefix[0..k-1] + candidate_block + SA_suffix[k+1..47] + LastLayer

    Returns: scores[position, inp_idx, out_idx] = full-chain MSE
    """
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']
    n_pos = 48
    n_inp = len(inp_ids)
    n_out = len(out_ids)

    # Subsample for speed
    if subsample and subsample < len(X):
        torch.manual_seed(42)
        idx = torch.randperm(len(X))[:subsample]
        Xs, ps = X[idx], pred[idx]
        print(f"Subsampled {subsample}/{len(X)} rows")
    else:
        Xs, ps = X, pred

    # Precompute SA prefixes
    prefix = [None] * (n_pos + 1)
    prefix[0] = Xs
    for k in range(n_pos):
        inp_i, out_i = sa_pairs[k]
        prefix[k+1] = block_forward(prefix[k], pieces, inp_i, out_i)

    # Baseline MSE
    out = F.linear(prefix[n_pos], last_w, last_b).squeeze(-1)
    baseline_mse = ((out - ps) ** 2).mean().item()
    print(f"SA baseline MSE (subsample): {baseline_mse:.6f}")

    scores = np.zeros((n_pos, n_inp, n_out))

    t0 = time.time()
    for pos in range(n_pos):
        x_before = prefix[pos]
        suffix_len = n_pos - pos - 1

        for ii, inp_i in enumerate(inp_ids):
            # Compute inp + ReLU once
            h = F.relu(F.linear(x_before, pieces[inp_i]['weight'], pieces[inp_i]['bias']))

            for oi, out_i in enumerate(out_ids):
                # Apply candidate block
                x = x_before + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])

                # Run SA suffix from pos+1 to 47
                for k in range(pos + 1, n_pos):
                    x = block_forward(x, pieces, sa_pairs[k][0], sa_pairs[k][1])

                # LastLayer
                out = F.linear(x, last_w, last_b).squeeze(-1)
                scores[pos, ii, oi] = ((out - ps) ** 2).mean().item()

        elapsed = time.time() - t0
        rate = (pos + 1) / elapsed
        remaining = (n_pos - pos - 1) / rate if rate > 0 else 0

        if (pos + 1) % 4 == 0:
            # Verify diagonal
            sa_inp, sa_out = sa_pairs[pos]
            sa_ii = inp_ids.index(sa_inp)
            sa_oi = out_ids.index(sa_out)
            diag = scores[pos, sa_ii, sa_oi]
            best = scores[pos].min()
            print(f"  pos {pos:>2d}: SA_MSE={diag:.4f} best={best:.4f} "
                  f"suffix_len={suffix_len} ({elapsed:.0f}s, ~{remaining:.0f}s left)")

    print(f"\nAll scores computed in {time.time()-t0:.0f}s")
    return scores, baseline_mse


def analyze_scores(scores, sa_pairs, inp_ids, out_ids, baseline_mse):
    """Detailed analysis of the full suffix scores."""
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}
    n_pos = 48

    print("\n" + "="*60)
    print("FULL SUFFIX SCORING ANALYSIS")
    print("="*60)

    # For each position, where does SA's pair rank?
    print("\n=== SA Pair Ranks (full-chain MSE, 1=best of 2304) ===")
    sa_ranks = []
    sa_is_best = 0
    sa_top10 = 0
    sa_top50 = 0
    improvements = []

    for pos in range(n_pos):
        sa_inp, sa_out = sa_pairs[pos]
        sa_ii = inp_to_idx[sa_inp]
        sa_oi = out_to_idx[sa_out]
        sa_score = scores[pos, sa_ii, sa_oi]

        flat = scores[pos].flatten()
        rank = (flat < sa_score).sum() + 1

        best_ii, best_oi = np.unravel_index(scores[pos].argmin(), scores[pos].shape)
        best_inp, best_out = inp_ids[best_ii], out_ids[best_oi]
        best_score = scores[pos].min()
        gap = sa_score - best_score

        sa_ranks.append(rank)
        improvements.append(gap)
        if rank == 1:
            sa_is_best += 1
        if rank <= 10:
            sa_top10 += 1
        if rank <= 50:
            sa_top50 += 1

        print(f"  pos {pos:>2d}: SA=({sa_inp:>2d},{sa_out:>2d}) rank={rank:>4d}/2304 "
              f"MSE={sa_score:.4f}, best=({best_inp:>2d},{best_out:>2d}) "
              f"MSE={best_score:.4f}, gap={gap:.4f}")

    sa_ranks = np.array(sa_ranks)
    print(f"\n  Summary:")
    print(f"    Mean rank: {sa_ranks.mean():.0f}  Median: {np.median(sa_ranks):.0f}")
    print(f"    #1: {sa_is_best}/48  Top-10: {sa_top10}/48  Top-50: {sa_top50}/48")
    print(f"    Total potential improvement: {sum(improvements):.4f}")

    # Best pair per position: check for conflicts
    print("\n=== Best Pair per Position (unconstrained) ===")
    best_pairs = []
    for pos in range(n_pos):
        best_ii, best_oi = np.unravel_index(scores[pos].argmin(), scores[pos].shape)
        best_pairs.append((inp_ids[best_ii], out_ids[best_oi]))

    inp_usage = {}
    out_usage = {}
    for pos, (inp_i, out_i) in enumerate(best_pairs):
        inp_usage.setdefault(inp_i, []).append(pos)
        out_usage.setdefault(out_i, []).append(pos)

    unique_inps = len(set(p[0] for p in best_pairs))
    unique_outs = len(set(p[1] for p in best_pairs))
    inp_conflicts = {k: v for k, v in inp_usage.items() if len(v) > 1}
    out_conflicts = {k: v for k, v in out_usage.items() if len(v) > 1}

    print(f"  Unique inps: {unique_inps}/48, Unique outs: {unique_outs}/48")
    print(f"  Inp conflicts: {len(inp_conflicts)}, Out conflicts: {len(out_conflicts)}")

    # Show most conflicted pieces
    for name, conflicts in [("Inp", inp_conflicts), ("Out", out_conflicts)]:
        if conflicts:
            worst = sorted(conflicts.items(), key=lambda x: -len(x[1]))[:5]
            for piece, positions in worst:
                print(f"    {name} {piece}: best at positions {positions}")

    # Agreement with SA
    n_agree = sum(1 for pos in range(n_pos) if best_pairs[pos] == sa_pairs[pos])
    n_agree_inp = sum(1 for pos in range(n_pos) if best_pairs[pos][0] == sa_pairs[pos][0])
    n_agree_out = sum(1 for pos in range(n_pos) if best_pairs[pos][1] == sa_pairs[pos][1])
    print(f"\n  Agreement with SA: pair={n_agree}/48, inp={n_agree_inp}/48, out={n_agree_out}/48")

    return sa_ranks, improvements, best_pairs


def hungarian_reassignment(scores, sa_pairs, inp_ids, out_ids, last_id, pieces, X, pred):
    """Try Hungarian assignment of SA pairs to positions based on full suffix scores."""
    from scipy.optimize import linear_sum_assignment

    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    # Build 48x48 cost matrix: cost[pair_idx, pos] = scores at that position
    cost = np.zeros((48, 48))
    for pair_idx, (inp_i, out_i) in enumerate(sa_pairs):
        ii = inp_to_idx[inp_i]
        oi = out_to_idx[out_i]
        for pos in range(48):
            cost[pair_idx, pos] = scores[pos, ii, oi]

    row_ind, col_ind = linear_sum_assignment(cost)
    reordered = [None] * 48
    for pair_idx, pos in zip(row_ind, col_ind):
        reordered[pos] = sa_pairs[pair_idx]

    # Evaluate on FULL data
    last_sd = pieces[last_id]
    x = X
    for inp_i, out_i in reordered:
        x = block_forward(x, pieces, inp_i, out_i)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    mse = ((out - pred) ** 2).mean().item()

    n_moved = sum(1 for i in range(48) if reordered[i] != sa_pairs[i])
    print(f"\n=== Hungarian Reorder (full suffix scores) ===")
    print(f"  MSE: {mse:.6f} (SA baseline: see best_solution.txt)")
    print(f"  Pairs moved: {n_moved}/48")

    # Save if best
    best_mse = float('inf')
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    best_mse = float(line.split(":")[1].strip())

    if mse < best_mse:
        perm = []
        for inp_i, out_i in reordered:
            perm.append(inp_i)
            perm.append(out_i)
        perm.append(last_id)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: full_suffix_hungarian\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** NEW BEST: MSE={mse:.6f}")
    else:
        print(f"  (Not better than {best_mse:.6f})")

    return reordered, mse


def greedy_repair(scores, sa_pairs, inp_ids, out_ids, last_id, pieces, X, pred):
    """Greedy single-position replacement: for each position (worst first),
    find the best (inp, out) pair not yet used, swap it in."""
    from scipy.optimize import linear_sum_assignment

    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    print("\n=== Greedy Repair (replace worst positions with best available pair) ===")

    # Rank positions by how much SA's pair is suboptimal
    gaps = []
    for pos in range(48):
        sa_inp, sa_out = sa_pairs[pos]
        sa_ii = inp_to_idx[sa_inp]
        sa_oi = out_to_idx[sa_out]
        sa_score = scores[pos, sa_ii, sa_oi]
        best_score = scores[pos].min()
        gaps.append((pos, sa_score - best_score, sa_score))

    gaps.sort(key=lambda x: -x[1])  # worst positions first

    current_pairs = list(sa_pairs)
    used_inp = set(p[0] for p in current_pairs)
    used_out = set(p[1] for p in current_pairs)

    repairs = 0
    for pos, gap, sa_score in gaps:
        if gap < 0.001:
            continue  # SA pair is already near-optimal

        # Find best available (inp, out) at this position
        best_score = float('inf')
        best_pair = None

        for ii, inp_i in enumerate(inp_ids):
            for oi, out_i in enumerate(out_ids):
                score = scores[pos, ii, oi]
                if score < best_score:
                    # Check if this pair creates a conflict
                    # For now, allow conflicts and resolve later
                    best_score = score
                    best_pair = (inp_i, out_i)

        if best_pair and best_score < sa_score - 0.001:
            old_pair = current_pairs[pos]
            current_pairs[pos] = best_pair
            repairs += 1

    print(f"  Repairs attempted: {repairs}")

    # Check conflicts
    inp_counts = {}
    out_counts = {}
    for inp_i, out_i in current_pairs:
        inp_counts[inp_i] = inp_counts.get(inp_i, 0) + 1
        out_counts[out_i] = out_counts.get(out_i, 0) + 1
    inp_conflicts = sum(1 for v in inp_counts.values() if v > 1)
    out_conflicts = sum(1 for v in out_counts.values() if v > 1)
    print(f"  Conflicts: {inp_conflicts} inp, {out_conflicts} out")
    print(f"  (Conflicts indicate multiple positions want the same piece)")


def main():
    print("=== Full Suffix Scoring (Ideas A+B, corrected) ===\n")
    t_total = time.time()

    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    sa_pairs, sa_mse = load_sa_pairings()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, last={last_id}")
    print(f"Data: {X.shape[0]} rows, SA pairs: {len(sa_pairs)} (MSE={sa_mse:.6f})")

    # Compute full suffix scores
    print("\n" + "="*60)
    print("Computing full suffix scores (48 pos × 2304 pairs, subsampled)...")
    print("="*60)
    scores, baseline = compute_full_suffix_scores(
        sa_pairs, pieces, inp_ids, out_ids, last_id, X, pred, subsample=1000)

    # Save
    np.save(os.path.join(ROOT, "full_suffix_scores.npy"), scores)

    # Analyze
    sa_ranks, improvements, best_pairs = analyze_scores(
        scores, sa_pairs, inp_ids, out_ids, baseline)

    # Try Hungarian reorder
    hungarian_reassignment(scores, sa_pairs, inp_ids, out_ids,
                           last_id, pieces, X, pred)

    # Try greedy repair
    greedy_repair(scores, sa_pairs, inp_ids, out_ids,
                  last_id, pieces, X, pred)

    print(f"\nTotal time: {time.time()-t_total:.0f}s")


if __name__ == "__main__":
    main()

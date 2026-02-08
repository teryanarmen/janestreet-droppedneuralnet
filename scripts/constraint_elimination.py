#!/usr/bin/env python3
"""Constraint Elimination (Idea A): Compute multiple signals for all 2304 (inp, out)
pairs, cross-reference to narrow plausible pairings.

Signals computed:
1. Position-0 MSE: apply pair as first block + LastLayer, compare to pred
2. Correction magnitude: ||out(ReLU(inp(X)))|| / ||X|| on raw data
3. ReLU alive fraction: per-inp, fraction of 96 hidden neurons > 0 on raw data
4. Output variance ratio: var(block(X)) / var(X) — stability signal
5. Weight product norms: spectral and Frobenius of W_out @ W_inp

Reference: SA best solution (MSE=0.440) pairings as ground truth proxy.

Usage: python3 scripts/constraint_elimination.py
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
    """Load best solution pairings as reference."""
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i+1]) for i in range(0, len(perm)-1, 2)]
    sa_pair_set = set(pairs)
    # Map: inp -> out for SA solution
    sa_map = {inp_i: out_i for inp_i, out_i in pairs}
    return pairs, sa_pair_set, sa_map


@torch.no_grad()
def compute_all_signals(pieces, inp_ids, out_ids, last_id, X, pred):
    """Compute all signals for every (inp, out) pair."""
    last_w = pieces[last_id]['weight']
    last_b = pieces[last_id]['bias']
    n_inp = len(inp_ids)
    n_out = len(out_ids)

    # Pre-index for fast lookup
    inp_to_idx = {pid: i for i, pid in enumerate(inp_ids)}
    out_to_idx = {pid: i for i, pid in enumerate(out_ids)}

    # Signal matrices: [n_inp, n_out]
    pos0_mse = np.zeros((n_inp, n_out))
    correction_mag = np.zeros((n_inp, n_out))
    output_var_ratio = np.zeros((n_inp, n_out))
    spectral_norm = np.zeros((n_inp, n_out))
    frobenius_norm = np.zeros((n_inp, n_out))

    # Per-inp signals
    relu_alive = np.zeros(n_inp)

    x_norm = torch.norm(X, dim=1).mean().item()  # average input norm
    x_var = X.var(dim=0).mean().item()  # average per-feature variance

    print(f"Computing signals for {n_inp}x{n_out} = {n_inp*n_out} pairs...")
    t0 = time.time()

    for ii, inp_i in enumerate(inp_ids):
        inp_w = pieces[inp_i]['weight']
        inp_b = pieces[inp_i]['bias']

        # Forward through inp + ReLU (shared across all out partners)
        h_pre = F.linear(X, inp_w, inp_b)       # [N, 96]
        h_relu = F.relu(h_pre)                    # [N, 96]

        # ReLU alive fraction for this inp
        alive_frac = (h_pre > 0).float().mean().item()
        relu_alive[ii] = alive_frac

        for oi, out_i in enumerate(out_ids):
            out_w = pieces[out_i]['weight']
            out_b = pieces[out_i]['bias']

            # Block output: x + out(ReLU(inp(x)))
            correction = F.linear(h_relu, out_w, out_b)   # [N, 48]
            block_out = X + correction                      # [N, 48]

            # Signal 1: Position-0 MSE
            pred_out = F.linear(block_out, last_w, last_b).squeeze(-1)
            mse = ((pred_out - pred) ** 2).mean().item()
            pos0_mse[ii, oi] = mse

            # Signal 2: Correction magnitude (relative)
            corr_norm = torch.norm(correction, dim=1).mean().item()
            correction_mag[ii, oi] = corr_norm / x_norm

            # Signal 3: Output variance ratio
            out_var = block_out.var(dim=0).mean().item()
            output_var_ratio[ii, oi] = out_var / x_var

            # Signal 4+5: Weight product norms (position-independent)
            wp = out_w @ inp_w  # [48, 48]
            svs = torch.linalg.svdvals(wp)
            spectral_norm[ii, oi] = svs[0].item()
            frobenius_norm[ii, oi] = torch.norm(wp, 'fro').item()

        if (ii + 1) % 12 == 0:
            print(f"  {ii+1}/{n_inp} inp pieces done ({time.time()-t0:.1f}s)")

    print(f"All signals computed in {time.time()-t0:.1f}s")

    return {
        'pos0_mse': pos0_mse,
        'correction_mag': correction_mag,
        'output_var_ratio': output_var_ratio,
        'spectral_norm': spectral_norm,
        'frobenius_norm': frobenius_norm,
        'relu_alive': relu_alive,
    }, inp_to_idx, out_to_idx


def analyze_signal(name, matrix, sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=True):
    """For each inp, rank the 48 out partners. Report where SA's chosen partner ranks."""
    n_inp = len(inp_ids)
    ranks = []

    for inp_i in inp_ids:
        ii = inp_to_idx[inp_i]
        sa_out = sa_map[inp_i]
        oi = out_to_idx[sa_out]

        row = matrix[ii, :]
        if lower_is_better:
            sorted_indices = np.argsort(row)
        else:
            sorted_indices = np.argsort(-row)

        rank = np.where(sorted_indices == oi)[0][0] + 1  # 1-indexed
        ranks.append(rank)

    ranks = np.array(ranks)
    print(f"\n=== {name} ===")
    print(f"  SA partner rank distribution (1=best):")
    print(f"    Mean: {ranks.mean():.1f}/48  Median: {np.median(ranks):.1f}")
    print(f"    Top-1: {(ranks == 1).sum()}/48  Top-3: {(ranks <= 3).sum()}/48  "
          f"Top-5: {(ranks <= 5).sum()}/48  Top-10: {(ranks <= 10).sum()}/48")
    print(f"    Worst rank: {ranks.max()}")

    # Distribution buckets
    for threshold in [1, 3, 5, 10, 15, 20, 25]:
        count = (ranks <= threshold).sum()
        print(f"    ≤{threshold:>2d}: {count:>2d}/48 ({100*count/48:.0f}%)")

    return ranks


def cross_reference_elimination(signals_dict, sa_map, inp_ids, out_ids,
                                 inp_to_idx, out_to_idx):
    """Cross-reference signals to eliminate implausible pairings."""
    n_inp = len(inp_ids)
    n_out = len(out_ids)

    # For each signal, compute per-inp rank of each out partner
    # Lower rank = more plausible for that signal
    all_ranks = {}  # signal_name -> [n_inp, n_out] rank matrix

    signal_configs = [
        ('pos0_mse', True),           # lower MSE = better
        ('correction_mag', None),      # moderate is good — use distance from median
        ('output_var_ratio', None),    # close to 1.0 is good
        ('spectral_norm', True),       # lower = more stable (hypothesis)
        ('frobenius_norm', True),      # lower = more stable
    ]

    for sig_name, lower_is_better in signal_configs:
        matrix = signals_dict[sig_name]
        rank_matrix = np.zeros((n_inp, n_out), dtype=int)

        for ii in range(n_inp):
            row = matrix[ii, :]
            if lower_is_better is None:
                # Rank by proximity to median
                med = np.median(row)
                distances = np.abs(row - med)
                rank_matrix[ii, :] = np.argsort(np.argsort(distances)) + 1
            elif lower_is_better:
                rank_matrix[ii, :] = np.argsort(np.argsort(row)) + 1
            else:
                rank_matrix[ii, :] = np.argsort(np.argsort(-row)) + 1

        all_ranks[sig_name] = rank_matrix

    # Cross-reference: for each (inp, out), compute worst rank across signals
    # A pair must rank "well" on ALL signals to survive
    worst_rank = np.zeros((n_inp, n_out), dtype=int)
    avg_rank = np.zeros((n_inp, n_out))
    for sig_name, rank_matrix in all_ranks.items():
        worst_rank = np.maximum(worst_rank, rank_matrix)
        avg_rank += rank_matrix
    avg_rank /= len(all_ranks)

    # For each inp, count how many out partners survive at different thresholds
    print("\n=== Cross-Reference Elimination ===")
    print("For each inp piece, how many out partners are 'plausible' (rank ≤ threshold on ALL signals)?")

    for threshold in [5, 10, 15, 20, 25]:
        survivors_per_inp = (worst_rank <= threshold).sum(axis=1)
        sa_survives = 0
        for inp_i in inp_ids:
            ii = inp_to_idx[inp_i]
            sa_out = sa_map[inp_i]
            oi = out_to_idx[sa_out]
            if worst_rank[ii, oi] <= threshold:
                sa_survives += 1

        print(f"\n  Threshold ≤ {threshold}:")
        print(f"    Survivors per inp: min={survivors_per_inp.min()}, "
              f"mean={survivors_per_inp.mean():.1f}, max={survivors_per_inp.max()}")
        print(f"    SA partner survives: {sa_survives}/48 ({100*sa_survives/48:.0f}%)")

        # How many inp pieces narrow to ≤ 5 candidates?
        narrow = (survivors_per_inp <= 5).sum()
        single = (survivors_per_inp == 1).sum()
        print(f"    Inp narrowed to ≤5 candidates: {narrow}/48")
        print(f"    Inp narrowed to 1 candidate: {single}/48")

    # Also analyze using average rank
    print("\n=== Average Rank Cross-Reference ===")
    print("For each inp, rank out partners by average rank across all signals:")
    avg_ranks_sa = []
    for inp_i in inp_ids:
        ii = inp_to_idx[inp_i]
        sa_out = sa_map[inp_i]
        oi = out_to_idx[sa_out]
        # Rank the out partners by average rank
        row = avg_rank[ii, :]
        sorted_ois = np.argsort(row)
        rank = np.where(sorted_ois == oi)[0][0] + 1
        avg_ranks_sa.append(rank)

    avg_ranks_sa = np.array(avg_ranks_sa)
    print(f"  SA partner rank by avg-rank (1=best):")
    print(f"    Mean: {avg_ranks_sa.mean():.1f}/48  Median: {np.median(avg_ranks_sa):.1f}")
    print(f"    Top-1: {(avg_ranks_sa == 1).sum()}/48  Top-5: {(avg_ranks_sa <= 5).sum()}/48  "
          f"Top-10: {(avg_ranks_sa <= 10).sum()}/48")

    return all_ranks, worst_rank, avg_rank


def main():
    print("=== Constraint Elimination (Idea A) ===\n")
    t0 = time.time()

    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    sa_pairs, sa_pair_set, sa_map = load_sa_pairings()

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, last={last_id}")
    print(f"Data: {X.shape[0]} rows x {X.shape[1]} features")
    print(f"SA reference: {len(sa_pairs)} pairs, MSE=0.440")

    # Compute all signals
    signals, inp_to_idx, out_to_idx = compute_all_signals(
        pieces, inp_ids, out_ids, last_id, X, pred)

    # Analyze each signal independently
    print("\n" + "="*60)
    print("SIGNAL ANALYSIS: How well does each signal rank SA's pairings?")
    print("="*60)

    analyze_signal("Position-0 MSE", signals['pos0_mse'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=True)

    analyze_signal("Correction Magnitude (lower=better)", signals['correction_mag'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=True)

    analyze_signal("Correction Magnitude (closer to median)", signals['correction_mag'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=None)

    analyze_signal("Output Variance Ratio (closer to 1.0)", signals['output_var_ratio'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=None)

    analyze_signal("Spectral Norm (lower=better)", signals['spectral_norm'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=True)

    analyze_signal("Frobenius Norm (lower=better)", signals['frobenius_norm'],
                   sa_map, inp_ids, out_ids, inp_to_idx, out_to_idx,
                   lower_is_better=True)

    # ReLU alive fraction analysis (per-inp, not per-pair)
    print("\n=== ReLU Alive Fraction (per inp piece) ===")
    relu = signals['relu_alive']
    print(f"  Range: [{relu.min():.3f}, {relu.max():.3f}]")
    print(f"  Mean: {relu.mean():.3f}, Std: {relu.std():.3f}")
    # Check if alive fraction correlates with position in SA solution
    sa_positions = {}
    for pos, (inp_i, _) in enumerate(sa_pairs):
        sa_positions[inp_i] = pos
    pos_list = [sa_positions[inp_i] for inp_i in inp_ids]
    alive_list = [relu[inp_to_idx[inp_i]] for inp_i in inp_ids]
    corr = np.corrcoef(pos_list, alive_list)[0, 1]
    print(f"  Correlation(alive_fraction, SA_position): {corr:.3f}")

    # Cross-reference elimination
    print("\n" + "="*60)
    print("CROSS-REFERENCE ELIMINATION")
    print("="*60)

    cross_reference_elimination(signals, sa_map, inp_ids, out_ids,
                                inp_to_idx, out_to_idx)

    print(f"\nTotal time: {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""Beam search with suffix-augmented scoring.

Builds the chain position by position. At each position k, evaluates
candidate blocks using the full chain:
  new_prefix[0..k-1] + candidate + current_suffix[k+1..47] + LastLayer

The suffix is fixed from the current best solution. This provides a rich
48D evaluation instead of the misleading 1D projection (prefix + LastLayer).

Phase 1: Forward beam search (re-ordering with fixed pairings)
Phase 2: Backward beam search (re-ordering with fixed pairings)

Usage: python3 scripts/beam_search_suffix.py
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


def parse_current_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                return list(map(int, line.split(":")[1].strip().split(",")))
    raise ValueError("No permutation found")


@torch.no_grad()
def main():
    print("=== Beam Search with Suffix-Augmented Scoring ===\n")
    t_total = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_all, pred_all = load_data()
    current_perm = parse_current_solution()

    # Extract current solution's 48 block pairs (indexed 0..47)
    block_pairs = []
    for i in range(48):
        block_pairs.append((current_perm[2 * i], current_perm[2 * i + 1]))

    # Precompute weight tensors
    bW_inp = [pieces[p[0]]['weight'] for p in block_pairs]
    bb_inp = [pieces[p[0]]['bias'] for p in block_pairs]
    bW_out = [pieces[p[1]]['weight'] for p in block_pairs]
    bb_out = [pieces[p[1]]['bias'] for p in block_pairs]
    W_last = pieces[last_piece]['weight']
    b_last = pieces[last_piece]['bias']

    def apply_block(x, bi):
        h = F.relu(F.linear(x, bW_inp[bi], bb_inp[bi]))
        return x + F.linear(h, bW_out[bi], bb_out[bi])

    def mse_after_last(x, target):
        out = F.linear(x, W_last, b_last).squeeze(-1)
        return ((out - target) ** 2).mean().item()

    # Subsample
    N_SUB = 2000
    BEAM_WIDTH = 20
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_all), N_SUB, replace=False)
    X = X_all[sub_idx]
    pred_sub = pred_all[sub_idx]

    # Current solution MSE
    x = X_all.clone()
    for i in range(48):
        x = apply_block(x, i)
    current_mse = mse_after_last(x, pred_all)
    print(f"Current solution MSE: {current_mse:.6f}")

    # ============================================================
    # Phase 1: Forward Beam Search
    # ============================================================
    print(f"\n--- Forward Beam Search (B={BEAM_WIDTH}, N={N_SUB}) ---")

    beam = [([], X.clone(), frozenset(range(48)))]

    for k in range(48):
        t0 = time.time()
        scored = []

        for order, state, remaining in beam:
            remaining_sorted = sorted(remaining)
            n_cand = len(remaining_sorted)

            # Apply all candidate blocks: (n_cand, N, 48)
            cand_states = torch.stack([apply_block(state, bi) for bi in remaining_sorted])

            # Evaluate through suffix (current solution's blocks k+1..47) + LastLayer
            C, N, D = cand_states.shape
            x_eval = cand_states.reshape(C * N, D)
            for pos in range(k + 1, 48):
                h = F.relu(F.linear(x_eval, bW_inp[pos], bb_inp[pos]))
                x_eval = x_eval + F.linear(h, bW_out[pos], bb_out[pos])
            out = F.linear(x_eval, W_last, b_last).squeeze(-1).reshape(C, N)
            mses = ((out - pred_sub.unsqueeze(0)) ** 2).mean(dim=1)

            for ci, bi in enumerate(remaining_sorted):
                scored.append((mses[ci].item(), order + [bi], cand_states[ci], remaining - {bi}))

        scored.sort(key=lambda x: x[0])
        beam = [(o, s, r) for _, o, s, r in scored[:BEAM_WIDTH]]

        elapsed = time.time() - t0
        chosen = scored[0][1][-1]
        mark = "*" if chosen != k else " "
        print(f"  Pos {k:2d}: block={chosen:2d}{mark} MSE={scored[0][0]:.6f} "
              f"({len(scored)} cands) {elapsed:.1f}s")

    # Evaluate on full data
    print(f"\n--- Forward: Full Data Evaluation ---")
    fwd_results = []
    for rank in range(min(5, len(beam))):
        order, _, _ = beam[rank]
        x = X_all.clone()
        for bi in order:
            x = apply_block(x, bi)
        mse_full = mse_after_last(x, pred_all)
        n_diff = sum(1 for i, bi in enumerate(order) if bi != i)
        fwd_results.append((mse_full, order))
        print(f"  Rank {rank}: MSE={mse_full:.6f} ({n_diff}/48 differ)")
        if rank == 0:
            print(f"    Order: {order}")

    # ============================================================
    # Phase 2: Backward Beam Search
    # ============================================================
    print(f"\n--- Backward Beam Search (B={BEAM_WIDTH}, N={N_SUB}) ---")

    # Precompute prefix states from current solution
    prefix_states = [X.clone()]
    x = X.clone()
    for k in range(48):
        x = apply_block(x, k)
        prefix_states.append(x.clone())

    # beam_bw: list of (suffix_order, remaining)
    beam_bw = [([], frozenset(range(48)))]

    for step in range(48):
        k = 47 - step  # position to fill
        t0 = time.time()
        scored = []

        for suffix_order, remaining in beam_bw:
            remaining_sorted = sorted(remaining)
            n_cand = len(remaining_sorted)

            # Apply candidates to current solution's prefix state at position k
            cand_states = torch.stack([
                apply_block(prefix_states[k], bi) for bi in remaining_sorted
            ])

            # Run through built suffix
            C, N, D = cand_states.shape
            x_eval = cand_states.reshape(C * N, D)
            for sbi in suffix_order:
                h = F.relu(F.linear(x_eval, bW_inp[sbi], bb_inp[sbi]))
                x_eval = x_eval + F.linear(h, bW_out[sbi], bb_out[sbi])
            out = F.linear(x_eval, W_last, b_last).squeeze(-1).reshape(C, N)
            mses = ((out - pred_sub.unsqueeze(0)) ** 2).mean(dim=1)

            for ci, bi in enumerate(remaining_sorted):
                scored.append((mses[ci].item(), [bi] + suffix_order, remaining - {bi}))

        scored.sort(key=lambda x: x[0])
        beam_bw = [(s, r) for _, s, r in scored[:BEAM_WIDTH]]

        elapsed = time.time() - t0
        chosen = scored[0][1][0]
        mark = "*" if chosen != k else " "
        print(f"  Pos {k:2d}: block={chosen:2d}{mark} MSE={scored[0][0]:.6f} "
              f"({len(scored)} cands) {elapsed:.1f}s")

    # Evaluate on full data
    print(f"\n--- Backward: Full Data Evaluation ---")
    bwd_results = []
    for rank in range(min(5, len(beam_bw))):
        order, _ = beam_bw[rank]
        x = X_all.clone()
        for bi in order:
            x = apply_block(x, bi)
        mse_full = mse_after_last(x, pred_all)
        n_diff = sum(1 for i, bi in enumerate(order) if bi != i)
        bwd_results.append((mse_full, order))
        print(f"  Rank {rank}: MSE={mse_full:.6f} ({n_diff}/48 differ)")
        if rank == 0:
            print(f"    Order: {order}")

    # ============================================================
    # Phase 3: Combined search — use forward for early, backward for late
    # ============================================================
    # Take the best forward and backward orderings and try combining
    best_fwd_order = fwd_results[0][1]
    best_bwd_order = bwd_results[0][1]

    print(f"\n--- Phase 3: Hybrid Combinations ---")
    best_hybrid = (float('inf'), None)

    for split in range(10, 40, 2):
        # Forward prefix (positions 0..split-1) + backward suffix (positions split..47)
        hybrid_order = best_fwd_order[:split] + best_bwd_order[split:]

        # Check validity: must use each block exactly once
        if len(set(hybrid_order)) != 48:
            continue

        x = X_all.clone()
        for bi in hybrid_order:
            x = apply_block(x, bi)
        mse = mse_after_last(x, pred_all)
        if mse < best_hybrid[0]:
            best_hybrid = (mse, hybrid_order)
        print(f"  Split at {split}: MSE={mse:.6f}")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Current solution: MSE={current_mse:.6f}")
    print(f"Forward beam:     MSE={fwd_results[0][0]:.6f}")
    print(f"Backward beam:    MSE={bwd_results[0][0]:.6f}")
    if best_hybrid[1] is not None:
        print(f"Best hybrid:      MSE={best_hybrid[0]:.6f}")

    # Report the overall best
    all_results = fwd_results + bwd_results
    if best_hybrid[1] is not None:
        all_results.append(best_hybrid)
    all_results.sort(key=lambda x: x[0])
    overall_best_mse, overall_best_order = all_results[0]

    if overall_best_mse < current_mse:
        print(f"\n*** NEW BEST: MSE={overall_best_mse:.6f} (improvement: {current_mse - overall_best_mse:.6f}) ***")
    else:
        print(f"\nNo improvement over current solution.")

    # Build permutation
    perm = []
    for bi in overall_best_order:
        perm.extend(block_pairs[bi])
    perm.append(last_piece)

    print(f"\nBest permutation: {','.join(map(str, perm))}")
    assert len(perm) == 97 and len(set(perm)) == 97 and perm[-1] == 85, "Validation failed!"
    print("Validation: OK")
    print(f"\nTotal time: {time.time() - t_total:.0f}s")


if __name__ == "__main__":
    main()

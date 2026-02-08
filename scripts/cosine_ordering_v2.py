"""Cosine pairing verification + aggressive ordering with novel starting points.

1. Independently verify transpose-cosine pairings
2. Construct initial ordering using multiple heuristics:
   a. Correction magnitude ordering (bootstrap)
   b. Greedy forward with full-suffix scoring
   c. Random starts
3. Run ordering-only SA from each starting point
4. Apply window search K=5 to polish the best result

Complementary to existing runs (different starting points + window search).

NEVER writes to best_solution.txt.
Usage: python3 scripts/cosine_ordering_v2.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from numpy.linalg import norm as np_norm
from scipy.optimize import linear_sum_assignment
import os
import csv
import time
import random
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

SA_TIME_PER_START = 120  # 2 minutes per SA start
TOTAL_TIME_LIMIT = 25 * 60  # 25 minutes total
N_SUB = 2000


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
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def compute_cosine_pairings(pieces, inp_ids, out_ids):
    """Independently verify transpose-cosine pairings."""
    n = len(inp_ids)
    cos_matrix = np.zeros((n, n))

    for ii, inp_id in enumerate(inp_ids):
        w_inp = pieces[inp_id]['weight'].numpy()  # (96, 48)
        w_inp_t = w_inp.T.flatten()  # (48, 96) flattened
        w_inp_t_norm = np_norm(w_inp_t)

        for oi, out_id in enumerate(out_ids):
            w_out = pieces[out_id]['weight'].numpy()  # (48, 96)
            w_out_flat = w_out.flatten()
            cos = np.dot(w_inp_t, w_out_flat) / (w_inp_t_norm * np_norm(w_out_flat) + 1e-12)
            cos_matrix[ii, oi] = cos

    # Hungarian matching (minimize cosine = find most negative)
    row_ind, col_ind = linear_sum_assignment(cos_matrix)
    pairs = [(inp_ids[r], out_ids[c]) for r, c in zip(row_ind, col_ind)]
    cosines = [cos_matrix[r, c] for r, c in zip(row_ind, col_ind)]

    # Verify: check greedy == Hungarian
    greedy_matches = 0
    for r in range(n):
        best_c = np.argmin(cos_matrix[r])
        if best_c == col_ind[r]:
            greedy_matches += 1

    # Statistics
    all_cos = cos_matrix.flatten()
    bg_mean = np.mean(all_cos)
    bg_std = np.std(all_cos)
    match_mean = np.mean(cosines)

    return pairs, cosines, {
        'greedy_matches': greedy_matches,
        'bg_mean': bg_mean,
        'bg_std': bg_std,
        'match_mean': match_mean,
        'match_range': (min(cosines), max(cosines)),
        'z_score': (match_mean - bg_mean) / (bg_std + 1e-12),
    }


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def correction_magnitude_ordering(pairs, pieces, X):
    """Order blocks by correction magnitude on raw X (largest first = early)."""
    magnitudes = []
    for inp_idx, out_idx in pairs:
        h = F.relu(F.linear(X, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        corr = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        mag = corr.norm(dim=1).mean().item()
        magnitudes.append((mag, (inp_idx, out_idx)))

    # Sort by magnitude descending (largest corrections early)
    magnitudes.sort(reverse=True)
    return [pair for _, pair in magnitudes]


@torch.no_grad()
def greedy_insert_ordering(pairs, pieces, last_piece, X, pred):
    """Greedy insert: for each block, insert at the position that minimizes MSE."""
    remaining = list(pairs)
    chain = []

    for step in range(len(pairs)):
        best_mse = float('inf')
        best_block = None
        best_pos = None

        for block in remaining:
            # Try inserting at each position in the current chain
            for pos in range(len(chain) + 1):
                trial = list(chain)
                trial.insert(pos, block)
                # Pad with remaining blocks at the end (in arbitrary order)
                suffix = [b for b in remaining if b != block]
                full_chain = trial + suffix
                mse = fast_mse(X, full_chain, pieces, last_piece, pred)

                if mse < best_mse:
                    best_mse = mse
                    best_block = block
                    best_pos = pos

        chain.insert(best_pos, best_block)
        remaining.remove(best_block)

        if (step + 1) % 12 == 0:
            print(f"    Greedy insert step {step+1}/48: MSE={best_mse:.4f}", flush=True)

    return chain


def ordering_sa(blocks, pieces, last_piece, X, pred, time_limit, rng, label=""):
    """Ordering-only SA with block swaps and relocations."""
    n = len(blocks)
    current = list(blocks)
    current_mse = fast_mse(X, current, pieces, last_piece, pred)
    best = list(current)
    best_mse = current_mse

    # Calibrate temperature
    deltas = []
    for _ in range(200):
        cand = list(current)
        if rng.random() < 0.5:
            i, j = rng.sample(range(n), 2)
            cand[i], cand[j] = cand[j], cand[i]
        else:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)
        cand_mse = fast_mse(X, cand, pieces, last_piece, pred)
        deltas.append(abs(cand_mse - current_mse))
    median_delta = sorted(deltas)[len(deltas) // 2]
    t_start = median_delta / math.log(5)
    t_end = t_start * 0.001

    start_time = time.time()
    iters = 0
    improvements = 0
    no_improve = 0

    while time.time() - start_time < time_limit:
        progress = min((time.time() - start_time) / time_limit, 1.0)
        T = t_start * (t_end / t_start) ** progress

        cand = list(current)
        move = rng.random()
        if move < 0.4:
            i, j = rng.sample(range(n), 2)
            cand[i], cand[j] = cand[j], cand[i]
        elif move < 0.7:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)
        else:
            # Reverse a short subsequence
            i, j = sorted(rng.sample(range(n), 2))
            if 1 < j - i < 8:
                cand[i:j+1] = cand[i:j+1][::-1]

        cand_mse = fast_mse(X, cand, pieces, last_piece, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current = cand
            current_mse = cand_mse
            no_improve = 0

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1
                if improvements <= 20 or improvements % 10 == 0:
                    elapsed = time.time() - start_time
                    print(f"    [{label}] #{improvements}: MSE={best_mse:.6f} "
                          f"(iter={iters}, T={T:.5f}, {elapsed:.1f}s)", flush=True)
        else:
            no_improve += 1

        iters += 1

    elapsed = time.time() - start_time
    print(f"  [{label}] Done: {iters} iters, {improvements} impr, "
          f"MSE={best_mse:.6f} ({elapsed:.1f}s)", flush=True)
    return best, best_mse


def window_search(blocks, pieces, last_piece, X, pred, K=5, max_passes=3):
    """Window search: try all K! orderings within sliding windows."""
    from itertools import permutations
    n = len(blocks)
    current = list(blocks)
    current_mse = fast_mse(X, current, pieces, last_piece, pred)
    total_improvements = 0

    for pass_num in range(max_passes):
        improved_this_pass = False
        for start in range(n - K + 1):
            window = list(range(start, start + K))
            window_blocks = [current[i] for i in window]
            best_window_mse = current_mse
            best_perm = None

            for perm in permutations(range(K)):
                trial = list(current)
                for wi, pi in enumerate(perm):
                    trial[start + wi] = window_blocks[pi]
                trial_mse = fast_mse(X, trial, pieces, last_piece, pred)
                if trial_mse < best_window_mse - 1e-8:
                    best_window_mse = trial_mse
                    best_perm = perm

            if best_perm is not None:
                for wi, pi in enumerate(best_perm):
                    current[start + wi] = window_blocks[pi]
                improvement = current_mse - best_window_mse
                current_mse = best_window_mse
                total_improvements += 1
                improved_this_pass = True
                print(f"    Window [{start}:{start+K}] improved: "
                      f"MSE={current_mse:.6f} (Δ={improvement:.6f})", flush=True)

        if not improved_this_pass:
            print(f"  Pass {pass_num+1}: no improvements, stopping window search")
            break
        else:
            print(f"  Pass {pass_num+1}: {total_improvements} total improvements so far")

    return current, current_mse, total_improvements


def main():
    print("=== Cosine Pairing Verification + Aggressive Ordering ===\n", flush=True)
    global_start = time.time()

    pieces, inp_ids, out_ids, last_piece = load_pieces()
    X_full, pred_full = load_data()

    # Subsample
    rng_np = np.random.default_rng(42)
    idx = rng_np.choice(len(X_full), N_SUB, replace=False)
    X = X_full[idx]
    pred = pred_full[idx]

    # ============================================================
    # Step 1: Verify cosine pairings
    # ============================================================
    print("--- Step 1: Verify Cosine Pairings ---", flush=True)
    pairs, cosines, stats = compute_cosine_pairings(pieces, inp_ids, out_ids)

    print(f"  Greedy = Hungarian: {stats['greedy_matches']}/48")
    print(f"  Background: mean={stats['bg_mean']:.4f}, std={stats['bg_std']:.4f}")
    print(f"  Matched: mean={stats['match_mean']:.4f}, range={stats['match_range']}")
    print(f"  Z-score: {stats['z_score']:.1f}")
    print(f"  Pairings verified: {'YES' if stats['greedy_matches'] == 48 else 'NO'}")
    print(f"\n  Pairs:", flush=True)
    for (inp_id, out_id), cos in sorted(zip(pairs, cosines), key=lambda x: x[1]):
        print(f"    ({inp_id:>2d}, {out_id:>2d}): cos={cos:.4f}")

    # ============================================================
    # Step 2: Construct starting orderings
    # ============================================================
    print(f"\n--- Step 2: Construct Starting Orderings ---", flush=True)

    starts = {}

    # 2a: Correction magnitude ordering
    print("  Building correction-magnitude ordering...", flush=True)
    corr_order = correction_magnitude_ordering(pairs, pieces, X)
    corr_mse = fast_mse(X, corr_order, pieces, last_piece, pred)
    starts['corr_mag'] = (corr_order, corr_mse)
    print(f"    Correction magnitude: MSE={corr_mse:.4f}")

    # 2b: Reverse correction magnitude
    rev_order = list(reversed(corr_order))
    rev_mse = fast_mse(X, rev_order, pieces, last_piece, pred)
    starts['corr_rev'] = (rev_order, rev_mse)
    print(f"    Reverse correction: MSE={rev_mse:.4f}")

    # 2c: Greedy insert (limited to first 24 blocks for speed, then append rest)
    print("  Building greedy-insert ordering (fast)...", flush=True)
    greedy_order = greedy_insert_ordering(pairs, pieces, last_piece, X, pred)
    greedy_mse = fast_mse(X, greedy_order, pieces, last_piece, pred)
    starts['greedy_insert'] = (greedy_order, greedy_mse)
    print(f"    Greedy insert: MSE={greedy_mse:.4f}")

    # 2d-2f: Random starts
    for i in range(3):
        rng = random.Random(i * 1000)
        rand_order = list(pairs)
        rng.shuffle(rand_order)
        rand_mse = fast_mse(X, rand_order, pieces, last_piece, pred)
        starts[f'random_{i}'] = (rand_order, rand_mse)
        print(f"    Random {i}: MSE={rand_mse:.4f}")

    # ============================================================
    # Step 3: SA from each starting point
    # ============================================================
    print(f"\n--- Step 3: Ordering SA from Each Start ---", flush=True)
    sa_results = {}

    for name, (order, start_mse) in sorted(starts.items(), key=lambda x: x[1]):
        elapsed = time.time() - global_start
        remaining = TOTAL_TIME_LIMIT - elapsed
        if remaining < 30:
            print(f"  Skipping {name}: not enough time ({remaining:.0f}s left)")
            continue

        sa_time = min(SA_TIME_PER_START, remaining * 0.7)
        print(f"\n  SA from '{name}' (start MSE={start_mse:.4f}, {sa_time:.0f}s):")

        rng = random.Random(hash(name) % 2**31)
        best_order, best_mse = ordering_sa(
            order, pieces, last_piece, X, pred, sa_time, rng, label=name
        )
        sa_results[name] = (best_order, best_mse)

    # ============================================================
    # Step 4: Window search on best result
    # ============================================================
    print(f"\n--- Step 4: Window Search K=5 on Best ---", flush=True)

    best_name = min(sa_results, key=lambda k: sa_results[k][1])
    best_order, best_sa_mse = sa_results[best_name]
    print(f"  Best SA result: '{best_name}' with MSE={best_sa_mse:.6f}")

    elapsed = time.time() - global_start
    if TOTAL_TIME_LIMIT - elapsed > 60:
        window_order, window_mse, n_window_impr = window_search(
            best_order, pieces, last_piece, X, pred, K=5
        )
        print(f"  Window K=5: {n_window_impr} improvements, MSE={window_mse:.6f}")
    else:
        window_order = best_order
        window_mse = best_sa_mse
        print("  Skipped (not enough time)")

    # Also try K=4 window search for polishing
    if TOTAL_TIME_LIMIT - (time.time() - global_start) > 30:
        window_order, window_mse, n_w4 = window_search(
            window_order, pieces, last_piece, X, pred, K=4
        )
        print(f"  Window K=4: {n_w4} more improvements, MSE={window_mse:.6f}")

    # ============================================================
    # Step 5: Final validation on full data
    # ============================================================
    print(f"\n--- Step 5: Final Validation ---", flush=True)

    full_mse = fast_mse(X_full, window_order, pieces, last_piece, pred_full)
    perm = []
    for inp_idx, out_idx in window_order:
        perm.extend([inp_idx, out_idx])
    perm.append(last_piece)

    print(f"  Sub MSE: {window_mse:.6f}")
    print(f"  Full MSE: {full_mse:.6f}")

    # Verify validity
    vals = sorted(perm)
    assert vals == list(range(97)), f"Invalid permutation! {len(set(perm))} unique"
    assert perm[-1] == 85
    print(f"  Solution verified: 97 unique values, piece 85 last")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print(f"FINAL RESULTS")
    print(f"{'='*60}")
    print(f"Cosine pairings: verified {stats['greedy_matches']}/48")
    print(f"\nSA results per starting point:")
    for name, (_, mse) in sorted(sa_results.items(), key=lambda x: x[1]):
        full_mse_check = fast_mse(X_full, sa_results[name][0], pieces, last_piece, pred_full)
        print(f"  {name:>15s}: sub={mse:.6f}, full={full_mse_check:.6f}")
    print(f"\nAfter window search: full MSE = {full_mse:.6f}")
    print(f"permutation: {','.join(map(str, perm))}")
    print(f"\nTotal time: {time.time() - global_start:.1f}s")


if __name__ == "__main__":
    main()

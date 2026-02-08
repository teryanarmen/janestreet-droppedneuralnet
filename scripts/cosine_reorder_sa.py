"""Quick SA ordering with cosine pairings, starting from current best ordering.

Strategy: Take current best solution's block ordering but replace all pairings
with the 48/48 cosine-matched pairs. This preserves ordering structure while
fixing 43 wrong pairings. Then run ordering-only SA to refine.

NEVER writes to best_solution.txt.
Usage: python3 scripts/cosine_reorder_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import os
import csv
import time
import random
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")

SA_TIME = 300  # 5 minutes SA
N_SUB = 2000   # subsample for speed


def log(msg):
    print(msg, flush=True)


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
    n = len(inp_ids)
    cos_matrix = np.zeros((n, n))
    for ii, inp_id in enumerate(inp_ids):
        w_inp = pieces[inp_id]['weight'].numpy()
        for oi, out_id in enumerate(out_ids):
            w_out = pieces[out_id]['weight'].numpy()
            cos = np.dot(w_inp.T.flatten(), w_out.flatten()) / (
                norm(w_inp.T.flatten()) * norm(w_out.flatten()) + 1e-12)
            cos_matrix[ii, oi] = cos
    row_ind, col_ind = linear_sum_assignment(cos_matrix)
    pairs = {inp_ids[r]: out_ids[c] for r, c in zip(row_ind, col_ind)}
    cosines = {inp_ids[r]: cos_matrix[r, c] for r, c in zip(row_ind, col_ind)}
    return pairs, cosines


def load_best_ordering():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                perm = list(map(int, line.strip().split(': ')[1].split(',')))
                break
    # Extract block ordering (just the inp piece at each position)
    ordering = []
    for k in range(0, len(perm) - 1, 2):
        ordering.append(perm[k])  # inp piece index
    return ordering


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def ordering_sa(blocks, pieces, last_piece, X, pred, max_time=SA_TIME, seed=42):
    rng = random.Random(seed)
    n = len(blocks)
    current = list(blocks)
    current_mse = fast_mse(X, current, pieces, last_piece, pred)
    best = list(current)
    best_mse = current_mse

    # Temperature calibration
    deltas = []
    for _ in range(200):
        cand = list(current)
        r = rng.random()
        if r < 0.5:
            i, j = rng.sample(range(n), 2)
            cand[i], cand[j] = cand[j], cand[i]
        elif r < 0.85:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)
        else:
            i, j = sorted(rng.sample(range(n), 2))
            cand[i:j+1] = reversed(cand[i:j+1])
        cand_mse = fast_mse(X, cand, pieces, last_piece, pred)
        deltas.append(abs(cand_mse - current_mse))

    median_delta = sorted(deltas)[len(deltas) // 2]
    t_start = median_delta / math.log(3)
    t_end = t_start * 0.0001
    log(f"  T_start={t_start:.6f}, T_end={t_end:.8f}, median_delta={median_delta:.6f}")

    start_time = time.time()
    iters = 0
    improvements = 0
    last_log = start_time

    while True:
        elapsed = time.time() - start_time
        if elapsed > max_time:
            break

        frac = min(elapsed / max_time, 1.0)
        T = t_start * (t_end / t_start) ** frac

        cand = list(current)
        r = rng.random()

        if r < 0.5:
            i, j = rng.sample(range(n), 2)
            cand[i], cand[j] = cand[j], cand[i]
        elif r < 0.85:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)
        else:
            i, j = sorted(rng.sample(range(n), 2))
            cand[i:j+1] = reversed(cand[i:j+1])

        cand_mse = fast_mse(X, cand, pieces, last_piece, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
            current = cand
            current_mse = cand_mse

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1

        iters += 1

        now = time.time()
        if now - last_log > 15:
            log(f"  [{elapsed:.0f}s] iters={iters}, best={best_mse:.6f}, "
                f"current={current_mse:.6f}, T={T:.6f}")
            last_log = now

    return best, best_mse, iters, improvements


@torch.no_grad()
def main():
    log("=== Cosine Reorder SA ===\n")
    t0 = time.time()

    pieces, inp_ids, out_ids, last_piece = load_pieces()
    X_full, pred_full = load_data()

    # Subsample
    rng_np = np.random.default_rng(42)
    idx = rng_np.choice(len(X_full), N_SUB, replace=False)
    X_sub = X_full[idx]
    pred_sub = pred_full[idx]

    # Step 1: Cosine pairings
    log("--- Step 1: Cosine pairings ---")
    pair_map, cosines = compute_cosine_pairings(pieces, inp_ids, out_ids)
    log(f"  48 pairs computed, cosines range [{min(cosines.values()):.4f}, {max(cosines.values()):.4f}]")

    # Step 2: Map current best ordering to new pairings
    log("\n--- Step 2: Build starting orderings ---")
    current_ordering = load_best_ordering()
    log(f"  Current best has {len(current_ordering)} blocks")

    # Create blocks with cosine pairings in current best's ordering
    cosine_blocks_current_order = [(inp, pair_map[inp]) for inp in current_ordering]
    mse_current = fast_mse(X_full, cosine_blocks_current_order, pieces, last_piece, pred_full)
    log(f"  Cosine pairings + current ordering: MSE={mse_current:.6f}")

    # Also try a completely random ordering for comparison
    random_blocks = list(cosine_blocks_current_order)
    random.Random(42).shuffle(random_blocks)
    mse_random = fast_mse(X_full, random_blocks, pieces, last_piece, pred_full)
    log(f"  Cosine pairings + random ordering: MSE={mse_random:.6f}")

    # Step 3: Multiple SA starts
    log("\n--- Step 3: Multi-start SA (5 min each) ---")
    results = []

    # Start 1: Current best ordering with cosine pairings
    log(f"\nStart 1: Current ordering (MSE={mse_current:.4f})")
    best1, mse1, iters1, imp1 = ordering_sa(
        cosine_blocks_current_order, pieces, last_piece, X_sub, pred_sub,
        max_time=SA_TIME, seed=1)
    full_mse1 = fast_mse(X_full, best1, pieces, last_piece, pred_full)
    log(f"  Result: {iters1} iters, {imp1} improvements, sub={mse1:.6f}, full={full_mse1:.6f}")
    results.append(("current_order", full_mse1, best1))

    # Start 2: Random ordering
    log(f"\nStart 2: Random ordering (MSE={mse_random:.4f})")
    best2, mse2, iters2, imp2 = ordering_sa(
        random_blocks, pieces, last_piece, X_sub, pred_sub,
        max_time=SA_TIME, seed=2)
    full_mse2 = fast_mse(X_full, best2, pieces, last_piece, pred_full)
    log(f"  Result: {iters2} iters, {imp2} improvements, sub={mse2:.6f}, full={full_mse2:.6f}")
    results.append(("random", full_mse2, best2))

    # Start 3: Another random
    random_blocks2 = list(cosine_blocks_current_order)
    random.Random(999).shuffle(random_blocks2)
    mse_r2 = fast_mse(X_sub, random_blocks2, pieces, last_piece, pred_sub)
    log(f"\nStart 3: Random ordering 2 (MSE~{mse_r2:.4f})")
    best3, mse3, iters3, imp3 = ordering_sa(
        random_blocks2, pieces, last_piece, X_sub, pred_sub,
        max_time=SA_TIME, seed=3)
    full_mse3 = fast_mse(X_full, best3, pieces, last_piece, pred_full)
    log(f"  Result: {iters3} iters, {imp3} improvements, sub={mse3:.6f}, full={full_mse3:.6f}")
    results.append(("random2", full_mse3, best3))

    # Final results
    results.sort(key=lambda x: x[1])
    log(f"\n{'='*60}")
    log("RESULTS SUMMARY")
    for name, mse, _ in results:
        log(f"  {name:>15s}: MSE={mse:.6f}")

    best_name, best_mse, best_blocks = results[0]
    log(f"\nBest: {best_name}, MSE={best_mse:.6f}")

    perm = []
    for inp_idx, out_idx in best_blocks:
        perm.extend([inp_idx, out_idx])
    perm.append(last_piece)

    assert sorted(perm) == list(range(97))
    assert perm[-1] == 85
    log("Verified: 97 unique values 0-96, piece 85 last.")
    log(f"\nmse: {best_mse}")
    log(f"method: cosine_reorder_sa")
    log(f"permutation: {','.join(map(str, perm))}")
    log(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

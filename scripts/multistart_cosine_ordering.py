"""Multi-start ordering SA with transpose-cosine pairings.

1. Verify cosine pairings (48/48 uncontested at 5-9 sigma)
2. Multi-start SA: 10 random starts, 2 min each, subsampled data
3. Refine best on full 10K data
4. Print results

NEVER writes to best_solution.txt.
Usage: PYTHONUNBUFFERED=1 python3 scripts/multistart_cosine_ordering.py
"""
import sys
import os

# Force unbuffered output
sys.stdout = os.fdopen(sys.stdout.fileno(), 'w', buffering=1)

import torch
import torch.nn.functional as F
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import csv
import time
import random
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")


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
    pairs = [(inp_ids[r], out_ids[c]) for r, c in zip(row_ind, col_ind)]
    cosines = [cos_matrix[r, c] for r, c in zip(row_ind, col_ind)]

    greedy_matches = sum(1 for r, c in zip(row_ind, col_ind) if np.argmin(cos_matrix[r]) == c)
    bg_mean = np.mean(cos_matrix.flatten())
    bg_std = np.std(cos_matrix.flatten())

    print(f"Cosine pairing: {greedy_matches}/48 uncontested")
    print(f"  Background: mean={bg_mean:.4f}, std={bg_std:.4f}")
    print(f"  Matched: mean={np.mean(cosines):.4f}, range=[{min(cosines):.4f}, {max(cosines):.4f}]")
    print(f"  Sigma: [{(min(cosines)-bg_mean)/bg_std:.1f}, {(max(cosines)-bg_mean)/bg_std:.1f}]")
    return pairs, cosines


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def ordering_sa(blocks, pieces, last_piece, X, pred, max_time=120, seed=42,
                label="", verbose=True):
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

    median_delta = sorted(deltas)[len(deltas)//2]
    t_start = median_delta / math.log(3)
    t_end = t_start * 0.0001

    if verbose:
        print(f"  [{label}] start MSE={current_mse:.4f}, T={t_start:.5f}->{t_end:.7f}")

    start_time = time.time()
    iters = 0
    improvements = 0
    last_print = start_time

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
                if verbose:
                    print(f"  [{label}] iter {iters}: MSE={best_mse:.6f} (T={T:.5f})")

        iters += 1

        now = time.time()
        if verbose and now - last_print > 30:
            print(f"  [{label}] status: iter={iters}, best={best_mse:.6f}, T={T:.6f}")
            last_print = now

    elapsed = time.time() - start_time
    if verbose:
        print(f"  [{label}] done: {iters} iters, {improvements} imps, MSE={best_mse:.6f} ({elapsed:.0f}s)")
    return best, best_mse, iters, improvements


def main():
    print("=== Multi-Start Ordering SA with Cosine Pairings ===")
    t0 = time.time()

    pieces, inp_ids, out_ids, last_piece = load_pieces()
    X_full, pred_full = load_data()
    print(f"Loaded {len(X_full)} samples, last_piece={last_piece}")

    # Subsample
    N_SUB = 2000
    rng_np = np.random.default_rng(42)
    idx = rng_np.choice(len(X_full), N_SUB, replace=False)
    X = X_full[idx]
    pred = pred_full[idx]

    # Step 1: Cosine pairings
    print("\n--- Step 1: Cosine pairings ---")
    pairs, cosines = compute_cosine_pairings(pieces, inp_ids, out_ids)

    # Quick random ordering check
    test_blocks = list(pairs)
    random.Random(0).shuffle(test_blocks)
    print(f"Random ordering MSE (full): {fast_mse(X_full, test_blocks, pieces, last_piece, pred_full):.4f}")

    # Step 2: Multi-start SA (2 min each, subsampled)
    print(f"\n--- Step 2: Multi-start SA ({N_SUB} samples, 2 min each) ---")
    N_STARTS = 12
    SA_TIME = 120
    all_results = []

    for s in range(N_STARTS):
        seed = s * 1337 + 42
        rand_blocks = list(pairs)
        random.Random(seed).shuffle(rand_blocks)
        print(f"\nStart {s+1}/{N_STARTS} (seed={seed}):")

        best_blocks, best_mse, iters, imps = ordering_sa(
            rand_blocks, pieces, last_piece, X, pred,
            max_time=SA_TIME, seed=seed, label=f"S{s+1}"
        )

        full_mse = fast_mse(X_full, best_blocks, pieces, last_piece, pred_full)
        print(f"  Full MSE: {full_mse:.6f}")
        all_results.append((full_mse, best_mse, best_blocks, seed))

    # Summary
    print(f"\n{'='*60}")
    print("MULTI-START RESULTS")
    print(f"{'='*60}")
    all_results.sort(key=lambda x: x[0])
    for i, (fmse, smse, _, seed) in enumerate(all_results):
        print(f"  #{i+1}: seed={seed:>6d}, full_MSE={fmse:.6f} (sub={smse:.6f})")

    best_full_mse, _, best_blocks, best_seed = all_results[0]
    print(f"\nBest: seed={best_seed}, MSE={best_full_mse:.6f}")

    # Step 3: Refine best on full data (5 min)
    print(f"\n--- Step 3: Refinement on full 10K data (5 min) ---")
    refined, refined_mse, ri, rp = ordering_sa(
        best_blocks, pieces, last_piece, X_full, pred_full,
        max_time=300, seed=99999, label="REFINE"
    )
    refined_full = fast_mse(X_full, refined, pieces, last_piece, pred_full)
    print(f"Refined MSE: {refined_full:.6f}")

    if refined_full < best_full_mse:
        best_blocks = refined
        best_full_mse = refined_full

    # Output
    perm = []
    for inp_idx, out_idx in best_blocks:
        perm.extend([inp_idx, out_idx])
    perm.append(last_piece)

    assert sorted(perm) == list(range(97))
    assert perm[-1] == 85

    print(f"\n{'='*60}")
    print(f"FINAL MSE: {best_full_mse:.6f}")
    print(f"permutation: {','.join(map(str, perm))}")
    print(f"Verified: 97 unique values 0-96, piece 85 last.")
    print(f"Total time: {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()

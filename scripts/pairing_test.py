"""Pairing correctness test.

DEFINITIVE TEST: Are the current pairings correct?
If yes, ordering-only SA from random starts should reach MSE << 0.38.
If no, ordering SA will plateau at MSE >= current.

Also tests: exhaustive 3-way out-rotations (pairing rotations, NOT ordering rotations).

Once paired correctly, ordering-only SA should converge to MSE near 0.

NEVER writes to best_solution.txt.

Usage: python3 scripts/pairing_test.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
import random
import math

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


def load_best_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                perm = list(map(int, line.strip().split(': ')[1].split(',')))
                blocks = [(perm[2*i], perm[2*i+1]) for i in range(48)]
                return perm, blocks
    raise ValueError("No permutation found")


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def ordering_sa(blocks, pieces, last_piece, X, pred, max_time=120, rng=None,
                label="", verbose=True):
    """Ordering-only SA: only block swaps and relocations. No pairing changes."""
    if rng is None:
        rng = random.Random(42)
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
    t_start = median_delta / math.log(5)  # ~80% acceptance
    t_end = t_start * 0.001

    if verbose:
        print(f"  [{label}] Start MSE={current_mse:.4f}, T: {t_start:.5f} -> {t_end:.7f}")

    start_time = time.time()
    iters = 0
    improvements = 0

    while time.time() - start_time < max_time:
        progress = min((time.time() - start_time) / max_time, 1.0)
        T = t_start * (t_end / t_start) ** progress

        cand = list(current)
        if rng.random() < 0.5:
            # Block swap
            i, j = rng.sample(range(n), 2)
            cand[i], cand[j] = cand[j], cand[i]
        else:
            # Relocation
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)

        cand_mse = fast_mse(X, cand, pieces, last_piece, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current = cand
            current_mse = cand_mse

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1

        iters += 1

    elapsed = time.time() - start_time
    if verbose:
        print(f"  [{label}] Done: {iters} iters, {improvements} improvements, "
              f"MSE={best_mse:.4f} ({elapsed:.1f}s)")

    return best, best_mse, iters


def main():
    print("=== Pairing Correctness Test ===\n", flush=True)
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()

    N = 3000
    rng_np = np.random.default_rng(42)
    idx = rng_np.choice(len(X_full), N, replace=False)
    X = X_full[idx]
    pred = pred_full[idx]

    perm, blocks = load_best_solution()
    base_mse = fast_mse(X, blocks, pieces, last_piece, pred)
    base_mse_full = fast_mse(X_full, blocks, pieces, last_piece, pred_full)
    print(f"Current: MSE_sub={base_mse:.4f}, MSE_full={base_mse_full:.6f}\n")

    # ============================================================
    # Test 1: Exhaustive 3-way out-rotations
    # ============================================================
    print("--- Test 1: Exhaustive 3-way out-rotations ---", flush=True)
    print("Testing all C(48,3) × 2 = 34592 rotations...", flush=True)

    t1 = time.time()
    n_tested = 0
    n_improving = 0
    best_improvement = 0
    best_rotation = None

    for i in range(48):
        for j in range(i + 1, 48):
            for k in range(j + 1, 48):
                inp_i, out_i = blocks[i]
                inp_j, out_j = blocks[j]
                inp_k, out_k = blocks[k]

                # Rotation 1: i→j, j→k, k→i (out pieces rotate forward)
                cand1 = list(blocks)
                cand1[i] = (inp_i, out_k)
                cand1[j] = (inp_j, out_i)
                cand1[k] = (inp_k, out_j)
                mse1 = fast_mse(X, cand1, pieces, last_piece, pred)

                # Rotation 2: i→k, k→j, j→i (out pieces rotate backward)
                cand2 = list(blocks)
                cand2[i] = (inp_i, out_j)
                cand2[j] = (inp_j, out_k)
                cand2[k] = (inp_k, out_i)
                mse2 = fast_mse(X, cand2, pieces, last_piece, pred)

                n_tested += 2

                for mse_val, label in [(mse1, "fwd"), (mse2, "bwd")]:
                    if mse_val < base_mse - 1e-8:
                        n_improving += 1
                        improvement = base_mse - mse_val
                        if improvement > best_improvement:
                            best_improvement = improvement
                            best_rotation = (i, j, k, label, mse_val)
                        print(f"  IMPROVEMENT: ({i},{j},{k}) {label}: "
                              f"MSE {base_mse:.6f} → {mse_val:.6f} "
                              f"(Δ={improvement:.6f})")

        if (i + 1) % 12 == 0:
            elapsed = time.time() - t1
            print(f"  Progress: {n_tested}/{34592} ({elapsed:.1f}s)", flush=True)

    elapsed = time.time() - t1
    print(f"\n3-way out-rotations: {n_tested} tested, {n_improving} improving, {elapsed:.1f}s")
    if best_rotation:
        print(f"Best rotation: positions {best_rotation[:3]} {best_rotation[3]}, "
              f"MSE={best_rotation[4]:.6f}")
    else:
        print("No improving 3-way out-rotations found → pairings are 3-opt stable")

    # Also test 3-way inp-rotations
    print("\n--- Test 1b: Exhaustive 3-way inp-rotations ---", flush=True)
    t1b = time.time()
    n_tested_inp = 0
    n_improving_inp = 0

    for i in range(48):
        for j in range(i + 1, 48):
            for k in range(j + 1, 48):
                inp_i, out_i = blocks[i]
                inp_j, out_j = blocks[j]
                inp_k, out_k = blocks[k]

                cand1 = list(blocks)
                cand1[i] = (inp_k, out_i)
                cand1[j] = (inp_i, out_j)
                cand1[k] = (inp_j, out_k)
                mse1 = fast_mse(X, cand1, pieces, last_piece, pred)

                cand2 = list(blocks)
                cand2[i] = (inp_j, out_i)
                cand2[j] = (inp_k, out_j)
                cand2[k] = (inp_i, out_k)
                mse2 = fast_mse(X, cand2, pieces, last_piece, pred)

                n_tested_inp += 2

                for mse_val, label in [(mse1, "fwd"), (mse2, "bwd")]:
                    if mse_val < base_mse - 1e-8:
                        n_improving_inp += 1
                        improvement = base_mse - mse_val
                        print(f"  IMPROVEMENT: ({i},{j},{k}) {label}: "
                              f"MSE {base_mse:.6f} → {mse_val:.6f}")

        if (i + 1) % 12 == 0:
            elapsed = time.time() - t1b
            print(f"  Progress: {n_tested_inp}/{34592} ({elapsed:.1f}s)", flush=True)

    elapsed = time.time() - t1b
    print(f"\n3-way inp-rotations: {n_tested_inp} tested, {n_improving_inp} improving, {elapsed:.1f}s")

    # ============================================================
    # Test 2: Ordering-only SA from random starts (current pairings)
    # ============================================================
    print("\n--- Test 2: Ordering-only SA from random starts ---", flush=True)
    print("Keeping current pairings, random ordering. 2 min per run.\n", flush=True)

    n_starts = 5
    results = []

    for s in range(n_starts):
        rng = random.Random(s * 1000 + 42)
        # Random ordering of current blocks
        rand_blocks = list(blocks)
        rng.shuffle(rand_blocks)
        rand_mse = fast_mse(X, rand_blocks, pieces, last_piece, pred)
        print(f"Start {s+1}: random ordering MSE = {rand_mse:.4f}")

        best_blocks, best_mse, iters = ordering_sa(
            rand_blocks, pieces, last_piece, X, pred,
            max_time=120, rng=rng, label=f"S{s+1}"
        )

        # Verify on full data
        full_mse = fast_mse(X_full, best_blocks, pieces, last_piece, pred_full)
        print(f"  Full MSE: {full_mse:.6f}")
        results.append((full_mse, best_mse, best_blocks))
        print()

    # Also from current ordering
    print("SA from current ordering (ordering-only):")
    rng = random.Random(99999)
    best_curr, mse_curr, _ = ordering_sa(
        list(blocks), pieces, last_piece, X, pred,
        max_time=120, rng=rng, label="CURR"
    )
    full_mse_curr = fast_mse(X_full, best_curr, pieces, last_piece, pred_full)
    print(f"  Full MSE: {full_mse_curr:.6f}\n")

    # ============================================================
    # Summary
    # ============================================================
    print(f"{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Current best: MSE_full = {base_mse_full:.6f}\n")

    print("3-way out-rotations: " +
          (f"{n_improving} improving" if n_improving > 0 else "0 (pairings are 3-opt stable)"))
    print("3-way inp-rotations: " +
          (f"{n_improving_inp} improving" if n_improving_inp > 0 else "0 (pairings are 3-opt stable)"))

    print(f"\nOrdering-only SA (current pairings):")
    results.sort(key=lambda x: x[0])
    for i, (full_mse, sub_mse, _) in enumerate(results):
        print(f"  Random start {i+1}: MSE_full={full_mse:.6f}")
    print(f"  From current:     MSE_full={full_mse_curr:.6f}")

    best_result = min(results, key=lambda x: x[0])
    print(f"\nBest ordering-only result: MSE = {best_result[0]:.6f}")

    if best_result[0] < 0.1:
        print(f"\n*** PAIRINGS LIKELY CORRECT! Ordering SA reached MSE < 0.1 ***")
    elif best_result[0] < base_mse_full:
        print(f"\n*** IMPROVEMENT! Ordering SA found better ordering: {base_mse_full:.6f} → {best_result[0]:.6f} ***")
        final_perm = []
        for inp_idx, out_idx in best_result[2]:
            final_perm.extend([inp_idx, out_idx])
        final_perm.append(last_piece)
        print(f"permutation: {','.join(map(str, final_perm))}")
    else:
        print(f"\n*** PAIRINGS LIKELY WRONG (or SA too weak). "
              f"Ordering-only SA couldn't beat current MSE. ***")

    # Agreement: how many blocks ended up at the same position?
    print(f"\n--- Ordering agreement (best random start vs current) ---")
    best_blocks_result = best_result[2]
    n_same_pos = sum(1 for a, b in zip(best_blocks_result, blocks) if a == b)
    print(f"Blocks at same position: {n_same_pos}/48")

    # How many pairings survived SA?
    orig_pairs = set(blocks)
    result_pairs = set(best_blocks_result)
    n_same_pairs = len(orig_pairs & result_pairs)
    print(f"Same (inp,out) pairs: {n_same_pairs}/48")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

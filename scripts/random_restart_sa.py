"""Random Restart Simulated Annealing.

All previous SA started from oracle greedy (MSE=1.986) or perturbations.
This tests whether truly random starting points reach the same ~0.4 plateau
or find different/better basins.

Uses subsample for speed, verifies on full data.
Includes pairing mutations (not just ordering swaps).

Usage: python3 scripts/random_restart_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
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
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


@torch.no_grad()
def fast_mse(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def random_pairs(inp_pieces, out_pieces):
    """Generate a random pairing + random ordering."""
    inp = list(inp_pieces)
    out = list(out_pieces)
    random.shuffle(inp)
    random.shuffle(out)
    return list(zip(inp, out))


def mutate(pairs, inp_pieces_set, out_pieces_set):
    """Random mutation: block swap, inp swap, out swap, relocation, or reversal."""
    n = len(pairs)
    pairs = list(pairs)
    r = random.random()

    if r < 0.35:
        # Block swap (ordering)
        i, j = random.sample(range(n), 2)
        pairs[i], pairs[j] = pairs[j], pairs[i]
    elif r < 0.50:
        # Inp swap (pairing)
        i, j = random.sample(range(n), 2)
        a_inp, a_out = pairs[i]
        b_inp, b_out = pairs[j]
        pairs[i] = (b_inp, a_out)
        pairs[j] = (a_inp, b_out)
    elif r < 0.65:
        # Out swap (pairing)
        i, j = random.sample(range(n), 2)
        a_inp, a_out = pairs[i]
        b_inp, b_out = pairs[j]
        pairs[i] = (a_inp, b_out)
        pairs[j] = (b_inp, a_out)
    elif r < 0.85:
        # Relocation (move block from pos i to pos j)
        i = random.randrange(n)
        j = random.randrange(n)
        if i != j:
            block = pairs.pop(i)
            pairs.insert(j, block)
    else:
        # Reversal (reverse a subsequence)
        i, j = sorted(random.sample(range(n), 2))
        if j - i > 1 and j - i < 10:
            pairs[i:j+1] = pairs[i:j+1][::-1]

    return pairs


@torch.no_grad()
def sa_run(X, pred, pieces, last_sd, inp_pieces, out_pieces, start_pairs,
           max_iters=100000, label=""):
    """Run SA from a given starting point."""
    inp_set = set(inp_pieces)
    out_set = set(out_pieces)

    current_pairs = list(start_pairs)
    current_mse = fast_mse(X, current_pairs, pieces, last_sd, pred)
    best_pairs = list(current_pairs)
    best_mse = current_mse

    # Temperature calibration: run 200 random mutations, measure delta distribution
    deltas = []
    for _ in range(200):
        new_pairs = mutate(current_pairs, inp_set, out_set)
        new_mse = fast_mse(X, new_pairs, pieces, last_sd, pred)
        deltas.append(abs(new_mse - current_mse))
    median_delta = sorted(deltas)[len(deltas) // 2]

    # Temperature: start accepting ~80% of moves
    t_start = median_delta / math.log(5)  # accept ratio ~80%
    t_end = t_start * 0.001

    print(f"  [{label}] Start MSE={current_mse:.4f}, median_delta={median_delta:.4f}, "
          f"T: {t_start:.4f} -> {t_end:.6f}")

    improvements = 0
    accepts = 0
    stale = 0

    for it in range(max_iters):
        # Temperature schedule: exponential decay
        progress = it / max_iters
        temp = t_start * (t_end / t_start) ** progress

        new_pairs = mutate(current_pairs, inp_set, out_set)
        new_mse = fast_mse(X, new_pairs, pieces, last_sd, pred)
        delta = new_mse - current_mse

        if delta < 0 or (temp > 0 and random.random() < math.exp(-delta / temp)):
            current_pairs = new_pairs
            current_mse = new_mse
            accepts += 1

            if current_mse < best_mse:
                best_pairs = list(current_pairs)
                best_mse = current_mse
                improvements += 1
                stale = 0

        stale += 1

        if (it + 1) % 10000 == 0:
            accept_rate = accepts / (it + 1)
            print(f"    iter {it+1:6d}: best={best_mse:.4f} current={current_mse:.4f} "
                  f"accept={accept_rate:.1%} T={temp:.6f} impr={improvements}")

    return best_pairs, best_mse


def parse_current_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                pairs = [(perm[2*i], perm[2*i+1]) for i in range(48)]
                return pairs
    raise ValueError("No permutation found")


@torch.no_grad()
def main():
    print("=== Random Restart Simulated Annealing ===\n")
    t_total = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_all, pred_all = load_data()
    last_sd = pieces[last_piece]

    # Subsample for SA
    N_SUB = 2000
    rng = np.random.default_rng(42)
    sub_idx = rng.choice(len(X_all), N_SUB, replace=False)
    X = X_all[sub_idx]
    pred = pred_all[sub_idx]

    # Current best for reference
    current_pairs = parse_current_solution()
    current_mse_sub = fast_mse(X, current_pairs, pieces, last_sd, pred)
    current_mse_full = fast_mse(X_all, current_pairs, pieces, last_sd, pred_all)
    print(f"Current best: MSE_sub={current_mse_sub:.4f}, MSE_full={current_mse_full:.4f}")

    # Random starts
    N_STARTS = 5
    ITERS_PER_START = 100000
    results = []

    for start_i in range(N_STARTS):
        print(f"\n--- Random Start {start_i + 1}/{N_STARTS} ---")
        random.seed(start_i * 1000 + 42)

        # Generate random starting point
        start_pairs = random_pairs(inp_pieces, out_pieces)
        start_mse = fast_mse(X, start_pairs, pieces, last_sd, pred)
        print(f"  Random start MSE: {start_mse:.4f}")

        t0 = time.time()
        best_pairs, best_mse = sa_run(
            X, pred, pieces, last_sd, inp_pieces, out_pieces,
            start_pairs, max_iters=ITERS_PER_START,
            label=f"R{start_i+1}"
        )
        elapsed = time.time() - t0

        # Verify on full data
        full_mse = fast_mse(X_all, best_pairs, pieces, last_sd, pred_all)
        print(f"  Final: MSE_sub={best_mse:.4f}, MSE_full={full_mse:.4f}, time={elapsed:.0f}s")

        results.append((full_mse, best_mse, best_pairs))

    # Also run from current best for comparison
    print(f"\n--- SA from Current Best ---")
    random.seed(99999)
    t0 = time.time()
    best_pairs_curr, best_mse_curr = sa_run(
        X, pred, pieces, last_sd, inp_pieces, out_pieces,
        current_pairs, max_iters=ITERS_PER_START,
        label="CURR"
    )
    elapsed = time.time() - t0
    full_mse_curr = fast_mse(X_all, best_pairs_curr, pieces, last_sd, pred_all)
    print(f"  Final: MSE_sub={best_mse_curr:.4f}, MSE_full={full_mse_curr:.4f}, time={elapsed:.0f}s")

    # ============================================================
    # Summary
    # ============================================================
    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    print(f"Current best MSE (full): {current_mse_full:.6f}\n")

    results.sort(key=lambda x: x[0])
    for i, (full_mse, sub_mse, _) in enumerate(results):
        print(f"  Random start {i+1}: MSE_full={full_mse:.6f} (sub={sub_mse:.4f})")
    print(f"  From current:    MSE_full={full_mse_curr:.6f} (sub={best_mse_curr:.4f})")

    # Report the overall best
    overall_best = min(results, key=lambda x: x[0])
    if overall_best[0] < current_mse_full:
        print(f"\n*** NEW BEST: MSE={overall_best[0]:.6f} ***")
        perm = []
        for inp_i, out_i in overall_best[2]:
            perm.extend([inp_i, out_i])
        perm.append(last_piece)
        print(f"Permutation: {','.join(map(str, perm))}")
    else:
        print(f"\nNo improvement over current best.")

    # Compare pairings across solutions
    print(f"\n--- Pairing Agreement ---")
    for i, (_, _, pairs) in enumerate(results):
        pair_set = set(pairs)
        current_set = set(current_pairs)
        agreement = len(pair_set & current_set)
        print(f"  Random start {i+1}: {agreement}/48 pairings agree with current")

    print(f"\nTotal time: {time.time() - t_total:.0f}s")


if __name__ == "__main__":
    main()

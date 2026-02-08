"""Fast Multi-Start Simulated Annealing solver.

Key improvements over sa_solver.py:
1. Uses data subsampling (1000/10000 rows) for ~10x faster MSE evaluation
2. Runs 20K iterations per start
3. Multiple starting points (perturbations of current best)
4. Reheating: if stuck for too long, reheat temperature
5. Validates on full data periodically for accurate tracking

Usage: python3 scripts/fast_multistart_sa.py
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


def forward_chain(X, pairs, pieces, last_sd):
    x = X
    for inp_idx, out_idx in pairs:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    return F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)


def fast_mse(X, pairs, pieces, last_sd, pred):
    output = forward_chain(X, pairs, pieces, last_sd)
    return ((output - pred) ** 2).mean().item()


def pairs_to_permutation(pairs, last_piece):
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return perm


def load_best_mse():
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    return float(line.split(":")[1].strip())
    return float('inf')


def save_if_best(pairs, mse, last_piece, method):
    current_best = load_best_mse()
    if mse < current_best:
        perm = pairs_to_permutation(pairs, last_piece)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"    ** SAVED new best: MSE={mse:.6f} (was {current_best:.6f})")


def load_existing_solution():
    if not os.path.exists(BEST_PATH):
        return None, float('inf')
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    if perm is None:
        return None, float('inf')
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k + 1]))
    return pairs, mse


def perturb_pairs(pairs, n_swaps):
    """Apply n_swaps random mutations to create a new starting point."""
    result = list(pairs)
    for _ in range(n_swaps):
        move = random.random()
        if move < 0.5:
            # Block swap
            i, j = random.sample(range(48), 2)
            result[i], result[j] = result[j], result[i]
        elif move < 0.75:
            # Inp swap
            i, j = random.sample(range(48), 2)
            inp_i, out_i = result[i]
            inp_j, out_j = result[j]
            result[i] = (inp_j, out_i)
            result[j] = (inp_i, out_j)
        else:
            # Out swap
            i, j = random.sample(range(48), 2)
            inp_i, out_i = result[i]
            inp_j, out_j = result[j]
            result[i] = (inp_i, out_j)
            result[j] = (inp_j, out_i)
    return result


@torch.no_grad()
def sa_run(pairs, pieces, last_piece, X_sub, pred_sub, X_full, pred_full,
           n_iters=20000, t_start=0.5, t_end=0.0001, seed=42, run_label=""):
    """Single SA run with subsampled data for speed, periodic full validation."""
    random.seed(seed)
    last_sd = pieces[last_piece]

    current_pairs = list(pairs)
    current_mse = fast_mse(X_sub, current_pairs, pieces, last_sd, pred_sub)
    best_pairs = list(current_pairs)
    best_mse_sub = current_mse

    # Also track full-data MSE for the best
    best_mse_full = fast_mse(X_full, best_pairs, pieces, last_sd, pred_full)

    n_accepted = 0
    moves_since_improve = 0
    window = 200
    recent_accepts = []

    print(f"\n  [{run_label}] SA start: sub_MSE={current_mse:.6f}, full_MSE={best_mse_full:.6f}")

    for it in range(n_iters):
        # Exponential temperature decay with optional reheat
        progress = it / max(n_iters - 1, 1)
        t = t_start * (t_end / t_start) ** progress

        # Reheat if stuck too long
        if moves_since_improve > 1000:
            t = max(t, t_start * 0.1)  # reheat to 10% of initial

        # Pick mutation
        move_type = random.random()
        candidate = list(current_pairs)

        if move_type < 0.35:
            # Block swap
            i, j = random.sample(range(48), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif move_type < 0.55:
            # Inp swap (pairing)
            i, j = random.sample(range(48), 2)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_j, out_i)
            candidate[j] = (inp_i, out_j)
        elif move_type < 0.75:
            # Out swap (pairing)
            i, j = random.sample(range(48), 2)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_i, out_j)
            candidate[j] = (inp_j, out_i)
        elif move_type < 0.90:
            # Reverse subsequence
            i, j = sorted(random.sample(range(48), 2))
            candidate[i:j + 1] = reversed(candidate[i:j + 1])
        else:
            # Move one block to a new position (insert move)
            i = random.randint(0, 47)
            j = random.randint(0, 47)
            if i != j:
                block = candidate.pop(i)
                candidate.insert(j, block)

        cand_mse = fast_mse(X_sub, candidate, pieces, last_sd, pred_sub)
        delta = cand_mse - current_mse

        if delta < 0 or random.random() < math.exp(-delta / max(t, 1e-10)):
            current_pairs = candidate
            current_mse = cand_mse
            n_accepted += 1
            recent_accepts.append(1)

            if current_mse < best_mse_sub:
                best_pairs = list(current_pairs)
                best_mse_sub = current_mse
                moves_since_improve = 0
        else:
            recent_accepts.append(0)
            moves_since_improve += 1

        if len(recent_accepts) > window:
            recent_accepts.pop(0)

        # Periodic logging + full validation
        if (it + 1) % 2000 == 0:
            accept_rate = sum(recent_accepts) / len(recent_accepts) * 100
            full_mse = fast_mse(X_full, best_pairs, pieces, last_sd, pred_full)
            if full_mse < best_mse_full:
                best_mse_full = full_mse
            print(f"    [{run_label}][{it + 1:>6d}] sub={best_mse_sub:.6f}  "
                  f"full={full_mse:.6f}  T={t:.6f}  accept={accept_rate:.1f}%  "
                  f"stale={moves_since_improve}", flush=True)
            save_if_best(best_pairs, full_mse, last_piece, f"fast_sa_{run_label}")

    # Final full validation
    best_mse_full = fast_mse(X_full, best_pairs, pieces, last_sd, pred_full)
    print(f"    [{run_label}] Final: sub={best_mse_sub:.6f}, full={best_mse_full:.6f}")
    save_if_best(best_pairs, best_mse_full, last_piece, f"fast_sa_{run_label}")

    return best_pairs, best_mse_full


if __name__ == "__main__":
    print("=== Fast Multi-Start SA ===\n")
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()

    # Subsample for fast evaluation
    n_sub = 1000
    idx = np.random.RandomState(0).choice(len(X_full), n_sub, replace=False)
    X_sub = X_full[idx]
    pred_sub = pred_full[idx]
    print(f"Using {n_sub}/{len(X_full)} rows for fast SA evaluation")

    # Load current best as starting point
    base_pairs, base_mse = load_existing_solution()
    if base_pairs is None:
        print("No existing solution found. Run oracle_greedy.py first.")
        exit(1)
    print(f"Starting from existing solution: MSE={base_mse:.6f}")

    # Run multiple SA starts
    overall_best_pairs = None
    overall_best_mse = float('inf')

    starts = [
        ("exact", 0, 42),        # Current best, no perturbation
        ("perturb5", 5, 123),    # 5 random swaps from best
        ("perturb10", 10, 456),  # 10 random swaps
        ("perturb20", 20, 789),  # 20 random swaps (more exploration)
        ("perturb50", 50, 1337), # 50 random swaps (heavy perturbation)
    ]

    for label, n_perturb, seed in starts:
        random.seed(seed)
        if n_perturb == 0:
            init_pairs = list(base_pairs)
        else:
            init_pairs = perturb_pairs(base_pairs, n_perturb)

        result_pairs, result_mse = sa_run(
            init_pairs, pieces, last_piece,
            X_sub, pred_sub, X_full, pred_full,
            n_iters=20000, t_start=0.3, t_end=0.00005,
            seed=seed, run_label=label
        )

        if result_mse < overall_best_mse:
            overall_best_mse = result_mse
            overall_best_pairs = list(result_pairs)
            print(f"\n  >> New overall best from [{label}]: MSE={result_mse:.6f}")

    # Final save
    if overall_best_pairs:
        save_if_best(overall_best_pairs, overall_best_mse, last_piece, "fast_multistart_sa")

    elapsed = time.time() - t0
    print(f"\n=== Done in {elapsed:.1f}s ===")
    print(f"Overall best MSE: {overall_best_mse:.6f}")
    perm = pairs_to_permutation(overall_best_pairs, last_piece)
    print(f"Permutation: {','.join(map(str, perm))}")

#!/usr/bin/env python3
"""Greedy Insert + Simulated Annealing solver.

Phase 1: Greedy insert — for each step, try inserting best (pair, position) combo.
          Strictly better than append-only oracle greedy.
Phase 2: SA with block swaps + pairing mutations.
          Move types: swap blocks, swap inp layers, swap out layers.

Usage: python3 scripts/greedy_insert_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
import random
import math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


# ===== DATA LOADING =====

def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location="cpu", weights_only=True)
        pieces[i] = sd
    inp_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (96, 48))
    out_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (48, 96))
    last_id = [i for i, sd in pieces.items() if sd["weight"].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_id


def load_data():
    import csv
    with open(CSV_PATH, "r") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_best_solution():
    if not os.path.exists(BEST_PATH):
        return float("inf"), None
    with open(BEST_PATH, "r") as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]
    return mse, pairs


def save_solution(pairs, last_id, mse, method):
    # Read current best to avoid overwriting a better solution from another process
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, "r") as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
                    if mse >= current_best:
                        return
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_id)
    with open(BEST_PATH, "w") as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, perm))}\n")
    print(f"  ** Saved: MSE={mse:.6f} ({method})")


# ===== FORWARD PASS =====

def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]["weight"], pieces[inp_idx]["bias"])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]["weight"], pieces[out_idx]["bias"])
    return x + h


def full_mse(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


# ===== PHASE 1: GREEDY INSERT =====

@torch.no_grad()
def greedy_insert(pieces, inp_ids, out_ids, last_sd, X, pred, subsample=2000):
    print("\n=== Phase 1: Greedy Insert ===")
    t0 = time.time()

    if subsample and subsample < len(X):
        idx = torch.randperm(len(X))[:subsample]
        Xs, ps = X[idx], pred[idx]
        print(f"  Subsampled {subsample}/{len(X)} rows")
    else:
        Xs, ps = X, pred

    remaining_inp = set(inp_ids)
    remaining_out = set(out_ids)
    pairs = []

    for step in range(48):
        st = time.time()
        best_mse = float("inf")
        best_pair = None
        best_pos = None

        # Precompute prefix activations for current chain
        prefix = [Xs]
        x = Xs
        for inp_i, out_i in pairs:
            x = block_forward(x, pieces, inp_i, out_i)
            prefix.append(x)

        avail_inp = list(remaining_inp)
        avail_out = list(remaining_out)

        for pos in range(len(pairs) + 1):
            x_at = prefix[pos]

            for inp_i in avail_inp:
                # Compute inp once, share across all out partners
                h = F.relu(F.linear(x_at, pieces[inp_i]["weight"], pieces[inp_i]["bias"]))

                for out_i in avail_out:
                    # Candidate block output
                    x = x_at + F.linear(h, pieces[out_i]["weight"], pieces[out_i]["bias"])

                    # Run suffix (existing blocks after insertion point)
                    for k in range(pos, len(pairs)):
                        x = block_forward(x, pieces, pairs[k][0], pairs[k][1])

                    # Score
                    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
                    mse = ((out - ps) ** 2).mean().item()

                    if mse < best_mse:
                        best_mse = mse
                        best_pair = (inp_i, out_i)
                        best_pos = pos

        pairs.insert(best_pos, best_pair)
        remaining_inp.remove(best_pair[0])
        remaining_out.remove(best_pair[1])

        elapsed = time.time() - st
        n_cand = len(avail_inp) * len(avail_out) * (step + 1)
        print(f"  Step {step:>2d}: ({best_pair[0]:>2d},{best_pair[1]:>2d}) @pos {best_pos:>2d}  "
              f"MSE={best_mse:.4f}  ({n_cand} cands, {elapsed:.1f}s)")

    # Verify on full data
    final_mse = full_mse(X, pairs, pieces, last_sd, pred)
    print(f"  Greedy insert: MSE={final_mse:.6f} (full data, {time.time()-t0:.0f}s total)")
    return pairs, final_mse


# ===== PHASE 2: SIMULATED ANNEALING =====

@torch.no_grad()
def simulated_annealing(init_pairs, pieces, last_sd, X, pred,
                        n_iters=100000, T_start=0.5, T_end=0.0001,
                        seed=42, label="SA"):
    print(f"\n=== Phase 2: {label} ({n_iters} iters) ===")
    t0 = time.time()
    random.seed(seed)

    # Mutable pairs: list of [inp, out]
    pairs = [list(p) for p in init_pairs]

    # Precompute prefix activations (prefix[k] = activation after block k-1)
    prefix = [None] * 49
    prefix[0] = X
    for k in range(48):
        prefix[k + 1] = block_forward(prefix[k], pieces, pairs[k][0], pairs[k][1])

    out = F.linear(prefix[48], last_sd["weight"], last_sd["bias"]).squeeze(-1)
    current_mse = ((out - pred) ** 2).mean().item()
    best_mse = current_mse
    best_pairs = [tuple(p) for p in pairs]

    T = T_start
    T_decay = (T_end / T_start) ** (1.0 / n_iters)
    accepted = 0
    improved = 0
    move_stats = {"swap_block": [0, 0], "swap_inp": [0, 0], "swap_out": [0, 0]}

    print(f"  Start: MSE={current_mse:.6f}, T={T_start}→{T_end}")

    for it in range(n_iters):
        # Pick two distinct positions
        i = random.randint(0, 47)
        j = random.randint(0, 46)
        if j >= i:
            j += 1
        if i > j:
            i, j = j, i

        # Save for rollback
        old_i = tuple(pairs[i])
        old_j = tuple(pairs[j])

        # Choose move
        r = random.random()
        if r < 0.5:
            move = "swap_block"
            pairs[i], pairs[j] = pairs[j], pairs[i]
        elif r < 0.75:
            move = "swap_inp"
            pairs[i][0], pairs[j][0] = pairs[j][0], pairs[i][0]
        else:
            move = "swap_out"
            pairs[i][1], pairs[j][1] = pairs[j][1], pairs[i][1]

        move_stats[move][0] += 1

        # Recompute from position i onward
        x = prefix[i]
        new_suffix = []
        for k in range(i, 48):
            x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
            new_suffix.append(x)

        out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
        new_mse = ((out - pred) ** 2).mean().item()

        delta = new_mse - current_mse
        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-12)):
            # Accept
            current_mse = new_mse
            for k_idx, k in enumerate(range(i, 48)):
                prefix[k + 1] = new_suffix[k_idx]
            accepted += 1
            move_stats[move][1] += 1

            if new_mse < best_mse:
                best_mse = new_mse
                best_pairs = [tuple(p) for p in pairs]
                improved += 1
                if improved <= 50 or improved % 100 == 0:
                    print(f"    new best: {best_mse:.6f} (iter {it}, {move})")
        else:
            # Reject
            pairs[i] = list(old_i)
            pairs[j] = list(old_j)

        T *= T_decay

        if (it + 1) % 10000 == 0:
            rate = accepted / (it + 1) * 100
            elapsed = time.time() - t0
            print(f"  [{it+1:>6d}] best={best_mse:.6f} curr={current_mse:.6f} "
                  f"T={T:.6f} accept={rate:.1f}% improved={improved} ({elapsed:.0f}s)")

    total = time.time() - t0
    print(f"  {label} done: best={best_mse:.6f} ({total:.0f}s)")
    print(f"  Move stats (attempts/accepted):")
    for m, (att, acc) in move_stats.items():
        print(f"    {m}: {att}/{acc} ({acc/max(att,1)*100:.1f}%)")
    return best_pairs, best_mse


# ===== MAIN =====

def main():
    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_id]

    print(f"Pieces: {len(inp_ids)} inp, {len(out_ids)} out, LastLayer={last_id}")
    print(f"Data: {len(X)} rows x {X.shape[1]} features")

    existing_mse, existing_pairs = load_best_solution()
    print(f"Current best: MSE={existing_mse:.6f}")

    # Phase 1: Greedy insert
    gi_pairs, gi_mse = greedy_insert(pieces, inp_ids, out_ids, last_sd, X, pred)

    # Save if better
    if gi_mse < existing_mse:
        save_solution(gi_pairs, last_id, gi_mse, "greedy_insert")
        existing_mse = gi_mse

    # Pick best starting point for SA
    if existing_pairs and existing_mse < gi_mse:
        sa_init, sa_label = existing_pairs, "existing+SA"
        print(f"\n  Using existing solution ({existing_mse:.6f}) as SA start")
    else:
        sa_init, sa_label = gi_pairs, "greedy_insert+SA"
        print(f"\n  Using greedy insert ({gi_mse:.6f}) as SA start")

    # Phase 2: SA from best starting point
    sa_pairs, sa_mse = simulated_annealing(
        sa_init, pieces, last_sd, X, pred,
        n_iters=100000, T_start=0.5, T_end=0.0001, seed=42,
        label=sa_label
    )

    if sa_mse < existing_mse:
        save_solution(sa_pairs, last_id, sa_mse, sa_label)
        existing_mse = sa_mse

    # If we used greedy insert, also try SA from oracle greedy
    if existing_pairs and sa_init != existing_pairs:
        sa2_pairs, sa2_mse = simulated_annealing(
            existing_pairs, pieces, last_sd, X, pred,
            n_iters=100000, T_start=0.5, T_end=0.0001, seed=123,
            label="oracle_greedy+SA"
        )
        if sa2_mse < existing_mse:
            save_solution(sa2_pairs, last_id, sa2_mse, "oracle_greedy+SA")

    print(f"\n=== Final best: MSE={load_best_solution()[0]:.6f} ===")


if __name__ == "__main__":
    main()

"""Fresh SA — fast version with precomputed block outputs.

Precomputes all possible block_forward results for each (inp, out) pair
at each input, then SA just indexes into the precomputed results.

Still too expensive if we precompute for all 2304 pairs at all positions.
Instead: use a smaller sample, fewer iters, and direct computation.

Does NOT write to best_solution.txt. Prints results to stdout.

Usage: python3 scripts/fresh_sa_fast.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import random
import time
import sys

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


def load_current_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))
                break
    pairs = set()
    for k in range(0, len(perm) - 1, 2):
        pairs.add((perm[k], perm[k+1]))
    return perm, pairs


@torch.no_grad()
def compute_mse(X, pred, blocks, pieces, last_piece):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    output = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((output - pred) ** 2).mean().item()


def sa_run(X, pred, pieces, inp_pieces, out_pieces, last_piece,
           init_blocks=None, n_iters=20000, t_start=1.0, t_end=0.0001, seed=42):
    random.seed(seed)
    np.random.seed(seed)

    if init_blocks is None:
        inp_list = list(inp_pieces)
        out_list = list(out_pieces)
        random.shuffle(inp_list)
        random.shuffle(out_list)
        blocks = list(zip(inp_list, out_list))
    else:
        blocks = [tuple(b) for b in init_blocks]

    current_mse = compute_mse(X, pred, blocks, pieces, last_piece)
    best_mse = current_mse
    best_blocks = list(blocks)

    print(f"  Initial MSE: {current_mse:.6f}", flush=True)
    n_improve = 0
    n_accept = 0

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / n_iters)

        r = random.random()
        if r < 0.35:
            # Block swap
            a, b = random.sample(range(48), 2)
            blocks[a], blocks[b] = blocks[b], blocks[a]
            new_mse = compute_mse(X, pred, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a], blocks[b] = blocks[b], blocks[a]

        elif r < 0.55:
            # Swap inp
            a, b = random.sample(range(48), 2)
            old_a, old_b = blocks[a], blocks[b]
            blocks[a] = (old_b[0], old_a[1])
            blocks[b] = (old_a[0], old_b[1])
            new_mse = compute_mse(X, pred, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a] = old_a
                blocks[b] = old_b

        elif r < 0.75:
            # Swap out
            a, b = random.sample(range(48), 2)
            old_a, old_b = blocks[a], blocks[b]
            blocks[a] = (old_a[0], old_b[1])
            blocks[b] = (old_b[0], old_a[1])
            new_mse = compute_mse(X, pred, blocks, pieces, last_piece)
            delta = new_mse - current_mse
            if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                current_mse = new_mse
                n_accept += 1
                if current_mse < best_mse:
                    best_mse = current_mse
                    best_blocks = list(blocks)
                    n_improve += 1
            else:
                blocks[a] = old_a
                blocks[b] = old_b

        else:
            # Relocation
            a = random.randint(0, 47)
            b = random.randint(0, 47)
            if a != b:
                block = blocks.pop(a)
                blocks.insert(b, block)
                new_mse = compute_mse(X, pred, blocks, pieces, last_piece)
                delta = new_mse - current_mse
                if delta < 0 or random.random() < np.exp(-delta / max(t, 1e-10)):
                    current_mse = new_mse
                    n_accept += 1
                    if current_mse < best_mse:
                        best_mse = current_mse
                        best_blocks = list(blocks)
                        n_improve += 1
                else:
                    blocks.pop(b)
                    blocks.insert(a, block)

        if (it + 1) % 2000 == 0:
            rate = n_accept / (it + 1)
            print(f"    iter {it+1}: best={best_mse:.6f}, curr={current_mse:.6f}, "
                  f"t={t:.6f}, acc={rate:.3f}", flush=True)

    return best_blocks, best_mse


@torch.no_grad()
def main():
    print("=== Fresh SA — Fast Version ===\n", flush=True)

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    current_perm, current_pairs = load_current_solution()

    current_blocks = []
    for k in range(0, len(current_perm) - 1, 2):
        current_blocks.append((current_perm[k], current_perm[k+1]))

    # Use 500 samples for speed (each iteration ~50ms instead of ~250ms)
    X_sub = X[:500]
    pred_sub = pred[:500]

    # Run 1: Random start
    print("Run 1: Random start, 20K iters", flush=True)
    t0 = time.time()
    blocks1, mse1 = sa_run(X_sub, pred_sub, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=None, n_iters=20000, t_start=2.0, t_end=0.0001, seed=42)
    t1 = time.time()
    full_mse1 = compute_mse(X, pred, blocks1, pieces, last_piece)
    pairs1 = set(blocks1)
    print(f"  MSE(500)={mse1:.6f}, MSE(full)={full_mse1:.6f}, time={t1-t0:.1f}s", flush=True)
    print(f"  Pairs matching current: {len(pairs1 & current_pairs)}/48", flush=True)

    # Run 2: Different seed
    print("\nRun 2: Random start, seed=123", flush=True)
    t0 = time.time()
    blocks2, mse2 = sa_run(X_sub, pred_sub, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=None, n_iters=20000, t_start=2.0, t_end=0.0001, seed=123)
    t1 = time.time()
    full_mse2 = compute_mse(X, pred, blocks2, pieces, last_piece)
    pairs2 = set(blocks2)
    print(f"  MSE(500)={mse2:.6f}, MSE(full)={full_mse2:.6f}, time={t1-t0:.1f}s", flush=True)
    print(f"  Pairs matching current: {len(pairs2 & current_pairs)}/48", flush=True)

    # Run 3: seed=456
    print("\nRun 3: Random start, seed=456", flush=True)
    t0 = time.time()
    blocks3, mse3 = sa_run(X_sub, pred_sub, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=None, n_iters=20000, t_start=2.0, t_end=0.0001, seed=456)
    t1 = time.time()
    full_mse3 = compute_mse(X, pred, blocks3, pieces, last_piece)
    pairs3 = set(blocks3)
    print(f"  MSE(500)={mse3:.6f}, MSE(full)={full_mse3:.6f}, time={t1-t0:.1f}s", flush=True)
    print(f"  Pairs matching current: {len(pairs3 & current_pairs)}/48", flush=True)

    # Run 4: From current solution (reference)
    print("\nRun 4: Current solution start, 20K iters", flush=True)
    t0 = time.time()
    blocks4, mse4 = sa_run(X_sub, pred_sub, pieces, inp_pieces, out_pieces, last_piece,
                            init_blocks=current_blocks, n_iters=20000,
                            t_start=0.1, t_end=0.0001, seed=42)
    t1 = time.time()
    full_mse4 = compute_mse(X, pred, blocks4, pieces, last_piece)
    pairs4 = set(blocks4)
    print(f"  MSE(500)={mse4:.6f}, MSE(full)={full_mse4:.6f}, time={t1-t0:.1f}s", flush=True)
    print(f"  Pairs matching current: {len(pairs4 & current_pairs)}/48", flush=True)

    # Cross-comparison
    print("\n=== Pairing Cross-Comparison ===", flush=True)
    all_runs = [("Run1", pairs1), ("Run2", pairs2), ("Run3", pairs3),
                ("Run4", pairs4), ("Current", current_pairs)]
    for i, (n1, p1) in enumerate(all_runs):
        for j, (n2, p2) in enumerate(all_runs):
            if i < j:
                print(f"  {n1} vs {n2}: {len(p1 & p2)}/48", flush=True)

    # CONSENSUS: find pairs that appear in 3+ runs
    from collections import Counter
    pair_counts = Counter()
    for pairs in [pairs1, pairs2, pairs3, pairs4]:
        for p in pairs:
            pair_counts[p] += 1

    print("\n=== Consensus Pairs (appear in 3+ of 4 runs) ===", flush=True)
    consensus = [(pair, cnt) for pair, cnt in pair_counts.items() if cnt >= 3]
    consensus.sort(key=lambda x: -x[1])
    n_consensus = len(consensus)
    n_in_current = sum(1 for p, _ in consensus if p in current_pairs)
    print(f"  Found {n_consensus} consensus pairs, {n_in_current} match current solution", flush=True)
    for pair, cnt in consensus:
        marker = "✓" if pair in current_pairs else "✗"
        print(f"  {marker} ({pair[0]:>2d}, {pair[1]:>2d}) appears in {cnt}/4 runs", flush=True)

    # Print best result
    results = [(full_mse1, blocks1, "Run1"), (full_mse2, blocks2, "Run2"),
               (full_mse3, blocks3, "Run3"), (full_mse4, blocks4, "Run4")]
    results.sort()
    print(f"\nBest: {results[0][2]} MSE={results[0][0]:.6f}", flush=True)
    perm = []
    for inp_idx, out_idx in results[0][1]:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    print(f"permutation: {','.join(map(str, perm))}", flush=True)


if __name__ == "__main__":
    main()

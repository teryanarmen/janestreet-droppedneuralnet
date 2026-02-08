"""
Window search K=5 and K=6 on full data.

Previous work: K=4 found improvements (0.440 → 0.396). K=5 has 120 perms/window
(5× richer), K=6 has 720 perms/window. Also tries cross-block weight alignment
as an ordering heuristic.

Prints results only — does NOT write to best_solution.txt.

Usage: python3 scripts/window_k5_search.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import itertools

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
    return pieces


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


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse_val = None
    perm = None
    for line in lines:
        line = line.strip()
        if line.startswith("mse:"):
            mse_val = float(line.split(":", 1)[1].strip())
        elif line.startswith("permutation:"):
            perm = list(map(int, line.split(":", 1)[1].strip().split(",")))
    pairs = [(perm[k], perm[k + 1]) for k in range(0, len(perm) - 1, 2)]
    return pairs, perm[-1], mse_val


def block_fwd(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def compute_prefix(X, pairs, pieces):
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_fwd(x, pieces, inp_idx, out_idx)
        prefix.append(x)
    return prefix


def eval_from(prefix_x, pairs, start, pieces, last_sd, pred):
    x = prefix_x
    for k in range(start, len(pairs)):
        x = block_fwd(x, pieces, pairs[k][0], pairs[k][1])
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def update_prefix(prefix, pairs, pieces, start):
    x = prefix[start]
    for i in range(start, len(pairs)):
        x = block_fwd(x, pieces, pairs[i][0], pairs[i][1])
        prefix[i + 1] = x
    return prefix


@torch.no_grad()
def window_pass(pairs, pieces, last_sd, X, pred, K, prefix):
    """Steepest-descent window search: find best K-window improvement, apply it, repeat."""
    current = list(pairs)
    mse = eval_from(prefix[0], current, 0, pieces, last_sd, pred)
    n_imp = 0

    while True:
        best_delta = 0.0
        best_start = None
        best_perm = None

        for start in range(48 - K + 1):
            window = current[start:start + K]
            suffix = current[start + K:]

            for pi in itertools.permutations(range(K)):
                if pi == tuple(range(K)):  # skip identity
                    continue
                reord = [window[i] for i in pi]
                test = current[:start] + reord + suffix
                m = eval_from(prefix[start], test, start, pieces, last_sd, pred)
                delta = m - mse
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_start = start
                    best_perm = pi

        if best_perm is None:
            break

        # Apply best move
        window = current[best_start:best_start + K]
        current[best_start:best_start + K] = [window[i] for i in best_perm]
        prefix = update_prefix(prefix, current, pieces, best_start)
        mse += best_delta
        n_imp += 1
        print(f"    K={K} window({best_start}): perm={best_perm} "
              f"MSE={mse:.6f} (delta={best_delta:.6f})", flush=True)

    return current, mse, n_imp, prefix


@torch.no_grad()
def relocation_pass(pairs, pieces, last_sd, X, pred, prefix):
    """Try removing each block and reinserting at every other position."""
    current = list(pairs)
    mse = eval_from(prefix[0], current, 0, pieces, last_sd, pred)
    n_imp = 0

    while True:
        best_delta = 0.0
        best_from = None
        best_to = None

        for i in range(48):
            block = current[i]
            remaining = current[:i] + current[i+1:]
            for j in range(48):
                if j == i:
                    continue
                test = list(remaining)
                insert_pos = j if j < i else j - 1
                test.insert(insert_pos, block)
                start = min(i, insert_pos)
                m = eval_from(prefix[start], test, start, pieces, last_sd, pred)
                delta = m - mse
                if delta < best_delta - 1e-9:
                    best_delta = delta
                    best_from = i
                    best_to = insert_pos

        if best_from is None:
            break

        block = current[best_from]
        remaining = current[:best_from] + current[best_from+1:]
        remaining.insert(best_to, block)
        current = remaining
        start = min(best_from, best_to)
        prefix = update_prefix(prefix, current, pieces, start)
        mse += best_delta
        n_imp += 1
        print(f"    relocate {best_from}->{best_to}: MSE={mse:.6f} "
              f"(delta={best_delta:.6f})", flush=True)

    return current, mse, n_imp, prefix


@torch.no_grad()
def main():
    pieces = load_pieces()
    X, pred = load_data()
    pairs, last_piece, init_mse = load_solution()
    last_sd = pieces[last_piece]

    print("=" * 70)
    print("WINDOW SEARCH K=5,6 + RELOCATION ON FULL DATA")
    print("=" * 70)
    print(f"Starting MSE: {init_mse:.6f}")
    print(f"Data: {X.shape[0]} samples")

    current = list(pairs)
    prefix = compute_prefix(X, current, pieces)
    mse = eval_from(prefix[0], current, 0, pieces, last_sd, pred)
    print(f"Verified MSE: {mse:.6f}")

    total_improvements = 0
    t_total = time.time()

    # Iterate: window K=3,4,5 + relocation until no more improvements
    for cycle in range(5):
        cycle_imp = 0
        print(f"\n--- Cycle {cycle+1} ---")

        for K in [3, 4, 5]:
            t0 = time.time()
            n_windows = 48 - K + 1
            n_perms = len(list(itertools.permutations(range(K)))) - 1
            print(f"\n  Window K={K}: {n_windows} windows × {n_perms} perms "
                  f"= {n_windows * n_perms} evals per round")

            current, mse, n_imp, prefix = window_pass(
                current, pieces, last_sd, X, pred, K, prefix)
            cycle_imp += n_imp
            total_improvements += n_imp
            elapsed = time.time() - t0
            print(f"  K={K}: {n_imp} improvements, MSE={mse:.6f} ({elapsed:.1f}s)")

        # Relocation
        print(f"\n  Relocation sweep:")
        t0 = time.time()
        current, mse, n_imp, prefix = relocation_pass(
            current, pieces, last_sd, X, pred, prefix)
        cycle_imp += n_imp
        total_improvements += n_imp
        elapsed = time.time() - t0
        print(f"  Relocation: {n_imp} improvements, MSE={mse:.6f} ({elapsed:.1f}s)")

        print(f"\n  Cycle {cycle+1} total: {cycle_imp} improvements, MSE={mse:.6f}")
        if cycle_imp == 0:
            print("  Converged!")
            break

    # Try K=6 (720 perms, slower)
    print(f"\n--- Window K=6 (720 perms/window, ~30K evals per round) ---")
    t0 = time.time()
    current, mse, n_imp, prefix = window_pass(
        current, pieces, last_sd, X, pred, 6, prefix)
    total_improvements += n_imp
    elapsed = time.time() - t0
    print(f"  K=6: {n_imp} improvements, MSE={mse:.6f} ({elapsed:.1f}s)")

    # Final relocation after K=6
    if n_imp > 0:
        print(f"\n  Final relocation after K=6:")
        current, mse, _, prefix = relocation_pass(
            current, pieces, last_sd, X, pred, prefix)

    # Report
    elapsed_total = time.time() - t_total
    print(f"\n{'=' * 70}")
    print(f"RESULTS")
    print(f"{'=' * 70}")
    print(f"Initial MSE:     {init_mse:.6f}")
    print(f"Final MSE:       {mse:.6f}")
    print(f"Improvement:     {init_mse - mse:.6f}")
    print(f"Total moves:     {total_improvements}")
    print(f"Time:            {elapsed_total:.1f}s")

    # Print permutation
    perm_out = []
    for inp_i, out_i in current:
        perm_out.extend([inp_i, out_i])
    perm_out.append(last_piece)
    assert len(perm_out) == 97
    assert len(set(perm_out)) == 97
    assert perm_out[-1] == 85
    print(f"\nmse: {mse}")
    print(f"method: window_k5_k6_relocation")
    print(f"permutation: {','.join(map(str, perm_out))}")
    print("Permutation valid!")


if __name__ == '__main__':
    main()

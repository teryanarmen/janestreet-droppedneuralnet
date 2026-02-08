"""SA v2: Focused on ordering with relocation moves.

Key insight from earlier experiments:
- Pairings are mostly correct (11/12 improving moves at MSE=0.44 were ordering swaps)
- Relocation moves are more powerful than swaps for ordering
- Temperature must be gentle (0.01-0.05 range for MSE ~0.4)

Move types:
- 50%: Relocation (remove block, insert elsewhere)
- 25%: Adjacent swap (swap positions i, i+1)
- 15%: Block swap (swap any two positions)
- 10%: Pairing mutation (swap inp or out between two blocks)

Usage: python3 scripts/sa_v2.py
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


def fast_mse(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse_val = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse_val = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k+1]))
    return pairs, perm[-1], mse_val


def save_solution(pairs, mse, last_piece, method):
    # Read current best to avoid overwriting a better solution from another process
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
                    if mse >= current_best:
                        return
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    with open(BEST_PATH, 'w') as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, perm))}\n")
    print(f"  ** Saved: MSE={mse:.6f}", flush=True)


@torch.no_grad()
def sa_v2(pairs, pieces, last_piece, X, pred,
          n_iters=20000, t_start=0.03, t_end=0.000005, seed=42):
    """SA focused on ordering with relocation as primary move."""
    random.seed(seed)
    last_sd = pieces[last_piece]

    current_pairs = list(pairs)
    current_mse = fast_mse(X, current_pairs, pieces, last_sd, pred)
    best_pairs = list(current_pairs)
    best_mse = current_mse
    n = len(pairs)

    print(f"=== SA v2 ({n_iters} iters) ===")
    print(f"  Initial MSE: {current_mse:.6f}")
    print(f"  Temperature: {t_start} → {t_end}")
    print(f"  Move mix: 50% relocate, 25% adj_swap, 15% block_swap, 10% pairing")

    move_counts = {'relocate': 0, 'adj_swap': 0, 'block_swap': 0, 'pairing': 0}
    improve_counts = {'relocate': 0, 'adj_swap': 0, 'block_swap': 0, 'pairing': 0}
    window = 200
    recent_accepts = []

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / max(n_iters - 1, 1))

        r = random.random()
        candidate = list(current_pairs)

        if r < 0.50:
            # Relocation: remove block i, insert at position j
            move = 'relocate'
            i = random.randint(0, n - 1)
            block = candidate.pop(i)
            j = random.randint(0, n - 2)
            candidate.insert(j, block)
        elif r < 0.75:
            # Adjacent swap
            move = 'adj_swap'
            i = random.randint(0, n - 2)
            candidate[i], candidate[i+1] = candidate[i+1], candidate[i]
        elif r < 0.90:
            # Block swap (any two positions)
            move = 'block_swap'
            i, j = random.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        else:
            # Pairing mutation: swap inp or out between two blocks
            move = 'pairing'
            i, j = random.sample(range(n), 2)
            if random.random() < 0.5:
                # Swap inp
                candidate[i] = (candidate[j][0], current_pairs[i][1])
                candidate[j] = (current_pairs[i][0], current_pairs[j][1])
            else:
                # Swap out
                candidate[i] = (current_pairs[i][0], candidate[j][1])
                candidate[j] = (current_pairs[j][0], current_pairs[i][1])

        move_counts[move] += 1
        cand_mse = fast_mse(X, candidate, pieces, last_sd, pred)
        delta = cand_mse - current_mse

        accepted = False
        if delta < 0 or random.random() < math.exp(-delta / max(t, 1e-12)):
            current_pairs = candidate
            current_mse = cand_mse
            accepted = True
            if current_mse < best_mse:
                best_pairs = list(current_pairs)
                best_mse = current_mse
                improve_counts[move] += 1
                print(f"  new best: {best_mse:.6f} (via {move})", flush=True)

        recent_accepts.append(1 if accepted else 0)
        if len(recent_accepts) > window:
            recent_accepts.pop(0)

        if (it + 1) % 500 == 0:
            accept_rate = sum(recent_accepts) / len(recent_accepts) * 100
            print(f"  [{it+1:>5d}] best={best_mse:.6f}  curr={current_mse:.6f}  "
                  f"T={t:.7f}  accept={accept_rate:.1f}%", flush=True)

        if (it + 1) % 2000 == 0:
            save_solution(best_pairs, best_mse, last_piece, "sa_v2")

    print(f"\n  Final best MSE: {best_mse:.6f}")
    print(f"\n  Move statistics:")
    for move in move_counts:
        total = move_counts[move]
        improved = improve_counts[move]
        print(f"    {move:>12s}: {total:>5d} tried, {improved:>3d} improvements")

    return best_pairs, best_mse


if __name__ == "__main__":
    print("=== SA v2: Ordering-Focused with Relocation ===\n", flush=True)
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    pairs, _, init_mse = load_solution()
    print(f"Starting MSE: {init_mse:.6f}\n", flush=True)

    # Run SA v2
    best_pairs, best_mse = sa_v2(
        pairs, pieces, last_piece, X, pred,
        n_iters=20000, t_start=0.03, t_end=0.000005, seed=42)

    save_solution(best_pairs, best_mse, last_piece, "sa_v2")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")
    print(f"Final MSE: {best_mse:.6f}")

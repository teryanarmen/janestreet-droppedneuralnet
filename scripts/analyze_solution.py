"""Analyze the current best solution to understand error patterns.

Questions:
1. Which blocks contribute most to MSE?
2. What's the per-block MSE contribution?
3. Are there blocks that seem clearly wrong (huge MSE increase)?
4. What does the correction ratio ||f(x)||/||x|| look like per block?
"""

import torch
import torch.nn.functional as F
import numpy as np
import os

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
    perm = None
    for line in lines:
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k+1]))
    last_piece = perm[-1]
    return pairs, last_piece


@torch.no_grad()
def analyze():
    pieces = load_pieces()
    X, pred = load_data()
    pairs, last_piece = load_solution()
    last_sd = pieces[last_piece]

    print(f"Solution: {len(pairs)} blocks, last_piece={last_piece}\n")

    x = X.clone()
    prev_mse = None

    print(f"{'Pos':>3s}  {'inp':>3s}  {'out':>3s}  {'MSE':>10s}  {'delta_MSE':>10s}  "
          f"{'||corr||/||x||':>14s}  {'relu_alive%':>11s}  {'||x||':>10s}")
    print("-" * 90)

    for pos, (inp_idx, out_idx) in enumerate(pairs):
        # Before applying block
        x_norm = x.norm(dim=1).mean().item()

        # Apply block
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h_relu = F.relu(h)
        correction = F.linear(h_relu, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x_new = x + correction

        # Stats
        corr_norm = correction.norm(dim=1).mean().item()
        corr_ratio = corr_norm / (x_norm + 1e-8)
        relu_alive = (h > 0).float().mean().item() * 100

        # MSE at this point
        pred_at_pos = F.linear(x_new, last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((pred_at_pos - pred) ** 2).mean().item()
        delta = mse - prev_mse if prev_mse is not None else 0.0

        print(f"{pos:>3d}  {inp_idx:>3d}  {out_idx:>3d}  {mse:>10.4f}  {delta:>+10.4f}  "
              f"{corr_ratio:>14.4f}  {relu_alive:>10.1f}%  {x_norm:>10.2f}")

        prev_mse = mse
        x = x_new

    print(f"\nFinal MSE: {prev_mse:.6f}")

    # Check for obviously bad blocks (MSE increases sharply)
    print("\n=== Blocks with largest MSE increase ===")
    x = X.clone()
    deltas = []
    prev_mse = None
    for pos, (inp_idx, out_idx) in enumerate(pairs):
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
        pred_at_pos = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((pred_at_pos - pred) ** 2).mean().item()
        delta = mse - prev_mse if prev_mse is not None else 0.0
        deltas.append((pos, inp_idx, out_idx, delta, mse))
        prev_mse = mse

    deltas.sort(key=lambda t: t[3], reverse=True)
    for pos, inp_idx, out_idx, delta, mse in deltas[:10]:
        print(f"  pos={pos:>2d}: inp={inp_idx:>2d}, out={out_idx:>2d}, "
              f"delta_MSE={delta:>+.4f}, MSE_after={mse:.4f}")


if __name__ == "__main__":
    analyze()

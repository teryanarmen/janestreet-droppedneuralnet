"""Position sensitivity test.

For key blocks (biggest MSE drops and increases in the trajectory),
test what happens when we move them to every other position.

Questions:
1. Are "hero blocks" (big MSE drops) position-specific or position-agnostic?
2. Are "villain blocks" (big MSE increases) wrong blocks or right blocks in wrong spots?
3. Does block 35 (10,72) need to be at position 35, or just needs to come after 34?

Usage: python3 scripts/position_sensitivity.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

BEST_PERM = [86,32,61,40,16,83,50,66,81,12,4,96,77,36,1,90,27,17,31,24,0,67,15,46,64,8,18,63,87,92,14,26,42,6,35,19,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,10,72,37,22,95,80,44,70,28,75,41,82,23,57,69,71,13,11,58,89,68,47,39,29,84,51]
CURRENT_PAIRS = [(BEST_PERM[2*i], BEST_PERM[2*i+1]) for i in range(48)]


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    return pieces


def load_data():
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


@torch.no_grad()
def compute_mse(pairs, pieces, last_piece, X, pred):
    last_sd = pieces[last_piece]
    x = X.clone()
    for inp_i, out_i in pairs:
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
    output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((output - pred) ** 2).mean().item()


@torch.no_grad()
def test_relocation(block_pos, pieces, last_piece, X, pred):
    """Remove block from block_pos, insert at every other position.
    Return MSE for each insertion position."""
    block = CURRENT_PAIRS[block_pos]
    remaining = [p for i, p in enumerate(CURRENT_PAIRS) if i != block_pos]

    results = []
    for insert_pos in range(48):  # 0 to 47
        test_pairs = remaining[:insert_pos] + [block] + remaining[insert_pos:]
        mse = compute_mse(test_pairs, pieces, last_piece, X, pred)
        results.append((insert_pos, mse))
    return results


def main():
    pieces = load_pieces()
    X, pred = load_data()
    last_piece = 85

    baseline_mse = compute_mse(CURRENT_PAIRS, pieces, last_piece, X, pred)
    print(f"Baseline MSE: {baseline_mse:.6f}\n")

    # Identify hero blocks (biggest drops) and villain blocks (biggest increases)
    # from the trajectory
    trajectory_deltas = [
        (0, -0.0050), (1, -0.0067), (2, +0.0020), (3, +0.0062),
        (4, +0.0425), (5, +0.0055), (6, +0.0082), (7, -0.0099),
        (8, -0.0127), (9, +0.0382), (10, +0.0558), (11, +0.0296),
        (12, +0.1649), (13, +0.0424), (14, +0.0510), (15, -0.0909),
        (16, -0.1733), (17, +0.0084), (18, +0.1553), (19, -0.0898),
        (20, +0.1814), (21, +0.2102), (22, -0.0505), (23, -0.1448),
        (24, +0.1862), (25, -0.0833), (26, +0.0177), (27, -0.1187),
        (28, -0.4897), (29, -0.0395), (30, +0.2726), (31, +0.0987),
        (32, +0.2256), (33, +0.2646), (34, +0.0331), (35, -0.5814),
        (36, +0.5697), (37, -0.1742), (38, -0.0329), (39, -0.2129),
        (40, -0.1196), (41, -0.3216), (42, -0.2138), (43, +0.0044),
        (44, +0.0050), (45, -0.0564), (46, +0.3075), (47, -0.3521),
    ]

    # Top heroes (biggest drops)
    heroes = sorted(trajectory_deltas, key=lambda x: x[1])[:6]
    # Top villains (biggest increases)
    villains = sorted(trajectory_deltas, key=lambda x: -x[1])[:6]

    test_blocks = heroes + villains
    test_blocks.sort(key=lambda x: x[0])

    for pos, delta in test_blocks:
        label = "HERO" if delta < 0 else "VILLAIN"
        pair = CURRENT_PAIRS[pos]
        print(f"{'='*60}")
        print(f"Block at pos {pos}: pair={pair}, delta={delta:+.4f} ({label})")
        print(f"{'='*60}")

        results = test_relocation(pos, pieces, last_piece, X, pred)

        # Find best position for this block
        best_pos, best_mse = min(results, key=lambda x: x[1])
        worst_pos, worst_mse = max(results, key=lambda x: x[1])
        current_mse = results[pos][1]  # MSE when block stays at its position

        print(f"  Current position {pos}: MSE={current_mse:.6f}")
        print(f"  Best position {best_pos}: MSE={best_mse:.6f} (delta={best_mse - baseline_mse:+.6f})")
        print(f"  Worst position {worst_pos}: MSE={worst_mse:.6f}")
        print(f"  Is current position optimal? {'YES' if best_pos == pos else 'NO (best=' + str(best_pos) + ')'}")

        # Show MSE at nearby positions
        print(f"\n  MSE by position (current={pos}):")
        mses = [r[1] for r in results]
        # Show a condensed view: every 4th position + neighbors of current
        show_positions = set(range(0, 48, 6))
        show_positions.update(range(max(0, pos-3), min(48, pos+4)))
        show_positions.add(best_pos)
        for p in sorted(show_positions):
            marker = " <-- CURRENT" if p == pos else (" <-- BEST" if p == best_pos else "")
            print(f"    pos {p:2d}: MSE={mses[p]:.4f}{marker}")

        # Position preference: how peaked is the MSE curve?
        mse_array = np.array(mses)
        print(f"\n  MSE range: [{mse_array.min():.4f}, {mse_array.max():.4f}]")
        print(f"  MSE std across positions: {mse_array.std():.4f}")
        # How many positions give MSE within 5% of best?
        threshold = best_mse * 1.05
        n_good = sum(1 for m in mses if m <= threshold)
        print(f"  Positions within 5% of best: {n_good}/48")

        print()


if __name__ == "__main__":
    main()

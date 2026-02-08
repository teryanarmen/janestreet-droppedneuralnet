"""Oracle Greedy Solver — baseline approach.

For each position 0-47, tries all remaining (inp, out) pairs,
applies the block + LastLayer, picks the pair minimizing MSE vs pred.
Saves result to best_solution.txt if it beats current best.

Usage: python scripts/oracle_greedy.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import json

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
        next(reader)  # skip header
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def run_full_model(x, permutation, pieces):
    for k in range(0, len(permutation) - 1, 2):
        x = block_forward(x, pieces, permutation[k], permutation[k + 1])
    last_sd = pieces[permutation[-1]]
    return F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)


def compute_mse(output, pred):
    return ((output - pred) ** 2).mean().item()


def load_best_mse():
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    return float(line.split(":")[1].strip())
    return float('inf')


def save_solution(permutation, mse, method):
    with open(BEST_PATH, 'w') as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, permutation))}\n")
    print(f"Saved to {BEST_PATH} (MSE={mse:.6f}, method={method})")


@torch.no_grad()
def oracle_greedy():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]

    remaining_inp = list(inp_pieces)
    remaining_out = list(out_pieces)
    chain = []
    x = X.clone()

    for pos in range(48):
        best_mse = float('inf')
        best_pair = None
        best_x = None
        n_pairs = len(remaining_inp) * len(remaining_out)

        for inp_idx in remaining_inp:
            h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
            h_relu = F.relu(h)

            for out_idx in remaining_out:
                block_out = x + F.linear(h_relu, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
                pred_candidate = F.linear(block_out, last_sd['weight'], last_sd['bias']).squeeze(-1)
                mse = ((pred_candidate - pred) ** 2).mean().item()

                if mse < best_mse:
                    best_mse = mse
                    best_pair = (inp_idx, out_idx)
                    best_x = block_out

        inp_idx, out_idx = best_pair
        chain.append(best_pair)
        remaining_inp.remove(inp_idx)
        remaining_out.remove(out_idx)
        x = best_x
        print(f"  Position {pos:>2d}: inp={inp_idx:>2d}, out={out_idx:>2d}, "
              f"MSE={best_mse:.6f} ({n_pairs} pairs tested)")

    # Build permutation
    permutation = []
    for inp_idx, out_idx in chain:
        permutation.append(inp_idx)
        permutation.append(out_idx)
    permutation.append(last_piece)

    # Verify
    output = run_full_model(X, permutation, pieces)
    final_mse = compute_mse(output, pred)
    print(f"\nFinal MSE: {final_mse:.6f}")

    # Save if best
    current_best = load_best_mse()
    if final_mse < current_best:
        save_solution(permutation, final_mse, "oracle_greedy")
    else:
        print(f"Not better than current best ({current_best:.6f})")

    return permutation, final_mse


if __name__ == "__main__":
    print("=== Oracle Greedy Solver ===")
    permutation, mse = oracle_greedy()
    print(f"\nPermutation: {','.join(map(str, permutation))}")

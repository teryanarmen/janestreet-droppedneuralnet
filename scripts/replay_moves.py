"""Replay the K=5 window + relocation moves found by window_k5_search.py
and output the final permutation verified on full data."""

import torch
import torch.nn.functional as F
import numpy as np
import os
import itertools

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(ROOT, "pieces", f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    last = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, last

def load_data():
    import csv
    with open(os.path.join(ROOT, "historical_data.csv"), 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])

def block_fwd(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h

def full_mse(X, pairs, pieces, last_idx, pred):
    x = X
    for inp_i, out_i in pairs:
        x = block_fwd(x, pieces, inp_i, out_i)
    last_sd = pieces[last_idx]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()

def apply_window(pairs, start, perm):
    K = len(perm)
    window = pairs[start:start+K]
    pairs[start:start+K] = [window[i] for i in perm]

def apply_relocate(pairs, frm, to):
    block = pairs.pop(frm)
    pairs.insert(to, block)

@torch.no_grad()
def main():
    pieces, last_idx = load_pieces()
    X, pred = load_data()

    # Start from cyclic_search solution (current best_solution.txt)
    perm_str = "61,40,86,32,16,83,50,66,81,12,4,96,27,17,64,8,31,24,77,36,1,90,18,63,0,67,35,19,87,92,15,46,14,26,42,6,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,28,75,10,72,37,22,58,89,95,80,44,70,41,82,23,57,69,71,13,11,68,47,39,29,84,51,85"
    perm = list(map(int, perm_str.split(',')))
    pairs = [(perm[2*k], perm[2*k+1]) for k in range(48)]

    mse = full_mse(X, pairs, pieces, last_idx, pred)
    print(f"Start: MSE={mse:.6f}")

    # K=5 window moves (from the log)
    moves = [
        ("K5 window(6)", 6, (3, 4, 0, 2, 1)),
        ("K5 window(11)", 11, (0, 1, 4, 2, 3)),
        ("K5 window(10)", 10, (2, 3, 0, 4, 1)),
        ("K5 window(34)", 34, (0, 2, 4, 3, 1)),
        ("K5 window(37)", 37, (0, 1, 2, 4, 3)),
        ("K5 window(34)", 34, (0, 1, 3, 4, 2)),
        ("K5 window(0)", 0, (1, 0, 2, 3, 4)),
        ("K5 window(37)", 37, (1, 2, 4, 0, 3)),
    ]

    for name, start, perm_idx in moves:
        apply_window(pairs, start, perm_idx)
        mse = full_mse(X, pairs, pieces, last_idx, pred)
        print(f"  {name}: MSE={mse:.6f}")

    # Relocation moves
    reloc_moves = [
        ("relocate 37->44", 37, 44),
        ("relocate 13->17", 13, 17),
    ]
    for name, frm, to in reloc_moves:
        apply_relocate(pairs, frm, to)
        mse = full_mse(X, pairs, pieces, last_idx, pred)
        print(f"  {name}: MSE={mse:.6f}")

    print(f"\nFinal MSE: {mse:.6f}")

    # Output permutation
    perm_out = []
    for inp_i, out_i in pairs:
        perm_out.extend([inp_i, out_i])
    perm_out.append(last_idx)

    assert len(perm_out) == 97, f"Got {len(perm_out)}"
    assert len(set(perm_out)) == 97, "Duplicates!"
    assert perm_out[-1] == 85
    print(f"Permutation valid!")
    print(f"\nmse: {mse}")
    print(f"method: window_k5_relocation")
    print(f"permutation: {','.join(map(str, perm_out))}")

if __name__ == '__main__':
    main()

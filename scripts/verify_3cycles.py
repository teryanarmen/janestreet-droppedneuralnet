"""Verify the 3-cycle improvements found by lns_solver on 500-row subsample.
Apply each move sequentially on full 10K data and check if they're real."""

import torch
import torch.nn.functional as F
import numpy as np
import os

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

def forward(X, pairs, pieces, last_idx):
    x = X
    for inp_i, out_i in pairs:
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        x = x + h
    last_sd = pieces[last_idx]
    return F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)

@torch.no_grad()
def main():
    pieces, last_idx = load_pieces()
    X, pred = load_data()

    # Current best permutation
    perm_str = "86,32,61,40,16,83,50,66,81,12,27,17,4,96,64,8,31,24,77,36,1,90,18,63,0,67,15,46,35,19,87,92,14,26,42,6,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,28,75,10,72,37,22,58,89,95,80,44,70,41,82,23,57,69,71,84,51,39,29,68,47,13,11,85"
    perm = list(map(int, perm_str.split(',')))
    pairs = [(perm[2*k], perm[2*k+1]) for k in range(48)]

    out = forward(X, pairs, pieces, last_idx)
    base_mse = ((out - pred)**2).mean().item()
    print(f"Base MSE (full 10K): {base_mse:.6f}")

    # The 5 moves found by lns_solver on 500-row subsample:
    # block_3cycle(i,j,k) d=0: pairs[i],pairs[j],pairs[k] = pairs[k],pairs[i],pairs[j]
    # block_3cycle(i,j,k) d=1: pairs[i],pairs[j],pairs[k] = pairs[j],pairs[k],pairs[i]
    moves = [
        ("block_3cycle(9,10,13) d=0", 9, 10, 13, 0),
        ("block_3cycle(3,5,6) d=0", 3, 5, 6, 0),
        ("block_3cycle(10,11,12) d=0", 10, 11, 12, 0),
        ("block_3cycle(34,35,38) d=1", 34, 35, 38, 1),
        ("block_3cycle(5,7,8) d=1", 5, 7, 8, 1),
    ]

    current_mse = base_mse
    for name, i, j, k, d in moves:
        old = [pairs[i], pairs[j], pairs[k]]
        # Test the move
        test = list(pairs)
        if d == 0:
            test[i], test[j], test[k] = old[2], old[0], old[1]
        else:
            test[i], test[j], test[k] = old[1], old[2], old[0]

        out = forward(X, test, pieces, last_idx)
        new_mse = ((out - pred)**2).mean().item()
        delta = new_mse - current_mse
        real = "REAL" if delta < -1e-6 else "NOISE"

        print(f"  {name}: MSE={new_mse:.6f} (delta={delta:+.6f}) [{real}]")

        if delta < -1e-6:
            # Apply the move
            if d == 0:
                pairs[i], pairs[j], pairs[k] = old[2], old[0], old[1]
            else:
                pairs[i], pairs[j], pairs[k] = old[1], old[2], old[0]
            current_mse = new_mse
        else:
            print(f"    Skipping (not an improvement on full data)")

    print(f"\nFinal MSE: {current_mse:.6f} (started at {base_mse:.6f})")
    print(f"Net improvement: {base_mse - current_mse:.6f}")

    if current_mse < base_mse - 1e-6:
        perm_out = []
        for inp_i, out_i in pairs:
            perm_out.extend([inp_i, out_i])
        perm_out.append(last_idx)
        print(f"\nImproved permutation:")
        print(','.join(map(str, perm_out)))
        assert len(set(perm_out)) == 97, "INVALID: duplicates!"
        assert perm_out[-1] == 85, "INVALID: last piece not 85!"
        print("Permutation valid!")

if __name__ == '__main__':
    main()

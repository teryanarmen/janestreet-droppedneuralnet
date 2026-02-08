"""Test multiple signals for pairing inp with out layers.

For all 2304 (inp, out) combinations, compute independent signals that
might discriminate correct from incorrect pairings. Compare against
the oracle greedy's pairings to see if any signal is predictive.

Signals tested:
1. Spectral norm of W_out @ W_inp
2. Frobenius norm of W_out @ W_inp
3. Trace of W_out @ W_inp (identity-like component)
4. MSE when applied as first block (position-independent quality)
5. Correction norm on raw data: ||out(ReLU(inp(X)))||
6. Correction norm relative to ||X||: ||correction|| / ||X||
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


def load_solution_pairs():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    for line in lines:
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = set()
    for k in range(0, len(perm) - 1, 2):
        pairs.add((perm[k], perm[k+1]))
    return pairs


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]
    solution_pairs = load_solution_pairs()

    n_inp = len(inp_pieces)
    n_out = len(out_pieces)

    # Precompute inp activations on raw data
    print("Precomputing inp activations...")
    inp_activations = {}
    for inp_idx in inp_pieces:
        h = F.linear(X, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h_relu = F.relu(h)
        inp_activations[inp_idx] = (h, h_relu)

    # Compute signals for all (inp, out) pairs
    print(f"Computing signals for {n_inp * n_out} pairs...")

    signals = {}  # (inp, out) -> dict of signal values

    for i, inp_idx in enumerate(inp_pieces):
        h, h_relu = inp_activations[inp_idx]
        W_inp = pieces[inp_idx]['weight']  # (96, 48)

        for out_idx in out_pieces:
            W_out = pieces[out_idx]['weight']  # (48, 96)

            # 1. Product matrix
            product = W_out @ W_inp  # (48, 48)
            spectral = torch.linalg.norm(product, ord=2).item()
            frob = torch.linalg.norm(product, ord='fro').item()
            trace = torch.trace(product).item()

            # 2. Correction on raw data
            correction = F.linear(h_relu, W_out, pieces[out_idx]['bias'])
            corr_norm = correction.norm(dim=1).mean().item()
            x_norm = X.norm(dim=1).mean().item()
            corr_ratio = corr_norm / x_norm

            # 3. MSE as first block
            x_out = X + correction
            pred_out = F.linear(x_out, last_sd['weight'], last_sd['bias']).squeeze(-1)
            mse = ((pred_out - pred) ** 2).mean().item()

            signals[(inp_idx, out_idx)] = {
                'spectral': spectral,
                'frobenius': frob,
                'trace': trace,
                'corr_norm': corr_norm,
                'corr_ratio': corr_ratio,
                'mse_first': mse,
            }

    # For each inp piece, rank the out pieces by each signal
    # and see where the solution pair ranks
    print("\n=== Signal discriminative power ===")
    print("For each signal, for each inp piece, rank all 48 out pieces.")
    print("Report where the current best solution's paired out lands.\n")

    signal_names = ['spectral', 'frobenius', 'trace', 'corr_norm', 'corr_ratio', 'mse_first']

    for sig_name in signal_names:
        ranks = []
        top5_count = 0
        top10_count = 0

        for inp_idx in inp_pieces:
            # Get all scores for this inp
            scores = []
            for out_idx in out_pieces:
                scores.append((out_idx, signals[(inp_idx, out_idx)][sig_name]))

            # Sort: for MSE, lower is better; for others, lower might be better too
            # (smaller spectral/frob norm = more stable correction)
            scores.sort(key=lambda x: x[1])

            # Find the rank of the solution pair
            sol_out = None
            for pair in solution_pairs:
                if pair[0] == inp_idx:
                    sol_out = pair[1]
                    break

            if sol_out is not None:
                rank = next(i for i, (o, _) in enumerate(scores) if o == sol_out) + 1
                ranks.append(rank)
                if rank <= 5:
                    top5_count += 1
                if rank <= 10:
                    top10_count += 1

        mean_rank = np.mean(ranks)
        median_rank = np.median(ranks)
        print(f"  {sig_name:>15s}: mean_rank={mean_rank:5.1f}  median={median_rank:4.0f}  "
              f"top5={top5_count:>2d}/48  top10={top10_count:>2d}/48  "
              f"ranks={sorted(ranks)[:10]}...")

    # Also check: do signals agree more for "confident" pairings?
    # For mse_first (strongest expected signal), show the top pair for each inp
    print("\n=== MSE-first-block top picks vs solution ===")
    agreements = 0
    for inp_idx in inp_pieces:
        scores = [(out_idx, signals[(inp_idx, out_idx)]['mse_first'])
                  for out_idx in out_pieces]
        scores.sort(key=lambda x: x[1])
        best_out = scores[0][0]
        sol_out = None
        for pair in solution_pairs:
            if pair[0] == inp_idx:
                sol_out = pair[1]
                break
        match = best_out == sol_out
        if match:
            agreements += 1

    print(f"  MSE-first agrees with solution: {agreements}/48")

    # Cross-signal: for each inp, find out pieces in top-K for ALL signals
    print("\n=== Cross-signal constraint elimination ===")
    for K in [5, 10, 15, 20]:
        narrowed = []
        for inp_idx in inp_pieces:
            plausible = set(out_pieces)
            for sig_name in signal_names:
                scores = [(out_idx, signals[(inp_idx, out_idx)][sig_name])
                          for out_idx in out_pieces]
                scores.sort(key=lambda x: x[1])
                top_k = set(o for o, _ in scores[:K])
                plausible = plausible & top_k
            narrowed.append(len(plausible))

        print(f"  K={K:>2d}: plausible set sizes: "
              f"min={min(narrowed)}, max={max(narrowed)}, "
              f"mean={np.mean(narrowed):.1f}, median={np.median(narrowed):.0f}")


if __name__ == "__main__":
    main()

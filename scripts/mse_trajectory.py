"""Analyze the partial MSE trajectory of the current best solution.

For each position k, compute MSE of (prefix[0..k] + LastLayer) vs pred.
Key question: does partial MSE monotonically decrease in the correct solution?

Also compares to random orderings to see if monotonicity is discriminative.

Usage: python3 scripts/mse_trajectory.py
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
def compute_trajectory(pairs, pieces, last_piece, X, pred):
    """Compute partial MSE at each position."""
    last_sd = pieces[last_piece]
    trajectory = []

    # MSE with no blocks (just LastLayer on raw input)
    output = F.linear(X, last_sd['weight'], last_sd['bias']).squeeze(-1)
    mse0 = ((output - pred) ** 2).mean().item()
    trajectory.append(mse0)

    x = X.clone()
    for pos, (inp_i, out_i) in enumerate(pairs):
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        x = x + correction
        output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((output - pred) ** 2).mean().item()
        trajectory.append(mse)

    return trajectory


def main():
    pieces = load_pieces()
    X, pred = load_data()
    last_piece = 85

    print("=" * 60)
    print("Partial MSE Trajectory — Current Best Solution")
    print("=" * 60)

    traj = compute_trajectory(CURRENT_PAIRS, pieces, last_piece, X, pred)

    n_increase = 0
    n_decrease = 0
    increases = []
    decreases = []

    print(f"\n  {'Pos':>3s}  {'MSE':>10s}  {'Delta':>10s}  {'Dir':>5s}  Pair")
    print("-" * 60)
    print(f"  {'---':>3s}  {traj[0]:>10.4f}  {'':>10s}  {'':>5s}  (no blocks)")
    for pos in range(48):
        delta = traj[pos + 1] - traj[pos]
        direction = "UP" if delta > 0 else "DOWN"
        if delta > 0:
            n_increase += 1
            increases.append((pos, delta, CURRENT_PAIRS[pos]))
        else:
            n_decrease += 1
            decreases.append((pos, delta, CURRENT_PAIRS[pos]))
        print(f"  {pos:>3d}  {traj[pos+1]:>10.4f}  {delta:>+10.4f}  {direction:>5s}  {CURRENT_PAIRS[pos]}")

    print(f"\n  Increases: {n_increase}/47")
    print(f"  Decreases: {n_decrease}/47")
    print(f"  Final MSE: {traj[-1]:.6f}")
    print(f"  Starting MSE (no blocks): {traj[0]:.6f}")
    print(f"  Best partial MSE: {min(traj):.6f} at position {traj.index(min(traj)) - 1}")

    # Largest increases (most suspicious blocks)
    increases.sort(key=lambda x: -x[1])
    print(f"\n  Largest MSE INCREASES (most suspicious):")
    for pos, delta, pair in increases[:10]:
        print(f"    pos={pos:2d} delta=+{delta:.4f} pair={pair}")

    # Compare to random orderings
    print(f"\n{'='*60}")
    print("Comparison to Random Orderings (20 shuffles)")
    print("=" * 60)

    random_increases = []
    random_final_mses = []
    rng = np.random.default_rng(42)
    for trial in range(20):
        shuffled = list(range(48))
        rng.shuffle(shuffled)
        shuffled_pairs = [CURRENT_PAIRS[i] for i in shuffled]
        traj_r = compute_trajectory(shuffled_pairs, pieces, last_piece, X, pred)
        n_inc = sum(1 for k in range(48) if traj_r[k+1] > traj_r[k])
        random_increases.append(n_inc)
        random_final_mses.append(traj_r[-1])

    print(f"  Current solution: {n_increase} increases, MSE={traj[-1]:.4f}")
    print(f"  Random orderings: {np.mean(random_increases):.1f} ± {np.std(random_increases):.1f} increases")
    print(f"  Random MSE: {np.mean(random_final_mses):.4f} ± {np.std(random_final_mses):.4f}")
    print(f"  Min random increases: {min(random_increases)}")
    print(f"  Max random increases: {max(random_increases)}")

    # What about using the increases as a diagnostic?
    # Try removing the blocks with largest increases and re-inserting them
    print(f"\n{'='*60}")
    print("Growth Curve Analysis")
    print("=" * 60)

    x = X.clone()
    norms = [torch.norm(x, dim=1).mean().item()]
    for pos, (inp_i, out_i) in enumerate(CURRENT_PAIRS):
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        x = x + correction
        norms.append(torch.norm(x, dim=1).mean().item())

    norm_diffs = [norms[i+1] - norms[i] for i in range(48)]
    smoothness = np.std(norm_diffs)
    print(f"  ||x|| growth: {norms[0]:.2f} → {norms[-1]:.2f} (ratio: {norms[-1]/norms[0]:.2f}x)")
    print(f"  Norm diff std (smoothness): {smoothness:.4f}")
    print(f"  Max norm jump: {max(norm_diffs):.4f} at pos {norm_diffs.index(max(norm_diffs))}")
    print(f"  Min norm jump: {min(norm_diffs):.4f} at pos {norm_diffs.index(min(norm_diffs))}")

    # Compare to random orderings
    random_smoothness = []
    for trial in range(20):
        shuffled = list(range(48))
        rng.shuffle(shuffled)
        shuffled_pairs = [CURRENT_PAIRS[i] for i in shuffled]
        x = X.clone()
        norms_r = [torch.norm(x, dim=1).mean().item()]
        for inp_i, out_i in shuffled_pairs:
            h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
            h = F.relu(h)
            correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
            x = x + correction
            norms_r.append(torch.norm(x, dim=1).mean().item())
        norm_diffs_r = [norms_r[i+1] - norms_r[i] for i in range(48)]
        random_smoothness.append(np.std(norm_diffs_r))

    print(f"\n  Current solution smoothness: {smoothness:.4f}")
    print(f"  Random smoothness: {np.mean(random_smoothness):.4f} ± {np.std(random_smoothness):.4f}")


if __name__ == "__main__":
    main()

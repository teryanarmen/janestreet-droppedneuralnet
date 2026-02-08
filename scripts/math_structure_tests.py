"""Mathematical structure tests for the permutation puzzle.

Tests:
1. Pairwise commutativity — do blocks that don't commute sit close together?
2. Correction magnitude ordering — do corrections decrease with depth?
3. Weight deviation from Kaiming initialization — do earlier blocks deviate more?
4. Correction magnitude bootstrap — iteratively sort by correction magnitude.

Usage: python3 scripts/math_structure_tests.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
from scipy.stats import spearmanr, pearsonr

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
    inp_idx = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_idx = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, inp_idx, out_idx, last_piece


def load_data(n_samples=2000):
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows[:n_samples], dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


@torch.no_grad()
def test_commutativity():
    """Test 1: Pairwise commutativity.
    For each pair of blocks, compute how much their outputs differ when swapped.
    """
    print("=" * 60)
    print("TEST 1: Pairwise Commutativity")
    print("=" * 60)

    pieces, _, _, _ = load_pieces()
    X, _ = load_data(n_samples=2000)

    n_blocks = len(CURRENT_PAIRS)
    # Compute commutativity matrix: C[i,j] = ||chain(i,j,x) - chain(j,i,x)||
    comm_matrix = np.zeros((n_blocks, n_blocks))

    for i in range(n_blocks):
        inp_i, out_i = CURRENT_PAIRS[i]
        for j in range(i + 1, n_blocks):
            inp_j, out_j = CURRENT_PAIRS[j]
            # Apply i then j
            x_ij = block_forward(X, pieces, inp_i, out_i)
            x_ij = block_forward(x_ij, pieces, inp_j, out_j)
            # Apply j then i
            x_ji = block_forward(X, pieces, inp_j, out_j)
            x_ji = block_forward(x_ji, pieces, inp_i, out_i)
            # Commutativity error
            diff = ((x_ij - x_ji) ** 2).mean().item()
            comm_matrix[i, j] = diff
            comm_matrix[j, i] = diff

    # Question: does non-commutativity correlate with distance in the current ordering?
    distances = []
    comms = []
    for i in range(n_blocks):
        for j in range(i + 1, n_blocks):
            distances.append(abs(i - j))
            comms.append(comm_matrix[i, j])

    distances = np.array(distances)
    comms = np.array(comms)
    r_pearson, p_pearson = pearsonr(distances, comms)
    r_spearman, p_spearman = spearmanr(distances, comms)

    print(f"  Commutativity matrix: {n_blocks}x{n_blocks}")
    print(f"  Mean commutativity error: {comms.mean():.6f}")
    print(f"  Std: {comms.std():.6f}")
    print(f"  Min: {comms.min():.6f}, Max: {comms.max():.6f}")
    print(f"\n  Distance vs non-commutativity correlation:")
    print(f"    Pearson:  r={r_pearson:.4f}, p={p_pearson:.4e}")
    print(f"    Spearman: r={r_spearman:.4f}, p={p_spearman:.4e}")

    # Check: do adjacent blocks have higher non-commutativity?
    adjacent_comms = [comm_matrix[i, i+1] for i in range(n_blocks - 1)]
    non_adjacent_comms = [comm_matrix[i, j] for i in range(n_blocks)
                          for j in range(i + 2, n_blocks)]
    print(f"\n  Adjacent pairs mean: {np.mean(adjacent_comms):.6f}")
    print(f"  Non-adjacent pairs mean: {np.mean(non_adjacent_comms):.6f}")
    print(f"  Ratio (adjacent/non-adjacent): {np.mean(adjacent_comms)/np.mean(non_adjacent_comms):.4f}")

    # Also check: do nearby blocks (dist ≤ 3) have higher non-commutativity?
    near = [comm_matrix[i, j] for i in range(n_blocks) for j in range(n_blocks)
            if 0 < abs(i - j) <= 3]
    far = [comm_matrix[i, j] for i in range(n_blocks) for j in range(n_blocks)
           if abs(i - j) > 10]
    print(f"  Near (dist≤3) mean: {np.mean(near):.6f}")
    print(f"  Far (dist>10) mean: {np.mean(far):.6f}")

    return comm_matrix


@torch.no_grad()
def test_correction_magnitude():
    """Test 2: Correction magnitude vs position.
    Does ||f_k(x)|| decrease with depth?
    """
    print("\n" + "=" * 60)
    print("TEST 2: Correction Magnitude vs Position")
    print("=" * 60)

    pieces, _, _, _ = load_pieces()
    X, _ = load_data(n_samples=2000)

    # Compute corrections at each position in current ordering
    x = X.clone()
    corrections = []
    for pos, (inp_i, out_i) in enumerate(CURRENT_PAIRS):
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        corr_norm = torch.norm(correction, dim=1).mean().item()
        x_norm = torch.norm(x, dim=1).mean().item()
        corrections.append({
            'pos': pos,
            'pair': (inp_i, out_i),
            'corr_norm': corr_norm,
            'x_norm': x_norm,
            'ratio': corr_norm / x_norm
        })
        x = x + correction

    positions = np.array([c['pos'] for c in corrections])
    corr_norms = np.array([c['corr_norm'] for c in corrections])
    ratios = np.array([c['ratio'] for c in corrections])
    x_norms = np.array([c['x_norm'] for c in corrections])

    r_corr, p_corr = pearsonr(positions, corr_norms)
    r_ratio, p_ratio = pearsonr(positions, ratios)

    print(f"  Position vs correction norm: r={r_corr:.4f}, p={p_corr:.4e}")
    print(f"  Position vs correction ratio: r={r_ratio:.4f}, p={p_ratio:.4e}")
    print(f"\n  First 5 blocks:")
    for c in corrections[:5]:
        print(f"    pos={c['pos']:2d} pair={c['pair']} corr={c['corr_norm']:.4f} "
              f"x={c['x_norm']:.4f} ratio={c['ratio']:.6f}")
    print(f"  Last 5 blocks:")
    for c in corrections[-5:]:
        print(f"    pos={c['pos']:2d} pair={c['pair']} corr={c['corr_norm']:.4f} "
              f"x={c['x_norm']:.4f} ratio={c['ratio']:.6f}")

    # Also compute corrections on RAW X (position-independent)
    print(f"\n  Corrections on RAW X (position-independent):")
    raw_corrections = []
    for pos, (inp_i, out_i) in enumerate(CURRENT_PAIRS):
        h = F.linear(X, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        corr_norm = torch.norm(correction, dim=1).mean().item()
        raw_corrections.append((pos, corr_norm))

    raw_norms = np.array([c[1] for c in raw_corrections])
    r_raw, p_raw = pearsonr(positions, raw_norms)
    print(f"  Position vs raw correction norm: r={r_raw:.4f}, p={p_raw:.4e}")

    # Sort by raw correction and compare to current ordering
    sorted_by_raw = sorted(range(48), key=lambda i: -raw_norms[i])
    # Spearman correlation between raw-correction rank and position
    raw_ranks = np.argsort(np.argsort(-raw_norms))
    r_rank, p_rank = spearmanr(positions, raw_ranks)
    print(f"  Spearman (position vs raw correction rank): r={r_rank:.4f}, p={p_rank:.4e}")


@torch.no_grad()
def test_weight_deviation():
    """Test 3: Weight deviation from Kaiming initialization.
    Earlier blocks (more gradient updates) should deviate more from init statistics.
    """
    print("\n" + "=" * 60)
    print("TEST 3: Weight Deviation from Kaiming Init")
    print("=" * 60)

    pieces, inp_idx, out_idx, _ = load_pieces()

    # Kaiming init for ReLU: std = sqrt(2/fan_in)
    # For inp (96, 48): fan_in = 48, std = sqrt(2/48) = 0.2041
    # For out (48, 96): fan_in = 96, std = sqrt(2/96) = 0.1443
    kaiming_std_inp = np.sqrt(2.0 / 48)
    kaiming_std_out = np.sqrt(2.0 / 96)

    deviations = []
    for pos, (inp_i, out_i) in enumerate(CURRENT_PAIRS):
        W_inp = pieces[inp_i]['weight'].numpy()
        W_out = pieces[out_i]['weight'].numpy()

        # Deviation: how far is the actual std from expected?
        inp_std = W_inp.std()
        out_std = W_out.std()
        inp_dev = abs(inp_std - kaiming_std_inp) / kaiming_std_inp
        out_dev = abs(out_std - kaiming_std_out) / kaiming_std_out

        # Also check kurtosis (Kaiming = normal → kurtosis ≈ 3)
        inp_kurt = float(np.mean((W_inp - W_inp.mean()) ** 4) / (W_inp.std() ** 4))
        out_kurt = float(np.mean((W_out - W_out.mean()) ** 4) / (W_out.std() ** 4))

        # Frobenius norm deviation from expected
        expected_frob_inp = kaiming_std_inp * np.sqrt(96 * 48)
        expected_frob_out = kaiming_std_out * np.sqrt(48 * 96)
        actual_frob_inp = np.linalg.norm(W_inp)
        actual_frob_out = np.linalg.norm(W_out)

        deviations.append({
            'pos': pos,
            'pair': (inp_i, out_i),
            'inp_std_dev': inp_dev,
            'out_std_dev': out_dev,
            'combined_dev': (inp_dev + out_dev) / 2,
            'inp_kurt': inp_kurt,
            'out_kurt': out_kurt,
            'inp_frob_dev': abs(actual_frob_inp - expected_frob_inp) / expected_frob_inp,
            'out_frob_dev': abs(actual_frob_out - expected_frob_out) / expected_frob_out,
        })

    positions = np.array([d['pos'] for d in deviations])
    combined_devs = np.array([d['combined_dev'] for d in deviations])
    inp_devs = np.array([d['inp_std_dev'] for d in deviations])
    out_devs = np.array([d['out_std_dev'] for d in deviations])
    inp_kurts = np.array([d['inp_kurt'] for d in deviations])
    inp_frob_devs = np.array([d['inp_frob_dev'] for d in deviations])

    r_comb, p_comb = pearsonr(positions, combined_devs)
    r_inp, p_inp = pearsonr(positions, inp_devs)
    r_out, p_out = pearsonr(positions, out_devs)
    r_kurt, p_kurt = pearsonr(positions, inp_kurts)
    r_frob, p_frob = pearsonr(positions, inp_frob_devs)

    print(f"  Position vs combined std deviation: r={r_comb:.4f}, p={p_comb:.4e}")
    print(f"  Position vs inp std deviation:      r={r_inp:.4f}, p={p_inp:.4e}")
    print(f"  Position vs out std deviation:      r={r_out:.4f}, p={p_out:.4e}")
    print(f"  Position vs inp kurtosis:           r={r_kurt:.4f}, p={p_kurt:.4e}")
    print(f"  Position vs inp Frobenius deviation: r={r_frob:.4f}, p={p_frob:.4e}")

    print(f"\n  Kaiming expected: inp_std={kaiming_std_inp:.4f}, out_std={kaiming_std_out:.4f}")
    print(f"  Actual inp std range: [{min(inp_devs):.4f}, {max(inp_devs):.4f}]")
    print(f"  Actual out std range: [{min(out_devs):.4f}, {max(out_devs):.4f}]")

    # Show specific blocks with largest/smallest deviation
    sorted_devs = sorted(enumerate(combined_devs), key=lambda x: -x[1])
    print(f"\n  Largest deviations (should be early positions if hypothesis holds):")
    for idx, dev in sorted_devs[:5]:
        print(f"    pos={idx:2d} pair={CURRENT_PAIRS[idx]} dev={dev:.4f}")
    print(f"  Smallest deviations (should be late positions):")
    for idx, dev in sorted_devs[-5:]:
        print(f"    pos={idx:2d} pair={CURRENT_PAIRS[idx]} dev={dev:.4f}")


@torch.no_grad()
def test_correction_bootstrap():
    """Test 4: Bootstrap correction magnitude ordering.
    Start with blocks sorted by correction on raw X.
    Recompute inputs at each position using current ordering.
    Re-sort by correction at those inputs. Iterate.
    """
    print("\n" + "=" * 60)
    print("TEST 4: Correction Magnitude Bootstrap")
    print("=" * 60)

    pieces, _, _, last_piece = load_pieces()
    X, pred = load_data(n_samples=2000)
    last_sd = pieces[last_piece]

    # Start: sort blocks by correction magnitude on raw X (descending)
    raw_corrections = []
    for idx, (inp_i, out_i) in enumerate(CURRENT_PAIRS):
        h = F.linear(X, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
        corr_norm = torch.norm(correction, dim=1).mean().item()
        raw_corrections.append((idx, corr_norm))

    # Sort descending (largest correction first)
    ordering = [idx for idx, _ in sorted(raw_corrections, key=lambda x: -x[1])]
    print(f"  Initial ordering (by raw correction magnitude):")
    print(f"    {ordering[:10]}...")

    # Evaluate MSE of this ordering
    x = X.clone()
    for idx in ordering:
        inp_i, out_i = CURRENT_PAIRS[idx]
        x = block_forward(x, pieces, inp_i, out_i)
    output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    mse = ((output - pred) ** 2).mean().item()
    print(f"  MSE of raw-correction ordering: {mse:.4f}")

    # Bootstrap iterations
    for iteration in range(10):
        # Compute corrections at each position in current ordering
        x = X.clone()
        pos_corrections = []
        for pos, idx in enumerate(ordering):
            inp_i, out_i = CURRENT_PAIRS[idx]
            h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
            h = F.relu(h)
            correction = F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
            corr_norm = torch.norm(correction, dim=1).mean().item()
            pos_corrections.append((idx, corr_norm))
            x = x + correction

        # Re-sort by correction magnitude (descending)
        new_ordering = [idx for idx, _ in sorted(pos_corrections, key=lambda x: -x[1])]

        # How many blocks changed position?
        n_changed = sum(1 for a, b in zip(ordering, new_ordering) if a != b)

        # Evaluate MSE
        x = X.clone()
        for idx in new_ordering:
            inp_i, out_i = CURRENT_PAIRS[idx]
            x = block_forward(x, pieces, inp_i, out_i)
        output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
        mse = ((output - pred) ** 2).mean().item()

        print(f"  Iteration {iteration+1}: MSE={mse:.4f}, {n_changed}/48 blocks moved")

        if n_changed == 0:
            print(f"  Converged after {iteration+1} iterations!")
            break
        ordering = new_ordering

    # Compare final ordering to current best
    from scipy.stats import kendalltau
    original_positions = list(range(48))
    bootstrap_positions = [ordering.index(i) for i in range(48)]
    tau, p = kendalltau(original_positions, bootstrap_positions)
    print(f"\n  Kendall tau with current best ordering: {tau:.4f}, p={p:.4e}")
    print(f"  Final ordering: {ordering}")

    # Also try ascending (smallest correction first)
    print(f"\n  --- Ascending order (smallest correction first) ---")
    ordering_asc = ordering[::-1]
    x = X.clone()
    for idx in ordering_asc:
        inp_i, out_i = CURRENT_PAIRS[idx]
        x = block_forward(x, pieces, inp_i, out_i)
    output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    mse_asc = ((output - pred) ** 2).mean().item()
    print(f"  MSE of ascending ordering: {mse_asc:.4f}")


if __name__ == "__main__":
    comm_matrix = test_commutativity()
    test_correction_magnitude()
    test_weight_deviation()
    test_correction_bootstrap()

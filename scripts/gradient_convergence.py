"""Gradient Convergence Scoring — Idea S.

At training convergence, ∂Loss/∂params ≈ 0 for the correct permutation.
With wrong permutation, gradients are nonzero.

Tests:
1. Compute gradient norms per block for current solution
2. Compare total gradient norm: current vs random permutations
3. Per-block gradient as misplacement signal

Uses `true` column (training target), NOT `pred`.
NEVER writes to best_solution.txt.

Usage: python3 scripts/gradient_convergence.py
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
import random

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
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        header = next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    true = torch.tensor(data[:, 49])
    return X, pred, true


def load_best_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                perm = list(map(int, line.strip().split(': ')[1].split(',')))
                blocks = [(perm[2*i], perm[2*i+1]) for i in range(48)]
                return perm, blocks
    raise ValueError("No permutation found")


def compute_gradients(blocks, pieces, last_piece, X, true_target):
    """Forward + backward pass. Returns per-block gradient norms and total gradient norm."""
    # We need gradients, so create parameter tensors
    # Build the chain with gradient tracking
    x = X.clone().detach()

    # Store intermediate activations for manual backward if needed
    # Actually, let's use PyTorch autograd properly

    # Create weight/bias tensors that require grad
    block_params = []
    for inp_idx, out_idx in blocks:
        w_inp = pieces[inp_idx]['weight'].clone().requires_grad_(True)
        b_inp = pieces[inp_idx]['bias'].clone().requires_grad_(True)
        w_out = pieces[out_idx]['weight'].clone().requires_grad_(True)
        b_out = pieces[out_idx]['bias'].clone().requires_grad_(True)
        block_params.append((w_inp, b_inp, w_out, b_out))

    last_sd = pieces[last_piece]
    w_last = last_sd['weight'].clone().requires_grad_(True)
    b_last = last_sd['bias'].clone().requires_grad_(True)

    # Forward pass
    x = X.clone().detach()
    for w_inp, b_inp, w_out, b_out in block_params:
        h = F.linear(x, w_inp, b_inp)
        h = F.relu(h)
        correction = F.linear(h, w_out, b_out)
        x = x + correction

    output = F.linear(x, w_last, b_last).squeeze(-1)
    loss = ((output - true_target) ** 2).mean()

    # Backward pass
    loss.backward()

    # Collect gradient norms per block
    grad_norms = []
    for k, (w_inp, b_inp, w_out, b_out) in enumerate(block_params):
        g_w_inp = w_inp.grad.norm().item()
        g_b_inp = b_inp.grad.norm().item()
        g_w_out = w_out.grad.norm().item()
        g_b_out = b_out.grad.norm().item()
        total_block = (w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
                       w_out.grad.norm()**2 + b_out.grad.norm()**2).sqrt().item()
        grad_norms.append({
            'pos': k,
            'inp_idx': blocks[k][0],
            'out_idx': blocks[k][1],
            'g_w_inp': g_w_inp,
            'g_b_inp': g_b_inp,
            'g_w_out': g_w_out,
            'g_b_out': g_b_out,
            'total': total_block,
        })

    # Total gradient norm (all blocks + last layer)
    total_grad_sq = sum(
        w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
        w_out.grad.norm()**2 + b_out.grad.norm()**2
        for w_inp, b_inp, w_out, b_out in block_params
    )
    total_grad_sq += w_last.grad.norm()**2 + b_last.grad.norm()**2
    total_grad_norm = total_grad_sq.sqrt().item()

    return grad_norms, total_grad_norm, loss.item()


@torch.no_grad()
def compute_mse_pred(blocks, pieces, last_piece, X, pred):
    """MSE against pred (for comparison)."""
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def random_blocks(inp_pieces, out_pieces):
    """Generate random pairing + ordering."""
    inp = list(inp_pieces)
    out = list(out_pieces)
    random.shuffle(inp)
    random.shuffle(out)
    return list(zip(inp, out))


def main():
    print("=== Gradient Convergence Scoring (Idea S) ===\n", flush=True)
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full, true_full = load_data()

    # Use 2000 samples for speed
    N = 2000
    X = X_full[:N]
    pred = pred_full[:N]
    true = true_full[:N]

    perm, blocks = load_best_solution()

    # ============================================================
    # Test 1: Gradient norms for current solution
    # ============================================================
    print("--- Test 1: Gradient norms for current solution ---", flush=True)
    grad_norms, total_grad, loss = compute_gradients(blocks, pieces, last_piece, X, true)
    mse_pred = compute_mse_pred(blocks, pieces, last_piece, X, pred)

    print(f"Loss (vs true): {loss:.6f}")
    print(f"MSE (vs pred):  {mse_pred:.6f}")
    print(f"Total gradient norm: {total_grad:.6f}\n")

    print("Per-block gradient norms (sorted by total, descending):")
    sorted_grads = sorted(grad_norms, key=lambda g: g['total'], reverse=True)
    for g in sorted_grads[:10]:
        print(f"  pos {g['pos']:>2d}: inp={g['inp_idx']:>2d} out={g['out_idx']:>2d} | "
              f"||grad||={g['total']:.4f} (W_inp={g['g_w_inp']:.4f} W_out={g['g_w_out']:.4f})")
    print(f"  ... (showing top 10 of 48)")

    # Summary stats
    totals = [g['total'] for g in grad_norms]
    print(f"\nGrad norm stats: mean={np.mean(totals):.4f}, std={np.std(totals):.4f}, "
          f"min={np.min(totals):.4f}, max={np.max(totals):.4f}")

    # ============================================================
    # Test 2: Compare gradient norms: current vs random permutations
    # ============================================================
    print("\n--- Test 2: Current vs random permutations ---", flush=True)

    random.seed(42)
    n_random = 20
    random_grad_norms = []
    random_losses = []
    random_mses = []

    for i in range(n_random):
        rand_blocks = random_blocks(inp_pieces, out_pieces)
        _, rand_grad, rand_loss = compute_gradients(rand_blocks, pieces, last_piece, X, true)
        rand_mse = compute_mse_pred(rand_blocks, pieces, last_piece, X, pred)
        random_grad_norms.append(rand_grad)
        random_losses.append(rand_loss)
        random_mses.append(rand_mse)
        if (i + 1) % 5 == 0:
            print(f"  Random {i+1}/{n_random}: grad_norm={rand_grad:.4f}, "
                  f"loss={rand_loss:.4f}, mse_pred={rand_mse:.4f}")

    print(f"\nCurrent solution:  grad_norm={total_grad:.4f}, loss={loss:.4f}, mse_pred={mse_pred:.4f}")
    print(f"Random mean±std:   grad_norm={np.mean(random_grad_norms):.4f}±{np.std(random_grad_norms):.4f}, "
          f"loss={np.mean(random_losses):.4f}±{np.std(random_losses):.4f}, "
          f"mse_pred={np.mean(random_mses):.4f}±{np.std(random_mses):.4f}")

    # Z-score
    z_grad = (total_grad - np.mean(random_grad_norms)) / (np.std(random_grad_norms) + 1e-10)
    z_loss = (loss - np.mean(random_losses)) / (np.std(random_losses) + 1e-10)
    print(f"Z-scores: grad_norm={z_grad:.2f}, loss={z_loss:.2f}")

    is_grad_discriminative = z_grad < -1.0
    print(f"\nGradient discriminative? {'YES' if is_grad_discriminative else 'NO'} (z < -1.0)")

    # ============================================================
    # Test 3: Gradient as pairing signal
    # ============================================================
    print("\n--- Test 3: Gradient as pairing signal ---", flush=True)
    print("Test: for each position, compute gradient when using correct out vs random out")

    n_tests = 10  # Test for 10 random positions
    rng = random.Random(123)
    pairing_results = []

    for _ in range(n_tests):
        pos = rng.randrange(48)
        # Current pairing
        correct_blocks = list(blocks)
        _, correct_grad, _ = compute_gradients(correct_blocks, pieces, last_piece, X, true)

        # Swap out piece at this position with a random other position
        other_pos = rng.randrange(48)
        while other_pos == pos:
            other_pos = rng.randrange(48)

        swapped_blocks = list(blocks)
        inp_p, out_p = swapped_blocks[pos]
        inp_o, out_o = swapped_blocks[other_pos]
        swapped_blocks[pos] = (inp_p, out_o)
        swapped_blocks[other_pos] = (inp_o, out_p)

        _, swapped_grad, _ = compute_gradients(swapped_blocks, pieces, last_piece, X, true)

        pairing_results.append({
            'pos': pos,
            'other': other_pos,
            'correct_grad': correct_grad,
            'swapped_grad': swapped_grad,
            'correct_lower': correct_grad < swapped_grad,
        })

        print(f"  pos {pos:>2d} ↔ {other_pos:>2d}: "
              f"correct={correct_grad:.4f}, swapped={swapped_grad:.4f} "
              f"({'✓ correct lower' if correct_grad < swapped_grad else '✗ swapped lower'})")

    n_correct_lower = sum(1 for r in pairing_results if r['correct_lower'])
    print(f"\nCorrect pairing has lower gradient: {n_correct_lower}/{n_tests}")

    # ============================================================
    # Test 4: Gradient as ordering signal
    # ============================================================
    print("\n--- Test 4: Gradient as ordering signal ---", flush=True)
    print("Test: swap two blocks' positions, compare gradient norms")

    ordering_results = []
    rng = random.Random(456)

    for _ in range(10):
        i = rng.randrange(48)
        j = rng.randrange(48)
        while j == i:
            j = rng.randrange(48)

        swapped_blocks = list(blocks)
        swapped_blocks[i], swapped_blocks[j] = swapped_blocks[j], swapped_blocks[i]

        _, swapped_grad, _ = compute_gradients(swapped_blocks, pieces, last_piece, X, true)

        ordering_results.append({
            'i': i,
            'j': j,
            'current_grad': total_grad,
            'swapped_grad': swapped_grad,
            'current_lower': total_grad < swapped_grad,
        })

        print(f"  swap pos {i:>2d} ↔ {j:>2d}: "
              f"current={total_grad:.4f}, swapped={swapped_grad:.4f} "
              f"({'✓ current lower' if total_grad < swapped_grad else '✗ swapped lower'})")

    n_current_lower = sum(1 for r in ordering_results if r['current_lower'])
    print(f"\nCurrent ordering has lower gradient: {n_current_lower}/10")

    # ============================================================
    # Test 5: Gradient norm vs position correlation
    # ============================================================
    print("\n--- Test 5: Gradient norm vs position ---", flush=True)
    positions = [g['pos'] for g in grad_norms]
    totals_arr = [g['total'] for g in grad_norms]
    corr = np.corrcoef(positions, totals_arr)[0, 1]
    print(f"Correlation(position, grad_norm): {corr:.4f}")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")


if __name__ == "__main__":
    main()

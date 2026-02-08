"""Polish the near-perfect solution with window search K=5,6 and gradient analysis.

The current solution has MSE=0.000429. If this is the correct permutation,
MSE should be ~0 (only float32 precision error). If some blocks are still
wrong, window search can fix them.

Also tests gradient convergence — at correct permutation, gradients should be ~0.

NEVER writes to best_solution.txt.
Usage: python3 scripts/polish_solution.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
from itertools import permutations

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
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, last_piece


def load_data():
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    true_val = torch.tensor(data[:, 49])
    return X, pred, true_val


def load_best_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                perm = list(map(int, line.strip().split(': ')[1].split(',')))
                blocks = [(perm[2*k], perm[2*k+1]) for k in range(48)]
                return perm, blocks
    raise ValueError("No permutation found")


@torch.no_grad()
def fast_mse(X, blocks, pieces, last_piece, pred):
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def window_search(blocks, pieces, last_piece, X, pred, K=5, max_passes=5):
    """Window search: try all K! orderings within sliding windows."""
    n = len(blocks)
    current = list(blocks)
    current_mse = fast_mse(X, current, pieces, last_piece, pred)
    total_improvements = 0

    for pass_num in range(max_passes):
        improved_this_pass = False
        for start in range(n - K + 1):
            window_blocks = [current[start + i] for i in range(K)]
            best_window_mse = current_mse
            best_perm = None

            for perm in permutations(range(K)):
                if perm == tuple(range(K)):
                    continue
                trial = list(current)
                for wi, pi in enumerate(perm):
                    trial[start + wi] = window_blocks[pi]
                trial_mse = fast_mse(X, trial, pieces, last_piece, pred)
                if trial_mse < best_window_mse - 1e-9:
                    best_window_mse = trial_mse
                    best_perm = perm

            if best_perm is not None:
                for wi, pi in enumerate(best_perm):
                    current[start + wi] = window_blocks[pi]
                improvement = current_mse - best_window_mse
                current_mse = best_window_mse
                total_improvements += 1
                improved_this_pass = True
                print(f"    Window [{start}:{start+K}] perm={best_perm}: "
                      f"MSE={current_mse:.10f} (Δ={improvement:.10f})", flush=True)

        if not improved_this_pass:
            print(f"  Pass {pass_num+1}: no improvements (K={K} optimal)")
            break
        else:
            print(f"  Pass {pass_num+1}: {total_improvements} total improvements")

    return current, current_mse, total_improvements


def compute_gradient_test(blocks, pieces, last_piece, X, true_target):
    """Gradient convergence test."""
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

    x = X.clone().detach()
    for w_inp, b_inp, w_out, b_out in block_params:
        h = F.relu(F.linear(x, w_inp, b_inp))
        x = x + F.linear(h, w_out, b_out)
    output = F.linear(x, w_last, b_last).squeeze(-1)
    loss = ((output - true_target) ** 2).mean()
    loss.backward()

    norms = []
    for k, (w_inp, b_inp, w_out, b_out) in enumerate(block_params):
        total = (w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
                 w_out.grad.norm()**2 + b_out.grad.norm()**2).sqrt().item()
        norms.append(total)

    total_grad_sq = sum(
        w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
        w_out.grad.norm()**2 + b_out.grad.norm()**2
        for w_inp, b_inp, w_out, b_out in block_params
    )
    total_grad_sq += w_last.grad.norm()**2 + b_last.grad.norm()**2

    return norms, total_grad_sq.sqrt().item(), loss.item()


def main():
    print("=== Solution Polishing ===\n", flush=True)
    t0 = time.time()

    pieces, last_piece = load_pieces()
    X_full, pred_full, true_full = load_data()
    perm, blocks = load_best_solution()

    base_mse = fast_mse(X_full, blocks, pieces, last_piece, pred_full)
    print(f"Current MSE (full 10K): {base_mse:.10f}")

    # ============================================================
    # Test 1: Gradient convergence
    # ============================================================
    print(f"\n--- Gradient Convergence Test ---")
    N = 2000
    grad_norms, total_grad, loss = compute_gradient_test(
        blocks, pieces, last_piece, X_full[:N], true_full[:N])

    print(f"Total gradient norm: {total_grad:.6f}")
    print(f"Loss (vs true): {loss:.6f}")
    print(f"Per-block gradient norms (top 10):")
    sorted_grads = sorted(enumerate(grad_norms), key=lambda x: x[1], reverse=True)
    for k, gn in sorted_grads[:10]:
        inp_idx, out_idx = blocks[k]
        print(f"  pos {k:>2d}: ({inp_idx:>2d},{out_idx:>2d}) grad={gn:.6f}")

    # Compare: gradient norm should be much lower than wrong permutations
    print(f"\nFor reference:")
    print(f"  Current solution: grad_norm = {total_grad:.4f}")
    print(f"  Old solution (MSE=0.34): grad_norm was ~1.46")
    print(f"  Random permutations: grad_norm was ~1544")

    # ============================================================
    # Test 2: Window search K=4
    # ============================================================
    print(f"\n--- Window Search K=4 ---")
    blocks_k4, mse_k4, n_k4 = window_search(
        blocks, pieces, last_piece, X_full, pred_full, K=4)
    print(f"K=4 result: {n_k4} improvements, MSE={mse_k4:.10f}")

    # ============================================================
    # Test 3: Window search K=5
    # ============================================================
    print(f"\n--- Window Search K=5 ---")
    blocks_k5, mse_k5, n_k5 = window_search(
        blocks_k4, pieces, last_piece, X_full, pred_full, K=5)
    print(f"K=5 result: {n_k5} improvements, MSE={mse_k5:.10f}")

    # ============================================================
    # Test 4: Window search K=6
    # ============================================================
    elapsed = time.time() - t0
    if elapsed < 600:  # only if we have time
        print(f"\n--- Window Search K=6 ---")
        blocks_k6, mse_k6, n_k6 = window_search(
            blocks_k5, pieces, last_piece, X_full, pred_full, K=6)
        print(f"K=6 result: {n_k6} improvements, MSE={mse_k6:.10f}")
        final_blocks = blocks_k6
        final_mse = mse_k6
    else:
        final_blocks = blocks_k5
        final_mse = mse_k5
        print(f"\nSkipping K=6 (time limit)")

    # ============================================================
    # Test 5: MSE trajectory (partial MSE at each position)
    # ============================================================
    print(f"\n--- MSE Trajectory ---")
    x = X_full.clone()
    last_sd = pieces[last_piece]
    for k in range(48):
        inp_idx, out_idx = final_blocks[k]
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
        partial_mse = ((out - pred_full) ** 2).mean().item()
        if k < 5 or k > 42 or k % 10 == 0:
            print(f"  After block {k:>2d}: MSE={partial_mse:.6f}")
    print(f"  Final:          MSE={final_mse:.10f}")

    # ============================================================
    # Final output
    # ============================================================
    print(f"\n{'='*60}")
    print(f"RESULTS")
    print(f"{'='*60}")
    print(f"Starting MSE: {base_mse:.10f}")
    print(f"Final MSE:    {final_mse:.10f}")
    print(f"Improvement:  {base_mse - final_mse:.10f}")
    print(f"K=4 improvements: {n_k4}")
    print(f"K=5 improvements: {n_k5}")

    if final_mse < base_mse - 1e-9:
        final_perm = []
        for inp_idx, out_idx in final_blocks:
            final_perm.extend([inp_idx, out_idx])
        final_perm.append(last_piece)
        print(f"\n*** IMPROVED! ***")
        print(f"permutation: {','.join(map(str, final_perm))}")
    else:
        print(f"\nSolution is already K={4 if n_k5 == 0 else 5}-optimal")

    print(f"\nTotal time: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()

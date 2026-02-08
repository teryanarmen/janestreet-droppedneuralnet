"""Gradient-norm SA: use total gradient norm as objective.

Hypothesis: gradient landscape has different local minima than MSE landscape.
If gradient-norm SA can escape the MSE=0.38 local minimum, it's a breakthrough.

Tests:
1. Exhaustive 1-swap check: are there swaps that decrease gradient norm but increase MSE?
2. SA with gradient norm objective
3. Compare resulting MSE to current best

NEVER writes to best_solution.txt.

Usage: python3 scripts/gradient_sa.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv
import time
import random
import math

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
        next(reader)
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


def compute_grad_norm(blocks, pieces, last_piece, X, true_target):
    """Compute total gradient norm. Returns (grad_norm, mse_vs_true)."""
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

    total_grad_sq = sum(
        w_inp.grad.norm()**2 + b_inp.grad.norm()**2 +
        w_out.grad.norm()**2 + b_out.grad.norm()**2
        for w_inp, b_inp, w_out, b_out in block_params
    )
    total_grad_sq += w_last.grad.norm()**2 + b_last.grad.norm()**2

    return total_grad_sq.sqrt().item(), loss.item()


@torch.no_grad()
def compute_mse_pred(blocks, pieces, last_piece, X, pred):
    """MSE against pred."""
    x = X.clone()
    for inp_idx, out_idx in blocks:
        h = F.relu(F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias']))
        x = x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    out = F.linear(x, pieces[last_piece]['weight'], pieces[last_piece]['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def main():
    print("=== Gradient-Norm SA (Idea S, Phase 2) ===\n", flush=True)
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full, true_full = load_data()

    N = 2000
    X = X_full[:N]
    pred = pred_full[:N]
    true = true_full[:N]

    perm, blocks = load_best_solution()

    # Baseline
    base_grad, base_loss = compute_grad_norm(blocks, pieces, last_piece, X, true)
    base_mse = compute_mse_pred(blocks, pieces, last_piece, X, pred)
    print(f"Current: grad_norm={base_grad:.4f}, loss_true={base_loss:.6f}, mse_pred={base_mse:.6f}")

    # ============================================================
    # Phase 1: Quick landscape comparison
    # ============================================================
    print(f"\n--- Phase 1: Landscape comparison (50 random swaps) ---", flush=True)

    rng = random.Random(42)
    swap_results = []

    for trial in range(50):
        i, j = rng.sample(range(48), 2)
        swapped = list(blocks)
        swapped[i], swapped[j] = swapped[j], swapped[i]

        swap_grad, swap_loss = compute_grad_norm(swapped, pieces, last_piece, X, true)
        swap_mse = compute_mse_pred(swapped, pieces, last_piece, X, pred)

        delta_grad = swap_grad - base_grad
        delta_mse = swap_mse - base_mse

        swap_results.append({
            'i': i, 'j': j,
            'delta_grad': delta_grad,
            'delta_mse': delta_mse,
            'grad': swap_grad,
            'mse': swap_mse,
        })

    # Check correlation between delta_grad and delta_mse
    deltas_grad = [r['delta_grad'] for r in swap_results]
    deltas_mse = [r['delta_mse'] for r in swap_results]
    corr = np.corrcoef(deltas_grad, deltas_mse)[0, 1]
    print(f"Correlation(delta_grad, delta_mse): {corr:.4f}")

    # Are there any swaps that improve gradient but worsen MSE?
    grad_improves = [r for r in swap_results if r['delta_grad'] < 0]
    mse_improves = [r for r in swap_results if r['delta_mse'] < 0]
    both_improve = [r for r in swap_results if r['delta_grad'] < 0 and r['delta_mse'] < 0]
    grad_only = [r for r in swap_results if r['delta_grad'] < 0 and r['delta_mse'] >= 0]
    mse_only = [r for r in swap_results if r['delta_grad'] >= 0 and r['delta_mse'] < 0]

    print(f"Grad improves: {len(grad_improves)}/50")
    print(f"MSE improves:  {len(mse_improves)}/50")
    print(f"Both improve:  {len(both_improve)}/50")
    print(f"Grad only:     {len(grad_only)}/50 (grad ↓ but mse ↑)")
    print(f"MSE only:      {len(mse_only)}/50 (mse ↓ but grad ↑)")

    if grad_improves:
        print(f"\nSwaps that improve gradient norm:")
        for r in sorted(grad_improves, key=lambda x: x['delta_grad'])[:5]:
            print(f"  swap ({r['i']},{r['j']}): Δgrad={r['delta_grad']:.4f}, Δmse={r['delta_mse']:.6f}")

    # Also check pairing swaps (out-swaps)
    print(f"\n--- Phase 1b: Pairing swaps (out-swaps, 50 random) ---", flush=True)
    pairing_results = []
    for trial in range(50):
        i, j = rng.sample(range(48), 2)
        swapped = list(blocks)
        inp_i, out_i = swapped[i]
        inp_j, out_j = swapped[j]
        swapped[i] = (inp_i, out_j)
        swapped[j] = (inp_j, out_i)

        swap_grad, swap_loss = compute_grad_norm(swapped, pieces, last_piece, X, true)
        swap_mse = compute_mse_pred(swapped, pieces, last_piece, X, pred)

        delta_grad = swap_grad - base_grad
        delta_mse = swap_mse - base_mse
        pairing_results.append({
            'i': i, 'j': j,
            'delta_grad': delta_grad,
            'delta_mse': delta_mse,
        })

    deltas_grad_p = [r['delta_grad'] for r in pairing_results]
    deltas_mse_p = [r['delta_mse'] for r in pairing_results]
    corr_p = np.corrcoef(deltas_grad_p, deltas_mse_p)[0, 1]
    print(f"Correlation(delta_grad, delta_mse) for pairing: {corr_p:.4f}")

    grad_improves_p = [r for r in pairing_results if r['delta_grad'] < 0]
    print(f"Pairing swaps that improve gradient: {len(grad_improves_p)}/50")
    if grad_improves_p:
        for r in sorted(grad_improves_p, key=lambda x: x['delta_grad'])[:5]:
            print(f"  swap ({r['i']},{r['j']}): Δgrad={r['delta_grad']:.4f}, Δmse={r['delta_mse']:.6f}")

    # ============================================================
    # Phase 2: Gradient-norm SA
    # ============================================================
    print(f"\n--- Phase 2: Gradient-norm SA ---", flush=True)

    SA_TIME_LIMIT = 5 * 60  # 5 minutes
    current = list(blocks)
    current_grad = base_grad
    current_mse = base_mse
    best = list(current)
    best_grad = current_grad
    best_mse = current_mse

    # Calibrate temperature
    deltas = []
    for _ in range(100):
        i, j = rng.sample(range(48), 2)
        cand = list(current)
        if rng.random() < 0.7:
            cand[i], cand[j] = cand[j], cand[i]
        else:
            inp_i, out_i = cand[i]
            inp_j, out_j = cand[j]
            if rng.random() < 0.5:
                cand[i] = (inp_i, out_j)
                cand[j] = (inp_j, out_i)
            else:
                cand[i] = (inp_j, out_i)
                cand[j] = (inp_i, out_j)
        cg, _ = compute_grad_norm(cand, pieces, last_piece, X, true)
        deltas.append(abs(cg - current_grad))
    median_delta = sorted(deltas)[len(deltas) // 2]
    t_start = median_delta / math.log(5)
    t_end = t_start * 0.001

    print(f"Temperature: {t_start:.4f} -> {t_end:.6f} (median delta={median_delta:.4f})")

    sa_start = time.time()
    iters = 0
    improvements = 0

    while time.time() - sa_start < SA_TIME_LIMIT:
        progress = min((time.time() - sa_start) / SA_TIME_LIMIT, 1.0)
        T = t_start * (t_end / t_start) ** progress

        cand = list(current)
        move = rng.random()

        if move < 0.4:
            # Block swap
            i, j = rng.sample(range(48), 2)
            cand[i], cand[j] = cand[j], cand[i]
        elif move < 0.6:
            # Out swap
            i, j = rng.sample(range(48), 2)
            inp_i, out_i = cand[i]
            inp_j, out_j = cand[j]
            cand[i] = (inp_i, out_j)
            cand[j] = (inp_j, out_i)
        elif move < 0.8:
            # Inp swap
            i, j = rng.sample(range(48), 2)
            inp_i, out_i = cand[i]
            inp_j, out_j = cand[j]
            cand[i] = (inp_j, out_i)
            cand[j] = (inp_i, out_j)
        else:
            # Relocation
            i = rng.randrange(48)
            j = rng.randrange(48)
            if i != j:
                block = cand.pop(i)
                cand.insert(j, block)

        cand_grad, _ = compute_grad_norm(cand, pieces, last_piece, X, true)
        delta = cand_grad - current_grad

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current = cand
            current_grad = cand_grad

            if current_grad < best_grad:
                best = list(current)
                best_grad = current_grad
                best_mse_check = compute_mse_pred(best, pieces, last_piece, X, pred)
                improvements += 1
                elapsed = time.time() - sa_start
                print(f"  iter {iters}: grad_norm={best_grad:.4f}, mse={best_mse_check:.6f} "
                      f"(T={T:.5f}, {elapsed:.1f}s)")
                best_mse = best_mse_check

        iters += 1

        if (iters % 500) == 0:
            elapsed = time.time() - sa_start
            curr_mse_check = compute_mse_pred(current, pieces, last_piece, X, pred)
            print(f"  [checkpoint {iters}] grad={current_grad:.4f} mse={curr_mse_check:.6f} "
                  f"best_grad={best_grad:.4f} T={T:.5f} ({elapsed:.1f}s)", flush=True)

    # Final validation
    print(f"\n--- Results ---", flush=True)
    final_grad, final_loss = compute_grad_norm(best, pieces, last_piece, X, true)
    final_mse = compute_mse_pred(best, pieces, last_piece, X, pred)
    final_mse_full = compute_mse_pred(best, pieces, last_piece, X_full, pred_full)

    print(f"SA iters: {iters}, improvements: {improvements}")
    print(f"Starting: grad_norm={base_grad:.4f}, mse_pred={base_mse:.6f}")
    print(f"Final:    grad_norm={final_grad:.4f}, mse_pred={final_mse:.6f}")
    print(f"Full 10K MSE: {final_mse_full:.6f}")

    if final_mse_full < base_mse:
        final_perm = []
        for inp_idx, out_idx in best:
            final_perm.extend([inp_idx, out_idx])
        final_perm.append(last_piece)
        print(f"\n*** IMPROVED! MSE: {base_mse:.6f} → {final_mse_full:.6f} ***")
        print(f"permutation: {','.join(map(str, final_perm))}")
    else:
        print(f"\nNo MSE improvement (gradient landscape aligned with MSE)")

    # Count changes from original
    orig_set = set(blocks)
    best_set = set(best)
    n_same = len(orig_set & best_set)
    print(f"Blocks matching original: {n_same}/48")

    total_time = time.time() - t0
    print(f"Total time: {total_time:.1f}s")


if __name__ == "__main__":
    main()

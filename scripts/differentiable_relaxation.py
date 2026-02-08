"""
Idea K: Differentiable Relaxation for Neural Network Reassembly

Represent block assignment as continuous doubly-stochastic matrices
(via Sinkhorn projection). Optimize with backprop through the full
48-block chain. The only approach using gradient information.

Usage: python3 scripts/differentiable_relaxation.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

DEVICE = 'cpu'


def load_pieces():
    pieces = []
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location=DEVICE, weights_only=True)
        pieces.append((sd['weight'].float(), sd['bias'].float()))
    inp_idx = sorted([i for i, (w, _) in enumerate(pieces) if w.shape == (96, 48)])
    out_idx = sorted([i for i, (w, _) in enumerate(pieces) if w.shape == (48, 96)])
    last_idx = [i for i, (w, _) in enumerate(pieces) if w.shape == (1, 48)][0]
    return pieces, inp_idx, out_idx, last_idx


def load_data():
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48], device=DEVICE)
    y = torch.tensor(data[:, 48], device=DEVICE)
    return X, y


def sinkhorn(log_alpha, tau=1.0, n_iters=20):
    """Sinkhorn normalization: project to doubly-stochastic matrix."""
    M = log_alpha / tau
    for _ in range(n_iters):
        M = M - torch.logsumexp(M, dim=1, keepdim=True)
        M = M - torch.logsumexp(M, dim=0, keepdim=True)
    return torch.exp(M)


def forward_hard(X, pairs, pieces, last_idx):
    """Standard discrete forward pass for evaluation."""
    x = X
    for inp_i, out_i in pairs:
        iw, ib = pieces[inp_i]
        ow, ob = pieces[out_i]
        x = x + F.linear(F.relu(F.linear(x, iw, ib)), ow, ob)
    lw, lb = pieces[last_idx]
    return F.linear(x, lw, lb).squeeze(-1)


def forward_soft(X, A, B, inp_W, inp_b, out_W, out_b, last_w, last_b):
    """Forward pass with soft assignment matrices.

    A[pos, j] = weight of inp piece j at position pos
    B[pos, k] = weight of out piece k at position pos
    """
    x = X
    for pos in range(48):
        a = A[pos]  # (n_inp,)
        b = B[pos]  # (n_out,)

        # Weighted combination of weight matrices
        iw = torch.einsum('j,jhw->hw', a, inp_W)  # (96, 48)
        ib = torch.einsum('j,jh->h', a, inp_b)    # (96,)
        ow = torch.einsum('j,jhw->hw', b, out_W)  # (48, 96)
        ob = torch.einsum('j,jh->h', b, out_b)    # (48,)

        x = x + F.linear(F.relu(F.linear(x, iw, ib)), ow, ob)

    return F.linear(x, last_w, last_b).squeeze(-1)


def round_to_permutation(soft_matrix):
    """Round doubly-stochastic matrix to permutation via Hungarian."""
    cost = -soft_matrix.detach().cpu().numpy()
    _, col_ind = linear_sum_assignment(cost)
    return col_ind


def parse_current_best():
    """Read current best permutation from best_solution.txt."""
    path = os.path.join(ROOT, "best_solution.txt")
    with open(path, 'r') as f:
        for line in f:
            if line.startswith("permutation:"):
                return list(map(int, line.split(":")[1].strip().split(',')))
    raise ValueError("No permutation found in best_solution.txt")


def main():
    print("=" * 70)
    print("IDEA K: DIFFERENTIABLE RELAXATION")
    print("=" * 70)

    # Load data
    pieces, inp_idx, out_idx, last_idx = load_pieces()
    X_full, y_full = load_data()
    print(f"Pieces: {len(inp_idx)} inp, {len(out_idx)} out, last={last_idx}")
    print(f"Data: {X_full.shape[0]} samples, {X_full.shape[1]} features")

    # Stack weight matrices for efficient einsum
    inp_W = torch.stack([pieces[i][0] for i in inp_idx])  # (48, 96, 48)
    inp_b = torch.stack([pieces[i][1] for i in inp_idx])   # (48, 96)
    out_W = torch.stack([pieces[i][0] for i in out_idx])  # (48, 48, 96)
    out_b = torch.stack([pieces[i][1] for i in out_idx])   # (48, 48)
    last_w, last_b = pieces[last_idx]

    # Index maps: piece_id -> position in inp_idx/out_idx arrays
    inp_id_to_j = {pid: j for j, pid in enumerate(inp_idx)}
    out_id_to_j = {pid: j for j, pid in enumerate(out_idx)}

    # Parse current best solution
    perm = parse_current_best()
    current_pairs = []
    for pos in range(48):
        current_pairs.append((perm[2 * pos], perm[2 * pos + 1]))

    # Verify initial MSE
    with torch.no_grad():
        pred_init = forward_hard(X_full, current_pairs, pieces, last_idx)
        init_mse = F.mse_loss(pred_init, y_full).item()
    print(f"Initial hard MSE (current best): {init_mse:.6f}")

    # Initialize log_A, log_B from current solution
    INIT_LOGIT = 5.0
    init_A = torch.zeros(48, len(inp_idx))
    init_B = torch.zeros(48, len(out_idx))
    for pos in range(48):
        inp_piece, out_piece = current_pairs[pos]
        init_A[pos, inp_id_to_j[inp_piece]] = INIT_LOGIT
        init_B[pos, out_id_to_j[out_piece]] = INIT_LOGIT

    log_A = init_A.clone().requires_grad_(True)
    log_B = init_B.clone().requires_grad_(True)

    # Subsample for training speed
    N_SUB = 2000
    torch.manual_seed(42)
    sub_idx = torch.randperm(X_full.shape[0])[:N_SUB]
    X_sub = X_full[sub_idx]
    y_sub = y_full[sub_idx]

    # Hyperparameters
    TAU_START = 0.5
    TAU_END = 0.05
    LR = 0.01
    N_EPOCHS = 1000
    EVAL_EVERY = 50
    SINKHORN_ITERS = 20

    optimizer = torch.optim.Adam([log_A, log_B], lr=LR)
    scheduler = None  # rely on tau annealing

    best_hard_mse = init_mse
    best_pairs = current_pairs[:]
    best_epoch = -1

    print(f"\nOptimization: {N_EPOCHS} epochs, tau {TAU_START}->{TAU_END}, "
          f"lr={LR}, subsample={N_SUB}")
    print("-" * 70)

    t0 = time.time()

    for epoch in range(N_EPOCHS):
        # Temperature annealing (exponential)
        frac = epoch / max(N_EPOCHS - 1, 1)
        tau = TAU_START * (TAU_END / TAU_START) ** frac

        # Sinkhorn projection
        A = sinkhorn(log_A, tau=tau, n_iters=SINKHORN_ITERS)
        B = sinkhorn(log_B, tau=tau, n_iters=SINKHORN_ITERS)

        # Forward + loss
        pred = forward_soft(X_sub, A, B, inp_W, inp_b, out_W, out_b,
                            last_w, last_b)
        loss = F.mse_loss(pred, y_sub)

        # Backward
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([log_A, log_B], max_norm=10.0)
        optimizer.step()

        # Logging
        if epoch % 20 == 0:
            elapsed = time.time() - t0
            with torch.no_grad():
                A_sharp = sinkhorn(log_A, tau=0.01, n_iters=30)
                max_probs = A_sharp.max(dim=1).values
                sharpness = max_probs.mean().item()
            grad_A_norm = log_A.grad.norm().item() if log_A.grad is not None else 0
            grad_B_norm = log_B.grad.norm().item() if log_B.grad is not None else 0
            print(f"Epoch {epoch:4d} | tau={tau:.4f} | soft_MSE={loss.item():.6f} "
                  f"| sharpness={sharpness:.4f} | grad_A={grad_A_norm:.4f} "
                  f"| grad_B={grad_B_norm:.4f} | {elapsed:.1f}s")

        # Periodic hard evaluation
        if (epoch + 1) % EVAL_EVERY == 0 or epoch == N_EPOCHS - 1:
            with torch.no_grad():
                A_eval = sinkhorn(log_A, tau=0.01, n_iters=30)
                B_eval = sinkhorn(log_B, tau=0.01, n_iters=30)

                perm_A = round_to_permutation(A_eval)
                perm_B = round_to_permutation(B_eval)

                # Convert to piece IDs
                test_pairs = []
                for pos in range(48):
                    test_pairs.append((inp_idx[perm_A[pos]], out_idx[perm_B[pos]]))

                # Full-data evaluation
                pred_hard = forward_hard(X_full, test_pairs, pieces, last_idx)
                hard_mse = F.mse_loss(pred_hard, y_full).item()

                # Count changes from init
                n_inp_changed = sum(1 for p in range(48)
                                    if test_pairs[p][0] != current_pairs[p][0])
                n_out_changed = sum(1 for p in range(48)
                                    if test_pairs[p][1] != current_pairs[p][1])

                print(f"  >>> HARD MSE (full): {hard_mse:.6f} | "
                      f"inp changed: {n_inp_changed}/48, "
                      f"out changed: {n_out_changed}/48")

                if hard_mse < best_hard_mse:
                    improvement = best_hard_mse - hard_mse
                    best_hard_mse = hard_mse
                    best_pairs = test_pairs[:]
                    best_epoch = epoch
                    print(f"  *** NEW BEST: {hard_mse:.6f} "
                          f"(improved by {improvement:.6f}) ***")

                    # Show which positions changed
                    for p in range(48):
                        if test_pairs[p] != current_pairs[p]:
                            print(f"      pos {p}: {current_pairs[p]} -> {test_pairs[p]}")

    # Final report
    elapsed = time.time() - t0
    print("\n" + "=" * 70)
    print("FINAL RESULTS")
    print(f"Initial MSE:   {init_mse:.6f}")
    print(f"Best hard MSE: {best_hard_mse:.6f} (epoch {best_epoch})")
    print(f"Improvement:   {init_mse - best_hard_mse:.6f}")
    print(f"Time:          {elapsed:.1f}s")

    # Print best permutation
    perm_out = []
    for inp_i, out_i in best_pairs:
        perm_out.extend([inp_i, out_i])
    perm_out.append(last_idx)

    # Validate
    assert len(perm_out) == 97, f"Expected 97, got {len(perm_out)}"
    assert len(set(perm_out)) == 97, f"Duplicates! {97 - len(set(perm_out))} dupes"
    assert perm_out[-1] == 85, f"Last piece should be 85, got {perm_out[-1]}"

    print(f"\nBest permutation:")
    print(','.join(map(str, perm_out)))
    print("Permutation valid!")

    # === Phase 2: Try different tau schedules if Phase 1 didn't improve ===
    if best_hard_mse >= init_mse - 1e-6:
        print("\n" + "=" * 70)
        print("Phase 1 didn't improve. Trying alternative strategies...")
        print("=" * 70)

        # Strategy: Higher tau (more exploration), longer training
        for strategy_name, tau_s, tau_e, lr, n_ep in [
            ("high_tau", 2.0, 0.1, 0.005, 500),
            ("very_high_tau", 5.0, 0.2, 0.001, 500),
        ]:
            print(f"\n--- Strategy: {strategy_name} (tau {tau_s}->{tau_e}, lr={lr}) ---")

            log_A2 = init_A.clone().requires_grad_(True)
            log_B2 = init_B.clone().requires_grad_(True)
            opt2 = torch.optim.Adam([log_A2, log_B2], lr=lr)

            for epoch in range(n_ep):
                frac = epoch / max(n_ep - 1, 1)
                tau = tau_s * (tau_e / tau_s) ** frac

                A = sinkhorn(log_A2, tau=tau, n_iters=SINKHORN_ITERS)
                B = sinkhorn(log_B2, tau=tau, n_iters=SINKHORN_ITERS)

                pred = forward_soft(X_sub, A, B, inp_W, inp_b, out_W, out_b,
                                    last_w, last_b)
                loss = F.mse_loss(pred, y_sub)

                opt2.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_([log_A2, log_B2], max_norm=10.0)
                opt2.step()

                if epoch % 100 == 0:
                    print(f"  Epoch {epoch:4d} | tau={tau:.4f} | "
                          f"soft_MSE={loss.item():.6f}")

            # Evaluate
            with torch.no_grad():
                A_eval = sinkhorn(log_A2, tau=0.01, n_iters=30)
                B_eval = sinkhorn(log_B2, tau=0.01, n_iters=30)
                perm_A = round_to_permutation(A_eval)
                perm_B = round_to_permutation(B_eval)
                test_pairs = [(inp_idx[perm_A[p]], out_idx[perm_B[p]])
                              for p in range(48)]
                pred_hard = forward_hard(X_full, test_pairs, pieces, last_idx)
                hard_mse = F.mse_loss(pred_hard, y_full).item()

                n_changed = sum(1 for p in range(48)
                                if test_pairs[p] != current_pairs[p])
                print(f"  Hard MSE: {hard_mse:.6f} | changed: {n_changed}/48")

                if hard_mse < best_hard_mse:
                    best_hard_mse = hard_mse
                    best_pairs = test_pairs[:]
                    print(f"  *** NEW BEST: {hard_mse:.6f} ***")

                    perm_out = []
                    for inp_i, out_i in best_pairs:
                        perm_out.extend([inp_i, out_i])
                    perm_out.append(last_idx)
                    print(','.join(map(str, perm_out)))

    print(f"\n=== DONE. Best MSE: {best_hard_mse:.6f} ===")


if __name__ == '__main__':
    main()

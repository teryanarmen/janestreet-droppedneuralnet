"""Greedy Insert + Simulated Annealing solver (Ideas C+D from CLAUDE.md).

Phase 1 — Greedy Insert: Build chain by trying each new block at every
position (0..k), not just appending. Strictly better than oracle greedy.

Phase 2 — Simulated Annealing: Starting from greedy insert solution, apply
random mutations (block swaps, pairing swaps, subsequence reversals) with
Metropolis acceptance. This allows escaping local minima.

Key innovation: We also mutate pairings (swap which inp goes with which out),
not just block ordering. This may break the ~0.5 plateau.

Usage: python3 scripts/sa_solver.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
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
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def forward_chain(X, pairs, pieces, last_sd):
    """Run X through a chain of (inp, out) pairs, then LastLayer."""
    x = X
    for inp_idx, out_idx in pairs:
        h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
        h = F.relu(h)
        h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
        x = x + h
    return F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)


def compute_mse(output, pred):
    return ((output - pred) ** 2).mean().item()


def fast_mse(X, pairs, pieces, last_sd, pred):
    """Compute MSE for a full chain."""
    output = forward_chain(X, pairs, pieces, last_sd)
    return compute_mse(output, pred)


# ─── Phase 1: Greedy Insert ───────────────────────────────────────────

@torch.no_grad()
def greedy_insert(pieces, inp_pieces, out_pieces, last_piece, X, pred):
    """Build chain by trying each new block at every insertion position."""
    last_sd = pieces[last_piece]
    used_inp = set()
    used_out = set()
    pairs = []  # list of (inp_idx, out_idx)

    for step in range(48):
        avail_inp = [i for i in inp_pieces if i not in used_inp]
        avail_out = [o for o in out_pieces if o not in used_out]

        best_mse = float('inf')
        best_pos = None
        best_pair = None

        # Try inserting at each position
        for pos in range(len(pairs) + 1):
            for inp_i in avail_inp:
                for out_i in avail_out:
                    test_pairs = pairs[:pos] + [(inp_i, out_i)] + pairs[pos:]
                    m = fast_mse(X, test_pairs, pieces, last_sd, pred)
                    if m < best_mse:
                        best_mse = m
                        best_pos = pos
                        best_pair = (inp_i, out_i)

        pairs = pairs[:best_pos] + [best_pair] + pairs[best_pos:]
        used_inp.add(best_pair[0])
        used_out.add(best_pair[1])
        print(f"  Step {step+1:>2d}/48: Insert ({best_pair[0]:>2d},{best_pair[1]:>2d}) "
              f"at pos {best_pos}, MSE={best_mse:.6f}", flush=True)

        # Save progress periodically
        if (step + 1) % 8 == 0 or step == 47:
            save_if_best(pairs, best_mse, last_piece, "greedy_insert")

    return pairs, best_mse


# ─── Phase 2: Simulated Annealing ─────────────────────────────────────

@torch.no_grad()
def simulated_annealing(pairs, pieces, last_piece, X, pred,
                        n_iters=5000, t_start=0.5, t_end=0.0001,
                        seed=42):
    """SA with block swaps, pairing swaps, and subsequence reversals."""
    random.seed(seed)
    last_sd = pieces[last_piece]
    current_pairs = list(pairs)
    current_mse = fast_mse(X, current_pairs, pieces, last_sd, pred)
    best_pairs = list(current_pairs)
    best_mse = current_mse

    n_accepted = 0
    n_improved = 0
    moves_since_improve = 0
    window = 100  # for acceptance rate tracking
    recent_accepts = []

    print(f"\n=== Simulated Annealing ({n_iters} iters) ===")
    print(f"  Initial MSE: {current_mse:.6f}")
    print(f"  Temperature: {t_start} → {t_end}")

    for it in range(n_iters):
        # Exponential temperature decay
        t = t_start * (t_end / t_start) ** (it / max(n_iters - 1, 1))

        # Pick a random move type
        move_type = random.random()
        candidate = list(current_pairs)

        if move_type < 0.4:
            # Swap two blocks (ordering)
            i, j = random.sample(range(48), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif move_type < 0.65:
            # Swap inp layers between two blocks (pairing mutation)
            i, j = random.sample(range(48), 2)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_j, out_i)
            candidate[j] = (inp_i, out_j)
        elif move_type < 0.85:
            # Swap out layers between two blocks (pairing mutation)
            i, j = random.sample(range(48), 2)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_i, out_j)
            candidate[j] = (inp_j, out_i)
        else:
            # Reverse a subsequence (ordering)
            i, j = sorted(random.sample(range(48), 2))
            candidate[i:j+1] = reversed(candidate[i:j+1])

        cand_mse = fast_mse(X, candidate, pieces, last_sd, pred)
        delta = cand_mse - current_mse

        # Metropolis acceptance
        if delta < 0 or random.random() < math.exp(-delta / t):
            current_pairs = candidate
            current_mse = cand_mse
            n_accepted += 1
            recent_accepts.append(1)

            if current_mse < best_mse:
                best_pairs = list(current_pairs)
                best_mse = current_mse
                n_improved += 1
                moves_since_improve = 0
                print(f"  new best: {best_mse:.6f}")
        else:
            recent_accepts.append(0)
            moves_since_improve += 1

        if len(recent_accepts) > window:
            recent_accepts.pop(0)

        # Periodic logging
        if (it + 1) % 100 == 0:
            accept_rate = sum(recent_accepts) / len(recent_accepts) * 100
            print(f"  [{it+1:>5d}] best={best_mse:.6f}  curr={current_mse:.6f}  "
                  f"delta={delta:.6f}  T={t:.6f}  accept={accept_rate:.1f}%  "
                  f"moves_since_improve={moves_since_improve}", flush=True)

        # Save progress periodically
        if (it + 1) % 500 == 0:
            save_if_best(best_pairs, best_mse, last_piece, "sa_solver")

    print(f"\n  Final best MSE: {best_mse:.6f}")
    print(f"  Total accepted: {n_accepted}/{n_iters} ({100*n_accepted/n_iters:.1f}%)")
    print(f"  Total improvements: {n_improved}")

    return best_pairs, best_mse


# ─── Utility ──────────────────────────────────────────────────────────

def pairs_to_permutation(pairs, last_piece):
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return perm


def load_best_mse():
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, 'r') as f:
            for line in f:
                if line.startswith("mse:"):
                    return float(line.split(":")[1].strip())
    return float('inf')


def save_if_best(pairs, mse, last_piece, method):
    current_best = load_best_mse()
    if mse < current_best:
        perm = pairs_to_permutation(pairs, last_piece)
        with open(BEST_PATH, 'w') as f:
            f.write(f"mse: {mse}\n")
            f.write(f"method: {method}\n")
            f.write(f"permutation: {','.join(map(str, perm))}\n")
        print(f"  ** Saved new best: MSE={mse:.6f} (was {current_best:.6f})")


def load_existing_solution(pieces, inp_pieces, out_pieces, last_piece):
    """Load the current best solution as pairs for SA initialization."""
    if not os.path.exists(BEST_PATH):
        return None, float('inf')
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    if perm is None:
        return None, float('inf')
    # Convert permutation to pairs
    pairs = []
    for k in range(0, len(perm) - 1, 2):
        pairs.append((perm[k], perm[k+1]))
    return pairs, mse


if __name__ == "__main__":
    print("=== SA Solver (Greedy Insert + Simulated Annealing) ===\n")
    t0 = time.time()

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X, pred = load_data()

    # Phase 1: Greedy Insert
    # This is slow (~48 * 48 * 48 * 48 forward passes for early steps)
    # so first check if we already have a decent solution to start from
    existing_pairs, existing_mse = load_existing_solution(
        pieces, inp_pieces, out_pieces, last_piece)

    if existing_mse < 2.0:
        print(f"Using existing solution (MSE={existing_mse:.6f}) as SA starting point.")
        print("Skipping greedy insert phase.\n")
        pairs = existing_pairs
        init_mse = existing_mse
    else:
        print("Phase 1: Greedy Insert")
        print("(This is slow — trying all positions × all pairs at each step)")
        pairs, init_mse = greedy_insert(
            pieces, inp_pieces, out_pieces, last_piece, X, pred)
        print(f"\nGreedy insert MSE: {init_mse:.6f}")

    # Phase 2: Simulated Annealing — long run with gentle temperature
    best_pairs, best_mse = simulated_annealing(
        pairs, pieces, last_piece, X, pred,
        n_iters=10000, t_start=0.08, t_end=0.00001,
        seed=123)

    # Final save
    save_if_best(best_pairs, best_mse, last_piece, "sa_solver")

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s")
    perm = pairs_to_permutation(best_pairs, last_piece)
    print(f"Final permutation: {','.join(map(str, perm))}")

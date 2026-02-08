#!/usr/bin/env python3
"""Optimized SA with prefix caching + steepest-descent local search.

Key improvements over sa_solver.py / fast_multistart_sa.py:
1. Prefix caching: only recompute from swap point (~2x faster per iteration)
2. Steepest-descent phase: try ALL 1128 block swaps + 1128 inp swaps + 1128 out
   swaps each step, pick the single best. Exhaust greedy improvements before SA.
3. Longer SA (100K+ iters) with better temperature schedule
4. Multiple rounds with reheating
5. Full 10K data (accurate MSE, no subsampling noise)

Usage: python3 scripts/optimized_sa.py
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
                        map_location="cpu", weights_only=True)
        pieces[i] = sd
    inp_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (96, 48))
    out_ids = sorted(i for i, sd in pieces.items() if sd["weight"].shape == (48, 96))
    last_id = [i for i, sd in pieces.items() if sd["weight"].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last_id


def load_data():
    import csv
    with open(CSV_PATH, "r") as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_best_solution():
    if not os.path.exists(BEST_PATH):
        return float("inf"), None
    with open(BEST_PATH, "r") as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]
    return mse, pairs


def save_solution(pairs, last_id, mse, method):
    # Read current best to avoid overwriting a better solution from another process
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH, "r") as f:
            for line in f:
                if line.startswith("mse:"):
                    current_best = float(line.split(":")[1].strip())
                    if mse >= current_best:
                        return
    perm = []
    for a, b in pairs:
        perm.extend([a, b])
    perm.append(last_id)
    with open(BEST_PATH, "w") as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, perm))}\n")
    print(f"  ** SAVED: MSE={mse:.6f} ({method})")


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]["weight"], pieces[inp_idx]["bias"])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]["weight"], pieces[out_idx]["bias"])
    return x + h


class ChainState:
    """Maintains prefix-cached state for fast swap evaluation."""

    def __init__(self, pairs, pieces, last_sd, X, pred):
        self.pairs = [list(p) for p in pairs]
        self.pieces = pieces
        self.last_sd = last_sd
        self.X = X
        self.pred = pred

        # prefix[k] = activation BEFORE block k (prefix[0] = X, prefix[48] = final)
        self.prefix = [None] * 49
        self._recompute_all()

    def _recompute_all(self):
        self.prefix[0] = self.X
        x = self.X
        for k in range(48):
            x = block_forward(x, self.pieces, self.pairs[k][0], self.pairs[k][1])
            self.prefix[k + 1] = x
        out = F.linear(self.prefix[48], self.last_sd["weight"], self.last_sd["bias"]).squeeze(-1)
        self.mse = ((out - self.pred) ** 2).mean().item()

    def _recompute_from(self, pos):
        """Recompute prefix[pos+1..48] and MSE."""
        x = self.prefix[pos]
        for k in range(pos, 48):
            x = block_forward(x, self.pieces, self.pairs[k][0], self.pairs[k][1])
            self.prefix[k + 1] = x
        out = F.linear(x, self.last_sd["weight"], self.last_sd["bias"]).squeeze(-1)
        self.mse = ((out - self.pred) ** 2).mean().item()

    def _compute_mse_from(self, pos):
        """Compute MSE if chain were recomputed from pos, WITHOUT modifying state."""
        x = self.prefix[pos]
        for k in range(pos, 48):
            x = block_forward(x, self.pieces, self.pairs[k][0], self.pairs[k][1])
        out = F.linear(x, self.last_sd["weight"], self.last_sd["bias"]).squeeze(-1)
        return ((out - self.pred) ** 2).mean().item()

    def try_swap_blocks(self, i, j):
        """Evaluate MSE after swapping blocks i and j (no state change)."""
        self.pairs[i], self.pairs[j] = self.pairs[j], self.pairs[i]
        mse = self._compute_mse_from(min(i, j))
        self.pairs[i], self.pairs[j] = self.pairs[j], self.pairs[i]
        return mse

    def try_swap_inp(self, i, j):
        """Evaluate MSE after swapping inp layers of blocks i and j."""
        self.pairs[i][0], self.pairs[j][0] = self.pairs[j][0], self.pairs[i][0]
        mse = self._compute_mse_from(min(i, j))
        self.pairs[i][0], self.pairs[j][0] = self.pairs[j][0], self.pairs[i][0]
        return mse

    def try_swap_out(self, i, j):
        """Evaluate MSE after swapping out layers of blocks i and j."""
        self.pairs[i][1], self.pairs[j][1] = self.pairs[j][1], self.pairs[i][1]
        mse = self._compute_mse_from(min(i, j))
        self.pairs[i][1], self.pairs[j][1] = self.pairs[j][1], self.pairs[i][1]
        return mse

    def apply_swap_blocks(self, i, j):
        """Actually apply block swap and update cached state."""
        self.pairs[i], self.pairs[j] = self.pairs[j], self.pairs[i]
        self._recompute_from(min(i, j))

    def apply_swap_inp(self, i, j):
        self.pairs[i][0], self.pairs[j][0] = self.pairs[j][0], self.pairs[i][0]
        self._recompute_from(min(i, j))

    def apply_swap_out(self, i, j):
        self.pairs[i][1], self.pairs[j][1] = self.pairs[j][1], self.pairs[i][1]
        self._recompute_from(min(i, j))

    def get_pairs(self):
        return [tuple(p) for p in self.pairs]


# ===== PHASE 1: STEEPEST DESCENT =====

@torch.no_grad()
def steepest_descent(state, max_rounds=100):
    """Exhaustive local search: try ALL swaps each round, apply the best."""
    print(f"\n=== Steepest Descent (max {max_rounds} rounds) ===")
    print(f"  Start: MSE={state.mse:.6f}")
    t0 = time.time()

    for rnd in range(max_rounds):
        best_delta = 0  # Only accept improvements
        best_move = None
        current = state.mse

        # Try all block swaps
        for i in range(48):
            for j in range(i + 1, 48):
                mse = state.try_swap_blocks(i, j)
                delta = mse - current
                if delta < best_delta:
                    best_delta = delta
                    best_move = ("block", i, j, mse)

        # Try all inp swaps
        for i in range(48):
            for j in range(i + 1, 48):
                mse = state.try_swap_inp(i, j)
                delta = mse - current
                if delta < best_delta:
                    best_delta = delta
                    best_move = ("inp", i, j, mse)

        # Try all out swaps
        for i in range(48):
            for j in range(i + 1, 48):
                mse = state.try_swap_out(i, j)
                delta = mse - current
                if delta < best_delta:
                    best_delta = delta
                    best_move = ("out", i, j, mse)

        if best_move is None:
            print(f"  Round {rnd}: no improving move found. Local optimum reached.")
            break

        # Apply the best move
        move_type, i, j, new_mse = best_move
        if move_type == "block":
            state.apply_swap_blocks(i, j)
        elif move_type == "inp":
            state.apply_swap_inp(i, j)
        else:
            state.apply_swap_out(i, j)

        elapsed = time.time() - t0
        print(f"  Round {rnd:>2d}: {move_type}_swap({i},{j})  "
              f"MSE={state.mse:.6f} (delta={best_delta:.6f}, {elapsed:.0f}s)")

    total = time.time() - t0
    print(f"  Steepest descent done: MSE={state.mse:.6f} ({total:.0f}s)")
    return state


# ===== PHASE 2: SIMULATED ANNEALING =====

@torch.no_grad()
def simulated_annealing(state, n_iters=100000, T_start=0.2, T_end=0.00001,
                        seed=42, label="SA"):
    print(f"\n=== {label}: {n_iters} iters, T={T_start}→{T_end} ===")
    print(f"  Start: MSE={state.mse:.6f}")
    t0 = time.time()
    random.seed(seed)

    current_mse = state.mse
    best_mse = current_mse
    best_pairs = state.get_pairs()

    T = T_start
    T_decay = (T_end / T_start) ** (1.0 / n_iters)
    accepted = 0
    improved = 0
    move_stats = {m: [0, 0] for m in ["block", "inp", "out"]}

    for it in range(n_iters):
        # Pick two distinct positions (bias toward nearby swaps for finer moves)
        if random.random() < 0.3:
            # Nearby swap (within 8 positions)
            i = random.randint(0, 47)
            offset = random.randint(1, min(8, 47))
            j = (i + offset) % 48
        else:
            i = random.randint(0, 47)
            j = random.randint(0, 46)
            if j >= i:
                j += 1
        if i > j:
            i, j = j, i

        # Save for rollback
        old_i = list(state.pairs[i])
        old_j = list(state.pairs[j])

        # Choose move type
        r = random.random()
        if r < 0.45:
            move = "block"
            state.pairs[i], state.pairs[j] = state.pairs[j], state.pairs[i]
        elif r < 0.70:
            move = "inp"
            state.pairs[i][0], state.pairs[j][0] = state.pairs[j][0], state.pairs[i][0]
        else:
            move = "out"
            state.pairs[i][1], state.pairs[j][1] = state.pairs[j][1], state.pairs[i][1]

        move_stats[move][0] += 1

        # Compute new MSE from swap point (prefix cached!)
        new_mse = state._compute_mse_from(i)
        delta = new_mse - current_mse

        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-12)):
            # Accept — update cached prefix
            state._recompute_from(i)
            state.mse = new_mse
            current_mse = new_mse
            accepted += 1
            move_stats[move][1] += 1

            if new_mse < best_mse:
                best_mse = new_mse
                best_pairs = state.get_pairs()
                improved += 1
                if improved <= 50 or improved % 100 == 0:
                    print(f"    new best: {best_mse:.6f} (iter {it}, {move})")
        else:
            # Reject — restore pairs
            state.pairs[i] = old_i
            state.pairs[j] = old_j

        T *= T_decay

        if (it + 1) % 10000 == 0:
            rate = accepted / (it + 1) * 100
            elapsed = time.time() - t0
            print(f"  [{it+1:>6d}] best={best_mse:.6f} curr={current_mse:.6f} "
                  f"T={T:.6f} accept={rate:.1f}% improved={improved} ({elapsed:.0f}s)")

    # Restore best state
    state.pairs = [list(p) for p in best_pairs]
    state._recompute_all()

    total = time.time() - t0
    print(f"  {label} done: best={best_mse:.6f} ({total:.0f}s)")
    for m, (att, acc) in move_stats.items():
        if att > 0:
            print(f"    {m}: {att} tried, {acc} accepted ({acc/att*100:.1f}%)")
    return state


# ===== MAIN =====

@torch.no_grad()
def main():
    pieces, inp_ids, out_ids, last_id = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_id]

    print(f"Data: {len(X)} rows, LastLayer=piece {last_id}")

    existing_mse, existing_pairs = load_best_solution()
    print(f"Current best: MSE={existing_mse:.6f}")

    if existing_pairs is None:
        print("No existing solution. Run oracle_greedy.py first.")
        return

    # Initialize cached state
    state = ChainState(existing_pairs, pieces, last_sd, X, pred)
    print(f"Verified MSE: {state.mse:.6f}")

    global_best_mse = existing_mse
    global_best_pairs = existing_pairs

    def maybe_save(label):
        nonlocal global_best_mse, global_best_pairs
        if state.mse < global_best_mse:
            global_best_mse = state.mse
            global_best_pairs = state.get_pairs()
            save_solution(global_best_pairs, last_id, global_best_mse, label)

    # Phase 1: Steepest descent to local optimum
    steepest_descent(state, max_rounds=100)
    maybe_save("steepest_descent")

    # Phase 2: SA with reheating rounds
    for rnd in range(5):
        T_start = 0.3 * (0.6 ** rnd)  # 0.3, 0.18, 0.108, 0.065, 0.039
        iters = 50000
        state = simulated_annealing(
            state, n_iters=iters, T_start=T_start, T_end=0.00001,
            seed=42 + rnd * 1000, label=f"SA-round{rnd}"
        )
        maybe_save(f"optimized_sa_round{rnd}")

        # Steepest descent after each SA round to reach local optimum
        steepest_descent(state, max_rounds=50)
        maybe_save(f"sd_after_round{rnd}")

    print(f"\n=== FINAL: MSE={global_best_mse:.6f} ===")


if __name__ == "__main__":
    main()

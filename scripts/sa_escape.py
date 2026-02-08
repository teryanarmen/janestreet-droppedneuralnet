#!/usr/bin/env python3
"""SA escape: break out of local minima found by greedy/window search.

Starts from current best solution. Uses prefix-cached SA to efficiently
explore, then calls window_search to exploit. Cycles SA→window repeatedly.

Key innovations vs sa_solver.py:
1. Prefix caching: ~2x speedup per SA iteration
2. Cycling: SA (explore) → window search (exploit) → SA → ...
3. Longer runs from better starting point
4. Focused move types based on what local search can't find

Usage: python3 scripts/sa_escape.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
import random
import math
import itertools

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


def load_best():
    with open(BEST_PATH, "r") as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]
    return mse, pairs


def save_best(pairs, last_id, mse, method):
    cur = float("inf")
    if os.path.exists(BEST_PATH):
        with open(BEST_PATH) as f:
            for line in f:
                if line.startswith("mse:"):
                    cur = float(line.split(":")[1].strip())
    if mse >= cur:
        return False
    perm = []
    for a, b in pairs:
        perm.extend([a, b])
    perm.append(last_id)
    with open(BEST_PATH, "w") as f:
        f.write(f"mse: {mse}\n")
        f.write(f"method: {method}\n")
        f.write(f"permutation: {','.join(map(str, perm))}\n")
    print(f"  ** SAVED: MSE={mse:.6f} ({method})")
    return True


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]["weight"], pieces[inp_idx]["bias"])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]["weight"], pieces[out_idx]["bias"])
    return x + h


def compute_prefix(X, pairs, pieces):
    """Compute prefix[k] = activation after blocks 0..k-1."""
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefix.append(x)
    return prefix


def mse_from(prefix, pos, pairs, pieces, last_sd, pred):
    """Compute MSE running blocks from position pos to end."""
    x = prefix[pos]
    for k in range(pos, len(pairs)):
        x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


# ===== SA WITH PREFIX CACHING =====

@torch.no_grad()
def sa_phase(pairs, pieces, last_sd, X, pred,
             n_iters=50000, T_start=0.15, T_end=0.00005, seed=42):
    """SA with prefix-cached evaluation."""
    random.seed(seed)
    pairs = [list(p) for p in pairs]

    prefix = [None] * 49
    prefix[0] = X
    for k in range(48):
        prefix[k + 1] = block_forward(prefix[k], pieces, pairs[k][0], pairs[k][1])

    out = F.linear(prefix[48], last_sd["weight"], last_sd["bias"]).squeeze(-1)
    current_mse = ((out - pred) ** 2).mean().item()
    best_mse = current_mse
    best_pairs = [tuple(p) for p in pairs]

    T = T_start
    T_decay = (T_end / T_start) ** (1.0 / n_iters)
    accepted = 0
    improved = 0

    print(f"  SA: {n_iters} iters, T={T_start}→{T_end}, start MSE={current_mse:.6f}")

    for it in range(n_iters):
        # Choose positions — bias toward nearby for fine-tuning
        if random.random() < 0.25:
            i = random.randint(0, 47)
            offset = random.randint(1, min(6, 47))
            j = (i + offset) % 48
        else:
            i, j = random.sample(range(48), 2)
        if i > j:
            i, j = j, i

        old_i = list(pairs[i])
        old_j = list(pairs[j])

        r = random.random()
        if r < 0.40:
            # Swap blocks
            pairs[i], pairs[j] = pairs[j], pairs[i]
        elif r < 0.60:
            # Swap inp
            pairs[i][0], pairs[j][0] = pairs[j][0], pairs[i][0]
        elif r < 0.80:
            # Swap out
            pairs[i][1], pairs[j][1] = pairs[j][1], pairs[i][1]
        else:
            # Relocate: move block at i to position j (or vice versa)
            src = random.choice([i, j])
            dst = j if src == i else i
            block = pairs.pop(src)
            if dst > src:
                dst -= 1
            pairs.insert(dst, block)
            # Need full recompute since indices shifted
            recompute_pos = min(src, dst)
            x = prefix[recompute_pos]
            for k in range(recompute_pos, 48):
                x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
                prefix[k + 1] = x
            out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
            new_mse = ((out - pred) ** 2).mean().item()

            delta = new_mse - current_mse
            if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-12)):
                current_mse = new_mse
                accepted += 1
                if new_mse < best_mse:
                    best_mse = new_mse
                    best_pairs = [tuple(p) for p in pairs]
                    improved += 1
                    if improved <= 50 or improved % 100 == 0:
                        print(f"    best: {best_mse:.6f} (iter {it}, relocate)")
            else:
                # Undo relocate
                block = pairs.pop(dst if dst <= src else dst)
                pairs.insert(src, block)
                # Restore prefix
                x = prefix[recompute_pos]
                for k in range(recompute_pos, 48):
                    x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
                    prefix[k + 1] = x
            T *= T_decay
            continue

        # For swap moves: compute MSE from swap point
        x = prefix[i]
        suffix = []
        for k in range(i, 48):
            x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
            suffix.append(x)
        out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
        new_mse = ((out - pred) ** 2).mean().item()

        delta = new_mse - current_mse
        if delta < 0 or random.random() < math.exp(-delta / max(T, 1e-12)):
            current_mse = new_mse
            for idx, k in enumerate(range(i, 48)):
                prefix[k + 1] = suffix[idx]
            accepted += 1
            if new_mse < best_mse:
                best_mse = new_mse
                best_pairs = [tuple(p) for p in pairs]
                improved += 1
                if improved <= 50 or improved % 100 == 0:
                    print(f"    best: {best_mse:.6f} (iter {it})")
        else:
            pairs[i] = old_i
            pairs[j] = old_j

        T *= T_decay

        if (it + 1) % 10000 == 0:
            rate = accepted / (it + 1) * 100
            print(f"  [{it+1:>6d}] best={best_mse:.6f} curr={current_mse:.6f} "
                  f"T={T:.6f} accept={rate:.1f}% improved={improved}")

    print(f"  SA done: best={best_mse:.6f}, accepted={accepted}/{n_iters}")
    return best_pairs, best_mse


# ===== WINDOW SEARCH (EXPLOIT PHASE) =====

@torch.no_grad()
def window_exploit(pairs, pieces, last_sd, X, pred, max_k=5):
    """Quick window search to exploit SA discoveries."""
    pairs = list(pairs)
    prefix = compute_prefix(X, pairs, pieces)
    out = F.linear(prefix[48], last_sd["weight"], last_sd["bias"]).squeeze(-1)
    current_mse = ((out - pred) ** 2).mean().item()
    total_imp = 0

    for k in [3, 4, max_k]:
        for _ in range(5):
            n_imp = 0
            for start in range(48 - k + 1):
                window = pairs[start:start + k]
                suffix = pairs[start + k:]
                x_at = prefix[start]

                best_mse = current_mse
                best_perm = None

                for perm_idx in itertools.permutations(range(k)):
                    reordered = [window[i] for i in perm_idx]
                    x = x_at
                    for inp_i, out_i in reordered + suffix:
                        x = block_forward(x, pieces, inp_i, out_i)
                    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
                    mse = ((out - pred) ** 2).mean().item()
                    if mse < best_mse:
                        best_mse = mse
                        best_perm = perm_idx

                if best_perm is not None:
                    pairs[start:start + k] = [window[i] for i in best_perm]
                    x = prefix[start]
                    for kk in range(start, 48):
                        x = block_forward(x, pieces, pairs[kk][0], pairs[kk][1])
                        prefix[kk + 1] = x
                    current_mse = best_mse
                    n_imp += 1

            total_imp += n_imp
            if n_imp == 0:
                break

    # Also try pair-wise with re-pairing (k=2)
    for _ in range(5):
        n_imp = 0
        for start in range(47):
            w = pairs[start:start + 2]
            suffix = pairs[start + 2:]
            x_at = prefix[start]
            inps = [w[0][0], w[1][0]]
            outs = [w[0][1], w[1][1]]

            best_mse = current_mse
            best_combo = None

            for op in itertools.permutations(range(2)):
                for ip in itertools.permutations(range(2)):
                    combo = [(inps[ip[kk]], outs[op[kk]]) for kk in range(2)]
                    x = x_at
                    for inp_i, out_i in combo + suffix:
                        x = block_forward(x, pieces, inp_i, out_i)
                    out = F.linear(x, last_sd["weight"], last_sd["bias"]).squeeze(-1)
                    mse = ((out - pred) ** 2).mean().item()
                    if mse < best_mse:
                        best_mse = mse
                        best_combo = combo

            if best_combo is not None:
                pairs[start:start + 2] = best_combo
                x = prefix[start]
                for kk in range(start, 48):
                    x = block_forward(x, pieces, pairs[kk][0], pairs[kk][1])
                    prefix[kk + 1] = x
                current_mse = best_mse
                n_imp += 1

        total_imp += n_imp
        if n_imp == 0:
            break

    if total_imp > 0:
        print(f"  Window exploit: {total_imp} improvements → MSE={current_mse:.6f}")
    else:
        print(f"  Window exploit: no improvements (already at local optimum)")
    return pairs, current_mse


# ===== MAIN =====

@torch.no_grad()
def main():
    pieces, _, _, last_id = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_id]

    base_mse, base_pairs = load_best()
    print(f"=== SA Escape ===")
    print(f"  Starting: MSE={base_mse:.6f}")

    current_pairs = list(base_pairs)
    current_mse = base_mse
    global_best_mse = base_mse
    global_best_pairs = list(base_pairs)

    # Cycle: SA (explore) → window search (exploit)
    for cycle in range(10):
        print(f"\n{'='*60}")
        print(f"  Cycle {cycle}")
        print(f"{'='*60}")

        # SA phase: escape local minimum
        T_start = 0.15 * (0.7 ** cycle)  # Decrease temperature across cycles
        sa_pairs, sa_mse = sa_phase(
            current_pairs, pieces, last_sd, X, pred,
            n_iters=50000, T_start=T_start, T_end=0.00005,
            seed=42 + cycle * 1000
        )

        if sa_mse < global_best_mse:
            global_best_mse = sa_mse
            global_best_pairs = list(sa_pairs)
            save_best(global_best_pairs, last_id, global_best_mse, f"sa_escape_c{cycle}")

        # Window search: exploit
        ws_pairs, ws_mse = window_exploit(sa_pairs, pieces, last_sd, X, pred)

        if ws_mse < global_best_mse:
            global_best_mse = ws_mse
            global_best_pairs = list(ws_pairs)
            save_best(global_best_pairs, last_id, global_best_mse, f"sa_escape_ws_c{cycle}")

        current_pairs = global_best_pairs
        current_mse = global_best_mse
        print(f"  Cycle {cycle} done: MSE={current_mse:.6f}")

        # Early stop if no improvement for 2 cycles
        if cycle >= 2 and current_mse >= base_mse:
            print("  No improvement in 2 cycles, stopping.")
            break
        base_mse = current_mse

    print(f"\n=== FINAL: MSE={global_best_mse:.6f} ===")


if __name__ == "__main__":
    main()

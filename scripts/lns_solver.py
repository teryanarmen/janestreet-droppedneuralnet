"""Large Neighborhood Search (LNS) solver — v2.

Two phases:
1. Exhaustive 3-cycle search: try all C(48,3)×2 = 34K non-contiguous 3-block
   rotations. Finds coordinated 3-move improvements that single swaps miss.
2. LNS with SA repair: destroy K positions, repair with short SA (not greedy
   insert, which just reconstructs the same local minimum).

Prints results to stdout only — does NOT write to best_solution.txt.

Usage: python3 scripts/lns_solver.py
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

WEAK_POSITIONS = [1, 5, 6, 9, 15, 23, 38, 40, 42]


def log(msg):
    print(msg, flush=True)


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


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def compute_mse_full(X, pairs, pieces, last_sd, pred):
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def compute_mse_from(prefix_x, pairs, start_pos, pieces, last_sd, pred):
    """Compute MSE starting from prefix activation, running blocks from start_pos."""
    x = prefix_x
    for k in range(start_pos, len(pairs)):
        x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def compute_prefixes(X, pairs, pieces):
    """prefixes[k] = activation after blocks 0..k-1."""
    prefixes = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        prefixes.append(x)
    return prefixes


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse_val = None
    perm = None
    for line in lines:
        if line.startswith("mse:"):
            mse_val = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = [(perm[k], perm[k+1]) for k in range(0, len(perm) - 1, 2)]
    return pairs, perm[-1], mse_val


def validate_solution(pairs, last_piece, inp_pieces, out_pieces):
    inps = [p[0] for p in pairs]
    outs = [p[1] for p in pairs]
    if len(set(inps)) != 48 or len(set(outs)) != 48:
        return False
    if set(inps) != set(inp_pieces) or set(outs) != set(out_pieces):
        return False
    return True


def format_permutation(pairs, last_piece):
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return ','.join(map(str, perm))


# =============================================================================
# Phase 1: Exhaustive 3-cycle search
# =============================================================================

def apply_3cycle(pairs, cycle_type, direction, i, j, k):
    """Apply a 3-cycle mutation and return new pairs list."""
    candidate = list(pairs)
    if cycle_type == 'block':
        if direction == 0:
            candidate[i], candidate[j], candidate[k] = pairs[k], pairs[i], pairs[j]
        else:
            candidate[i], candidate[j], candidate[k] = pairs[j], pairs[k], pairs[i]
    elif cycle_type == 'inp':
        if direction == 0:
            candidate[i] = (pairs[k][0], pairs[i][1])
            candidate[j] = (pairs[i][0], pairs[j][1])
            candidate[k] = (pairs[j][0], pairs[k][1])
        else:
            candidate[i] = (pairs[j][0], pairs[i][1])
            candidate[j] = (pairs[k][0], pairs[j][1])
            candidate[k] = (pairs[i][0], pairs[k][1])
    elif cycle_type == 'out':
        if direction == 0:
            candidate[i] = (pairs[i][0], pairs[k][1])
            candidate[j] = (pairs[j][0], pairs[i][1])
            candidate[k] = (pairs[k][0], pairs[j][1])
        else:
            candidate[i] = (pairs[i][0], pairs[j][1])
            candidate[j] = (pairs[j][0], pairs[k][1])
            candidate[k] = (pairs[k][0], pairs[i][1])
    return candidate


def exhaustive_3cycles(pairs, pieces, last_sd, X_sub, pred_sub,
                       X_full, pred_full, inp_pieces, out_pieces):
    """Screen 3-cycles on subsample, verify improvements on full data."""
    n = 48
    best_pairs = list(pairs)
    best_mse_sub = compute_mse_full(X_sub, pairs, pieces, last_sd, pred_sub)
    best_mse_full = compute_mse_full(X_full, pairs, pieces, last_sd, pred_full)
    total_improvements = 0
    t0 = time.time()

    for cycle_type in ['block', 'inp', 'out']:
        improved = True
        while improved:
            improved = False
            prefixes = compute_prefixes(X_sub, best_pairs, pieces)
            # Collect top candidates from subsample screening
            candidates = []

            n_evals = 0
            for i in range(n):
                for j in range(i + 1, n):
                    for k in range(j + 1, n):
                        for direction in [0, 1]:
                            candidate = apply_3cycle(best_pairs, cycle_type,
                                                     direction, i, j, k)
                            m = compute_mse_from(prefixes[i], candidate, i,
                                                 pieces, last_sd, pred_sub)
                            n_evals += 1
                            delta = m - best_mse_sub
                            if delta < -1e-4:  # promising on subsample
                                candidates.append((delta, cycle_type, direction,
                                                    i, j, k))

                if (i + 1) % 16 == 0:
                    elapsed = time.time() - t0
                    log(f"    {cycle_type}: i={i}, evals={n_evals}, "
                        f"promising={len(candidates)}, {elapsed:.0f}s")

            # Sort candidates by subsample delta, verify top ones on full data
            candidates.sort()
            log(f"    {cycle_type}: {len(candidates)} promising candidates, "
                f"verifying on full data...")

            best_full_delta = 0.0
            best_full_move = None
            for delta_sub, ct, d, i, j, k in candidates[:50]:  # verify top 50
                candidate = apply_3cycle(best_pairs, ct, d, i, j, k)
                m_full = compute_mse_full(X_full, candidate, pieces,
                                          last_sd, pred_full)
                delta_full = m_full - best_mse_full
                if delta_full < best_full_delta - 1e-9:
                    best_full_delta = delta_full
                    best_full_move = (ct, d, i, j, k)

            if best_full_move is not None and best_full_delta < -1e-8:
                ct, d, i, j, k = best_full_move
                candidate = apply_3cycle(best_pairs, ct, d, i, j, k)
                if validate_solution(candidate, 85, inp_pieces, out_pieces):
                    best_pairs = candidate
                    best_mse_full += best_full_delta
                    best_mse_sub = compute_mse_full(X_sub, best_pairs, pieces,
                                                     last_sd, pred_sub)
                    total_improvements += 1
                    improved = True
                    log(f"  ** {ct}_3cycle({i},{j},{k}) d={d}: "
                        f"MSE_full={best_mse_full:.6f} "
                        f"(delta_full={best_full_delta:.6f})")

        log(f"  {cycle_type} 3-cycles done. Improvements: {total_improvements}")

    actual_mse = compute_mse_full(X_full, best_pairs, pieces, last_sd, pred_full)
    log(f"\n  3-cycle search complete: {total_improvements} improvements")
    log(f"  Verified MSE_full: {actual_mse:.6f}")
    return best_pairs, actual_mse


# =============================================================================
# Phase 2: LNS with SA repair
# =============================================================================

def sa_repair(pairs, destroyed_positions, pieces, last_sd, X, pred,
              n_iters=500, t_start=0.05, t_end=0.0001):
    """Short SA that only mutates blocks at/near destroyed positions.
    Unlike greedy insert, this explores beyond the local minimum."""
    current = list(pairs)
    current_mse = compute_mse_full(X, current, pieces, last_sd, pred)
    best = list(current)
    best_mse = current_mse
    n = len(current)

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / max(n_iters - 1, 1))
        candidate = list(current)
        move = random.random()

        if move < 0.5:
            # Swap two positions (at least one from destroyed set)
            i = random.choice(destroyed_positions)
            j = random.randint(0, n - 1)
            while j == i:
                j = random.randint(0, n - 1)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif move < 0.7:
            # Relocate: move a destroyed-position block to random position
            i = random.choice(destroyed_positions)
            block = candidate.pop(i)
            j = random.randint(0, n - 2)
            candidate.insert(j, block)
        elif move < 0.85:
            # Swap inp pieces between a destroyed and random position
            i = random.choice(destroyed_positions)
            j = random.randint(0, n - 1)
            while j == i:
                j = random.randint(0, n - 1)
            candidate[i] = (current[j][0], current[i][1])
            candidate[j] = (current[i][0], current[j][1])
        else:
            # Swap out pieces
            i = random.choice(destroyed_positions)
            j = random.randint(0, n - 1)
            while j == i:
                j = random.randint(0, n - 1)
            candidate[i] = (current[i][0], current[j][1])
            candidate[j] = (current[j][0], current[i][1])

        cand_mse = compute_mse_full(X, candidate, pieces, last_sd, pred)
        delta = cand_mse - current_mse

        if delta < 0 or random.random() < math.exp(-delta / max(t, 1e-10)):
            current = candidate
            current_mse = cand_mse
            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse

    return best, best_mse


def lns_with_sa(pairs, pieces, last_sd, X_sub, pred_sub, X_full, pred_full,
                inp_pieces, out_pieces, last_piece, n_iterations=200):
    """LNS: destroy random positions, repair with SA instead of greedy."""
    best_pairs = list(pairs)
    best_mse_full = compute_mse_full(X_full, pairs, pieces, last_sd, pred_full)
    best_mse_sub = compute_mse_full(X_sub, pairs, pieces, last_sd, pred_sub)
    improvements = 0
    stale = 0
    t0 = time.time()

    strategies = ['random', 'weak_biased', 'spread']

    for it in range(n_iterations):
        # Adaptive K
        if stale < 30:
            K = random.choice([5, 6, 8])
        elif stale < 80:
            K = random.choice([8, 10, 12])
        else:
            K = random.choice([12, 15, 20])

        strategy = strategies[it % len(strategies)]

        # Choose positions to destroy
        if strategy == 'weak_biased':
            n_weak = min(len(WEAK_POSITIONS), max(1, K // 2))
            chosen = random.sample(WEAK_POSITIONS, n_weak)
            pool = [i for i in range(48) if i not in chosen]
            chosen += random.sample(pool, K - len(chosen))
            positions = sorted(chosen)
        elif strategy == 'spread':
            step = 48 / K
            positions = sorted(set(min(int(i * step + random.uniform(0, step)), 47)
                                   for i in range(K)))
            while len(positions) < K:
                p = random.randint(0, 47)
                if p not in positions:
                    positions.append(p)
                    positions.sort()
        else:
            positions = sorted(random.sample(range(48), K))

        # SA repair on subsampled data (fast)
        repaired, repair_mse = sa_repair(
            best_pairs, positions, pieces, last_sd, X_sub, pred_sub,
            n_iters=500, t_start=0.1, t_end=0.0001)

        stale += 1

        if repair_mse < best_mse_sub - 1e-8:
            full_mse = compute_mse_full(X_full, repaired, pieces, last_sd, pred_full)
            if full_mse < best_mse_full - 1e-8:
                if validate_solution(repaired, last_piece, inp_pieces, out_pieces):
                    best_pairs = repaired
                    best_mse_sub = repair_mse
                    best_mse_full = full_mse
                    improvements += 1
                    stale = 0
                    elapsed = time.time() - t0
                    log(f"  [{it+1:>4d}] IMPROVED! K={K} strategy={strategy} "
                        f"MSE={best_mse_full:.6f} [{elapsed:.0f}s]")

        if (it + 1) % 25 == 0:
            elapsed = time.time() - t0
            rate = (it + 1) / elapsed
            log(f"  [{it+1:>4d}] best={best_mse_full:.6f} "
                f"improvements={improvements} stale={stale} "
                f"{rate:.2f} it/s  {elapsed:.0f}s")

    return best_pairs, best_mse_full


@torch.no_grad()
def main():
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()
    last_sd = pieces[last_piece]
    log("Data loaded.")

    # Subsample for Phase 2 (Phase 1 uses full data for accuracy)
    rng = np.random.RandomState(42)
    sub_idx = rng.choice(X_full.shape[0], 2000, replace=False)
    X_sub = X_full[sub_idx]
    pred_sub = pred_full[sub_idx]

    pairs, _, init_mse = load_solution()
    log(f"Initial MSE: {init_mse:.6f}")

    # Phase 1: Exhaustive 3-cycle search (screen on subsample, verify on full)
    log("\n=== Phase 1: Exhaustive 3-Cycle Search ===")
    t0 = time.time()
    pairs, mse_full = exhaustive_3cycles(
        pairs, pieces, last_sd, X_sub, pred_sub, X_full, pred_full,
        inp_pieces, out_pieces)
    log(f"Phase 1 done in {time.time()-t0:.0f}s. MSE_full={mse_full:.6f}")

    # Phase 2: LNS with SA repair
    log("\n=== Phase 2: LNS with SA Repair ===")
    t0 = time.time()
    pairs, mse_full = lns_with_sa(
        pairs, pieces, last_sd, X_sub, pred_sub, X_full, pred_full,
        inp_pieces, out_pieces, last_piece, n_iterations=200)
    log(f"Phase 2 done in {time.time()-t0:.0f}s. MSE_full={mse_full:.6f}")

    # Final output
    perm_str = format_permutation(pairs, last_piece)
    valid = validate_solution(pairs, last_piece, inp_pieces, out_pieces)
    log(f"\nValidation: {'OK' if valid else 'INVALID'}")
    log(f"mse: {mse_full}")
    log(f"method: lns_v2")
    log(f"permutation: {perm_str}")


if __name__ == "__main__":
    log("=== LNS Solver v2 ===\n")
    main()

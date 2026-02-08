"""Hybrid ACO + SA with Greedy Re-pairing Perturbation.

Phase 1: ACO constructs diverse orderings + SA refines best ant
Phase 2: Greedy re-pairing on best solutions found (large perturbation)
         + SA recovery to find new basins

Pheromone tracks which blocks prefer which positions across iterations.

NEVER writes to best_solution.txt. Prints best solution to stdout.
Usage: python3 -u scripts/aco_alternating.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import sys
import time
import math
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")

# ACO
N_ANTS = 20
ALPHA = 2.0
RHO = 0.1
N_ELITE = 3
TAU_MIN = 0.05
TAU_MAX = 8.0
SEED_STRENGTH = 5.0

# SA
SA_T_START = 0.05
SA_T_END = 0.0001

# Data / time
N_SAMPLES = 3000
TIME_LIMIT = 25 * 60
STAGNATION_LIMIT = 8


def log(msg):
    print(msg, flush=True)


# ============================================================
# Loading
# ============================================================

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
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def load_best_solution():
    with open(BEST_PATH, 'r') as f:
        for line in f:
            if line.startswith('permutation:'):
                return list(map(int, line.strip().split(': ')[1].split(',')))
    raise ValueError("No permutation found")


def perm_to_blocks(perm):
    return [(perm[i], perm[i + 1]) for i in range(0, len(perm) - 1, 2)]


def blocks_to_perm(blocks, last_piece):
    perm = []
    for inp_id, out_id in blocks:
        perm.extend([inp_id, out_id])
    perm.append(last_piece)
    return perm


# ============================================================
# Evaluation
# ============================================================

@torch.no_grad()
def eval_mse(blocks, pieces, last_piece, X, pred):
    x = X.clone()
    for inp_id, out_id in blocks:
        h = F.linear(x, pieces[inp_id]['weight'], pieces[inp_id]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_id]['weight'], pieces[out_id]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def eval_suffix(x_at_k, blocks_from_k, pieces, last_piece, pred):
    """Given activations at position k, run blocks from k onward + LastLayer."""
    x = x_at_k
    for inp_id, out_id in blocks_from_k:
        h = F.linear(x, pieces[inp_id]['weight'], pieces[inp_id]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_id]['weight'], pieces[out_id]['bias'])
    last_sd = pieces[last_piece]
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def compute_prefix(blocks, pieces, X, up_to):
    x = X.clone()
    for k in range(up_to):
        inp_id, out_id = blocks[k]
        h = F.linear(x, pieces[inp_id]['weight'], pieces[inp_id]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_id]['weight'], pieces[out_id]['bias'])
    return x


# ============================================================
# ACO Construction
# ============================================================

def construct_pheromone(tau, n, rng):
    remaining = list(range(n))
    ordering = []
    for pos in range(n):
        weights = np.array([tau[b, pos] for b in remaining])
        weights = weights ** ALPHA
        total = weights.sum()
        if total < 1e-15:
            weights = np.ones(len(remaining))
            total = float(len(remaining))
        probs = (weights / total).tolist()
        idx = rng.choices(range(len(remaining)), weights=probs, k=1)[0]
        ordering.append(remaining.pop(idx))
    return ordering


def construct_perturbed(n, rng, n_swaps=None):
    ordering = list(range(n))
    if n_swaps is None:
        n_swaps = rng.randint(3, 15)
    for _ in range(n_swaps):
        i, j = rng.sample(range(n), 2)
        ordering[i], ordering[j] = ordering[j], ordering[i]
    return ordering


# ============================================================
# SA (ordering-only)
# ============================================================

@torch.no_grad()
def sa_ordering(blocks, pieces, last_piece, X, pred, time_limit, rng, label="SA"):
    n = len(blocks)
    current = list(blocks)
    current_mse = eval_mse(current, pieces, last_piece, X, pred)
    best = list(current)
    best_mse = current_mse

    start = time.time()
    iters = 0
    improvements = 0
    no_improve = 0

    while True:
        elapsed = time.time() - start
        if elapsed > time_limit or no_improve > 5000:
            break

        frac = min(elapsed / time_limit, 1.0)
        T = SA_T_START * (SA_T_END / SA_T_START) ** frac

        candidate = list(current)
        r = rng.random()
        if r < 0.45:
            i, j = rng.sample(range(n), 2)
            candidate[i], candidate[j] = candidate[j], candidate[i]
        elif r < 0.80:
            i = rng.randrange(n)
            j = rng.randrange(n)
            if i != j:
                block = candidate.pop(i)
                candidate.insert(j, block)
        else:
            seg_len = rng.randint(3, min(6, n))
            start_pos = rng.randrange(n - seg_len + 1)
            candidate[start_pos:start_pos + seg_len] = reversed(
                candidate[start_pos:start_pos + seg_len])

        cand_mse = eval_mse(candidate, pieces, last_piece, X, pred)
        delta = cand_mse - current_mse
        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-10)):
            current = candidate
            current_mse = cand_mse
            no_improve = 0
            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse
                improvements += 1
        else:
            no_improve += 1
        iters += 1

    elapsed = time.time() - start
    log(f"    [{label}] {iters} iters, {improvements} impr, "
        f"{elapsed:.1f}s, MSE={best_mse:.6f}")
    return best, best_mse


# ============================================================
# Greedy Re-pairing (perturbation)
# ============================================================

@torch.no_grad()
def greedy_out_reassign(blocks, pieces, last_piece, X, pred):
    """Reassign all out pieces greedily. Large perturbation."""
    n = len(blocks)
    new_blocks = list(blocks)
    changes = 0

    for pos in range(n):
        x_at_pos = compute_prefix(new_blocks, pieces, X, pos)
        best_mse = float('inf')
        best_out = None

        # Try all out pieces that haven't been locked yet
        # Get all out pieces from positions pos..n-1 (available pool)
        available_outs = [new_blocks[k][1] for k in range(pos, n)]
        inp_at_pos = new_blocks[pos][0]

        for out_cand in available_outs:
            trial = list(new_blocks)
            trial[pos] = (inp_at_pos, out_cand)
            suffix = [trial[pos]] + list(new_blocks[pos + 1:])
            mse = eval_suffix(x_at_pos, suffix, pieces, last_piece, pred)
            if mse < best_mse:
                best_mse = mse
                best_out = out_cand

        old_out = new_blocks[pos][1]
        if best_out != old_out:
            # Find where best_out currently lives and swap
            for other in range(pos + 1, n):
                if new_blocks[other][1] == best_out:
                    new_blocks[other] = (new_blocks[other][0], old_out)
                    break
            new_blocks[pos] = (inp_at_pos, best_out)
            changes += 1

    final_mse = eval_mse(new_blocks, pieces, last_piece, X, pred)
    return new_blocks, final_mse, changes


@torch.no_grad()
def greedy_inp_reassign(blocks, pieces, last_piece, X, pred):
    """Reassign all inp pieces greedily. Large perturbation."""
    n = len(blocks)
    new_blocks = list(blocks)
    changes = 0

    for pos in range(n):
        x_at_pos = compute_prefix(new_blocks, pieces, X, pos)
        best_mse = float('inf')
        best_inp = None

        available_inps = [new_blocks[k][0] for k in range(pos, n)]
        out_at_pos = new_blocks[pos][1]

        for inp_cand in available_inps:
            trial = list(new_blocks)
            trial[pos] = (inp_cand, out_at_pos)
            suffix = [trial[pos]] + list(new_blocks[pos + 1:])
            mse = eval_suffix(x_at_pos, suffix, pieces, last_piece, pred)
            if mse < best_mse:
                best_mse = mse
                best_inp = inp_cand

        old_inp = new_blocks[pos][0]
        if best_inp != old_inp:
            for other in range(pos + 1, n):
                if new_blocks[other][0] == best_inp:
                    new_blocks[other] = (old_inp, new_blocks[other][1])
                    break
            new_blocks[pos] = (best_inp, out_at_pos)
            changes += 1

    final_mse = eval_mse(new_blocks, pieces, last_piece, X, pred)
    return new_blocks, final_mse, changes


# ============================================================
# Pheromone
# ============================================================

def init_pheromone(n, seed_strength):
    tau = np.full((n, n), 0.5)
    for pos in range(n):
        tau[pos, pos] = seed_strength
    return tau


def update_pheromone(tau, ant_solutions, global_best_ordering, global_best_mse):
    tau *= (1 - RHO)
    ranked = sorted(ant_solutions, key=lambda x: x[0])
    for rank, (mse, ordering) in enumerate(ranked[:N_ELITE]):
        deposit = 1.0 / (1.0 + mse) * (N_ELITE - rank)
        for pos, block_idx in enumerate(ordering):
            tau[block_idx, pos] += deposit
    if global_best_ordering is not None:
        deposit = 2.0 / (1.0 + global_best_mse)
        for pos, block_idx in enumerate(global_best_ordering):
            tau[block_idx, pos] += deposit
    np.clip(tau, TAU_MIN, TAU_MAX, out=tau)


# ============================================================
# Main
# ============================================================

def main():
    log("=== Hybrid ACO + SA + Greedy Re-pairing ===")
    log(f"N_ANTS={N_ANTS}, ALPHA={ALPHA}, N_SAMPLES={N_SAMPLES}")
    log(f"Time limit: {TIME_LIMIT / 60:.0f} min\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()

    np_rng = np.random.default_rng(42)
    idx = np_rng.choice(len(X_full), size=min(N_SAMPLES, len(X_full)), replace=False)
    X, pred = X_full[idx], pred_full[idx]
    rng = random.Random(42)
    log(f"Using {len(X)} / {len(X_full)} samples")

    perm = load_best_solution()
    base_blocks = perm_to_blocks(perm)
    n = len(base_blocks)

    initial_mse = eval_mse(base_blocks, pieces, last_piece, X, pred)
    initial_mse_full = eval_mse(base_blocks, pieces, last_piece, X_full, pred_full)
    log(f"Starting MSE: {initial_mse:.6f} (sub), {initial_mse_full:.6f} (full)\n")

    tau = init_pheromone(n, SEED_STRENGTH)
    global_best_blocks = list(base_blocks)
    global_best_mse = initial_mse
    global_best_mse_full = initial_mse_full
    global_best_ordering = list(range(n))

    start_time = time.time()
    stagnation_count = 0

    # Track best solutions found during exploration for Phase 2
    top_solutions = [(initial_mse, list(base_blocks))]

    for iteration in range(200):
        elapsed = time.time() - start_time
        remaining = TIME_LIMIT - elapsed
        if remaining < 30:
            log(f"\nTime running low ({remaining:.0f}s). Stopping ACO loop.")
            break

        # ========== ACO Construction ==========
        ant_solutions = []
        for ant in range(N_ANTS):
            r = rng.random()
            if r < 0.55:
                ordering = construct_pheromone(tau, n, rng)
            elif r < 0.85:
                ordering = construct_perturbed(n, rng)
            else:
                ordering = list(range(n))
                rng.shuffle(ordering)

            ordered_blocks = [base_blocks[idx] for idx in ordering]
            mse = eval_mse(ordered_blocks, pieces, last_piece, X, pred)
            ant_solutions.append((mse, ordering))

        ant_solutions.sort(key=lambda x: x[0])
        iter_best_mse_raw, iter_best_ordering = ant_solutions[0]

        # ========== SA on best ant ==========
        iter_blocks = [base_blocks[idx] for idx in iter_best_ordering]
        sa_time = min(60, remaining * 0.3)
        sa_result, sa_mse = sa_ordering(
            iter_blocks, pieces, last_piece, X, pred, sa_time, rng,
            label=f"Iter {iteration + 1}")

        # Track top solutions
        if len(top_solutions) < 10 or sa_mse < top_solutions[-1][0]:
            top_solutions.append((sa_mse, list(sa_result)))
            top_solutions.sort(key=lambda x: x[0])
            top_solutions = top_solutions[:10]

        # ========== Check global best ==========
        improved = sa_mse < global_best_mse - 1e-8
        if improved:
            global_best_blocks = list(sa_result)
            global_best_mse = sa_mse
            base_blocks = list(sa_result)
            global_best_ordering = list(range(n))
            global_best_mse_full = eval_mse(
                global_best_blocks, pieces, last_piece, X_full, pred_full)
            tau = init_pheromone(n, SEED_STRENGTH)
            stagnation_count = 0
            log(f"  ** NEW BEST: {sa_mse:.6f} (full: {global_best_mse_full:.6f})")
        else:
            stagnation_count += 1
            update_pheromone(tau, ant_solutions, global_best_ordering, global_best_mse)

        if iteration % 3 == 0 and not improved:
            log(f"  [Iter {iteration + 1:>3d}] ant_best={iter_best_mse_raw:.4f}, "
                f"SA={sa_mse:.4f}, global={global_best_mse:.4f}, "
                f"stag={stagnation_count}, {elapsed:.0f}s")

        # ========== Stagnation: try greedy re-pairing perturbation ==========
        if stagnation_count >= STAGNATION_LIMIT:
            log(f"\n  Stagnation ({stagnation_count} iters). "
                f"Attempting greedy re-pairing perturbation...")

            # Greedy out-reassign as perturbation
            t0 = time.time()
            perturbed, pert_mse, n_changes = greedy_out_reassign(
                global_best_blocks, pieces, last_piece, X, pred)
            log(f"    Out-reassign: {n_changes} changes, MSE={pert_mse:.6f} "
                f"({time.time() - t0:.1f}s)")

            # Greedy inp-reassign
            t0 = time.time()
            perturbed2, pert_mse2, n_changes2 = greedy_inp_reassign(
                perturbed, pieces, last_piece, X, pred)
            log(f"    Inp-reassign: {n_changes2} changes, MSE={pert_mse2:.6f} "
                f"({time.time() - t0:.1f}s)")

            # SA recovery from perturbation
            recovery_time = min(120, (TIME_LIMIT - (time.time() - start_time)) * 0.5)
            if recovery_time > 10:
                recovered, rec_mse = sa_ordering(
                    perturbed2, pieces, last_piece, X, pred, recovery_time, rng,
                    label="Recovery")

                if rec_mse < global_best_mse - 1e-8:
                    global_best_blocks = list(recovered)
                    global_best_mse = rec_mse
                    base_blocks = list(recovered)
                    global_best_mse_full = eval_mse(
                        global_best_blocks, pieces, last_piece, X_full, pred_full)
                    log(f"  ** NEW BEST after perturbation: {rec_mse:.6f} "
                        f"(full: {global_best_mse_full:.6f})")
                    top_solutions.append((rec_mse, list(recovered)))
                    top_solutions.sort(key=lambda x: x[0])
                    top_solutions = top_solutions[:10]
                else:
                    log(f"    Recovery MSE={rec_mse:.6f} (no improvement)")

            # Reset pheromone and stagnation
            tau = init_pheromone(n, SEED_STRENGTH)
            stagnation_count = 0
            log("")

    # ========== Phase 2: Deep optimization on top solutions ==========
    remaining = TIME_LIMIT - (time.time() - start_time)
    if remaining > 60 and len(top_solutions) > 1:
        log(f"\n=== Phase 2: Deep optimization on top {min(3, len(top_solutions))} solutions ===")
        for rank, (mse, blocks) in enumerate(top_solutions[:3]):
            remaining = TIME_LIMIT - (time.time() - start_time)
            if remaining < 30:
                break

            log(f"\n  Solution #{rank + 1} (MSE={mse:.6f}):")

            # Greedy re-pair
            t0 = time.time()
            pert, pert_mse, nc = greedy_out_reassign(
                blocks, pieces, last_piece, X, pred)
            log(f"    Out-reassign: {nc} changes, MSE={pert_mse:.6f} ({time.time()-t0:.1f}s)")

            pert2, pert_mse2, nc2 = greedy_inp_reassign(
                pert, pieces, last_piece, X, pred)
            log(f"    Inp-reassign: {nc2} changes, MSE={pert_mse2:.6f}")

            # SA recovery
            rec_time = min(90, remaining * 0.4)
            if rec_time > 10:
                rec, rec_mse = sa_ordering(
                    pert2, pieces, last_piece, X, pred, rec_time, rng,
                    label=f"Deep #{rank+1}")

                if rec_mse < global_best_mse - 1e-8:
                    global_best_blocks = list(rec)
                    global_best_mse = rec_mse
                    global_best_mse_full = eval_mse(
                        global_best_blocks, pieces, last_piece, X_full, pred_full)
                    log(f"  ** NEW BEST: {rec_mse:.6f} (full: {global_best_mse_full:.6f})")

    # ========== Final Output ==========
    final_mse = eval_mse(global_best_blocks, pieces, last_piece, X_full, pred_full)
    final_perm = blocks_to_perm(global_best_blocks, last_piece)

    log(f"\n{'=' * 60}")
    log(f"Final MSE (full 10K): {final_mse:.6f}")
    log(f"Starting MSE was:     {initial_mse_full:.6f}")
    log(f"Improvement:          {initial_mse_full - final_mse:.6f}")
    log(f"Total time:           {time.time() - start_time:.1f}s")
    log(f"permutation: {','.join(map(str, final_perm))}")

    vals = sorted(final_perm)
    assert vals == list(range(97)), f"Invalid! {len(set(final_perm))} unique"
    assert final_perm[-1] == 85, f"Last should be 85, got {final_perm[-1]}"
    log("Solution verified: 97 unique values 0-96, piece 85 last.")


if __name__ == "__main__":
    main()

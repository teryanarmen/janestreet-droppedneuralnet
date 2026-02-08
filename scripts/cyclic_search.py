"""Cyclic permutation search + Iterated Local Search.

Stage 1: Exhaustive 3-cycle search (all C(48,3)×2 = 34,592 moves)
Stage 2: Window search (K=3,4) to exploit improvements
Stage 3: ILS perturbation + repeat

Uses data subsampling (500 rows) for fast search + full validation.
First-improvement strategy for 3-cycles (random scan order, apply first improving move).

Usage: python3 scripts/cyclic_search.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import time
import random
import itertools
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")

SUBSAMPLE = 500  # For fast 3-cycle scanning


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, last_piece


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


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    mse = float(lines[0].split(":")[1].strip())
    perm = list(map(int, lines[2].split(":")[1].strip().split(",")))
    pairs = [(perm[k], perm[k + 1]) for k in range(0, len(perm) - 1, 2)]
    return pairs, perm[-1], mse


def report_improvement(pairs, mse, last_piece, method):
    """Print improvement for agent to manually update best_solution.txt.
    Scripts must NEVER write to best_solution.txt directly."""
    all_p = []
    for a, b in pairs:
        all_p.extend([a, b])
    all_p.append(last_piece)
    if len(set(all_p)) != len(all_p) or len(all_p) != 97:
        print(f"  !! INVALID solution (dupes or wrong count)", flush=True)
        return False
    print(f"  ** NEW BEST: MSE={mse:.6f} method={method}", flush=True)
    print(f"  permutation: {','.join(map(str, all_p))}", flush=True)
    return True


def block_fwd(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def compute_prefix(X, pairs, pieces):
    prefix = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_fwd(x, pieces, inp_idx, out_idx)
        prefix.append(x)
    return prefix


def eval_from(prefix, pairs, start, pieces, last_sd, pred):
    x = prefix[start]
    for i in range(start, len(pairs)):
        x = block_fwd(x, pieces, pairs[i][0], pairs[i][1])
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


def update_prefix(prefix, pairs, pieces, start):
    x = prefix[start]
    for i in range(start, len(pairs)):
        x = block_fwd(x, pieces, pairs[i][0], pairs[i][1])
        prefix[i + 1] = x
    return prefix


# ---- 3-cycle search (first-improvement, random scan) ----

@torch.no_grad()
def three_cycle_search(pairs, pieces, last_sd, X_sub, pred_sub,
                       X_full, pred_full, prefix_sub, prefix_full):
    """First-improvement 3-cycle search. Scans all triples in random order,
    applies the first improving move found, then rescans."""
    current = list(pairs)
    n = len(current)
    mse_sub = eval_from(prefix_sub, current, 0, pieces, last_sd, pred_sub)
    mse_full = eval_from(prefix_full, current, 0, pieces, last_sd, pred_full)
    total_imp = 0

    # Generate all triples
    triples = [(a, b, c) for a in range(n) for b in range(a+1, n) for c in range(b+1, n)]
    print(f"    {len(triples)} triples to scan", flush=True)

    round_num = 0
    while True:
        round_num += 1
        random.shuffle(triples)
        found = False
        t0 = time.time()
        scanned = 0

        for a, b, c in triples:
            # +1 rotation
            test = list(current)
            test[a], test[b], test[c] = current[c], current[a], current[b]
            m = eval_from(prefix_sub, test, a, pieces, last_sd, pred_sub)
            scanned += 1
            if m < mse_sub - 1e-7:  # Must beat by small margin to avoid noise
                # Validate on full data
                test_full = list(current)
                test_full[a], test_full[b], test_full[c] = current[c], current[a], current[b]
                m_full = eval_from(prefix_full, test_full, a, pieces, last_sd, pred_full)
                if m_full < mse_full:
                    old = [current[a], current[b], current[c]]
                    current[a], current[b], current[c] = old[2], old[0], old[1]
                    prefix_sub = update_prefix(prefix_sub, current, pieces, a)
                    prefix_full = update_prefix(prefix_full, current, pieces, a)
                    mse_sub = m
                    mse_full = m_full
                    total_imp += 1
                    print(f"    round {round_num}: 3-cycle ({a},{b},{c}) +1 "
                          f"MSE={mse_full:.6f} (scanned {scanned}, {time.time()-t0:.1f}s)",
                          flush=True)
                    found = True
                    break

            # -1 rotation
            test[a], test[b], test[c] = current[b], current[c], current[a]
            m = eval_from(prefix_sub, test, a, pieces, last_sd, pred_sub)
            scanned += 1
            if m < mse_sub - 1e-7:
                test_full = list(current)
                test_full[a], test_full[b], test_full[c] = current[b], current[c], current[a]
                m_full = eval_from(prefix_full, test_full, a, pieces, last_sd, pred_full)
                if m_full < mse_full:
                    old = [current[a], current[b], current[c]]
                    current[a], current[b], current[c] = old[1], old[2], old[0]
                    prefix_sub = update_prefix(prefix_sub, current, pieces, a)
                    prefix_full = update_prefix(prefix_full, current, pieces, a)
                    mse_sub = m
                    mse_full = m_full
                    total_imp += 1
                    print(f"    round {round_num}: 3-cycle ({a},{b},{c}) -1 "
                          f"MSE={mse_full:.6f} (scanned {scanned}, {time.time()-t0:.1f}s)",
                          flush=True)
                    found = True
                    break

        if not found:
            elapsed = time.time() - t0
            print(f"    round {round_num}: no improvement (scanned {scanned}, {elapsed:.1f}s)",
                  flush=True)
            break

    return current, mse_full, total_imp, prefix_sub, prefix_full


# ---- 2-swap search (pairs that aren't adjacent) ----

@torch.no_grad()
def two_swap_search(pairs, pieces, last_sd, X, pred, prefix):
    """Exhaustive 2-swap (block swap at any two positions)."""
    current = list(pairs)
    n = len(current)
    mse = eval_from(prefix, current, 0, pieces, last_sd, pred)
    n_imp = 0

    while True:
        found = False
        for i in range(n):
            for j in range(i + 1, n):
                test = list(current)
                test[i], test[j] = current[j], current[i]
                m = eval_from(prefix, test, i, pieces, last_sd, pred)
                if m < mse - 1e-8:
                    current[i], current[j] = current[j], current[i]
                    prefix = update_prefix(prefix, current, pieces, i)
                    mse = m
                    n_imp += 1
                    found = True
                    print(f"    swap ({i},{j}): MSE={mse:.6f}", flush=True)
                    break
            if found:
                break
        if not found:
            break

    return current, mse, n_imp, prefix


# ---- Window search ----

@torch.no_grad()
def window_pass(pairs, pieces, last_sd, X, pred, ws, prefix):
    current = list(pairs)
    mse = eval_from(prefix, current, 0, pieces, last_sd, pred)
    n_imp = 0
    for start in range(48 - ws + 1):
        window = current[start:start + ws]
        best_mse = mse
        best_perm = None
        for pi in itertools.permutations(range(ws)):
            reord = [window[i] for i in pi]
            test = current[:start] + reord + current[start + ws:]
            m = eval_from(prefix, test, start, pieces, last_sd, pred)
            if m < best_mse:
                best_mse = m
                best_perm = pi
        if best_perm is not None:
            current[start:start + ws] = [window[i] for i in best_perm]
            prefix = update_prefix(prefix, current, pieces, start)
            mse = best_mse
            n_imp += 1
    return current, mse, n_imp, prefix


# ---- Pairing swap search ----

@torch.no_grad()
def pairing_swap_search(pairs, pieces, last_sd, X, pred, prefix):
    """Try swapping inp or out pieces between all block pairs."""
    current = list(pairs)
    n = len(current)
    mse = eval_from(prefix, current, 0, pieces, last_sd, pred)
    n_imp = 0

    while True:
        found = False
        for i in range(n):
            for j in range(i + 1, n):
                # Swap inp
                test = list(current)
                test[i] = (current[j][0], current[i][1])
                test[j] = (current[i][0], current[j][1])
                m = eval_from(prefix, test, i, pieces, last_sd, pred)
                if m < mse - 1e-8:
                    current = test
                    prefix = update_prefix(prefix, current, pieces, i)
                    mse = m
                    n_imp += 1
                    found = True
                    print(f"    inp_swap ({i},{j}): MSE={mse:.6f}", flush=True)
                    break

                # Swap out
                test = list(current)
                test[i] = (current[i][0], current[j][1])
                test[j] = (current[j][0], current[i][1])
                m = eval_from(prefix, test, i, pieces, last_sd, pred)
                if m < mse - 1e-8:
                    current = test
                    prefix = update_prefix(prefix, current, pieces, i)
                    mse = m
                    n_imp += 1
                    found = True
                    print(f"    out_swap ({i},{j}): MSE={mse:.6f}", flush=True)
                    break
            if found:
                break
        if not found:
            break

    return current, mse, n_imp, prefix


# ---- Full local search cycle ----

@torch.no_grad()
def local_search(pairs, pieces, last_sd, X_sub, pred_sub, X_full, pred_full):
    """Full local search: 2-swaps -> 3-cycles -> window search -> pairing swaps."""
    current = list(pairs)
    prefix_sub = compute_prefix(X_sub, current, pieces)
    prefix_full = compute_prefix(X_full, current, pieces)
    mse_full = eval_from(prefix_full, current, 0, pieces, last_sd, pred_full)
    total_imp = 0

    print(f"\n  --- Local search (MSE={mse_full:.6f}) ---", flush=True)

    # 2-swaps on full data first (fast, covers basics)
    t0 = time.time()
    current, mse_full, n, prefix_full = two_swap_search(
        current, pieces, last_sd, X_full, pred_full, prefix_full)
    total_imp += n
    if n > 0:
        print(f"  2-swap: {n} improvements, MSE={mse_full:.6f} ({time.time()-t0:.1f}s)", flush=True)
        prefix_sub = compute_prefix(X_sub, current, pieces)

    # 3-cycles (first-improvement, subsampled)
    t0 = time.time()
    current, mse_full, n, prefix_sub, prefix_full = three_cycle_search(
        current, pieces, last_sd, X_sub, pred_sub, X_full, pred_full,
        prefix_sub, prefix_full)
    total_imp += n
    print(f"  3-cycle: {n} improvements, MSE={mse_full:.6f} ({time.time()-t0:.1f}s)", flush=True)

    # Window search K=3,4 on full data
    t0 = time.time()
    for ws in [3, 4]:
        for _ in range(5):
            current, mse_full, n, prefix_full = window_pass(
                current, pieces, last_sd, X_full, pred_full, ws, prefix_full)
            total_imp += n
            if n == 0:
                break
    if total_imp > 0:
        prefix_sub = compute_prefix(X_sub, current, pieces)
    print(f"  Window: MSE={mse_full:.6f} ({time.time()-t0:.1f}s)", flush=True)

    # Pairing swaps on full data
    t0 = time.time()
    current, mse_full, n, prefix_full = pairing_swap_search(
        current, pieces, last_sd, X_full, pred_full, prefix_full)
    total_imp += n
    if n > 0:
        print(f"  Pairing: {n} improvements, MSE={mse_full:.6f} ({time.time()-t0:.1f}s)", flush=True)

    return current, mse_full, total_imp


# ---- Perturbation operators ----

def perturb_ordering(pairs, n_swaps):
    """Random block swaps."""
    p = list(pairs)
    n = len(p)
    for _ in range(n_swaps):
        i, j = random.sample(range(n), 2)
        p[i], p[j] = p[j], p[i]
    return p


def perturb_pairing(pairs, n_swaps):
    """Random inp/out swaps between blocks."""
    p = list(pairs)
    n = len(p)
    for _ in range(n_swaps):
        i, j = random.sample(range(n), 2)
        if random.random() < 0.5:
            old_i_inp = p[i][0]
            p[i] = (p[j][0], p[i][1])
            p[j] = (old_i_inp, p[j][1])
        else:
            old_i_out = p[i][1]
            p[i] = (p[i][0], p[j][1])
            p[j] = (p[j][0], old_i_out)
    return p


def perturb_segment_reverse(pairs, seg_len):
    """Reverse a random segment of blocks."""
    p = list(pairs)
    n = len(p)
    start = random.randint(0, n - seg_len)
    p[start:start+seg_len] = p[start:start+seg_len][::-1]
    return p


def perturb_relocate(pairs, n_moves):
    """Remove random blocks and insert them elsewhere."""
    p = list(pairs)
    n = len(p)
    for _ in range(n_moves):
        i = random.randint(0, len(p) - 1)
        block = p.pop(i)
        j = random.randint(0, len(p))
        p.insert(j, block)
    return p


# ---- Main ILS loop ----

@torch.no_grad()
def main():
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    pieces, last_piece = load_pieces()
    X, pred = load_data()
    last_sd = pieces[last_piece]

    idx = np.random.choice(len(X), SUBSAMPLE, replace=False)
    X_sub = X[idx]
    pred_sub = pred[idx]

    pairs, _, init_mse = load_solution()
    print(f"=== Cyclic Search + ILS ===", flush=True)
    print(f"  Starting MSE: {init_mse:.6f}", flush=True)
    print(f"  Subsample: {SUBSAMPLE} (full: {len(X)})", flush=True)

    best_pairs = list(pairs)
    best_mse = init_mse
    t_total = time.time()

    # Initial local search from current solution
    current, mse, n_imp = local_search(
        pairs, pieces, last_sd, X_sub, pred_sub, X, pred)
    if mse < best_mse:
        best_pairs = list(current)
        best_mse = mse
        report_improvement(best_pairs, best_mse, last_piece, "cyclic_search")
    print(f"\n  After initial search: MSE={mse:.6f} ({n_imp} improvements)", flush=True)

    # ILS iterations
    max_iters = 80
    stale = 0

    # Perturbation schedule: mix of different operators and sizes
    perturbation_ops = [
        ("order", 3), ("order", 5), ("relocate", 3), ("order", 4),
        ("order", 7), ("pairing", 2), ("reverse", 8), ("order", 6),
        ("order", 5), ("relocate", 4), ("pairing", 3), ("order", 8),
        ("order", 10), ("relocate", 5), ("reverse", 12), ("order", 3),
    ]

    for it in range(max_iters):
        op_name, op_size = perturbation_ops[it % len(perturbation_ops)]

        # Scale up perturbation if stuck
        if stale >= 8:
            op_size = min(op_size * 3, 40)

        if op_name == "order":
            perturbed = perturb_ordering(best_pairs, op_size)
        elif op_name == "relocate":
            perturbed = perturb_relocate(best_pairs, op_size)
        elif op_name == "pairing":
            perturbed = perturb_pairing(best_pairs, op_size)
        elif op_name == "reverse":
            perturbed = perturb_segment_reverse(best_pairs, op_size)
        else:
            perturbed = perturb_ordering(best_pairs, op_size)

        prefix_full = compute_prefix(X, perturbed, pieces)
        pert_mse = eval_from(prefix_full, perturbed, 0, pieces, last_sd, pred)

        print(f"\n=== ILS {it+1}/{max_iters}: {op_name}({op_size}), "
              f"pert_MSE={pert_mse:.4f} ===", flush=True)

        optimized, opt_mse, n_imp = local_search(
            perturbed, pieces, last_sd, X_sub, pred_sub, X, pred)

        if opt_mse < best_mse:
            best_pairs = list(optimized)
            best_mse = opt_mse
            report_improvement(best_pairs, best_mse, last_piece, "cyclic_ils")
            print(f"  *** NEW BEST: {best_mse:.6f} ***", flush=True)
            stale = 0
        else:
            stale += 1
            print(f"  No improvement (best={best_mse:.6f}, got={opt_mse:.6f}, "
                  f"stale={stale})", flush=True)

        elapsed = time.time() - t_total
        print(f"  Time: {elapsed:.0f}s", flush=True)

        # After being stuck for a while, try a complete restart from a random good solution
        if stale >= 16:
            print(f"\n  === RANDOM RESTART (stale={stale}) ===", flush=True)
            stale = 0
            # Large random perturbation
            perturbed = perturb_ordering(best_pairs, 20)
            perturbed = perturb_pairing(perturbed, 5)
            optimized, opt_mse, n_imp = local_search(
                perturbed, pieces, last_sd, X_sub, pred_sub, X, pred)
            if opt_mse < best_mse:
                best_pairs = list(optimized)
                best_mse = opt_mse
                report_improvement(best_pairs, best_mse, last_piece, "cyclic_restart")
                print(f"  *** NEW BEST from restart: {best_mse:.6f} ***", flush=True)

    elapsed = time.time() - t_total
    print(f"\n=== Final: MSE={best_mse:.6f} (was {init_mse:.6f}) ===", flush=True)
    print(f"  Total time: {elapsed:.0f}s", flush=True)


if __name__ == "__main__":
    main()

"""LNS with SA Repair — with incremental MSE computation.

Destroy K random positions, repair with SA. Key optimization: cache prefix
activations and only recompute from the mutation point forward. This makes
each SA iteration ~2-10x faster than full-chain evaluation.

Prints results to stdout only — does NOT write to best_solution.txt.

Usage: python3 scripts/lns_sa_repair.py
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

# --- Config ---
TOTAL_TIME_LIMIT = 15 * 60  # 15 minutes
N_SCREEN = 1000             # subsample for SA repair (speed)
N_VERIFY = 0                # 0 = use full data for verification
SA_ITERS = 500              # SA iterations per repair
SA_T_START = 0.08
SA_T_END = 0.0001
LNS_MAX_ITERS = 800
LNS_STALE_LIMIT = 150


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


def load_solution():
    with open(BEST_PATH, 'r') as f:
        lines = f.readlines()
    perm = None
    mse_val = None
    for line in lines:
        if line.startswith("mse:"):
            mse_val = float(line.split(":")[1].strip())
        if line.startswith("permutation:"):
            perm = list(map(int, line.split(":")[1].strip().split(",")))
    pairs = [(perm[k], perm[k+1]) for k in range(0, len(perm) - 1, 2)]
    return pairs, perm[-1], mse_val


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    return x + F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])


@torch.no_grad()
def compute_activations(pairs, pieces, X):
    """Compute prefix activations: acts[k] = state after first k blocks."""
    acts = [X]
    x = X
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
        acts.append(x)
    return acts


@torch.no_grad()
def compute_mse_from(x, pairs, start_pos, pieces, last_sd, pred):
    """Compute MSE running blocks from start_pos to end."""
    for k in range(start_pos, len(pairs)):
        x = block_forward(x, pieces, pairs[k][0], pairs[k][1])
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((out - pred) ** 2).mean().item()


@torch.no_grad()
def compute_mse_full(pairs, pieces, last_sd, X, pred):
    """Compute MSE from scratch (for verification)."""
    return compute_mse_from(X, pairs, 0, pieces, last_sd, pred)


def validate_solution(pairs, last_piece, inp_pieces, out_pieces):
    inps = [p[0] for p in pairs]
    outs = [p[1] for p in pairs]
    return (len(set(inps)) == 48 and len(set(outs)) == 48 and
            set(inps) == set(inp_pieces) and set(outs) == set(out_pieces))


def format_permutation(pairs, last_piece):
    perm = []
    for inp_idx, out_idx in pairs:
        perm.append(inp_idx)
        perm.append(out_idx)
    perm.append(last_piece)
    return ','.join(map(str, perm))


def perturb_destroyed(pairs, destroyed_positions, rng, perturb_type='shuffle'):
    """Actually destroy/perturb the blocks at destroyed positions.

    This is the key LNS step — start SA from a DIFFERENT point, not the original.
    """
    perturbed = list(pairs)
    dp = list(destroyed_positions)

    if perturb_type == 'shuffle_order':
        # Shuffle the ordering of blocks at destroyed positions
        blocks_at_dp = [perturbed[p] for p in dp]
        rng.shuffle(blocks_at_dp)
        for idx, p in enumerate(dp):
            perturbed[p] = blocks_at_dp[idx]

    elif perturb_type == 'shuffle_and_repair':
        # Shuffle ordering AND swap some out-pieces among destroyed
        blocks_at_dp = [perturbed[p] for p in dp]
        rng.shuffle(blocks_at_dp)
        # Also swap out-pieces among ~30% of destroyed pairs
        n_swaps = max(1, len(dp) // 3)
        for _ in range(n_swaps):
            if len(dp) < 2:
                break
            a, b = rng.sample(range(len(blocks_at_dp)), 2)
            inp_a, out_a = blocks_at_dp[a]
            inp_b, out_b = blocks_at_dp[b]
            blocks_at_dp[a] = (inp_a, out_b)
            blocks_at_dp[b] = (inp_b, out_a)
        for idx, p in enumerate(dp):
            perturbed[p] = blocks_at_dp[idx]

    elif perturb_type == 'relocate_random':
        # Remove destroyed blocks and re-insert at random positions
        blocks_to_relocate = [perturbed[p] for p in reversed(dp)]
        for p in reversed(dp):
            perturbed.pop(p)
        rng.shuffle(blocks_to_relocate)
        for block in blocks_to_relocate:
            pos = rng.randint(0, len(perturbed))
            perturbed.insert(pos, block)

    return perturbed


@torch.no_grad()
def sa_repair(pairs, destroyed_positions, pieces, last_sd, X, pred, rng,
              n_iters=SA_ITERS, t_start=SA_T_START, t_end=SA_T_END,
              perturb_type='shuffle_order'):
    """SA repair with actual destruction + incremental MSE computation.

    1. Perturb the solution at destroyed positions (the actual LNS destroy step)
    2. Run SA with mutations biased toward destroyed region
    3. Return best found (may be better OR worse than input)
    """
    n = len(pairs)

    # DESTROY: actually perturb the solution
    current = perturb_destroyed(pairs, destroyed_positions, rng, perturb_type)

    # Build initial activations cache
    min_dp = min(destroyed_positions)
    acts = compute_activations(current, pieces, X)
    current_mse = compute_mse_from(acts[0], current, 0, pieces, last_sd, pred)

    best = list(current)
    best_mse = current_mse

    # Also track the original solution MSE as a floor
    orig_mse = compute_mse_from(X, pairs, 0, pieces, last_sd, pred)

    for it in range(n_iters):
        t = t_start * (t_end / t_start) ** (it / max(n_iters - 1, 1))
        candidate = list(current)

        # Pick a focus position (bias toward destroyed region)
        if rng.random() < 0.6 and destroyed_positions:
            i = rng.choice(destroyed_positions)
        else:
            i = rng.randint(0, n - 1)

        move = rng.random()
        min_changed = n

        if move < 0.45:
            # Block swap
            j = rng.randint(0, n - 1)
            while j == i:
                j = rng.randint(0, n - 1)
            candidate[i], candidate[j] = candidate[j], candidate[i]
            min_changed = min(i, j)

        elif move < 0.65:
            # Relocation
            j = rng.randint(0, n - 1)
            while j == i:
                j = rng.randint(0, n - 1)
            block = candidate.pop(i)
            if j >= len(candidate):
                j = len(candidate) - 1
            candidate.insert(j, block)
            min_changed = min(i, j)

        elif move < 0.80:
            # Swap inp pieces
            j = rng.randint(0, n - 1)
            while j == i:
                j = rng.randint(0, n - 1)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_j, out_i)
            candidate[j] = (inp_i, out_j)
            min_changed = min(i, j)

        elif move < 0.95:
            # Swap out pieces
            j = rng.randint(0, n - 1)
            while j == i:
                j = rng.randint(0, n - 1)
            inp_i, out_i = candidate[i]
            inp_j, out_j = candidate[j]
            candidate[i] = (inp_i, out_j)
            candidate[j] = (inp_j, out_i)
            min_changed = min(i, j)

        else:
            # Reverse short subsequence
            length = rng.randint(2, min(6, n))
            start = max(0, min(i - rng.randint(0, length - 1), n - length))
            candidate[start:start+length] = reversed(candidate[start:start+length])
            min_changed = start

        # Incremental MSE
        cand_mse = compute_mse_from(
            acts[min_changed], candidate, min_changed, pieces, last_sd, pred)
        delta = cand_mse - current_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(t, 1e-10)):
            current = candidate
            current_mse = cand_mse

            # Update activations cache
            x = acts[min_changed]
            for k in range(min_changed, n):
                x = block_forward(x, pieces, current[k][0], current[k][1])
                acts[k + 1] = x

            if current_mse < best_mse:
                best = list(current)
                best_mse = current_mse

    return best, best_mse


def choose_destroy_positions(n, K, strategy, rng):
    if strategy == 'random':
        return sorted(rng.sample(range(n), K))
    elif strategy == 'contiguous':
        start = rng.randint(0, n - K)
        return list(range(start, start + K))
    elif strategy == 'spread':
        step = n / K
        positions = set()
        for i in range(K):
            p = min(int(i * step + rng.uniform(0, step)), n - 1)
            positions.add(p)
        while len(positions) < K:
            positions.add(rng.randint(0, n - 1))
        return sorted(positions)
    elif strategy == 'early':
        weights = [1.0 / (i + 1) for i in range(n)]
        total = sum(weights)
        weights = [w / total for w in weights]
        positions = set()
        while len(positions) < K:
            p = rng.choices(range(n), weights=weights, k=1)[0]
            positions.add(p)
        return sorted(positions)
    elif strategy == 'late':
        weights = [(i + 1) / n for i in range(n)]
        total = sum(weights)
        weights = [w / total for w in weights]
        positions = set()
        while len(positions) < K:
            p = rng.choices(range(n), weights=weights, k=1)[0]
            positions.add(p)
        return sorted(positions)
    else:
        return sorted(rng.sample(range(n), K))


@torch.no_grad()
def main():
    log("=== LNS with SA Repair (v2 — incremental) ===\n")

    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    X_full, pred_full = load_data()
    last_sd = pieces[last_piece]

    # Subsample for SA repair
    np_rng = np.random.default_rng(42)
    idx = np_rng.choice(len(X_full), size=min(N_SCREEN, len(X_full)), replace=False)
    X_screen = X_full[idx]
    pred_screen = pred_full[idx]

    pairs, _, init_mse_reported = load_solution()
    init_mse_full = compute_mse_full(pairs, pieces, last_sd, X_full, pred_full)
    init_mse_screen = compute_mse_full(pairs, pieces, last_sd, X_screen, pred_screen)
    log(f"Starting MSE: {init_mse_full:.6f} (full 10K), {init_mse_screen:.6f} (screen {N_SCREEN})")
    log(f"Config: SA_ITERS={SA_ITERS}, N_SCREEN={N_SCREEN}")
    log(f"Time limit: {TOTAL_TIME_LIMIT/60:.0f} min\n")

    # Quick benchmark
    t_bench = time.time()
    _ = compute_mse_full(pairs, pieces, last_sd, X_screen, pred_screen)
    bench_time = time.time() - t_bench
    log(f"Benchmark: full chain MSE on {N_SCREEN} samples = {bench_time*1000:.1f}ms")

    t_bench = time.time()
    test_acts = compute_activations(pairs, pieces, X_screen)
    _ = compute_mse_from(test_acts[24], pairs, 24, pieces, last_sd, pred_screen)
    bench_time2 = time.time() - t_bench
    log(f"Benchmark: half chain (from pos 24) = {bench_time2*1000:.1f}ms")
    log(f"Estimated SA repair time: {SA_ITERS * bench_time * 0.6:.1f}s per repair\n")

    best_pairs = list(pairs)
    best_mse_full = init_mse_full
    best_mse_screen = init_mse_screen

    rng = random.Random(42)
    strategies = ['random', 'contiguous', 'spread', 'early', 'late']
    perturb_types = ['shuffle_order', 'shuffle_and_repair', 'relocate_random']

    improvements = 0
    stale = 0
    t_global = time.time()

    for it in range(LNS_MAX_ITERS):
        elapsed = time.time() - t_global
        if elapsed > TOTAL_TIME_LIMIT:
            log(f"\nTime limit reached ({TOTAL_TIME_LIMIT/60:.0f} min)")
            break
        if stale >= LNS_STALE_LIMIT:
            log(f"\nStale limit reached ({LNS_STALE_LIMIT} iters)")
            break

        # Adaptive destroy size
        if stale < 25:
            K = rng.choice([6, 8, 10])
        elif stale < 60:
            K = rng.choice([10, 14, 18])
        elif stale < 100:
            K = rng.choice([18, 22, 28])
        else:
            K = rng.choice([28, 35, 40])

        strategy = strategies[it % len(strategies)]
        perturb_type = perturb_types[it % len(perturb_types)]
        positions = choose_destroy_positions(48, K, strategy, rng)

        # SA repair on screen data (with actual destruction!)
        repaired, repair_mse = sa_repair(
            best_pairs, positions, pieces, last_sd,
            X_screen, pred_screen, rng,
            n_iters=SA_ITERS, perturb_type=perturb_type)

        stale += 1

        # Check if screening MSE improved
        if repair_mse < best_mse_screen - 1e-5:
            # Verify on full data
            full_mse = compute_mse_full(repaired, pieces, last_sd, X_full, pred_full)
            if full_mse < best_mse_full - 1e-8:
                if validate_solution(repaired, last_piece, inp_pieces, out_pieces):
                    delta = best_mse_full - full_mse
                    best_pairs = repaired
                    best_mse_full = full_mse
                    best_mse_screen = repair_mse
                    improvements += 1
                    stale = 0
                    elapsed = time.time() - t_global
                    log(f"  [{it+1:>4d}] IMPROVED! K={K:>2d} strategy={strategy:<10s} "
                        f"MSE={best_mse_full:.6f} (delta={delta:.6f}) [{elapsed:.0f}s]")

        if (it + 1) % 10 == 0:
            elapsed = time.time() - t_global
            rate = (it + 1) / elapsed
            log(f"  [{it+1:>4d}] best={best_mse_full:.6f} "
                f"improvements={improvements} stale={stale} "
                f"K={K} {rate:.2f} it/s [{elapsed:.0f}s]")

    # Final report
    elapsed = time.time() - t_global
    log(f"\n{'='*60}")
    log(f"LNS SA Repair complete in {elapsed:.0f}s")
    log(f"Total improvements: {improvements}")
    log(f"Starting MSE: {init_mse_full:.6f}")
    log(f"Final MSE:    {best_mse_full:.6f}")
    log(f"Delta:        {init_mse_full - best_mse_full:.6f}")

    perm_str = format_permutation(best_pairs, last_piece)
    log(f"\nmse: {best_mse_full}")
    log(f"method: lns_sa_repair")
    log(f"permutation: {perm_str}")

    valid = validate_solution(best_pairs, last_piece, inp_pieces, out_pieces)
    log(f"Validation: {'OK' if valid else 'INVALID'}")


if __name__ == "__main__":
    main()

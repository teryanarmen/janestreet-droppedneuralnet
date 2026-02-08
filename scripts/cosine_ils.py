"""ILS ordering solver with fixed cosine pairings.

Strategy: Iterated Local Search (jump + optimize).
- Fix pairings via cosine(W_inp.T, W_out) — 48/48 uncontested at 5-9 sigma
- Multiple initializations: greedy insert, correction magnitude sort, random
- SA for optimization with swap/relocation/reverse/or-opt moves
- ILS: perturb + SA + track global best
- Final refinement on full 10K data

NEVER writes to best_solution.txt. Prints results to stdout.
Usage: python3 scripts/cosine_ils.py
"""

import torch
import torch.nn.functional as F
import numpy as np
from numpy.linalg import norm
from scipy.optimize import linear_sum_assignment
import os, csv, time, random, math

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")


def load_pieces():
    pieces = {}
    for i in range(97):
        pieces[i] = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                                map_location='cpu', weights_only=True)
    inp_ids = sorted(i for i, s in pieces.items() if s['weight'].shape == (96, 48))
    out_ids = sorted(i for i, s in pieces.items() if s['weight'].shape == (48, 96))
    last = [i for i, s in pieces.items() if s['weight'].shape == (1, 48)][0]
    return pieces, inp_ids, out_ids, last


def load_data():
    with open(CSV_PATH) as f:
        reader = csv.reader(f)
        next(reader)
        data = np.array([list(map(float, r)) for r in reader], dtype=np.float32)
    return torch.tensor(data[:, :48]), torch.tensor(data[:, 48])


def cosine_pairings(pieces, inp_ids, out_ids):
    """Compute pairings via cosine(W_inp.T, W_out) + Hungarian matching."""
    n = len(inp_ids)
    C = np.zeros((n, n))
    for i, iid in enumerate(inp_ids):
        wi = pieces[iid]['weight'].numpy()
        for j, oid in enumerate(out_ids):
            wo = pieces[oid]['weight'].numpy()
            C[i, j] = np.dot(wi.T.flatten(), wo.flatten()) / (
                norm(wi.T.flatten()) * norm(wo.flatten()) + 1e-12)
    r, c = linear_sum_assignment(C)
    pairs = [(inp_ids[ri], out_ids[ci]) for ri, ci in zip(r, c)]
    cosines = [C[ri, ci] for ri, ci in zip(r, c)]
    uncontested = sum(1 for ri, ci in zip(r, c) if np.argmin(C[ri]) == ci)
    print(f"Cosine pairings: {uncontested}/48 uncontested")
    print(f"  mean={np.mean(cosines):.4f}, min={min(cosines):.4f}, max={max(cosines):.4f}")
    return pairs


@torch.no_grad()
def compute_mse(blocks, pieces, last, X, pred):
    """Full chain MSE."""
    x = X
    for inp, out in blocks:
        h = F.relu(F.linear(x, pieces[inp]['weight'], pieces[inp]['bias']))
        x = x + F.linear(h, pieces[out]['weight'], pieces[out]['bias'])
    y = F.linear(x, pieces[last]['weight'], pieces[last]['bias']).squeeze(-1)
    return ((y - pred) ** 2).mean().item()


@torch.no_grad()
def greedy_insert(pairs, pieces, last, X, pred, seed=0):
    """Build ordering by inserting each block at best position."""
    order = list(pairs)
    random.Random(seed).shuffle(order)
    chain = []
    for step, pair in enumerate(order):
        best_pos, best_mse = 0, float('inf')
        for pos in range(len(chain) + 1):
            cand = list(chain)
            cand.insert(pos, pair)
            full = cand + order[step + 1:]
            m = compute_mse(full, pieces, last, X, pred)
            if m < best_mse:
                best_mse = m
                best_pos = pos
        chain.insert(best_pos, pair)
    return chain


def sa_optimize(blocks, pieces, last, X, pred, time_limit=60, seed=42):
    """Ordering-only SA with temperature calibration and diverse moves."""
    rng = random.Random(seed)
    n = len(blocks)
    cur = list(blocks)
    cur_mse = compute_mse(cur, pieces, last, X, pred)
    best, best_mse = list(cur), cur_mse

    # Temperature calibration: sample random moves, use median |delta|
    deltas = []
    for _ in range(200):
        c = list(cur)
        _apply_random_move(c, n, rng)
        deltas.append(abs(compute_mse(c, pieces, last, X, pred) - cur_mse))
    med = sorted(deltas)[len(deltas) // 2]
    T0 = med / math.log(2)  # ~50% initial acceptance
    T1 = T0 * 1e-4

    t0 = time.time()
    iters = imps = 0

    while True:
        elapsed = time.time() - t0
        if elapsed > time_limit:
            break
        frac = elapsed / time_limit
        T = T0 * (T1 / T0) ** frac

        c = list(cur)
        _apply_random_move(c, n, rng)

        c_mse = compute_mse(c, pieces, last, X, pred)
        delta = c_mse - cur_mse

        if delta < 0 or rng.random() < math.exp(-delta / max(T, 1e-12)):
            cur, cur_mse = c, c_mse
            if cur_mse < best_mse:
                best, best_mse = list(cur), cur_mse
                imps += 1
        iters += 1

    return best, best_mse, iters, imps


def _apply_random_move(c, n, rng):
    """Apply a random move in-place: swap/relocation/reverse/or-opt."""
    r = rng.random()
    if r < 0.35:
        # Swap
        i, j = rng.sample(range(n), 2)
        c[i], c[j] = c[j], c[i]
    elif r < 0.65:
        # Relocation
        i = rng.randrange(n)
        block = c.pop(i)
        c.insert(rng.randrange(n), block)
    elif r < 0.85:
        # Reverse subsequence
        i, j = sorted(rng.sample(range(n), 2))
        c[i:j + 1] = reversed(c[i:j + 1])
    else:
        # Or-opt: relocate segment of 2-3 blocks
        seg_len = rng.randint(2, 3)
        i = rng.randrange(n - seg_len + 1)
        seg = c[i:i + seg_len]
        del c[i:i + seg_len]
        j = rng.randrange(len(c) + 1)
        c[j:j] = seg


def perturb(blocks, strength, rng):
    """Random perturbation for ILS escape."""
    result = list(blocks)
    n = len(result)
    for _ in range(strength):
        if rng.random() < 0.6:
            # Random swap
            i, j = rng.sample(range(n), 2)
            result[i], result[j] = result[j], result[i]
        else:
            # Reverse random segment
            i = rng.randrange(max(1, n - 5))
            L = rng.randint(3, min(7, n - i))
            result[i:i + L] = reversed(result[i:i + L])
    return result


def main():
    print("=" * 60)
    print("ILS Ordering Solver with Cosine Pairings")
    print("=" * 60)
    T_START = time.time()

    pieces, inp_ids, out_ids, last = load_pieces()
    X_full, pred_full = load_data()

    # Subsample for fast search
    N_SUB = 2000
    idx = np.random.default_rng(42).choice(len(X_full), N_SUB, replace=False)
    X, pred = X_full[idx], pred_full[idx]
    print(f"Data: {len(X_full)} total, {N_SUB} subsampled, last_piece={last}")

    # ---- Phase 1: Cosine pairings ----
    print("\n--- Phase 1: Cosine Pairings ---")
    pairs = cosine_pairings(pieces, inp_ids, out_ids)

    # Quick check: random ordering MSE
    test = list(pairs)
    random.Random(42).shuffle(test)
    rand_mse = compute_mse(test, pieces, last, X, pred)
    print(f"Random ordering MSE (sub): {rand_mse:.4f}")
    rand_mse_full = compute_mse(test, pieces, last, X_full, pred_full)
    print(f"Random ordering MSE (full): {rand_mse_full:.4f}")

    # ---- Phase 2: Quick SA test (2 min) ----
    print("\n--- Phase 2: Quick SA test (2 min, random start) ---")
    test_best, test_mse, test_it, test_im = sa_optimize(
        test, pieces, last, X, pred, time_limit=120, seed=42)
    test_full = compute_mse(test_best, pieces, last, X_full, pred_full)
    print(f"Quick SA: {test_it} iters, {test_im} imps")
    print(f"  sub MSE={test_mse:.6f}, full MSE={test_full:.6f}")
    print(f"  Time: {time.time() - T_START:.1f}s")

    if test_full > 0.5:
        print("\n*** WARNING: MSE > 0.5 after 2 min SA. Pairings may be wrong. ***")
    elif test_full < 0.05:
        print("\n*** Pairings appear correct! MSE < 0.05 ***")
    else:
        print(f"\n  MSE={test_full:.4f} — promising, continuing with ILS")

    # ---- Phase 3: Build initial orderings ----
    print("\n--- Phase 3: Initial Orderings ---")
    starts = []

    # Greedy inserts
    for seed in [0, 42, 123, 777]:
        t1 = time.time()
        gi = greedy_insert(pairs, pieces, last, X, pred, seed=seed)
        m = compute_mse(gi, pieces, last, X, pred)
        print(f"  Greedy insert (seed={seed}): MSE={m:.4f} ({time.time()-t1:.1f}s)")
        starts.append((f"greedy_{seed}", gi, m))

    # Correction magnitude ordering
    with torch.no_grad():
        mags = []
        for p in pairs:
            h = F.relu(F.linear(X, pieces[p[0]]['weight'], pieces[p[0]]['bias']))
            c = F.linear(h, pieces[p[1]]['weight'], pieces[p[1]]['bias'])
            mags.append((c.norm(dim=1).mean().item(), p))
        mags.sort(reverse=True)
        corr_blocks = [p for _, p in mags]
    m = compute_mse(corr_blocks, pieces, last, X, pred)
    print(f"  Correction magnitude: MSE={m:.4f}")
    starts.append(("corr_mag", corr_blocks, m))

    # Include quick SA result
    starts.append(("quick_sa", test_best, test_mse))

    starts.sort(key=lambda x: x[2])
    print(f"\nRanked starts (sub MSE):")
    for name, _, m in starts:
        print(f"  {name}: {m:.4f}")

    # ---- Phase 4: SA from top starts ----
    print(f"\n--- Phase 4: SA from top 3 starts (90s each) ---")
    global_best = None
    global_best_mse = float('inf')
    sa_results = []

    for si, (name, blocks, init_mse) in enumerate(starts[:3]):
        print(f"\n  SA start {si+1}/3: {name} (MSE={init_mse:.4f})")
        best, best_mse, iters, imps = sa_optimize(
            blocks, pieces, last, X, pred, time_limit=90, seed=si * 7777)
        full_mse = compute_mse(best, pieces, last, X_full, pred_full)
        print(f"    {iters} iters, {imps} imps, sub={best_mse:.6f}, full={full_mse:.6f}")
        sa_results.append((name, best, best_mse, full_mse))

        if best_mse < global_best_mse:
            global_best, global_best_mse = list(best), best_mse
            print(f"    *** GLOBAL BEST (sub): {global_best_mse:.6f} ***")

    print(f"\nPhase 4 elapsed: {time.time() - T_START:.1f}s")

    # ---- Phase 5: ILS (jump + optimize) ----
    print(f"\n--- Phase 5: ILS from global best ---")
    current, current_mse = list(global_best), global_best_mse
    rng = random.Random(54321)
    no_improve = 0
    ils_round = 0

    while True:
        elapsed = time.time() - T_START
        if elapsed > 1000:  # ~17 min limit for ILS
            print(f"  Time limit reached ({elapsed:.0f}s)")
            break
        if ils_round >= 15:
            break

        # Adaptive perturbation: stronger when stuck
        strength = 3 + no_improve * 2
        strength = min(strength, 15)

        perturbed = perturb(current, strength, rng)
        new, new_mse, it, im = sa_optimize(
            perturbed, pieces, last, X, pred,
            time_limit=45, seed=rng.randint(0, 999999))

        improved = new_mse < current_mse
        if improved:
            current, current_mse = list(new), new_mse
            no_improve = 0
        else:
            no_improve += 1

        tag = ""
        if new_mse < global_best_mse:
            global_best, global_best_mse = list(new), new_mse
            tag = " *** GLOBAL BEST ***"

        print(f"  ILS {ils_round+1}: str={strength}, SA({it},{im}), "
              f"MSE={new_mse:.4f} ({'v' if improved else 'x'}){tag}")

        # Reset to global best when stuck
        if no_improve >= 3:
            current, current_mse = list(global_best), global_best_mse
            no_improve = 0
            print(f"  [reset to global best: {global_best_mse:.4f}]")

        ils_round += 1

    print(f"\nILS done. Global best (sub): {global_best_mse:.6f}")
    gb_full = compute_mse(global_best, pieces, last, X_full, pred_full)
    print(f"Global best (full): {gb_full:.6f}")
    print(f"Total elapsed: {time.time() - T_START:.1f}s")

    # ---- Phase 6: Final refinement on full data ----
    print(f"\n--- Phase 6: Final SA on full 10K data (3 min) ---")
    refined, ref_mse, ref_it, ref_im = sa_optimize(
        global_best, pieces, last, X_full, pred_full,
        time_limit=180, seed=99999)
    print(f"  {ref_it} iters, {ref_im} imps, MSE={ref_mse:.6f}")

    # Pick final best
    final = refined if ref_mse < gb_full else global_best
    final_mse = min(ref_mse, gb_full)

    # ---- Output ----
    perm = []
    for inp, out in final:
        perm.extend([inp, out])
    perm.append(last)

    assert sorted(perm) == list(range(97)), f"Invalid: {len(set(perm))} unique"
    assert perm[-1] == 85, f"Last={perm[-1]}, expected 85"

    print(f"\n{'=' * 60}")
    print(f"FINAL MSE: {final_mse:.6f}")
    print(f"permutation: {','.join(map(str, perm))}")
    print(f"Total time: {time.time() - T_START:.1f}s")
    print("Verified: 97 unique values 0-96, piece 85 last.")


if __name__ == "__main__":
    main()

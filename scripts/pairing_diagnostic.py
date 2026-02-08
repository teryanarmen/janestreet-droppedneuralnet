"""Pairing Diagnostic — identify likely wrong pairings via position sensitivity.

For each of 48 blocks in current solution:
1. Relocate it to every position, measure MSE at each
2. Compute "position sensitivity" = how peaked the MSE curve is
3. High sensitivity = sharply position-specific = likely correct pairing
4. Low sensitivity = position-insensitive = likely wrong pairing (useless everywhere)

Then for suspicious pairs (low sensitivity), try swapping out pieces between pairs
to see if any swap improves MSE.

Does NOT write to best_solution.txt.

Usage: python3 scripts/pairing_diagnostic.py
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
import csv

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

BEST_PERM = [86,32,61,40,16,83,50,66,81,12,4,96,77,36,1,90,27,17,31,24,0,67,15,46,64,8,18,63,87,92,14,26,42,6,35,19,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,10,72,37,22,95,80,44,70,28,75,41,82,23,57,69,71,13,11,58,89,68,47,39,29,84,51]
CURRENT_PAIRS = [(BEST_PERM[2*i], BEST_PERM[2*i+1]) for i in range(48)]


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    return pieces


def load_data():
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


@torch.no_grad()
def compute_mse(pairs, pieces, last_piece, X, pred):
    last_sd = pieces[last_piece]
    x = X.clone()
    for inp_i, out_i in pairs:
        h = F.linear(x, pieces[inp_i]['weight'], pieces[inp_i]['bias'])
        h = F.relu(h)
        x = x + F.linear(h, pieces[out_i]['weight'], pieces[out_i]['bias'])
    output = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return ((output - pred) ** 2).mean().item()


@torch.no_grad()
def main():
    pieces = load_pieces()
    X, pred = load_data()
    last_piece = 85

    baseline_mse = compute_mse(CURRENT_PAIRS, pieces, last_piece, X, pred)
    print(f"Baseline MSE: {baseline_mse:.6f}\n")

    # ============================================================
    # PHASE 1: Position sensitivity for all 48 blocks
    # ============================================================
    print("=" * 70)
    print("PHASE 1: Position Sensitivity Analysis (all 48 blocks)")
    print("=" * 70)

    sensitivities = []

    for block_pos in range(48):
        block = CURRENT_PAIRS[block_pos]
        remaining = [p for i, p in enumerate(CURRENT_PAIRS) if i != block_pos]

        mses = []
        for insert_pos in range(48):
            test_pairs = remaining[:insert_pos] + [block] + remaining[insert_pos:]
            mse = compute_mse(test_pairs, pieces, last_piece, X, pred)
            mses.append(mse)

        mse_array = np.array(mses)
        best_pos = np.argmin(mse_array)
        best_mse = mse_array[best_pos]
        n_within_5pct = sum(1 for m in mses if m <= best_mse * 1.05)

        sensitivities.append({
            'pos': block_pos,
            'pair': block,
            'best_pos': best_pos,
            'best_mse': best_mse,
            'current_is_best': best_pos == block_pos,
            'mse_std': mse_array.std(),
            'mse_range': mse_array.max() - mse_array.min(),
            'n_within_5pct': n_within_5pct,
            'mses': mses,
        })

        if (block_pos + 1) % 8 == 0:
            print(f"  {block_pos + 1}/48 blocks analyzed")

    # Sort by sensitivity (n_within_5pct: more = less sensitive = more suspicious)
    sensitivities.sort(key=lambda x: -x['n_within_5pct'])

    print(f"\n{'Pos':>3s} {'Pair':>10s} {'BestPos':>7s} {'Optimal':>7s} {'Std':>8s} {'Range':>8s} {'#5%':>4s} {'Verdict':>12s}")
    print("-" * 70)
    for s in sensitivities:
        if s['n_within_5pct'] >= 20:
            verdict = "SUSPICIOUS"
        elif s['n_within_5pct'] >= 10:
            verdict = "weak"
        elif s['n_within_5pct'] >= 5:
            verdict = "moderate"
        else:
            verdict = "CONFIDENT"
        print(f"{s['pos']:>3d} {str(s['pair']):>10s} {s['best_pos']:>7d} {'YES' if s['current_is_best'] else 'NO':>7s} "
              f"{s['mse_std']:>8.4f} {s['mse_range']:>8.4f} {s['n_within_5pct']:>4d} {verdict:>12s}")

    # ============================================================
    # PHASE 2: Pair swap experiments for suspicious blocks
    # ============================================================
    suspicious = [s for s in sensitivities if s['n_within_5pct'] >= 15]
    print(f"\n{'='*70}")
    print(f"PHASE 2: Pair Swap Experiments ({len(suspicious)} suspicious blocks)")
    print("=" * 70)
    print("For each suspicious pair, try swapping its out piece with every other pair.")

    improvements_found = []

    for s in suspicious:
        pos_a = s['pos']
        inp_a, out_a = CURRENT_PAIRS[pos_a]
        print(f"\n  Block at pos {pos_a}: ({inp_a},{out_a}), #5%={s['n_within_5pct']}")

        best_swap_mse = baseline_mse
        best_swap_partner = None

        for pos_b in range(48):
            if pos_b == pos_a:
                continue
            inp_b, out_b = CURRENT_PAIRS[pos_b]

            # Swap out pieces: (inp_a, out_b) and (inp_b, out_a)
            test_pairs = list(CURRENT_PAIRS)
            test_pairs[pos_a] = (inp_a, out_b)
            test_pairs[pos_b] = (inp_b, out_a)
            mse = compute_mse(test_pairs, pieces, last_piece, X, pred)

            if mse < best_swap_mse:
                best_swap_mse = mse
                best_swap_partner = pos_b
                delta = mse - baseline_mse
                print(f"    IMPROVEMENT: swap out with pos {pos_b} ({inp_b},{out_b}): "
                      f"MSE={mse:.6f} (delta={delta:+.6f})")

        if best_swap_partner is not None:
            inp_b, out_b = CURRENT_PAIRS[best_swap_partner]
            improvements_found.append({
                'pos_a': pos_a, 'pair_a': (inp_a, out_a),
                'pos_b': best_swap_partner, 'pair_b': (inp_b, out_b),
                'new_mse': best_swap_mse,
                'delta': best_swap_mse - baseline_mse,
            })
        else:
            print(f"    No improving swap found")

    # Also try inp swaps for suspicious blocks
    print(f"\n{'='*70}")
    print(f"PHASE 2b: Inp Swap Experiments ({len(suspicious)} suspicious blocks)")
    print("=" * 70)

    for s in suspicious:
        pos_a = s['pos']
        inp_a, out_a = CURRENT_PAIRS[pos_a]
        print(f"\n  Block at pos {pos_a}: ({inp_a},{out_a}), #5%={s['n_within_5pct']}")

        best_swap_mse = baseline_mse
        best_swap_partner = None

        for pos_b in range(48):
            if pos_b == pos_a:
                continue
            inp_b, out_b = CURRENT_PAIRS[pos_b]

            # Swap inp pieces: (inp_b, out_a) and (inp_a, out_b)
            test_pairs = list(CURRENT_PAIRS)
            test_pairs[pos_a] = (inp_b, out_a)
            test_pairs[pos_b] = (inp_a, out_b)
            mse = compute_mse(test_pairs, pieces, last_piece, X, pred)

            if mse < best_swap_mse:
                best_swap_mse = mse
                best_swap_partner = pos_b
                delta = mse - baseline_mse
                print(f"    IMPROVEMENT: swap inp with pos {pos_b} ({inp_b},{out_b}): "
                      f"MSE={mse:.6f} (delta={delta:+.6f})")

        if best_swap_partner is not None:
            inp_b, out_b = CURRENT_PAIRS[best_swap_partner]
            improvements_found.append({
                'pos_a': pos_a, 'pair_a': (inp_a, out_a),
                'pos_b': best_swap_partner, 'pair_b': (inp_b, out_b),
                'new_mse': best_swap_mse,
                'delta': best_swap_mse - baseline_mse,
                'swap_type': 'inp',
            })
        else:
            print(f"    No improving swap found")

    # ============================================================
    # SUMMARY
    # ============================================================
    print(f"\n{'='*70}")
    print("SUMMARY")
    print("=" * 70)

    n_confident = sum(1 for s in sensitivities if s['n_within_5pct'] < 5)
    n_moderate = sum(1 for s in sensitivities if 5 <= s['n_within_5pct'] < 10)
    n_weak = sum(1 for s in sensitivities if 10 <= s['n_within_5pct'] < 20)
    n_suspicious = sum(1 for s in sensitivities if s['n_within_5pct'] >= 20)

    print(f"  CONFIDENT (sharply position-specific, <5 within 5%): {n_confident}/48")
    print(f"  Moderate (5-9 within 5%): {n_moderate}/48")
    print(f"  Weak (10-19 within 5%): {n_weak}/48")
    print(f"  SUSPICIOUS (position-insensitive, ≥20 within 5%): {n_suspicious}/48")

    if improvements_found:
        print(f"\n  {len(improvements_found)} improving pair swaps found:")
        for imp in sorted(improvements_found, key=lambda x: x['delta']):
            swap_type = imp.get('swap_type', 'out')
            print(f"    Swap {swap_type}: pos {imp['pos_a']} {imp['pair_a']} <-> "
                  f"pos {imp['pos_b']} {imp['pair_b']}: "
                  f"MSE={imp['new_mse']:.6f} (delta={imp['delta']:+.6f})")
    else:
        print(f"\n  No improving pair swaps found")

    # Print the confident blocks (most likely correct pairings)
    confident = [s for s in sensitivities if s['n_within_5pct'] < 5]
    confident.sort(key=lambda x: x['pos'])
    print(f"\n  Most confident pairings (position-specific):")
    for s in confident:
        print(f"    pos={s['pos']:2d} pair={s['pair']} #5%={s['n_within_5pct']}")


if __name__ == "__main__":
    main()

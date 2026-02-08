import argparse
import os
import random
import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"), map_location="cpu", weights_only=True)
        pieces[i] = sd

    inp_pieces = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_pieces = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    last_piece = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]
    return pieces, inp_pieces, out_pieces, last_piece


def load_data(sample_size=None, seed=0):
    import csv
    with open(CSV_PATH, 'r') as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    if sample_size is not None and sample_size < len(data):
        rng = np.random.default_rng(seed)
        idx = rng.choice(len(data), size=sample_size, replace=False)
        data = data[idx]
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    return X, pred


def parse_best_solution():
    with open(BEST_PATH, "r") as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = [int(x) for x in line.split(":", 1)[1].strip().split(",")]
                return perm
    raise RuntimeError("No permutation found in best_solution.txt")


def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h


def run_chain(x, pieces, pairs):
    for inp_idx, out_idx in pairs:
        x = block_forward(x, pieces, inp_idx, out_idx)
    return x


def compute_mse(output, pred):
    return ((output - pred) ** 2).mean().item()


def generate_contexts(base_pairs, num_contexts, swaps, rng):
    contexts = []
    for c in range(num_contexts):
        order = list(base_pairs)
        for _ in range(swaps):
            if len(order) < 2:
                break
            i = rng.randrange(len(order))
            j = rng.randrange(len(order))
            if i != j:
                order[i], order[j] = order[j], order[i]
        contexts.append(order)
    return contexts


def score_candidate(X, pred, pieces, prefix_pairs, candidate_pair, suffix_pairs, last_sd):
    x = run_chain(X, pieces, prefix_pairs)
    x = block_forward(x, pieces, candidate_pair[0], candidate_pair[1])
    x = run_chain(x, pieces, suffix_pairs)
    out = F.linear(x, last_sd['weight'], last_sd['bias']).squeeze(-1)
    return compute_mse(out, pred)


@torch.no_grad()
def backward_peeling(args):
    pieces, inp_pieces, out_pieces, last_piece = load_pieces()
    last_sd = pieces[last_piece]
    X, pred = load_data(sample_size=args.samples, seed=args.seed)

    perm = parse_best_solution()
    if perm[-1] != last_piece:
        print(f"Warning: last piece in best_solution is {perm[-1]}, expected {last_piece}")

    base_pairs = [(perm[i], perm[i + 1]) for i in range(0, 96, 2)]

    rng = random.Random(args.seed)
    fixed_suffix = []  # list of pairs in order (positions p+1..47)
    fixed_set = set()

    for step in range(args.max_positions):
        p = 47 - step
        remaining = [pair for pair in base_pairs if pair not in fixed_set]
        if len(remaining) != p + 1:
            print(f"Inconsistent remaining pairs at position {p}: got {len(remaining)}, expected {p+1}")
            break

        contexts = generate_contexts(remaining, args.contexts, args.swaps, rng)
        candidates = list(remaining)

        win_counts = {cand: 0 for cand in candidates}
        topk_counts = {cand: 0 for cand in candidates}
        rank_sums = {cand: 0 for cand in candidates}
        mse_sums = {cand: 0.0 for cand in candidates}

        for ctx_idx, ctx_order in enumerate(contexts):
            mses = []
            for cand in candidates:
                prefix = [pair for pair in ctx_order if pair != cand]
                mse = score_candidate(X, pred, pieces, prefix, cand, fixed_suffix, last_sd)
                mses.append(mse)

            order = np.argsort(mses)
            for rank, idx in enumerate(order):
                cand = candidates[idx]
                rank_sums[cand] += (rank + 1)
                mse_sums[cand] += mses[idx]
                if rank == 0:
                    win_counts[cand] += 1
                if rank < args.topk:
                    topk_counts[cand] += 1

            best_idx = order[0]
            print(f"pos {p:2d} | ctx {ctx_idx+1:02d}/{args.contexts} best {candidates[best_idx]} mse={mses[best_idx]:.6f}")

        # decide
        winners = [c for c in candidates if win_counts[c] == args.contexts]
        if winners:
            winners.sort(key=lambda c: rank_sums[c])
            chosen = winners[0]
            status = "CERTAIN"
        else:
            chosen = min(candidates, key=lambda c: rank_sums[c])
            status = "UNCERTAIN"

        avg_rank = rank_sums[chosen] / args.contexts
        avg_mse = mse_sums[chosen] / args.contexts

        print(
            f"pos {p:2d} chosen {chosen} | status={status} | "
            f"avg_rank={avg_rank:.2f} | win={win_counts[chosen]}/{args.contexts} | "
            f"top{args.topk}={topk_counts[chosen]}/{args.contexts} | avg_mse={avg_mse:.6f}"
        )

        if status != "CERTAIN" and args.require_consensus:
            print("Stopping: no consensus winner across contexts.")
            break

        fixed_suffix = [chosen] + fixed_suffix
        fixed_set.add(chosen)

    print("\nFixed suffix (from earliest fixed to end):")
    for pair in fixed_suffix:
        print(pair)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Multi-context backward peeling (fixed pairings).")
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--contexts", type=int, default=20)
    parser.add_argument("--swaps", type=int, default=8)
    parser.add_argument("--topk", type=int, default=10)
    parser.add_argument("--max-positions", type=int, default=3)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--require-consensus", action="store_true")
    args = parser.parse_args()

    torch.set_grad_enabled(False)
    backward_peeling(args)

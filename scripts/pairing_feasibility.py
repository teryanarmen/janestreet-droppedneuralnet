"""Quick feasibility test: can we identify correct pairings from hidden-space structure?

For each (inp, out) pair, compare:
  - Per-neuron activation rates of inp on raw X (96D)
  - Per-neuron column norms of out's W_out (96D)

Correct pairs should show higher correlation (co-trained weights).

Also tests several other pairing signals for comparison.
"""

import torch
import torch.nn.functional as F
import numpy as np
import os
from scipy.optimize import linear_sum_assignment

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")
BEST_PATH = os.path.join(ROOT, "best_solution.txt")


def load_all():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    inp_ids = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_ids = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    last_id = [i for i, sd in pieces.items() if sd['weight'].shape == (1, 48)][0]

    import csv
    with open(CSV_PATH) as f:
        reader = csv.reader(f)
        next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])

    with open(BEST_PATH) as f:
        for line in f:
            if line.startswith("permutation:"):
                perm = list(map(int, line.split(":")[1].strip().split(",")))

    current_pairs = [(perm[2*i], perm[2*i+1]) for i in range(48)]
    return pieces, inp_ids, out_ids, last_id, X, pred, current_pairs


@torch.no_grad()
def main():
    pieces, inp_ids, out_ids, last_id, X, pred, current_pairs = load_all()
    current_set = set(current_pairs)

    print("=== Pairing Feasibility Test ===\n")
    print(f"48 inp pieces, 48 out pieces, 2304 possible pairs")
    print(f"Current solution has 48 pairings\n")

    N = len(X)

    # === Compute per-neuron features for each piece ===

    # For each inp: activation rate per neuron (96D)
    inp_act_rates = {}  # inp_id -> (96,) tensor
    inp_act_means = {}  # mean activation value (not just rate)
    inp_act_vars = {}   # variance of pre-ReLU activations
    for iid in inp_ids:
        W, b = pieces[iid]['weight'], pieces[iid]['bias']
        pre_relu = F.linear(X, W, b)  # (N, 96)
        inp_act_rates[iid] = (pre_relu > 0).float().mean(dim=0)  # (96,)
        inp_act_means[iid] = F.relu(pre_relu).mean(dim=0)  # (96,)
        inp_act_vars[iid] = pre_relu.var(dim=0)  # (96,)

    # For each out: column norms of W_out (96D), and row norms
    out_col_norms = {}
    out_row_norms = {}
    for oid in out_ids:
        W = pieces[oid]['weight']  # (48, 96)
        out_col_norms[oid] = W.norm(dim=0)  # (96,) - norm of each column
        out_row_norms[oid] = W.norm(dim=1)  # (48,) - norm of each row

    # === Signal 1: Correlation between activation rate and column norm ===
    print("--- Signal 1: corr(activation_rate, column_norm) ---")
    scores_1 = {}
    for iid in inp_ids:
        for oid in out_ids:
            a = inp_act_rates[iid]
            w = out_col_norms[oid]
            corr = torch.corrcoef(torch.stack([a, w]))[0, 1].item()
            scores_1[(iid, oid)] = corr

    current_corrs = [scores_1[p] for p in current_pairs]
    all_corrs = list(scores_1.values())
    print(f"  Current pairs: mean={np.mean(current_corrs):.4f}, "
          f"median={np.median(current_corrs):.4f}")
    print(f"  All pairs:     mean={np.mean(all_corrs):.4f}, "
          f"median={np.median(all_corrs):.4f}")

    # Rank of current pairs among all pairs for same inp
    ranks_1 = []
    for iid, oid in current_pairs:
        all_for_inp = sorted([(scores_1[(iid, o)], o) for o in out_ids], reverse=True)
        rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
        ranks_1.append(rank)
    print(f"  Current pair ranks: mean={np.mean(ranks_1):.1f}, "
          f"median={np.median(ranks_1):.0f}, "
          f"rank-1: {sum(1 for r in ranks_1 if r == 0)}/48")

    # === Signal 2: Correlation between mean activation and column norm ===
    print("\n--- Signal 2: corr(mean_activation, column_norm) ---")
    scores_2 = {}
    for iid in inp_ids:
        for oid in out_ids:
            a = inp_act_means[iid]
            w = out_col_norms[oid]
            corr = torch.corrcoef(torch.stack([a, w]))[0, 1].item()
            scores_2[(iid, oid)] = corr

    current_corrs2 = [scores_2[p] for p in current_pairs]
    all_corrs2 = list(scores_2.values())
    print(f"  Current pairs: mean={np.mean(current_corrs2):.4f}")
    print(f"  All pairs:     mean={np.mean(all_corrs2):.4f}")

    ranks_2 = []
    for iid, oid in current_pairs:
        all_for_inp = sorted([(scores_2[(iid, o)], o) for o in out_ids], reverse=True)
        rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
        ranks_2.append(rank)
    print(f"  Current pair ranks: mean={np.mean(ranks_2):.1f}, "
          f"median={np.median(ranks_2):.0f}, "
          f"rank-1: {sum(1 for r in ranks_2 if r == 0)}/48")

    # === Signal 3: W_out @ W_inp product (Frobenius norm) ===
    print("\n--- Signal 3: ||W_out @ W_inp||_F ---")
    scores_3 = {}
    for iid in inp_ids:
        Wi = pieces[iid]['weight']  # (96, 48)
        for oid in out_ids:
            Wo = pieces[oid]['weight']  # (48, 96)
            prod = Wo @ Wi  # (48, 48)
            scores_3[(iid, oid)] = prod.norm().item()

    ranks_3 = []
    for iid, oid in current_pairs:
        all_for_inp = sorted([(scores_3[(iid, o)], o) for o in out_ids], reverse=True)
        rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
        ranks_3.append(rank)
    print(f"  Current pair ranks: mean={np.mean(ranks_3):.1f}, "
          f"median={np.median(ranks_3):.0f}, "
          f"rank-1: {sum(1 for r in ranks_3 if r == 0)}/48")

    # === Signal 4: Correction magnitude on raw X ===
    print("\n--- Signal 4: ||correction(X)||_F per pair ---")
    scores_4 = {}
    for iid in inp_ids:
        Wi, bi = pieces[iid]['weight'], pieces[iid]['bias']
        h = F.relu(F.linear(X, Wi, bi))  # (N, 96)
        for oid in out_ids:
            Wo, bo = pieces[oid]['weight'], pieces[oid]['bias']
            corr = F.linear(h, Wo, bo)  # (N, 48)
            scores_4[(iid, oid)] = corr.norm().item()

    ranks_4 = []
    for iid, oid in current_pairs:
        all_for_inp = sorted([(scores_4[(iid, o)], o) for o in out_ids])
        rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
        ranks_4.append(rank)
    print(f"  Current pair ranks (ascending): mean={np.mean(ranks_4):.1f}, "
          f"median={np.median(ranks_4):.0f}, "
          f"rank-1: {sum(1 for r in ranks_4 if r == 0)}/48")

    # === Signal 5: Cosine similarity between activation variance and column norm ===
    print("\n--- Signal 5: cosine(activation_variance, column_norm²) ---")
    scores_5 = {}
    for iid in inp_ids:
        for oid in out_ids:
            a = inp_act_vars[iid]
            w = out_col_norms[oid] ** 2
            cos = F.cosine_similarity(a.unsqueeze(0), w.unsqueeze(0)).item()
            scores_5[(iid, oid)] = cos

    ranks_5 = []
    for iid, oid in current_pairs:
        all_for_inp = sorted([(scores_5[(iid, o)], o) for o in out_ids], reverse=True)
        rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
        ranks_5.append(rank)
    print(f"  Current pair ranks: mean={np.mean(ranks_5):.1f}, "
          f"median={np.median(ranks_5):.0f}, "
          f"rank-1: {sum(1 for r in ranks_5 if r == 0)}/48")

    # === Signal 6: Dead neuron matching ===
    # Neurons with low activation rate in inp should have small column norms in out
    print("\n--- Signal 6: Dead neuron matching ---")
    scores_6 = {}
    for iid in inp_ids:
        rates = inp_act_rates[iid]
        dead_mask = rates < 0.1  # neurons that rarely fire
        n_dead = dead_mask.sum().item()
        if n_dead == 0:
            for oid in out_ids:
                scores_6[(iid, oid)] = 0.0
            continue
        for oid in out_ids:
            cn = out_col_norms[oid]
            # Mean column norm of dead neurons (should be small for correct pair)
            dead_norm = cn[dead_mask].mean().item() if n_dead > 0 else 0.0
            alive_norm = cn[~dead_mask].mean().item()
            scores_6[(iid, oid)] = alive_norm - dead_norm  # higher = better separation

    ranks_6 = []
    n_dead_pieces = 0
    for iid, oid in current_pairs:
        if any(scores_6[(iid, o)] != 0 for o in out_ids):
            n_dead_pieces += 1
            all_for_inp = sorted([(scores_6[(iid, o)], o) for o in out_ids], reverse=True)
            rank = next(i for i, (_, o) in enumerate(all_for_inp) if o == oid)
            ranks_6.append(rank)
    if ranks_6:
        print(f"  Pieces with dead neurons: {n_dead_pieces}/48")
        print(f"  Current pair ranks: mean={np.mean(ranks_6):.1f}, "
              f"rank-1: {sum(1 for r in ranks_6 if r == 0)}/{len(ranks_6)}")
    else:
        print(f"  No pieces have dead neurons (rate < 0.1)")

    # === Hungarian matching on best signal ===
    print("\n--- Hungarian Matching ---")
    for name, scores, maximize in [
        ("Signal 1 (act_rate×col_norm)", scores_1, True),
        ("Signal 2 (mean_act×col_norm)", scores_2, True),
        ("Signal 5 (var×col_norm²)", scores_5, True),
    ]:
        # Build cost matrix
        cost = np.zeros((48, 48))
        for ri, iid in enumerate(inp_ids):
            for ci, oid in enumerate(out_ids):
                cost[ri, ci] = scores[(iid, oid)]
        if maximize:
            cost = -cost  # Hungarian minimizes
        row_ind, col_ind = linear_sum_assignment(cost)
        hungarian_pairs = set()
        for r, c in zip(row_ind, col_ind):
            hungarian_pairs.add((inp_ids[r], out_ids[c]))
        agreement = len(hungarian_pairs & current_set)
        print(f"  {name}: {agreement}/48 agree with current")

    # === Summary ===
    print(f"\n{'='*50}")
    print("SUMMARY: Which signals discriminate correct pairings?")
    print(f"{'='*50}")
    print(f"  Signal 1 (act_rate × col_norm):  mean rank {np.mean(ranks_1):.1f}/48")
    print(f"  Signal 2 (mean_act × col_norm):  mean rank {np.mean(ranks_2):.1f}/48")
    print(f"  Signal 3 (||W_out@W_inp||):      mean rank {np.mean(ranks_3):.1f}/48")
    print(f"  Signal 4 (||correction||):        mean rank {np.mean(ranks_4):.1f}/48")
    print(f"  Signal 5 (var × col_norm²):      mean rank {np.mean(ranks_5):.1f}/48")
    print(f"\n  Random baseline: mean rank 23.5/48")
    print(f"  Perfect signal:  mean rank 0.0/48")


if __name__ == "__main__":
    main()

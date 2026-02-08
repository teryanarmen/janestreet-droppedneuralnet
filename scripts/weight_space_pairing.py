"""Weight-space structural signals for (inp, out) pairing.

Tests whether co-training leaves detectable correlations in the weight
matrices themselves, without needing input data. Key signals:
1. Row-norm/column-norm correlation (neuron importance alignment)
2. SVD subspace alignment
3. Bias-predicted dead neurons vs W_out column norms
4. Canonical correlation analysis
5. W_out @ W_inp eigenvalue structure

Usage: python3 scripts/weight_space_pairing.py
"""

import torch
import numpy as np
import os
from scipy.stats import pearsonr, spearmanr
from scipy.linalg import subspace_angles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")

# Current best solution pairings (from best_solution.txt)
BEST_PERM = [86,32,61,40,16,83,50,66,81,12,4,96,77,36,1,90,27,17,31,24,0,67,15,46,64,8,18,63,87,92,14,26,42,6,35,19,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,10,72,37,22,95,80,44,70,28,75,41,82,23,57,69,71,13,11,58,89,68,47,39,29,84,51]
CURRENT_PAIRS = [(BEST_PERM[2*i], BEST_PERM[2*i+1]) for i in range(48)]


def load_pieces():
    pieces = {}
    for i in range(97):
        sd = torch.load(os.path.join(PIECES_DIR, f"piece_{i}.pth"),
                        map_location='cpu', weights_only=True)
        pieces[i] = sd
    inp_idx = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (96, 48)])
    out_idx = sorted([i for i, sd in pieces.items() if sd['weight'].shape == (48, 96)])
    return pieces, inp_idx, out_idx


def signal_row_col_norm_pearson(W_inp, b_inp, W_out, b_out):
    """Pearson correlation between W_inp row norms and W_out column norms."""
    row_norms = torch.norm(W_inp, dim=1).numpy()  # (96,)
    col_norms = torch.norm(W_out, dim=0).numpy()  # (96,)
    if row_norms.std() < 1e-10 or col_norms.std() < 1e-10:
        return 0.0
    r, _ = pearsonr(row_norms, col_norms)
    return r


def signal_row_col_norm_spearman(W_inp, b_inp, W_out, b_out):
    """Spearman rank correlation between W_inp row norms and W_out column norms."""
    row_norms = torch.norm(W_inp, dim=1).numpy()
    col_norms = torch.norm(W_out, dim=0).numpy()
    r, _ = spearmanr(row_norms, col_norms)
    return r


def signal_svd_alignment(W_inp, b_inp, W_out, b_out, k=10):
    """Alignment between top-k left singular vectors of W_inp and W_out.T.

    W_inp (96, 48): SVD gives U_inp (96, 96) — the hidden-space directions
    W_out.T (96, 48): SVD gives U_out (96, 96) — the hidden-space directions
    For correct pairs, these should share subspace structure.
    """
    U_inp, _, _ = torch.linalg.svd(W_inp, full_matrices=False)
    U_out, _, _ = torch.linalg.svd(W_out.T, full_matrices=False)
    # Top-k left singular vectors (columns of U)
    # But W_inp is (96,48) so U_inp is (96,48) with full_matrices=False
    # We want the 96-dim hidden space directions, which are the LEFT singular vectors
    A = U_inp[:, :k].numpy()
    B = U_out[:, :k].numpy()
    angles = subspace_angles(A, B)
    # Return mean cosine of principal angles (1 = aligned, 0 = orthogonal)
    return np.mean(np.cos(angles))


def signal_bias_dead_neuron(W_inp, b_inp, W_out, b_out):
    """Use bias of inp to predict dead neurons, check if W_out columns agree.

    Large negative bias_inp[k] → neuron k is hard to activate → likely dead.
    If dead, W_out[:,k] should have small norm (no gradient to update it).
    Score: negative correlation between bias_inp and W_out column norms.
    (More negative bias → smaller column norm → positive correlation expected)
    """
    bias = b_inp.numpy()  # (96,)
    col_norms = torch.norm(W_out, dim=0).numpy()  # (96,)
    if bias.std() < 1e-10 or col_norms.std() < 1e-10:
        return 0.0
    r, _ = pearsonr(bias, col_norms)
    return r  # Expect positive: more positive bias → more active → bigger W_out column


def signal_cca(W_inp, b_inp, W_out, b_out, k=10):
    """Canonical correlation between W_inp rows and W_out columns.

    W_inp rows (96 vectors of dim 48) and W_out columns (96 vectors of dim 48).
    CCA finds linear combinations that maximize correlation.
    For correct pairs, the top canonical correlations should be higher.
    """
    # W_inp: (96, 48), each row is a 48-dim vector
    # W_out: (48, 96), each column is a 48-dim vector → W_out.T: (96, 48)
    A = W_inp.numpy()  # (96, 48)
    B = W_out.T.numpy()  # (96, 48)

    # Center
    A = A - A.mean(axis=0, keepdims=True)
    B = B - B.mean(axis=0, keepdims=True)

    # Cross-covariance
    n = A.shape[0]
    Caa = (A.T @ A) / n + 1e-6 * np.eye(48)
    Cbb = (B.T @ B) / n + 1e-6 * np.eye(48)
    Cab = (A.T @ B) / n

    # CCA via generalized eigenvalue problem
    Caa_inv_sqrt = np.linalg.cholesky(np.linalg.inv(Caa))
    M = Caa_inv_sqrt.T @ Cab @ np.linalg.inv(Cbb) @ Cab.T @ Caa_inv_sqrt
    eigvals = np.sort(np.real(np.linalg.eigvals(M)))[::-1]
    # Top-k canonical correlations (sqrt of eigenvalues)
    top_k = np.sqrt(np.clip(eigvals[:k], 0, None))
    return np.mean(top_k)


def signal_product_trace(W_inp, b_inp, W_out, b_out):
    """Trace of W_out @ W_inp normalized by dimensions.
    Already tested as a scalar, but including for completeness.
    """
    P = W_out @ W_inp  # (48, 48)
    return torch.trace(P).item() / 48


def signal_product_rank(W_inp, b_inp, W_out, b_out):
    """Effective rank of W_out @ W_inp (Shannon entropy of normalized singular values).
    Correct pairs might have lower effective rank (more structured composition).
    """
    P = W_out @ W_inp  # (48, 48)
    s = torch.linalg.svdvals(P).numpy()
    s = s / s.sum()
    s = s[s > 1e-10]
    entropy = -np.sum(s * np.log(s))
    return entropy  # Lower = more concentrated = more structured


def signal_row_col_cosine(W_inp, b_inp, W_out, b_out):
    """Average cosine similarity between W_inp rows and corresponding W_out columns.

    For each hidden neuron k, compute cosine(W_inp[k,:], W_out[:,k]).
    Co-adapted pairs might have aligned directions.
    """
    row_vecs = W_inp  # (96, 48)
    col_vecs = W_out.T  # (96, 48) — each row is a column of W_out
    # Normalize
    row_norm = row_vecs / (torch.norm(row_vecs, dim=1, keepdim=True) + 1e-10)
    col_norm = col_vecs / (torch.norm(col_vecs, dim=1, keepdim=True) + 1e-10)
    cosines = (row_norm * col_norm).sum(dim=1)  # (96,)
    return cosines.mean().item()


def signal_abs_row_col_cosine(W_inp, b_inp, W_out, b_out):
    """Average absolute cosine similarity between W_inp rows and W_out columns.
    Direction might be flipped (ReLU discards sign info).
    """
    row_vecs = W_inp  # (96, 48)
    col_vecs = W_out.T  # (96, 48)
    row_norm = row_vecs / (torch.norm(row_vecs, dim=1, keepdim=True) + 1e-10)
    col_norm = col_vecs / (torch.norm(col_vecs, dim=1, keepdim=True) + 1e-10)
    cosines = (row_norm * col_norm).sum(dim=1).abs()
    return cosines.mean().item()


SIGNALS = {
    'row_col_pearson': signal_row_col_norm_pearson,
    'row_col_spearman': signal_row_col_norm_spearman,
    'svd_align_k10': signal_svd_alignment,
    'bias_dead_neuron': signal_bias_dead_neuron,
    'cca_k10': signal_cca,
    'product_trace': signal_product_trace,
    'product_rank': signal_product_rank,
    'row_col_cosine': signal_row_col_cosine,
    'abs_row_col_cosine': signal_abs_row_col_cosine,
}


def main():
    pieces, inp_idx, out_idx = load_pieces()

    print(f"Loaded {len(inp_idx)} inp pieces, {len(out_idx)} out pieces")
    print(f"Current solution has {len(CURRENT_PAIRS)} pairs\n")

    # Build a lookup: which out goes with which inp in current solution
    current_pair_set = set(CURRENT_PAIRS)

    # For each signal, compute score for all 2304 (inp, out) pairs
    for sig_name, sig_fn in SIGNALS.items():
        print(f"\n{'='*60}")
        print(f"Signal: {sig_name}")
        print(f"{'='*60}")

        scores = {}
        for i in inp_idx:
            W_inp = pieces[i]['weight']  # (96, 48)
            b_inp = pieces[i]['bias']    # (96,)
            for o in out_idx:
                W_out = pieces[o]['weight']  # (48, 96)
                b_out = pieces[o]['bias']    # (48,)
                try:
                    s = sig_fn(W_inp, b_inp, W_out, b_out)
                    scores[(i, o)] = s
                except Exception as e:
                    scores[(i, o)] = float('nan')

        # For each current pair, rank it among all 48 possible partners
        ranks = []
        for inp_i, out_i in CURRENT_PAIRS:
            # Score of current pair
            current_score = scores[(inp_i, out_i)]
            # All scores for this inp
            all_scores = [(scores[(inp_i, o)], o) for o in out_idx]
            # Sort descending (higher score = "better" signal)
            all_scores.sort(key=lambda x: -x[0])
            rank = [o for _, o in all_scores].index(out_i)
            ranks.append(rank)

        ranks = np.array(ranks)
        print(f"  Mean rank: {ranks.mean():.1f}/48 (random=23.5)")
        print(f"  Median rank: {np.median(ranks):.1f}")
        print(f"  Rank 0 (best): {(ranks == 0).sum()}/48")
        print(f"  Top 5: {(ranks < 5).sum()}/48")
        print(f"  Top 10: {(ranks < 10).sum()}/48")
        print(f"  Worst rank: {ranks.max()}")

        # Also check if sorting ascending is better
        ranks_asc = []
        for inp_i, out_i in CURRENT_PAIRS:
            all_scores = [(scores[(inp_i, o)], o) for o in out_idx]
            all_scores.sort(key=lambda x: x[0])  # ascending
            rank = [o for _, o in all_scores].index(out_i)
            ranks_asc.append(rank)
        ranks_asc = np.array(ranks_asc)

        better = "DESC" if ranks.mean() < ranks_asc.mean() else "ASC"
        print(f"  Ascending mean rank: {ranks_asc.mean():.1f}/48")
        print(f"  Better direction: {better}")
        best_ranks = ranks if ranks.mean() < ranks_asc.mean() else ranks_asc

        # Show specific pair ranks for top and bottom
        if best_ranks.mean() < 20:  # Only show details if signal looks promising
            pair_ranks = list(zip(CURRENT_PAIRS, best_ranks))
            pair_ranks.sort(key=lambda x: x[1])
            print(f"\n  Best-ranked pairs:")
            for (inp_i, out_i), r in pair_ranks[:5]:
                print(f"    ({inp_i},{out_i}) rank={r}")
            print(f"  Worst-ranked pairs:")
            for (inp_i, out_i), r in pair_ranks[-5:]:
                print(f"    ({inp_i},{out_i}) rank={r}")

    # Summary
    print(f"\n{'='*60}")
    print("SUMMARY")
    print(f"{'='*60}")
    print(f"{'Signal':<25} {'Mean':>6} {'#Rank0':>7} {'#Top5':>6} {'#Top10':>7}")
    print("-" * 55)
    for sig_name, sig_fn in SIGNALS.items():
        scores = {}
        for i in inp_idx:
            W_inp = pieces[i]['weight']
            b_inp = pieces[i]['bias']
            for o in out_idx:
                W_out = pieces[o]['weight']
                b_out = pieces[o]['bias']
                try:
                    scores[(i, o)] = sig_fn(W_inp, b_inp, W_out, b_out)
                except:
                    scores[(i, o)] = float('nan')

        # Try both directions
        best_mean = 48
        best_r0 = 0
        best_t5 = 0
        best_t10 = 0
        for ascending in [True, False]:
            ranks = []
            for inp_i, out_i in CURRENT_PAIRS:
                all_scores = [(scores[(inp_i, o)], o) for o in out_idx]
                all_scores.sort(key=lambda x: x[0] if ascending else -x[0])
                rank = [o for _, o in all_scores].index(out_i)
                ranks.append(rank)
            ranks = np.array(ranks)
            if ranks.mean() < best_mean:
                best_mean = ranks.mean()
                best_r0 = (ranks == 0).sum()
                best_t5 = (ranks < 5).sum()
                best_t10 = (ranks < 10).sum()

        flag = " <-- PROMISING" if best_mean < 18 else ""
        print(f"{sig_name:<25} {best_mean:>6.1f} {best_r0:>7} {best_t5:>6} {best_t10:>7}{flag}")


if __name__ == "__main__":
    main()

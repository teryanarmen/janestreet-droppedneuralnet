"""Deep mathematical structure analysis of the puzzle.

Explores weight structure, data relationships, and potential one-shot approaches.
"""

import torch
import torch.nn.functional as F
import numpy as np
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PIECES_DIR = os.path.join(ROOT, "pieces")
CSV_PATH = os.path.join(ROOT, "historical_data.csv")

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
        header = next(reader)
        rows = [list(map(float, row)) for row in reader]
    data = np.array(rows, dtype=np.float32)
    X = torch.tensor(data[:, :48])
    pred = torch.tensor(data[:, 48])
    true = torch.tensor(data[:, 49])
    return X, pred, true

def block_forward(x, pieces, inp_idx, out_idx):
    h = F.linear(x, pieces[inp_idx]['weight'], pieces[inp_idx]['bias'])
    h = F.relu(h)
    h = F.linear(h, pieces[out_idx]['weight'], pieces[out_idx]['bias'])
    return x + h

print("=" * 70)
print("MATHEMATICAL STRUCTURE ANALYSIS")
print("=" * 70)

pieces, inp_pieces, out_pieces, last_piece = load_pieces()
X, pred, true = load_data()

# =====================================================================
# 1. LAST LAYER ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("1. LAST LAYER (piece 85) ANALYSIS")
print("=" * 70)

W_last = pieces[last_piece]['weight']  # shape (1, 48)
b_last = pieces[last_piece]['bias']    # shape (1,)
print(f"W_last shape: {W_last.shape}")
print(f"b_last: {b_last.item():.6f}")
print(f"W_last norm: {W_last.norm().item():.6f}")
print(f"W_last max: {W_last.max().item():.6f}, min: {W_last.min().item():.6f}")
print(f"W_last mean: {W_last.mean().item():.6f}, std: {W_last.std().item():.6f}")

# Which features matter most?
w = W_last.squeeze()
sorted_indices = torch.argsort(w.abs(), descending=True)
print(f"\nTop 10 features by |W_last| magnitude:")
for rank, idx in enumerate(sorted_indices[:10]):
    print(f"  Feature {idx.item():2d}: W_last = {w[idx].item():+.6f}")
print(f"\nBottom 5 features by |W_last| magnitude:")
for rank, idx in enumerate(sorted_indices[-5:]):
    print(f"  Feature {idx.item():2d}: W_last = {w[idx].item():+.6f}")

# Distribution of W_last weights
print(f"\nW_last weight distribution:")
print(f"  Positive: {(w > 0).sum().item()}, Negative: {(w < 0).sum().item()}")
print(f"  |W| > 0.1: {(w.abs() > 0.1).sum().item()}")
print(f"  |W| > 0.01: {(w.abs() > 0.01).sum().item()}")

# =====================================================================
# 2. LINEAR MODEL ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("2. LINEAR MODEL (regression pred on X)")
print("=" * 70)

# Fit pred = X @ beta + intercept
# Using least squares: beta = (X^T X)^{-1} X^T pred
X_np = X.numpy()
pred_np = pred.numpy()
X_aug = np.column_stack([X_np, np.ones(len(X_np))])
beta, residuals, rank, sv = np.linalg.lstsq(X_aug, pred_np, rcond=None)
linear_pred = X_aug @ beta
linear_mse = np.mean((pred_np - linear_pred) ** 2)
total_var = np.var(pred_np)
r_squared = 1 - linear_mse / total_var

print(f"Linear model MSE: {linear_mse:.6f}")
print(f"R²: {r_squared:.6f}")
print(f"Total variance of pred: {total_var:.6f}")
print(f"Nonlinear component MSE: {linear_mse:.6f}")
nonlinear_residual = pred_np - linear_pred
print(f"Nonlinear residual std: {np.std(nonlinear_residual):.6f}")
print(f"Pred std: {np.std(pred_np):.6f}")
print(f"Ratio nonlinear/total: {np.std(nonlinear_residual)/np.std(pred_np):.4f}")

# How does this compare to W_last @ X + b_last (zero-block model)?
zero_block_pred = F.linear(X, W_last, b_last).squeeze(-1)
zero_block_mse = ((zero_block_pred - pred) ** 2).mean().item()
print(f"\nZero-block model (W_last @ X + b_last) MSE: {zero_block_mse:.6f}")
print(f"  This tells us how much the 48 blocks change the output")
print(f"  Total block contribution to output: sqrt({zero_block_mse:.4f}) = {np.sqrt(zero_block_mse):.4f} RMS")

# =====================================================================
# 3. WHAT MUST x_48 LOOK LIKE?
# =====================================================================
print("\n" + "=" * 70)
print("3. RECONSTRUCTING x_48 CONSTRAINTS")
print("=" * 70)

# We know: pred = W_last @ x_48 + b_last
# So: pred - b_last = W_last @ x_48
# x_48 = X + total_correction
# So: pred - b_last = W_last @ X + W_last @ total_correction
# Therefore: W_last @ total_correction = pred - b_last - W_last @ X = pred - zero_block_pred

required_correction_proj = (pred - zero_block_pred).numpy()
print(f"Required correction projected onto W_last direction:")
print(f"  Mean: {np.mean(required_correction_proj):.6f}")
print(f"  Std: {np.std(required_correction_proj):.6f}")
print(f"  This is what Σ blocks must produce, projected through W_last")

# Can we reconstruct x_48 more fully?
# We know pred = W_last @ x_48 + b_last (1 equation per sample)
# We also know x_48 = X + correction (48 equations, but correction unknown)
# If correction is "small", x_48 ≈ X, and pred ≈ W_last @ X + b_last
# The deviation from this tells us about the correction magnitude

correction_in_output = required_correction_proj
print(f"\n  Per-sample correction magnitude (in output space):")
print(f"  Mean |correction|: {np.mean(np.abs(correction_in_output)):.6f}")
print(f"  Max |correction|: {np.max(np.abs(correction_in_output)):.6f}")

# =====================================================================
# 4. CURRENT BEST SOLUTION ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("4. CURRENT BEST SOLUTION (MSE=0.392) — BLOCK CONTRIBUTIONS")
print("=" * 70)

best_perm_str = "86,32,61,40,16,83,50,66,81,12,27,17,4,96,64,8,31,24,77,36,1,90,18,63,0,67,15,46,35,19,87,92,14,26,42,6,49,78,94,93,73,54,45,30,2,9,3,53,5,21,62,38,91,52,60,33,65,55,74,20,88,79,48,34,59,7,43,76,56,25,28,75,10,72,37,22,58,89,95,80,44,70,41,82,23,57,69,71,84,51,39,29,68,47,13,11,85"
best_perm = list(map(int, best_perm_str.split(',')))

# Run the current best and analyze per-block contributions
with torch.no_grad():
    x = X.clone()
    block_corrections = []
    block_mses = []

    for pos in range(48):
        inp_idx = best_perm[2 * pos]
        out_idx = best_perm[2 * pos + 1]
        x_new = block_forward(x, pieces, inp_idx, out_idx)
        correction = (x_new - x)  # shape (10000, 48)
        correction_norm = correction.norm(dim=1).mean().item()
        x_norm = x.norm(dim=1).mean().item()

        # MSE at this point
        out = F.linear(x_new, W_last, b_last).squeeze(-1)
        mse = ((out - pred) ** 2).mean().item()

        # Correction projected through W_last
        corr_proj = (F.linear(correction, W_last, torch.zeros(1)).squeeze(-1)).numpy()

        block_corrections.append(correction_norm)
        block_mses.append(mse)

        if pos < 5 or pos >= 43:
            print(f"  Block {pos:2d} (inp={inp_idx:2d}, out={out_idx:2d}): "
                  f"||corr||={correction_norm:.4f}, ||x||={x_norm:.4f}, "
                  f"ratio={correction_norm/x_norm:.4f}, MSE={mse:.4f}")
        elif pos == 5:
            print(f"  ... (blocks 5-42 omitted)")

        x = x_new

    print(f"\n  Correction norm stats:")
    print(f"    Mean: {np.mean(block_corrections):.4f}")
    print(f"    Max:  {np.max(block_corrections):.4f} (block {np.argmax(block_corrections)})")
    print(f"    Min:  {np.min(block_corrections):.4f} (block {np.argmin(block_corrections)})")

    print(f"\n  MSE trajectory (should decrease monotonically if blocks are correct):")
    for i in range(0, 48, 8):
        vals = block_mses[i:i+8]
        print(f"    Blocks {i}-{i+7}: {' '.join(f'{v:.3f}' for v in vals)}")

    # Check if MSE ever increases
    increases = [(i, block_mses[i-1], block_mses[i])
                 for i in range(1, 48) if block_mses[i] > block_mses[i-1]]
    print(f"\n  MSE increases: {len(increases)} out of 47 transitions")
    if increases:
        print(f"  Worst 5 increases:")
        increases.sort(key=lambda x: x[2] - x[1], reverse=True)
        for pos, prev, curr in increases[:5]:
            print(f"    Block {pos}: {prev:.4f} → {curr:.4f} (Δ={curr-prev:+.4f})")

# =====================================================================
# 5. WEIGHT MATRIX STATISTICS
# =====================================================================
print("\n" + "=" * 70)
print("5. WEIGHT MATRIX STATISTICS ACROSS ALL PIECES")
print("=" * 70)

# For each inp piece, compute statistics
inp_stats = []
for i in inp_pieces:
    w = pieces[i]['weight']  # (96, 48)
    b = pieces[i]['bias']    # (96,)
    inp_stats.append({
        'idx': i,
        'w_norm': w.norm().item(),
        'w_mean': w.mean().item(),
        'w_std': w.std().item(),
        'b_norm': b.norm().item(),
        'b_mean': b.mean().item(),
        'svd_max': torch.linalg.svdvals(w)[0].item(),
        'svd_min': torch.linalg.svdvals(w)[-1].item(),
    })

out_stats = []
for i in out_pieces:
    w = pieces[i]['weight']  # (48, 96)
    b = pieces[i]['bias']    # (48,)
    out_stats.append({
        'idx': i,
        'w_norm': w.norm().item(),
        'w_mean': w.mean().item(),
        'w_std': w.std().item(),
        'b_norm': b.norm().item(),
        'b_mean': b.mean().item(),
        'svd_max': torch.linalg.svdvals(w)[0].item(),
        'svd_min': torch.linalg.svdvals(w)[-1].item(),
    })

print(f"\nInp pieces (96x48) — weight norm range: "
      f"[{min(s['w_norm'] for s in inp_stats):.3f}, {max(s['w_norm'] for s in inp_stats):.3f}]")
print(f"Inp pieces — max singular value range: "
      f"[{min(s['svd_max'] for s in inp_stats):.3f}, {max(s['svd_max'] for s in inp_stats):.3f}]")
print(f"Inp pieces — bias norm range: "
      f"[{min(s['b_norm'] for s in inp_stats):.3f}, {max(s['b_norm'] for s in inp_stats):.3f}]")

print(f"\nOut pieces (48x96) — weight norm range: "
      f"[{min(s['w_norm'] for s in out_stats):.3f}, {max(s['w_norm'] for s in out_stats):.3f}]")
print(f"Out pieces — max singular value range: "
      f"[{min(s['svd_max'] for s in out_stats):.3f}, {max(s['svd_max'] for s in out_stats):.3f}]")
print(f"Out pieces — bias norm range: "
      f"[{min(s['b_norm'] for s in out_stats):.3f}, {max(s['b_norm'] for s in out_stats):.3f}]")

# =====================================================================
# 6. BIAS ANALYSIS — might encode position
# =====================================================================
print("\n" + "=" * 70)
print("6. BIAS VECTOR ANALYSIS (position encoding?)")
print("=" * 70)

# In the current best solution, look at out-bias vs position
print("\nOut-layer bias norms by position (current best):")
out_bias_norms_by_pos = []
for pos in range(48):
    out_idx = best_perm[2 * pos + 1]
    b = pieces[out_idx]['bias']
    out_bias_norms_by_pos.append(b.norm().item())

# Check correlation with position
pos_range = np.arange(48)
corr = np.corrcoef(pos_range, out_bias_norms_by_pos)[0, 1]
print(f"  Correlation(position, out_bias_norm): {corr:.4f}")

# Same for inp bias
inp_bias_norms_by_pos = []
for pos in range(48):
    inp_idx = best_perm[2 * pos]
    b = pieces[inp_idx]['bias']
    inp_bias_norms_by_pos.append(b.norm().item())
corr_inp = np.corrcoef(pos_range, inp_bias_norms_by_pos)[0, 1]
print(f"  Correlation(position, inp_bias_norm): {corr_inp:.4f}")

# Weight norms by position
w_norms_by_pos = []
for pos in range(48):
    inp_idx = best_perm[2 * pos]
    out_idx = best_perm[2 * pos + 1]
    w_inp = pieces[inp_idx]['weight'].norm().item()
    w_out = pieces[out_idx]['weight'].norm().item()
    w_norms_by_pos.append(w_inp * w_out)
corr_w = np.corrcoef(pos_range, w_norms_by_pos)[0, 1]
print(f"  Correlation(position, inp_norm × out_norm): {corr_w:.4f}")

# Correction norms by position
corr_c = np.corrcoef(pos_range, block_corrections)[0, 1]
print(f"  Correlation(position, correction_norm): {corr_c:.4f}")

# =====================================================================
# 7. PER-SAMPLE ERROR ANALYSIS (Idea L)
# =====================================================================
print("\n" + "=" * 70)
print("7. PER-SAMPLE ERROR ANALYSIS")
print("=" * 70)

with torch.no_grad():
    x = X.clone()
    for pos in range(48):
        inp_idx = best_perm[2 * pos]
        out_idx = best_perm[2 * pos + 1]
        x = block_forward(x, pieces, inp_idx, out_idx)
    final_pred = F.linear(x, W_last, b_last).squeeze(-1)

per_sample_error = ((final_pred - pred) ** 2).numpy()
total_mse = np.mean(per_sample_error)
print(f"Total MSE: {total_mse:.6f}")
print(f"Error distribution:")
print(f"  Mean: {np.mean(per_sample_error):.6f}")
print(f"  Median: {np.median(per_sample_error):.6f}")
print(f"  Std: {np.std(per_sample_error):.6f}")
print(f"  Max: {np.max(per_sample_error):.6f}")
print(f"  p90: {np.percentile(per_sample_error, 90):.6f}")
print(f"  p99: {np.percentile(per_sample_error, 99):.6f}")

# What fraction of samples account for what fraction of error?
sorted_errors = np.sort(per_sample_error)[::-1]
cumsum = np.cumsum(sorted_errors) / np.sum(sorted_errors)
for frac in [0.01, 0.05, 0.1, 0.2, 0.5]:
    n = int(frac * len(sorted_errors))
    print(f"  Top {frac*100:.0f}% samples ({n}) account for {cumsum[n-1]*100:.1f}% of error")

# Correlation of error with input features
signed_error = (final_pred - pred).numpy()
print(f"\nCorrelation of signed error with input features (top 5):")
feature_corrs = []
for d in range(48):
    c = np.corrcoef(signed_error, X[:, d].numpy())[0, 1]
    feature_corrs.append((d, c))
feature_corrs.sort(key=lambda x: abs(x[1]), reverse=True)
for d, c in feature_corrs[:5]:
    print(f"  Feature {d:2d}: r = {c:+.4f}")

# =====================================================================
# 8. JACOBIAN / GRADIENT ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("8. EFFECTIVE JACOBIAN ANALYSIS")
print("=" * 70)

# For the current best solution, compute the Jacobian of pred w.r.t. X
# for a few samples (using finite differences)
n_samples = 100
eps = 1e-4
jacobians = np.zeros((n_samples, 48))

with torch.no_grad():
    for d in range(48):
        X_plus = X[:n_samples].clone()
        X_minus = X[:n_samples].clone()
        X_plus[:, d] += eps
        X_minus[:, d] -= eps

        # Forward pass with perturbed inputs
        x_plus = X_plus.clone()
        x_minus = X_minus.clone()
        for pos in range(48):
            inp_idx = best_perm[2 * pos]
            out_idx = best_perm[2 * pos + 1]
            x_plus = block_forward(x_plus, pieces, inp_idx, out_idx)
            x_minus = block_forward(x_minus, pieces, inp_idx, out_idx)

        pred_plus = F.linear(x_plus, W_last, b_last).squeeze(-1)
        pred_minus = F.linear(x_minus, W_last, b_last).squeeze(-1)

        jacobians[:, d] = ((pred_plus - pred_minus) / (2 * eps)).numpy()

print(f"Jacobian computed for {n_samples} samples")
print(f"Mean Jacobian (average gradient of model output w.r.t. each input feature):")
mean_jac = np.mean(jacobians, axis=0)
std_jac = np.std(jacobians, axis=0)
top_features = np.argsort(np.abs(mean_jac))[::-1][:10]
for idx in top_features:
    print(f"  Feature {idx:2d}: mean_grad = {mean_jac[idx]:+.4f} ± {std_jac[idx]:.4f}")

# Compare Jacobian to W_last (if blocks did nothing, Jacobian = W_last)
w_last_np = W_last.squeeze().numpy()
jac_vs_wlast = np.corrcoef(mean_jac, w_last_np)[0, 1]
print(f"\nCorrelation between mean Jacobian and W_last: {jac_vs_wlast:.4f}")
print(f"  (1.0 = blocks don't change gradient direction, 0.0 = blocks fully reshape)")

# =====================================================================
# 9. CHAINING SIGNAL: W_out_i columns vs W_inp_{i+1} rows
# =====================================================================
print("\n" + "=" * 70)
print("9. CHAIN COMPATIBILITY: adjacent blocks in current solution")
print("=" * 70)

# For consecutive blocks in the current solution, check compatibility
# between W_out_i and W_inp_{i+1}
# The intuition: block i outputs x_{i+1} = x_i + W_out_i @ ReLU(...)
# Block i+1 processes x_{i+1} with W_inp_{i+1}
# During training, W_inp_{i+1} adapts to the distribution of x_{i+1}
# which includes W_out_i's contribution

chain_compat_scores = []
for pos in range(47):
    out_idx = best_perm[2 * pos + 1]
    inp_idx_next = best_perm[2 * (pos + 1)]

    W_out = pieces[out_idx]['weight']  # (48, 96)
    W_inp_next = pieces[inp_idx_next]['weight']  # (96, 48)

    # Product W_inp_next @ W_out^T — how well does the next inp "see" the current out?
    # The trace of this product measures alignment
    product = W_inp_next @ W_out  # (96, 96)
    trace_val = torch.trace(product).item()
    frobenius = product.norm().item()

    chain_compat_scores.append({
        'pos': pos,
        'trace': trace_val,
        'frobenius': frobenius,
    })

# Compare with random pairings
random_traces = []
for _ in range(1000):
    i = np.random.choice(len(out_pieces))
    j = np.random.choice(len(inp_pieces))
    W_out = pieces[out_pieces[i]]['weight']
    W_inp_next = pieces[inp_pieces[j]]['weight']
    product = W_inp_next @ W_out
    random_traces.append(torch.trace(product).item())

chain_traces = [s['trace'] for s in chain_compat_scores]
print(f"Adjacent block trace(W_inp_next @ W_out):")
print(f"  Current solution mean: {np.mean(chain_traces):.4f} ± {np.std(chain_traces):.4f}")
print(f"  Random pairs mean: {np.mean(random_traces):.4f} ± {np.std(random_traces):.4f}")
print(f"  T-test separation: {(np.mean(chain_traces) - np.mean(random_traces)) / np.std(random_traces):.2f} sigma")

# =====================================================================
# 10. KEY QUESTION: How close is our solution to correct?
# =====================================================================
print("\n" + "=" * 70)
print("10. SOLUTION QUALITY DIAGNOSTICS")
print("=" * 70)

# If the solution were correct, MSE = 0
# With MSE = 0.392, we can estimate how many blocks are wrong

# A single block at the wrong position typically contributes how much error?
# Let's estimate by temporarily removing each block (replacing with identity)
print("\nBlock removal analysis (how much does each block contribute to the final MSE):")
with torch.no_grad():
    baseline_x = X.clone()
    states = [baseline_x.clone()]
    for pos in range(48):
        inp_idx = best_perm[2 * pos]
        out_idx = best_perm[2 * pos + 1]
        baseline_x = block_forward(baseline_x, pieces, inp_idx, out_idx)
        states.append(baseline_x.clone())

    baseline_pred = F.linear(baseline_x, W_last, b_last).squeeze(-1)
    baseline_mse = ((baseline_pred - pred) ** 2).mean().item()

    # For each block, compute MSE if we skip it
    skip_deltas = []
    for skip_pos in range(48):
        x = X.clone()
        for pos in range(48):
            if pos == skip_pos:
                continue  # skip this block
            inp_idx = best_perm[2 * pos]
            out_idx = best_perm[2 * pos + 1]
            x = block_forward(x, pieces, inp_idx, out_idx)
        out = F.linear(x, W_last, b_last).squeeze(-1)
        skip_mse = ((out - pred) ** 2).mean().item()
        delta = skip_mse - baseline_mse
        skip_deltas.append((skip_pos, delta, skip_mse))

    # Sort by impact
    skip_deltas.sort(key=lambda x: x[1])

    print(f"  Blocks that HURT when present (removing them improves MSE):")
    harmful = [(p, d, m) for p, d, m in skip_deltas if d < -0.001]
    if harmful:
        for pos, delta, mse_val in harmful[:10]:
            inp_idx = best_perm[2 * pos]
            out_idx = best_perm[2 * pos + 1]
            print(f"    Block {pos:2d} (inp={inp_idx:2d}, out={out_idx:2d}): "
                  f"removing it changes MSE by {delta:+.4f} (to {mse_val:.4f})")
    else:
        print(f"    None (all blocks contribute positively)")

    print(f"\n  Blocks whose removal hurts the most (critical blocks):")
    skip_deltas.sort(key=lambda x: x[1], reverse=True)
    for pos, delta, mse_val in skip_deltas[:5]:
        inp_idx = best_perm[2 * pos]
        out_idx = best_perm[2 * pos + 1]
        print(f"    Block {pos:2d} (inp={inp_idx:2d}, out={out_idx:2d}): "
              f"removing it changes MSE by {delta:+.4f} (to {mse_val:.4f})")

# =====================================================================
# 11. DATA DISTRIBUTION ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("11. DATA DISTRIBUTION")
print("=" * 70)

print(f"X shape: {X.shape}")
print(f"X mean per feature: range [{X.mean(dim=0).min():.4f}, {X.mean(dim=0).max():.4f}]")
print(f"X std per feature: range [{X.std(dim=0).min():.4f}, {X.std(dim=0).max():.4f}]")
print(f"X overall mean: {X.mean():.4f}, std: {X.std():.4f}")
print(f"pred mean: {pred.mean():.4f}, std: {pred.std():.4f}")
print(f"true mean: {true.mean():.4f}, std: {true.std():.4f}")
print(f"pred - true: mean={torch.mean(pred - true):.4f}, std={torch.std(pred - true):.4f}")
print(f"Correlation pred vs true: {np.corrcoef(pred.numpy(), true.numpy())[0,1]:.4f}")

# =====================================================================
# 12. ACTIVATION PATTERN ANALYSIS
# =====================================================================
print("\n" + "=" * 70)
print("12. RELU ACTIVATION PATTERNS")
print("=" * 70)

# For each inp piece, compute the activation rate when applied to X
print("Activation rate = fraction of ReLU neurons > 0")
act_rates = []
for i in inp_pieces:
    h = F.linear(X, pieces[i]['weight'], pieces[i]['bias'])
    rate = (h > 0).float().mean().item()
    act_rates.append((i, rate))

act_rates.sort(key=lambda x: x[1])
print(f"  Range: [{act_rates[0][1]:.4f}, {act_rates[-1][1]:.4f}]")
print(f"  Mean: {np.mean([r for _, r in act_rates]):.4f}")
print(f"  Bottom 5: {[(idx, f'{r:.3f}') for idx, r in act_rates[:5]]}")
print(f"  Top 5: {[(idx, f'{r:.3f}') for idx, r in act_rates[-5:]]}")

# After the current best solution's first block, compute activation rates
print(f"\nActivation rates after block 0 of current solution:")
with torch.no_grad():
    x_after_0 = block_forward(X, pieces, best_perm[0], best_perm[1])
    act_rates_after = []
    for i in inp_pieces:
        h = F.linear(x_after_0, pieces[i]['weight'], pieces[i]['bias'])
        rate = (h > 0).float().mean().item()
        act_rates_after.append((i, rate))
    act_rates_after.sort(key=lambda x: x[1])
    print(f"  Range: [{act_rates_after[0][1]:.4f}, {act_rates_after[-1][1]:.4f}]")
    print(f"  Mean: {np.mean([r for _, r in act_rates_after]):.4f}")

print("\n" + "=" * 70)
print("ANALYSIS COMPLETE")
print("=" * 70)

import torch
import os
from collections import Counter

pieces_dir = "/Users/teryanarmen/Desktop/Repos/janestreet-puzzle/pieces"

piece_files = sorted(
    [f for f in os.listdir(pieces_dir) if f.endswith('.pth')],
    key=lambda x: int(x.replace('piece_', '').replace('.pth', ''))
)
print(f"=== Total pieces: {len(piece_files)} ===\n")

shapes = []
shape_counter = Counter()

for fname in piece_files:
    idx = int(fname.replace('piece_', '').replace('.pth', ''))
    path = os.path.join(pieces_dir, fname)
    sd = torch.load(path, map_location='cpu', weights_only=True)
    w = sd['weight']
    b = sd['bias']
    out_dim, in_dim = w.shape
    shapes.append((idx, in_dim, out_dim))
    shape_counter[(in_dim, out_dim)] += 1
    print(f"piece_{idx:>2d}: weight={tuple(w.shape)} bias={tuple(b.shape)} => in_dim={in_dim}, out_dim={out_dim}")

print(f"\n=== Shape Distribution (in_dim, out_dim) -> count ===")
for dims, count in sorted(shape_counter.items()):
    print(f"  {dims}: {count} pieces")

# Classify: a Block has 2 linear layers: inp (in_dim -> hidden_dim) and out (hidden_dim -> in_dim)
# A LastLayer has 1 linear layer (in_dim -> out_dim)
# Since Block uses residual connection, in_dim must match for inp and out
# Let's see which shapes could pair up
print(f"\n=== Analysis ===")
print("If we have Blocks with in_dim=48 and hidden_dim=48:")
print("  inp layer: (48, 48) and out layer: (48, 48)")
print("Both are (48,48) so we can't distinguish by shape alone.")

# Check unique shapes
unique_shapes = set((in_d, out_d) for _, in_d, out_d in shapes)
print(f"\nUnique (in_dim, out_dim) pairs: {unique_shapes}")

# Identify potential LastLayer pieces (those with out_dim=1, since this is a trading model predicting a scalar)
last_layer_candidates = [(idx, in_d, out_d) for idx, in_d, out_d in shapes if out_d != in_d or out_d == 1]
print(f"\nPotential LastLayer candidates (where in_dim != out_dim or out_dim=1):")
for idx, in_d, out_d in last_layer_candidates:
    print(f"  piece_{idx}: ({in_d} -> {out_d})")

# Also check pieces where in_dim != 48 (or whatever the main dim is)
main_dims = shape_counter.most_common()
print(f"\nMost common shapes: {main_dims}")

# Check dtypes
sample = torch.load(os.path.join(pieces_dir, "piece_0.pth"), map_location='cpu', weights_only=True)
print(f"\nWeight dtype: {sample['weight'].dtype}")
print(f"Bias dtype: {sample['bias'].dtype}")

# Check some stats
print(f"\n=== Sample weight statistics ===")
for idx in [0, 1, 2, 96]:
    sd = torch.load(os.path.join(pieces_dir, f"piece_{idx}.pth"), map_location='cpu', weights_only=True)
    w = sd['weight']
    print(f"piece_{idx}: mean={w.mean():.6f}, std={w.std():.6f}, min={w.min():.6f}, max={w.max():.6f}")


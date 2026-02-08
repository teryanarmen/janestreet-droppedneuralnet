import torch
import os
import csv
from collections import Counter

pieces_dir = "/Users/teryanarmen/Desktop/Repos/janestreet-puzzle/pieces"
csv_path = "/Users/teryanarmen/Desktop/Repos/janestreet-puzzle/historical_data.csv"

# 1. Count pieces
piece_files = sorted(
    [f for f in os.listdir(pieces_dir) if f.endswith('.pth')],
    key=lambda x: int(x.replace('piece_', '').replace('.pth', ''))
)
print(f"=== Total pieces: {len(piece_files)} ===\n")

# 2-5. Inspect each piece
blocks = []
last_layers = []
block_dims = []
last_layer_dims = []

for fname in piece_files:
    idx = int(fname.replace('piece_', '').replace('.pth', ''))
    path = os.path.join(pieces_dir, fname)
    sd = torch.load(path, map_location='cpu', weights_only=True)
    keys = sorted(sd.keys())
    
    if 'inp.weight' in keys:
        # Block
        inp_w = sd['inp.weight']
        inp_b = sd['inp.bias']
        out_w = sd['out.weight']
        out_b = sd['out.bias']
        hidden_dim, in_dim = inp_w.shape
        blocks.append(idx)
        block_dims.append((in_dim, hidden_dim))
        print(f"piece_{idx}: BLOCK | keys={keys} | inp.weight={tuple(inp_w.shape)}, inp.bias={tuple(inp_b.shape)}, out.weight={tuple(out_w.shape)}, out.bias={tuple(out_b.shape)} | in_dim={in_dim}, hidden_dim={hidden_dim}")
    elif 'layer.weight' in keys:
        # LastLayer
        lw = sd['layer.weight']
        lb = sd['layer.bias']
        out_dim, in_dim = lw.shape
        last_layers.append(idx)
        last_layer_dims.append((in_dim, out_dim))
        print(f"piece_{idx}: LASTLAYER | keys={keys} | layer.weight={tuple(lw.shape)}, layer.bias={tuple(lb.shape)} | in_dim={in_dim}, out_dim={out_dim}")
    else:
        print(f"piece_{idx}: UNKNOWN | keys={keys}")

print(f"\n=== Summary ===")
print(f"Blocks: {len(blocks)} pieces -> indices: {blocks}")
print(f"LastLayers: {len(last_layers)} pieces -> indices: {last_layers}")

print(f"\nBlock dimension counts: {Counter(block_dims)}")
print(f"LastLayer dimension counts: {Counter(last_layer_dims)}")

# Check if all block dims are the same
unique_block_dims = set(block_dims)
print(f"\nUnique Block (in_dim, hidden_dim) values: {unique_block_dims}")
unique_ll_dims = set(last_layer_dims)
print(f"Unique LastLayer (in_dim, out_dim) values: {unique_ll_dims}")

# 6. Historical data
print(f"\n=== Historical Data ===")
with open(csv_path, 'r') as f:
    reader = csv.reader(f)
    header = next(reader)
    rows = sum(1 for _ in reader)
print(f"Columns ({len(header)}): {header}")
print(f"Rows (excluding header): {rows}")
print(f"Shape: ({rows}, {len(header)})")

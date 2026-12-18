import os
import numpy as np
import pandas as pd


DATA_DIR = "data"
OUT_DIR = os.path.join(DATA_DIR, "gnn")
os.makedirs(OUT_DIR, exist_ok=True)


expr = pd.read_csv(os.path.join(DATA_DIR, "expression.tsv"), sep="\t", header=None)
X = expr.values.astype(np.float32)


mu = X.mean(axis=0, keepdims=True)
std = X.std(axis=0, keepdims=True) + 1e-8
X = (X - mu) / std


edges = pd.read_csv("out_skeleton/edges.csv")
src = edges["src"].to_numpy(dtype=np.int64)
dst = edges["dst"].to_numpy(dtype=np.int64)
w   = edges["weight"].to_numpy(dtype=np.float32)

n_nodes = X.shape[0]
max_idx = int(max(src.max(), dst.max()))
if max_idx >= n_nodes:
    raise SystemExit(f"Node index {max_idx} >= n_nodes {n_nodes}. evaluate edges.csv and expression.tsv are similar .")


edge_index = np.stack([src, dst], axis=0)
edge_weight = w


pos = pd.read_csv("out_pairs/pos_pairs.csv")
neg = pd.read_csv("out_pairs/neg_pairs.csv")

pos_y = np.ones(len(pos), dtype=np.int64)
neg_y = np.zeros(len(neg), dtype=np.int64)

pairs = pd.concat([pos[["src","dst"]], neg[["src","dst"]]], ignore_index=True).to_numpy(dtype=np.int64)
labels = np.concatenate([pos_y, neg_y], axis=0)


rng = np.random.default_rng(42)
perm = rng.permutation(len(pairs))
pairs, labels = pairs[perm], labels[perm]

n = len(pairs)
n_train = int(0.70 * n)
n_val   = int(0.15 * n)
n_test  = n - n_train - n_val

pairs_train, y_train = pairs[:n_train], labels[:n_train]
pairs_val,   y_val   = pairs[n_train:n_train+n_val], labels[n_train:n_train+n_val]
pairs_test,  y_test  = pairs[n_train+n_val:],labels[n_train+n_val:]


np.save(os.path.join(OUT_DIR, "X.npy"), X)
np.save(os.path.join(OUT_DIR, "edge_index.npy"), edge_index)
np.save(os.path.join(OUT_DIR, "edge_weight.npy"), edge_weight)

np.save(os.path.join(OUT_DIR, "links_train.npy"), pairs_train)
np.save(os.path.join(OUT_DIR, "labels_train.npy"), y_train)
np.save(os.path.join(OUT_DIR, "links_val.npy"),   pairs_val)
np.save(os.path.join(OUT_DIR, "labels_val.npy"),  y_val)
np.save(os.path.join(OUT_DIR, "links_test.npy"),  pairs_test)
np.save(os.path.join(OUT_DIR, "labels_test.npy"), y_test)

print("Saved to:", OUT_DIR)
print("X:", X.shape, "| edges:", edge_index.shape[1], "| train/val/test:", len(y_train), len(y_val), len(y_test))

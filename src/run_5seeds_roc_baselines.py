import os
import random
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.nn import GATv2Conv

from sklearn.metrics import roc_auc_score, roc_curve, auc
import matplotlib.pyplot as plt



DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_DIR = "data/gnn"
EPOCHS = 120
PATIENCE = 10
LR = 1e-3
WEIGHT_DECAY = 1e-4
GRAD_CLIP = 5.0


def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



X = torch.from_numpy(np.load(os.path.join(DATA_DIR, "X.npy"))).float()
edge_index = torch.from_numpy(np.load(os.path.join(DATA_DIR, "edge_index.npy"))).long()


edge_weight_raw = torch.from_numpy(np.load(os.path.join(DATA_DIR, "edge_weight.npy"))).float()
edge_weight_raw = edge_weight_raw.view(-1)


edge_weight = edge_weight_raw.abs()
edge_weight = (edge_weight - edge_weight.min()) / (edge_weight.max() - edge_weight.min() + 1e-8)
edge_weight = edge_weight.view(-1, 1)

links_tr = torch.from_numpy(np.load(os.path.join(DATA_DIR, "links_train.npy"))).long()
y_tr = torch.from_numpy(np.load(os.path.join(DATA_DIR, "labels_train.npy"))).float()

links_va = torch.from_numpy(np.load(os.path.join(DATA_DIR, "links_val.npy"))).long()
y_va = torch.from_numpy(np.load(os.path.join(DATA_DIR, "labels_val.npy"))).float()


test_exists = (
    os.path.exists(os.path.join(DATA_DIR, "links_test.npy")) and
    os.path.exists(os.path.join(DATA_DIR, "labels_test.npy"))
)
if test_exists:
    links_te = torch.from_numpy(np.load(os.path.join(DATA_DIR, "links_test.npy"))).long()
    y_te = torch.from_numpy(np.load(os.path.join(DATA_DIR, "labels_test.npy"))).float()
else:
    links_te, y_te = None, None

data = Data(x=X, edge_index=edge_index, edge_weight=edge_weight).to(DEVICE)



class GATv2Net(nn.Module):
    def __init__(self, in_dim, hidden=64, heads=4, dropout=0.2):
        super().__init__()
        self.g1 = GATv2Conv(in_dim, hidden, heads=heads, edge_dim=1, dropout=dropout)
        self.g2 = GATv2Conv(hidden * heads, hidden, heads=1, concat=False, edge_dim=1, dropout=dropout)
        self.dropout = dropout

    def forward(self, x, edge_index, edge_attr):
        x = self.g1(x, edge_index, edge_attr)
        x = F.elu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)
        x = self.g2(x, edge_index, edge_attr)
        return x


class DotPredictor(nn.Module):
    def forward(self, z, pairs):
        # logits
        return (z[pairs[:, 0]] * z[pairs[:, 1]]).sum(dim=1)


def train_one_run(seed: int):
    set_seed(seed)

    model = GATv2Net(in_dim=X.shape[1]).to(DEVICE)
    scorer = DotPredictor().to(DEVICE)

    optimizer = torch.optim.Adam(
        list(model.parameters()) + list(scorer.parameters()),
        lr=LR, weight_decay=WEIGHT_DECAY
    )
    loss_fn = nn.BCEWithLogitsLoss()

    best_val_auc = -1.0
    best_state = None
    patience_left = PATIENCE

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()

        z = model(data.x, data.edge_index, data.edge_weight)
        logits = scorer(z, links_tr.to(DEVICE))
        loss = loss_fn(logits, y_tr.to(DEVICE))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()


        model.eval()
        with torch.no_grad():
            z = model(data.x, data.edge_index, data.edge_weight)
            val_logits = scorer(z, links_va.to(DEVICE))
            val_probs = torch.sigmoid(val_logits).detach().cpu().numpy()
            val_auc = roc_auc_score(y_va.cpu().numpy(), val_probs)


        if val_auc > best_val_auc + 1e-6:
            best_val_auc = val_auc
            best_state = {
                "model": model.state_dict(),
                "scorer": scorer.state_dict(),
                "epoch": epoch
            }
            patience_left = PATIENCE
        else:
            patience_left -= 1
            if patience_left == 0:
                break


    model.load_state_dict(best_state["model"])
    scorer.load_state_dict(best_state["scorer"])
    best_epoch = best_state["epoch"]


    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index, data.edge_weight)

        val_logits = scorer(z, links_va.to(DEVICE))
        val_probs = torch.sigmoid(val_logits).detach().cpu().numpy()
        final_val_auc = roc_auc_score(y_va.cpu().numpy(), val_probs)

        if test_exists:
            te_logits = scorer(z, links_te.to(DEVICE))
            te_probs = torch.sigmoid(te_logits).detach().cpu().numpy()
            final_te_auc = roc_auc_score(y_te.cpu().numpy(), te_probs)
        else:
            te_probs, final_te_auc = None, None

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "val_auc": final_val_auc,
        "val_probs": val_probs,
        "test_auc": final_te_auc,
        "test_probs": te_probs
    }



def build_edge_weight_map(edge_index_np, edge_weight_np):

    wmap = {}
    for (u, v), w in zip(edge_index_np.T, edge_weight_np):
        wmap[(int(u), int(v))] = float(w)
        wmap[(int(v), int(u))] = float(w)
    return wmap


edge_index_np = edge_index.cpu().numpy()
edge_weight_raw_np = edge_weight_raw.cpu().numpy()

wmap = build_edge_weight_map(edge_index_np, edge_weight_raw_np)

def correlation_baseline_scores(pairs_tensor):
    pairs = pairs_tensor.cpu().numpy()
    scores = np.zeros(len(pairs), dtype=float)
    for i, (u, v) in enumerate(pairs):

        scores[i] = abs(wmap.get((int(u), int(v)), 0.0))
    return scores

def random_baseline_scores(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.random(n)



seeds = [0, 1, 2, 3, 4]
runs = []

print("\n==== Running ====")
for s in seeds:
    out = train_one_run(s)
    runs.append(out)
    if test_exists:
        print(f"seed={s} | best_epoch={out['best_epoch']} | val_auc={out['val_auc']:.4f} | test_auc={out['test_auc']:.4f}")
    else:
        print(f"seed={s} | best_epoch={out['best_epoch']} | val_auc={out['val_auc']:.4f}")

val_aucs = np.array([r["val_auc"] for r in runs])
print("\n---- abstract Validation ----")
print(f"means of  AUC (Validation) = {val_aucs.mean():.4f}  ±  {val_aucs.std(ddof=1):.4f}")

if test_exists:
    test_aucs = np.array([r["test_auc"] for r in runs])
    print("\n---- abstract Test ----")
    print(f"mean of AUC (Test) = {test_aucs.mean():.4f}  ±  {test_aucs.std(ddof=1):.4f}")



best_run = max(runs, key=lambda x: x["val_auc"])
best_seed = best_run["seed"]


if test_exists:
    y_true = y_te.cpu().numpy()
    gnn_scores = best_run["test_probs"]
    pairs_for_baseline = links_te
    title_suffix = "Test"
else:
    y_true = y_va.cpu().numpy()
    gnn_scores = best_run["val_probs"]
    pairs_for_baseline = links_va
    title_suffix = "Validation"

# Baselines
corr_scores = correlation_baseline_scores(pairs_for_baseline)
rand_scores = random_baseline_scores(len(y_true), seed=best_seed)

# ROC curves
fpr_gnn, tpr_gnn, _ = roc_curve(y_true, gnn_scores)
fpr_corr, tpr_corr, _ = roc_curve(y_true, corr_scores)
fpr_rand, tpr_rand, _ = roc_curve(y_true, rand_scores)

auc_gnn = auc(fpr_gnn, tpr_gnn)
auc_corr = auc(fpr_corr, tpr_corr)
auc_rand = auc(fpr_rand, tpr_rand)

plt.figure()
plt.plot(fpr_gnn, tpr_gnn, label=f"GNN (seed={best_seed}) AUC={auc_gnn:.3f}")
plt.plot(fpr_corr, tpr_corr, label=f"Correlation baseline AUC={auc_corr:.3f}")
plt.plot(fpr_rand, tpr_rand, label=f"Random baseline AUC={auc_rand:.3f}")
plt.plot([0, 1], [0, 1], linestyle="--", label="Chance")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title(f"ROC Curve ({title_suffix})")
plt.legend()
plt.tight_layout()
plt.show()

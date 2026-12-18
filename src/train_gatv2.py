import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATv2Conv
from torch_geometric.data import Data

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


X = torch.from_numpy(np.load("data/gnn/X.npy")).float()
edge_index = torch.from_numpy(np.load("data/gnn/edge_index.npy")).long()
edge_weight = torch.from_numpy(np.load("data/gnn/edge_weight.npy")).float()


edge_weight = edge_weight.abs()
edge_weight = (edge_weight - edge_weight.min()) / (edge_weight.max() - edge_weight.min() + 1e-8)
edge_weight = edge_weight.view(-1, 1)

links_tr = torch.from_numpy(np.load("data/gnn/links_train.npy")).long()
y_tr = torch.from_numpy(np.load("data/gnn/labels_train.npy")).float()

links_va = torch.from_numpy(np.load("data/gnn/links_val.npy")).long()
y_va = torch.from_numpy(np.load("data/gnn/labels_val.npy")).float()

data = Data(x=X, edge_index=edge_index, edge_weight=edge_weight).to(device)


class GATv2Net(nn.Module):
    def __init__(self, in_dim, hidden=64):
        super().__init__()
        self.g1 = GATv2Conv(in_dim, hidden, heads=4, edge_dim=1, dropout=0.2)
        self.g2 = GATv2Conv(hidden*4, hidden, heads=1, edge_dim=1, dropout=0.2)

    def forward(self, x, edge_index, edge_attr):
        x = self.g1(x, edge_index, edge_attr)
        x = F.elu(x)
        x = self.g2(x, edge_index, edge_attr)
        return x

class DotPredictor(nn.Module):
    def forward(self, z, edges):
        return (z[edges[:,0]] * z[edges[:,1]]).sum(dim=1)

model = GATv2Net(in_dim=X.shape[1]).to(device)
scorer = DotPredictor().to(device)

optimizer = torch.optim.Adam(
    list(model.parameters()) + list(scorer.parameters()),
    lr=1e-3, weight_decay=1e-4
)

criterion = nn.BCEWithLogitsLoss()


best_auc = 0.0
patience = 8
pat_counter = 0

for epoch in range(1, 101):
    model.train()
    optimizer.zero_grad()

    z = model(data.x, data.edge_index, data.edge_weight)
    logits = scorer(z, links_tr.to(device))
    loss = criterion(logits, y_tr.to(device))

    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
    optimizer.step()


    model.eval()
    with torch.no_grad():
        z = model(data.x, data.edge_index, data.edge_weight)
        val_logits = scorer(z, links_va.to(device))
        val_probs = torch.sigmoid(val_logits)
        from sklearn.metrics import roc_auc_score
        val_auc = roc_auc_score(y_va.cpu().numpy(), val_probs.cpu().numpy())

    print(f"Epoch {epoch:03d} | Loss {loss.item():.4f} | Val AUC {val_auc:.4f}")

    if val_auc > best_auc:
        best_auc = val_auc
        best_state = {
            "model": model.state_dict(),
            "scorer": scorer.state_dict()
        }
        patience = 8
    else:
        patience -= 1
        if patience == 0:
            print("Early stopping triggered.")
            break

print(f"\nBest validation AUC: {best_auc:.4f}")

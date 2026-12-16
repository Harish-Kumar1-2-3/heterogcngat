"""Models: the proposed HeteroGCNGATPlus plus every baseline, all exposing the
same ``fit_predict(train_idx, test_idx, seed)`` interface so that
``evaluate.py`` runs them on identical partitions.

Two changes of substance relative to the original notebook:

1. Drug node features come from :mod:`data`, which uses measured descriptors
   when available and a one-hot identity otherwise, never random noise.

2. ``hide_test_edges`` removes the evaluated gene-drug edges from the message
   passing graph. In the notebook every edge, including the test edges, was
   present while its own label was being predicted. Keep it True unless you
   intend a transductive setting, and say which you used in the paper.

Requires torch and torch_geometric. For a dependency-free check of the data
loading and table generation, use ``--smoke-test`` (see sklearn_baselines.py).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch_geometric.data import HeteroData
from torch_geometric.nn import GATConv, GCNConv, GINConv, HeteroConv, SAGEConv

from data import Dataset, pair_matrix

GENE, DRUG, CELL, BM = "gene", "drug", "cell_line", "biomarker"
GG = (GENE, "interacts_with", GENE)
GD = (GENE, "interacts_with", DRUG)
DG = (DRUG, "rev_interacts_with", GENE)
GC = (GENE, "expressed_in", CELL)
CG = (CELL, "rev_expressed_in", GENE)
DC = (DRUG, "sensitive_in", CELL)
CD = (CELL, "rev_sensitive_in", DRUG)
GB = (GENE, "has_biomarker", BM)
BG = (BM, "rev_has_biomarker", GENE)


# --------------------------------------------------------------------------
# graph construction
# --------------------------------------------------------------------------

def _edges(src: np.ndarray, dst: np.ndarray) -> torch.Tensor:
    return torch.tensor(np.vstack([src, dst]).astype(np.int64), dtype=torch.long)


def build_graph(ds: Dataset, keep_pair_idx: np.ndarray | None = None) -> HeteroData:
    """Heterogeneous graph whose gene-drug edges are restricted to `keep_pair_idx`.

    Node and edge types present depend on which modalities `ds` carries, so the
    per-modality ablation changes the graph rather than only the features.
    """
    g = HeteroData()
    g[GENE].x = torch.tensor(ds.gene_features, dtype=torch.float)
    g[DRUG].x = torch.tensor(ds.drug_features, dtype=torch.float)

    gi = ds.gene_drug["gene_claim_name"].map(ds.gene_mapping).to_numpy()
    di = ds.gene_drug["drug_claim_name"].map(ds.drug_mapping).to_numpy()
    sel = np.arange(len(gi)) if keep_pair_idx is None else np.asarray(keep_pair_idx)
    gd = _edges(gi[sel], di[sel])
    g[GD].edge_index = gd
    g[DG].edge_index = gd.flip(0)

    g1 = ds.gene_gene["Gene1"].map(ds.gene_mapping).to_numpy()
    g2 = ds.gene_gene["Gene2"].map(ds.gene_mapping).to_numpy()
    g[GG].edge_index = _edges(g1, g2)

    if ds.cell_mapping:
        cf = (ds.cell_features if ds.cell_features is not None
              else np.eye(len(ds.cell_mapping)))
        g[CELL].x = torch.tensor(cf, dtype=torch.float)
        if ds.gene_cell is not None and len(ds.gene_cell):
            e = _edges(ds.gene_cell["gene_claim_name"].map(ds.gene_mapping).to_numpy(),
                       ds.gene_cell["cell_line"].map(ds.cell_mapping).to_numpy())
            g[GC].edge_index, g[CG].edge_index = e, e.flip(0)
        if ds.drug_cell is not None and len(ds.drug_cell):
            e = _edges(ds.drug_cell["drug_claim_name"].map(ds.drug_mapping).to_numpy(),
                       ds.drug_cell["cell_line"].map(ds.cell_mapping).to_numpy())
            g[DC].edge_index, g[CD].edge_index = e, e.flip(0)

    if ds.biomarker_mapping:
        g[BM].x = torch.tensor(np.eye(len(ds.biomarker_mapping)), dtype=torch.float)
        if ds.gene_biomarker is not None and len(ds.gene_biomarker):
            e = _edges(ds.gene_biomarker["gene_claim_name"].map(ds.gene_mapping).to_numpy(),
                       ds.gene_biomarker["biomarker"].map(ds.biomarker_mapping).to_numpy())
            g[GB].edge_index, g[BG].edge_index = e, e.flip(0)

    return g


def homogeneous_view(ds: Dataset, keep_pair_idx: np.ndarray | None = None):
    """Collapse the graph into a single node/edge type.

    Used by the homogeneous GCN / GraphSAGE / GIN baselines and by the
    "w/o heterogeneous graph construction" ablation: node types and relation
    types are discarded, features are zero-padded to a common width.
    """
    n_gene, n_drug = len(ds.gene_mapping), len(ds.drug_mapping)
    blocks = [ds.gene_features, ds.drug_features]
    offs = {GENE: 0, DRUG: n_gene}
    total = n_gene + n_drug
    if ds.cell_mapping:
        offs[CELL] = total
        total += len(ds.cell_mapping)
        blocks.append(ds.cell_features if ds.cell_features is not None
                      else np.eye(len(ds.cell_mapping)))
    if ds.biomarker_mapping:
        offs[BM] = total
        total += len(ds.biomarker_mapping)
        blocks.append(np.eye(len(ds.biomarker_mapping)))

    width = max(b.shape[1] for b in blocks)
    x = np.zeros((total, width), dtype=float)
    row = 0
    for b in blocks:
        x[row:row + b.shape[0], :b.shape[1]] = b
        row += b.shape[0]

    gi = ds.gene_drug["gene_claim_name"].map(ds.gene_mapping).to_numpy()
    di = ds.gene_drug["drug_claim_name"].map(ds.drug_mapping).to_numpy()
    sel = np.arange(len(gi)) if keep_pair_idx is None else np.asarray(keep_pair_idx)
    src = [gi[sel], ds.gene_gene["Gene1"].map(ds.gene_mapping).to_numpy()]
    dst = [di[sel] + offs[DRUG], ds.gene_gene["Gene2"].map(ds.gene_mapping).to_numpy()]
    if ds.cell_mapping and ds.gene_cell is not None and len(ds.gene_cell):
        src.append(ds.gene_cell["gene_claim_name"].map(ds.gene_mapping).to_numpy())
        dst.append(ds.gene_cell["cell_line"].map(ds.cell_mapping).to_numpy() + offs[CELL])
    if ds.cell_mapping and ds.drug_cell is not None and len(ds.drug_cell):
        src.append(ds.drug_cell["drug_claim_name"].map(ds.drug_mapping).to_numpy() + offs[DRUG])
        dst.append(ds.drug_cell["cell_line"].map(ds.cell_mapping).to_numpy() + offs[CELL])
    if ds.biomarker_mapping and ds.gene_biomarker is not None and len(ds.gene_biomarker):
        src.append(ds.gene_biomarker["gene_claim_name"].map(ds.gene_mapping).to_numpy())
        dst.append(ds.gene_biomarker["biomarker"].map(ds.biomarker_mapping).to_numpy() + offs[BM])

    s = np.concatenate(src).astype(np.int64)
    t = np.concatenate(dst).astype(np.int64)
    edge_index = torch.tensor(np.hstack([np.vstack([s, t]), np.vstack([t, s])]),
                              dtype=torch.long)   # undirected
    return torch.tensor(x, dtype=torch.float), edge_index, offs


# --------------------------------------------------------------------------
# proposed model
# --------------------------------------------------------------------------

class HeteroGCNGATPlus(nn.Module):
    """HeteroGCN + GAT with residual connections and a pairwise predictor.

    ``use_gat`` / ``use_residual`` / ``num_layers`` exist so the component
    ablation requested by Reviewer 2 is a flag rather than a forked model.
    """

    def __init__(self, in_dims: dict[str, int], relations: list[tuple[str, str, str]],
                 hidden: int = 64, heads: int = 4, num_layers: int = 2,
                 dropout: float = 0.5, use_gat: bool = True, use_residual: bool = True):
        super().__init__()
        H = hidden * heads
        self.use_residual = use_residual
        self.embedders = nn.ModuleDict(
            {nt: self._mlp(d, H, dropout) for nt, d in in_dims.items()}
        )
        self.layers = nn.ModuleList()
        for _ in range(num_layers):
            if use_gat:
                convs = {r: GATConv((H, H), hidden, heads=heads, dropout=dropout,
                                    add_self_loops=False, concat=True) for r in relations}
            else:                       # attention removed -> mean aggregation
                convs = {r: SAGEConv((H, H), H, aggr="mean") for r in relations}
            self.layers.append(HeteroConv(convs, aggr="sum"))

        self.predictor = nn.Sequential(
            nn.Linear(H * 2, hidden), nn.BatchNorm1d(hidden), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2), nn.ReLU(),
            nn.Linear(hidden // 2, 1),
        )

    @staticmethod
    def _mlp(i: int, o: int, p: float) -> nn.Sequential:
        return nn.Sequential(nn.Linear(i, o), nn.BatchNorm1d(o), nn.ReLU(), nn.Dropout(p))

    def forward(self, x_dict, edge_index_dict, pairs: torch.Tensor):
        h = {nt: self.embedders[nt](x) for nt, x in x_dict.items() if nt in self.embedders}
        for conv in self.layers:
            out = conv(h, edge_index_dict)
            for nt, v in out.items():
                h[nt] = h[nt] + v if self.use_residual else v
        z = torch.cat([h[GENE][pairs[0]], h[DRUG][pairs[1]]], dim=1)
        return self.predictor(z).squeeze(-1)       # logits


class HomogeneousGNN(nn.Module):
    """GCN / GraphSAGE / GIN baseline over the collapsed graph."""

    def __init__(self, in_dim: int, kind: str = "gcn", hidden: int = 128,
                 num_layers: int = 2, dropout: float = 0.5):
        super().__init__()
        self.dropout = dropout
        self.convs = nn.ModuleList()
        d = in_dim
        for _ in range(num_layers):
            if kind == "gcn":
                self.convs.append(GCNConv(d, hidden))
            elif kind == "sage":
                self.convs.append(SAGEConv(d, hidden))
            elif kind == "gin":
                self.convs.append(GINConv(nn.Sequential(
                    nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, hidden))))
            else:
                raise ValueError(f"unknown kind {kind!r}")
            d = hidden
        self.predictor = nn.Sequential(
            nn.Linear(hidden * 2, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, 1))

    def forward(self, x, edge_index, pairs):
        h = x
        for conv in self.convs:
            h = torch.relu(conv(h, edge_index))
            h = nn.functional.dropout(h, p=self.dropout, training=self.training)
        z = torch.cat([h[pairs[0]], h[pairs[1]]], dim=1)
        return self.predictor(z).squeeze(-1)


class TabularNet(nn.Module):
    """FFNN / DNN / CNN baselines on the concatenated pair feature vector."""

    def __init__(self, in_dim: int, kind: str = "ffnn", dropout: float = 0.3):
        super().__init__()
        if kind == "ffnn":
            self.net = nn.Sequential(
                nn.Linear(in_dim, 128), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(128, 1))
        elif kind == "dnn":
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256), nn.BatchNorm1d(256), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(256, 128), nn.BatchNorm1d(128), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(128, 64), nn.ReLU(),
                nn.Linear(64, 1))
        elif kind == "cnn":
            self.net = None
            self.conv = nn.Sequential(
                nn.Conv1d(1, 32, kernel_size=5, padding=2), nn.ReLU(),
                nn.MaxPool1d(2),
                nn.Conv1d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
                nn.AdaptiveMaxPool1d(8))
            self.head = nn.Sequential(nn.Flatten(), nn.Linear(64 * 8, 64),
                                      nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))
        else:
            raise ValueError(f"unknown kind {kind!r}")
        self.kind = kind

    def forward(self, x):
        if self.kind == "cnn":
            return self.head(self.conv(x.unsqueeze(1))).squeeze(-1)
        return self.net(x).squeeze(-1)


# --------------------------------------------------------------------------
# training loop, shared by every torch model
# --------------------------------------------------------------------------

def _train(model, forward, y, train_idx, *, epochs, lr, weight_decay, patience,
           device, seed):
    """Train with pos_weight-balanced BCE and early stopping on an inner split."""
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5,
                                                       patience=5)
    n_pos = float(y[train_idx].sum())
    pos_weight = torch.tensor([(len(train_idx) - n_pos) / max(n_pos, 1.0)], device=device)
    crit = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    rng = np.random.default_rng(seed)
    perm = rng.permutation(train_idx)
    cut = max(1, int(0.1 * len(perm)))
    val_idx, tr_idx = perm[:cut], perm[cut:]

    best, best_state, bad = float("inf"), None, 0
    for _ in range(epochs):
        model.train(); opt.zero_grad()
        loss = crit(forward(tr_idx), y[tr_idx])
        loss.backward(); opt.step()

        model.eval()
        with torch.no_grad():
            vl = crit(forward(val_idx), y[val_idx]).item()
        sched.step(vl)
        if vl < best - 1e-5:
            best, bad = vl, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= patience:
                break
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model


def _pairs_tensor(ds: Dataset, drug_offset: int = 0) -> torch.Tensor:
    gi = ds.gene_drug["gene_claim_name"].map(ds.gene_mapping).to_numpy()
    di = ds.gene_drug["drug_claim_name"].map(ds.drug_mapping).to_numpy() + drug_offset
    return torch.tensor(np.vstack([gi, di]).astype(np.int64), dtype=torch.long)


def make_hetero(ds: Dataset, *, hide_test_edges: bool = True, epochs: int = 100,
                lr: float = 1e-3, weight_decay: float = 1e-4, patience: int = 15,
                device: str = "cpu", **model_kw):
    """fit_predict for the proposed HeteroGCNGATPlus."""
    y_all = torch.tensor(ds.labels, dtype=torch.float)
    pairs_all = _pairs_tensor(ds)

    def fit_predict(train_idx, test_idx, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        g = build_graph(ds, train_idx if hide_test_edges else None).to(device)
        pairs, y = pairs_all.to(device), y_all.to(device)
        in_dims = {nt: g[nt].x.shape[1] for nt in g.node_types}
        model = HeteroGCNGATPlus(in_dims, list(g.edge_types), **model_kw).to(device)
        fwd = lambda idx: model(g.x_dict, g.edge_index_dict, pairs[:, idx])
        _train(model, fwd, y, train_idx, epochs=epochs, lr=lr,
               weight_decay=weight_decay, patience=patience, device=device, seed=seed)
        with torch.no_grad():
            return torch.sigmoid(fwd(test_idx)).cpu().numpy()

    return fit_predict


def make_homogeneous(ds: Dataset, kind: str = "gcn", *, hide_test_edges: bool = True,
                     epochs: int = 100, lr: float = 1e-3, weight_decay: float = 1e-4,
                     patience: int = 15, device: str = "cpu", **model_kw):
    """fit_predict for the homogeneous GCN / GraphSAGE / GIN baselines."""
    y_all = torch.tensor(ds.labels, dtype=torch.float)

    def fit_predict(train_idx, test_idx, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        x, edge_index, offs = homogeneous_view(ds, train_idx if hide_test_edges else None)
        x, edge_index = x.to(device), edge_index.to(device)
        pairs = _pairs_tensor(ds, drug_offset=offs[DRUG]).to(device)
        y = y_all.to(device)
        model = HomogeneousGNN(x.shape[1], kind=kind, **model_kw).to(device)
        fwd = lambda idx: model(x, edge_index, pairs[:, idx])
        _train(model, fwd, y, train_idx, epochs=epochs, lr=lr,
               weight_decay=weight_decay, patience=patience, device=device, seed=seed)
        with torch.no_grad():
            return torch.sigmoid(fwd(test_idx)).cpu().numpy()

    return fit_predict


def make_tabular(ds: Dataset, kind: str = "ffnn", *, epochs: int = 100, lr: float = 1e-3,
                 weight_decay: float = 1e-4, patience: int = 15, device: str = "cpu",
                 **model_kw):
    """fit_predict for the non-graph CNN / DNN / FFNN baselines.

    These see the same records as the graph models, flattened into a per-pair
    feature vector, which is what makes the comparison in Table 12 fair.
    """
    X_all = torch.tensor(pair_matrix(ds), dtype=torch.float)
    y_all = torch.tensor(ds.labels, dtype=torch.float)

    def fit_predict(train_idx, test_idx, seed):
        torch.manual_seed(seed); np.random.seed(seed)
        X, y = X_all.to(device), y_all.to(device)
        model = TabularNet(X.shape[1], kind=kind, **model_kw).to(device)
        fwd = lambda idx: model(X[idx])
        _train(model, fwd, y, train_idx, epochs=epochs, lr=lr,
               weight_decay=weight_decay, patience=patience, device=device, seed=seed)
        with torch.no_grad():
            return torch.sigmoid(fwd(test_idx)).cpu().numpy()

    return fit_predict

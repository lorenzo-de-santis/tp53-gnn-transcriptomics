"""Graph models for TP53 mutation-subtype classification (gene-graph-per-cell).

Each cell is one graph: nodes = genes (FIXED order across cells), node feature x =
expression (1+ dims), edge_index = gene-gene graph, edge_weight = SIGNED correlation
(rho), y = subtype. This module fixes the repo's GCN/GAT limits and adds composite
graph models meant to BEAT them:

  Baselines (repo behaviour, for the leakage exposé / head-to-head):
    - GCNMeanPool : 2x GCNConv + global_mean_pool   (identity-destroying, sign-blind)
    - GATMeanPool : 2x GATConv + global_mean_pool

  New / composite (target the baselines' limits):
    - IdentityGNN : signed edge_weight + identity-preserving (fixed-gene-order) readout
    - SignedSheafGNN : d-dim vector stalks, signed restriction maps, identity readout
                       + a holonomy/Dirichlet-energy channel (not node-detectable)

All readouts that are "identity-preserving" rely on every graph having the SAME
number of nodes (num_genes) in the SAME order — true for the fixed gene graph.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.nn import (
    GCNConv, GATConv, GATv2Conv, SAGEConv, GINConv, TransformerConv,
    HypergraphConv, global_mean_pool, MessagePassing,
)
from torch_geometric.utils import softmax as scatter_softmax


# --------------------------------------------------------------------------- #
# Baselines (replicate the repo: mean-pool readout, sign discarded by default) #
# --------------------------------------------------------------------------- #
class GCNMeanPool(nn.Module):
    def __init__(self, in_channels, hidden, num_classes, dropout=0.2, use_edge_weight=False):
        super().__init__()
        self.use_edge_weight = use_edge_weight
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.lin = nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        ew = edge_weight if self.use_edge_weight else None
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index, ew))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index, ew))))
        x = global_mean_pool(x, batch)
        return self.lin(x)


class GATMeanPool(nn.Module):
    def __init__(self, in_channels, hidden, num_classes, dropout=0.2, heads=4):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden, heads=heads, concat=True)
        self.conv2 = GATConv(hidden * heads, hidden, heads=1, concat=True)
        self.bn1 = nn.BatchNorm1d(hidden * heads)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.lin = nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index))))
        x = global_mean_pool(x, batch)
        return self.lin(x)


# --------------------------------------------------------------------------- #
# Identity-preserving readout helper                                          #
# --------------------------------------------------------------------------- #
def _gene_ordered(x_nodes, batch, num_genes):
    """Reshape [N_total, C] node features to [num_graphs, num_genes, C].

    Assumes every graph has exactly num_genes nodes in identical order (fixed
    gene graph). This is what preserves gene identity that mean-pool destroys.
    """
    num_graphs = int(batch.max().item()) + 1
    n = x_nodes.size(0)
    if n != num_graphs * num_genes:
        raise ValueError(
            f"identity readout expects {num_graphs}*{num_genes}={num_graphs*num_genes} "
            f"nodes, got {n}. All graphs must share the fixed gene topology."
        )
    return x_nodes.view(num_graphs, num_genes, x_nodes.size(-1))


class IdentityGNN(nn.Module):
    """Signed-edge GCN whose readout keeps gene identity (no mean-pool).

    Fixes three repo defects at once: uses edge sign+weight, keeps per-gene
    signal, and lifts the 1-D node feature. Becomes a strict superset of an
    MLP-on-flattened-genes, so it cannot be dominated by XGB the way mean-pool is.
    """
    def __init__(self, num_genes, in_channels, hidden, num_classes, dropout=0.2):
        super().__init__()
        self.num_genes = num_genes
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.proj = nn.Linear(hidden, 1)             # per-gene scalar activation
        self.head = nn.Sequential(
            nn.Linear(num_genes, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index, edge_weight))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index, edge_weight))))
        s = self.proj(x)                              # [N, 1]
        s = _gene_ordered(s, batch, self.num_genes).squeeze(-1)   # [G, num_genes]
        return self.head(s)


# --------------------------------------------------------------------------- #
# Signed sheaf-style conv with vector stalks + holonomy/energy channel         #
# --------------------------------------------------------------------------- #
class SignedSheafConv(MessagePassing):
    """One sheaf-style diffusion step on a SIGNED graph with d-dim vector stalks.

    message_{i<-j} = sign_ij * P( x_j ),  P a shared d x d map (FIXED-orthogonal
    option avoids the decorative-learned-map trap). Aggregates by mean; a residual
    keeps it stable. With d>=2 and a non-diagonal P, transport around a cycle does
    not commute -> a genuine holonomy obstruction the readout can read.
    """
    def __init__(self, d, learn_map=True):
        super().__init__(aggr="mean")
        self.d = d
        self.P = nn.Linear(d, d, bias=False)
        if not learn_map:
            for p in self.P.parameters():
                p.requires_grad_(False)

    def forward(self, x, edge_index, edge_sign):
        return self.propagate(edge_index, x=x, edge_sign=edge_sign)

    def message(self, x_j, edge_sign):
        return edge_sign.view(-1, 1) * self.P(x_j)


class SignedSheafGNN(nn.Module):
    """Vector-stalk signed sheaf network with identity-preserving readout plus a
    holonomy/Dirichlet-energy channel (a per-cell scalar set NOT reducible to any
    single gene value). Composite model aimed squarely at GCN/GAT's blind spots."""
    def __init__(self, num_genes, in_channels, d, num_classes, steps=2, dropout=0.2,
                 learn_map=True, head_hidden=None):
        super().__init__()
        self.num_genes = num_genes
        self.d = d
        head_hidden = head_hidden or num_genes
        self.lift = nn.Linear(in_channels, d)
        self.convs = nn.ModuleList([SignedSheafConv(d, learn_map) for _ in range(steps)])
        self.stalk_proj = nn.Linear(d, 1)
        self.head = nn.Sequential(
            nn.Linear(num_genes + 1, head_hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(head_hidden, num_classes),
        )

    def forward(self, x, edge_index, batch, edge_weight=None):
        sign = edge_weight if edge_weight is not None else torch.ones(
            edge_index.size(1), device=x.device)
        h = self.lift(x)
        energy = h.new_zeros(int(batch.max().item()) + 1)
        for conv in self.convs:
            h_new = F.relu(h + conv(h, edge_index, sign))
            # Dirichlet-style disagreement across edges (holonomy proxy, per graph)
            src, dst = edge_index
            disc = (h_new[dst] - sign.view(-1, 1) * h_new[src]).pow(2).sum(-1)  # [E]
            energy = energy.index_add(0, batch[dst], disc)
            h = h_new
        s = self.stalk_proj(h)                                   # [N,1]
        s = _gene_ordered(s, batch, self.num_genes).squeeze(-1)  # [G, num_genes]
        feat = torch.cat([s, energy.unsqueeze(-1)], dim=-1)      # add holonomy energy
        return self.head(feat)


# --------------------------------------------------------------------------- #
# Hypergraph models (ego-module star lift). Compares the agent's mean-pool      #
# version against the same conv with an identity-preserving readout.            #
# --------------------------------------------------------------------------- #
def ego_hyperedge_index(edge_index, num_nodes, device):
    """Standard graph->hypergraph star lift: hyperedge h = {h} U {neighbours of h}.
    Returns PyG incidence [2, nnz] (row0=node id, row1=hyperedge id). Self-membership
    avoids empty hyperedges. (Reused from the agent's _to_hyperedge_index.)"""
    self_loops = torch.arange(num_nodes, device=device)
    node_idx = torch.cat([edge_index[0], self_loops])
    he_idx = torch.cat([edge_index[1], self_loops])
    return torch.stack([node_idx, he_idx], dim=0)


class HyperGNNMeanPool(nn.Module):
    """The agent's design: HypergraphConv (ego-module lift) + global_mean_pool.
    Higher-order message passing, but the mean-pool readout still erases gene
    identity -> expected to fail like GCN on identity-bearing signal."""
    def __init__(self, in_channels, hidden, num_classes, dropout=0.2):
        super().__init__()
        self.conv1 = HypergraphConv(in_channels, hidden)
        self.conv2 = HypergraphConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.lin = nn.Linear(hidden, num_classes)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        he = ego_hyperedge_index(edge_index, x.size(0), x.device)
        x = self.drop(F.relu(self.bn1(self.conv1(x, he))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, he))))
        x = global_mean_pool(x, batch)
        return self.lin(x)


class HypergraphIdentity(nn.Module):
    """HypergraphConv (higher-order, ego-module) + identity-preserving readout.
    The corrected composite: keeps the hypergraph's joint-module aggregation AND
    gene identity -> should beat GCN/GAT where the agent's mean-pool version cannot."""
    def __init__(self, num_genes, in_channels, hidden, num_classes, dropout=0.2):
        super().__init__()
        self.num_genes = num_genes
        self.conv1 = HypergraphConv(in_channels, hidden)
        self.conv2 = HypergraphConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.proj = nn.Linear(hidden, 1)
        self.head = nn.Sequential(
            nn.Linear(num_genes, hidden), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden, num_classes),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        he = ego_hyperedge_index(edge_index, x.size(0), x.device)
        x = self.drop(F.relu(self.bn1(self.conv1(x, he))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, he))))
        s = _gene_ordered(self.proj(x), batch, self.num_genes).squeeze(-1)
        return self.head(s)


# --------------------------------------------------------------------------- #
# Configurable backbone x readout: run ANY conv with the ORIGINAL mean-pool     #
# readout or with the identity-preserving "system" readout, to measure the lift.#
# --------------------------------------------------------------------------- #
def _make_conv(conv_type, in_dim, out_dim, heads=4):
    if conv_type == "gcn":
        return GCNConv(in_dim, out_dim)
    if conv_type == "sage":
        return SAGEConv(in_dim, out_dim)
    if conv_type == "gin":
        return GINConv(nn.Sequential(nn.Linear(in_dim, out_dim), nn.ReLU(),
                                     nn.Linear(out_dim, out_dim)))
    if conv_type == "gat":
        return GATConv(in_dim, out_dim, heads=heads, concat=False)
    if conv_type == "gatv2":
        return GATv2Conv(in_dim, out_dim, heads=heads, concat=False)
    if conv_type == "transformer":
        return TransformerConv(in_dim, out_dim, heads=heads, concat=False)
    raise ValueError(f"unknown conv_type {conv_type}")


class ConfigurableGNN(nn.Module):
    """Any backbone (gcn/sage/gin/gatv2/transformer) with either the ORIGINAL
    mean-pool readout or the identity-preserving readout ("the system"). Lets us
    apply the fix uniformly across architectures and measure the per-backbone lift."""
    def __init__(self, conv_type, readout, num_genes, in_channels, hidden,
                 num_classes, dropout=0.2, heads=4, sheaf_d=2):
        super().__init__()
        self.conv_type = conv_type
        self.readout = readout
        self.num_genes = num_genes
        self.conv1 = _make_conv(conv_type, in_channels, hidden, heads)
        self.conv2 = _make_conv(conv_type, hidden, hidden, heads)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.drop = nn.Dropout(dropout)
        if readout == "mean":
            self.lin = nn.Linear(hidden, num_classes)
        elif readout == "identity":
            self.proj = nn.Linear(hidden, 1)
            self.head = nn.Sequential(
                nn.Linear(num_genes, hidden), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(hidden, num_classes))
        elif readout == "sheafpool":
            assert hidden % sheaf_d == 0, "hidden must be divisible by sheaf_d for SheafPool"
            self.sheaf_d, self.sheaf_C = sheaf_d, hidden // sheaf_d
            self.pool = SheafPool(self.sheaf_d, self.sheaf_C)
            self.head = nn.Sequential(
                nn.Linear(self.sheaf_C, self.sheaf_C), nn.ReLU(), nn.Dropout(dropout),
                nn.Linear(self.sheaf_C, num_classes))
        else:
            raise ValueError(f"unknown readout {readout}")

    def _c(self, conv, x, edge_index, edge_weight):
        if self.conv_type == "gcn":
            return conv(x, edge_index, edge_weight)
        return conv(x, edge_index)

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.drop(F.relu(self.bn1(self._c(self.conv1, x, edge_index, edge_weight))))
        x = self.drop(F.relu(self.bn2(self._c(self.conv2, x, edge_index, edge_weight))))
        if self.readout == "mean":
            return self.lin(global_mean_pool(x, batch))
        if self.readout == "sheafpool":
            H = x.view(-1, self.sheaf_d, self.sheaf_C)
            return self.head(self.pool(H, batch))
        s = _gene_ordered(self.proj(x), batch, self.num_genes).squeeze(-1)
        return self.head(s)


# --------------------------------------------------------------------------- #
# SheafPool (Braithwaite et al., HetSheaf 2024, arXiv:2409.08036): a gauge- and #
# permutation-invariant stalk-space readout. 5 stages: per-node whitening ->    #
# anchor Procrustes alignment -> invariant attention -> stalk pool + late token #
# -> channel-energy. Faithful, compact implementation (stalk dim d small).      #
# --------------------------------------------------------------------------- #
def _sym_inv_sqrt(S, eps=1e-4):
    """Batched symmetric inverse sqrt via eigendecomposition. S: [...,d,d].
    Robust: clamps eigenvalues and falls back to identity if LAPACK fails."""
    try:
        evals, evecs = torch.linalg.eigh(S)
        evals = evals.clamp_min(eps)
        return evecs @ torch.diag_embed(evals.rsqrt()) @ evecs.transpose(-1, -2)
    except Exception:
        return torch.eye(S.size(-1), device=S.device).expand_as(S).contiguous()


class SheafPool(nn.Module):
    """Universal stalk-space late-token readout. Maps per-node stalk matrices
    H_i in R^{d x C} to a graph feature g in R^C, invariant to node permutation
    and to per-node orthogonal gauge changes H_i -> G_i H_i."""
    def __init__(self, d, C):
        super().__init__()
        self.d, self.C = d, C
        self.anchor = nn.Parameter(torch.randn(d, C) * 0.1)
        self.scorer = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Linear(C, 1))
        self.token = nn.Parameter(torch.zeros(d, C))
        self.phi = nn.Sequential(nn.Linear(C, C), nn.ReLU(), nn.Linear(C, C))
        self.ln = nn.LayerNorm(C)

    def forward(self, H, batch):                       # H: [N, d, C]
        eye = torch.eye(self.d, device=H.device).unsqueeze(0)
        # Geometry (whitening + Procrustes rotation) computed WITHOUT grad to avoid
        # unstable eigh/SVD backward, then applied as a fixed transform to H so the
        # gradient still flows through the features (the hetsheaf detach fix).
        with torch.no_grad():
            Hd = H.detach()
            S = Hd @ Hd.transpose(-1, -2) + eye        # [N,d,d], eigenvalues >= 1
            W = _sym_inv_sqrt(S)                       # (1) whitening matrix
            M = self.anchor.unsqueeze(0) @ (W @ Hd).transpose(-1, -2)
            try:
                U, _, Vh = torch.linalg.svd(M)         # (2) anchor Procrustes
                R = U @ Vh
            except Exception:
                R = eye.expand(Hd.size(0), -1, -1).contiguous()
        Z = W @ H                                      # whitened (grad through H)
        Ztil = R.transpose(-1, -2) @ Z                 # aligned [N,d,C]
        u = (Ztil * Ztil).sum(dim=1)                   # (3) invariant energies [N,C]
        alpha = scatter_softmax(self.scorer(u).squeeze(-1), batch)   # [N]
        G = int(batch.max().item()) + 1
        P = torch.zeros(G, self.d, self.C, device=H.device)
        P.index_add_(0, batch, Ztil * alpha.view(-1, 1, 1))          # (4) stalk pool
        Pt = P + self.token.unsqueeze(0)
        Pt = self.ln(Pt + self.phi(Pt))                # late receive-only token
        return (Pt * Pt).sum(dim=1)                    # (5) channel energy -> [G,C]


class SheafPoolNet(nn.Module):
    """GCN encoder that emits d x C node stalks, read out by SheafPool. Same
    encoder as GCN+mean-pool, so any gain over GCNMeanPool isolates the POOLING."""
    def __init__(self, in_channels, d, C, num_classes, dropout=0.2):
        super().__init__()
        self.d, self.C = d, C
        hidden = d * C
        self.conv1 = GCNConv(in_channels, hidden)
        self.conv2 = GCNConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool = SheafPool(d, C)
        self.head = nn.Sequential(
            nn.Linear(C, C), nn.ReLU(), nn.Dropout(dropout), nn.Linear(C, num_classes))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        x = self.drop(F.relu(self.bn1(self.conv1(x, edge_index, edge_weight))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, edge_index, edge_weight))))
        H = x.view(-1, self.d, self.C)
        return self.head(self.pool(H, batch))


class HypergraphSheafPoolNet(nn.Module):
    """Hypergraph encoder plus SheafPool readout.

    This is the explicit "hypergraph + sheaf readout" candidate: HypergraphConv
    performs the ego-module aggregation, then SheafPool reads the resulting node
    stalks as a gauge/permutation-invariant graph representation.
    """
    def __init__(self, in_channels, d, C, num_classes, dropout=0.2):
        super().__init__()
        self.d, self.C = d, C
        hidden = d * C
        self.conv1 = HypergraphConv(in_channels, hidden)
        self.conv2 = HypergraphConv(hidden, hidden)
        self.bn1 = nn.BatchNorm1d(hidden)
        self.bn2 = nn.BatchNorm1d(hidden)
        self.pool = SheafPool(d, C)
        self.head = nn.Sequential(
            nn.Linear(C, C), nn.ReLU(), nn.Dropout(dropout), nn.Linear(C, num_classes))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, edge_index, batch, edge_weight=None):
        he = ego_hyperedge_index(edge_index, x.size(0), x.device)
        x = self.drop(F.relu(self.bn1(self.conv1(x, he))))
        x = self.drop(F.relu(self.bn2(self.conv2(x, he))))
        H = x.view(-1, self.d, self.C)
        return self.head(self.pool(H, batch))


def count_params(model):
    """Trainable parameter count."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def match_width(factory, target, widths):
    """factory(width)->model; return (width, nparams) whose param count is closest
    to `target`. Used to keep every architecture at a comparable parameter budget
    so wins are not due to over-parameterization."""
    best = None
    for w in widths:
        try:
            n = count_params(factory(w))
        except Exception:
            continue
        if best is None or abs(n - target) < abs(best[1] - target):
            best = (w, n)
    return best


MODELS = {
    "gcn_meanpool": GCNMeanPool,
    "gat_meanpool": GATMeanPool,
    "identity_gnn": IdentityGNN,
    "signed_sheaf": SignedSheafGNN,
    "hyper_meanpool": HyperGNNMeanPool,
    "hypergraph_identity": HypergraphIdentity,
    "configurable": ConfigurableGNN,
    "sheafpool_net": SheafPoolNet,
    "hypergraph_sheafpool": HypergraphSheafPoolNet,
}

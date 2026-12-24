#!/usr/bin/env python3
"""Leakage-free real multi-dataset TP53 mutation classification runner."""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import torch
import torch.nn.functional as F
import torch_geometric.utils as tgu
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(__file__))
from models import (  # noqa: E402
    ConfigurableGNN,
    GATMeanPool,
    GCNMeanPool,
    HyperGNNMeanPool,
    HypergraphIdentity,
    HypergraphSheafPoolNet,
    IdentityGNN,
    SheafPoolNet,
    SignedSheafGNN,
)
from real_multidataset import gene_columns, summarize_labels, task_frame, write_json  # noqa: E402
from seeding import seed_everything  # noqa: E402


META_COLS = [
    "NAME",
    "Cell_line",
    "canonical_cell_line",
    "dataset_source",
    "Pool_ID",
    "Cancer_type",
    "mutation_status",
    "mutation_source",
    "tp53_variant_count",
    "tp53_variant_types",
    "tp53_protein_changes",
    "usable_single_label",
    "drop_reason",
    "n_cells",
]

WEIGHT_ATTR = {
    "gcn_meanpool": None,
    "gcn_weighted_meanpool": "edge_mag",
    "gat_meanpool": None,
    "gatv2_meanpool": None,
    "sage_meanpool": None,
    "gin_meanpool": None,
    "transformer_meanpool": None,
    "identity_gnn": "edge_mag",
    "signed_sheaf": "edge_sign",
    "hyper_meanpool": "edge_mag",
    "hypergraph_identity": "edge_mag",
    "sheafpool_net": "edge_mag",
    "hypergraph_sheafpool": "edge_mag",
}


class FixedGraphExpressionDataset(torch.utils.data.Dataset):
    def __init__(self, X, y, edge_index, edge_w):
        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)
        self.edge_index = edge_index
        self.edge_sign = torch.sign(edge_w)
        self.edge_mag = edge_w.abs()

    def __len__(self):
        return int(self.X.shape[0])

    def __getitem__(self, idx):
        return Data(
            x=self.X[idx].view(-1, 1),
            edge_index=self.edge_index,
            edge_sign=self.edge_sign,
            edge_mag=self.edge_mag,
            y=self.y[idx].view(1),
        )


class _FastBatch:
    """Mimics the subset of a PyG Batch used by train_model/evaluate."""
    __slots__ = ("x", "edge_index", "batch", "y", "edge_sign", "edge_mag")

    def __init__(self, x, edge_index, batch, y, edge_sign, edge_mag):
        self.x, self.edge_index, self.batch = x, edge_index, batch
        self.y, self.edge_sign, self.edge_mag = y, edge_sign, edge_mag

    def to(self, device):  # tensors are already on the target device
        return self


class FixedGraphBatcher:
    """Fast loader for the fixed-gene-graph setting.

    Every cell is classified on the SAME gene graph, so instead of building one
    PyG ``Data`` per cell and collating ~N of them per epoch (Python-heavy, and it
    re-transfers the identical graph to the GPU every batch), we keep the feature
    matrix and the graph resident on the device and assemble each batch with cheap
    tensor ops. The yielded object exposes the same attributes a PyG ``Batch`` would
    (``x``, ``edge_index``, ``batch``, ``y``, ``edge_sign``, ``edge_mag``), so the
    model forward and ``train_model``/``evaluate`` are unchanged. The math is
    identical to PyG batching (same per-graph node offsets and batch vector).
    """

    def __init__(self, X, y, edge_index, edge_w, batch_size=128, shuffle=False, device="cpu"):
        self.device = torch.device(device)
        self.X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        self.y_all = torch.as_tensor(np.asarray(y), dtype=torch.long).to(self.device)
        self.N = int(self.X.shape[1])
        self.base_ei = edge_index.to(self.device)
        self.E = int(self.base_ei.shape[1])
        self.base_sign = torch.sign(edge_w).to(self.device)
        self.base_mag = edge_w.abs().to(self.device)
        self.bs = int(batch_size)
        self.shuffle = bool(shuffle)
        self._tmpl = {}

    def _template(self, B):
        t = self._tmpl.get(B)
        if t is None:
            node_off = (torch.arange(B, device=self.device) * self.N).repeat_interleave(self.E)
            ei = self.base_ei.repeat(1, B) + node_off.unsqueeze(0)
            batch = torch.arange(B, device=self.device).repeat_interleave(self.N)
            t = (ei, batch, self.base_sign.repeat(B), self.base_mag.repeat(B))
            self._tmpl[B] = t
        return t

    def __len__(self):
        n = int(self.X.shape[0])
        return (n + self.bs - 1) // self.bs

    def __iter__(self):
        n = int(self.X.shape[0])
        order = torch.randperm(n, device=self.device) if self.shuffle else torch.arange(n, device=self.device)
        for s in range(0, n, self.bs):
            sel = order[s:s + self.bs]
            ei, batch, sign, mag = self._template(int(sel.numel()))
            x = self.X.index_select(0, sel).reshape(-1, 1)
            yield _FastBatch(x, ei, batch, self.y_all.index_select(0, sel), sign, mag)


def _spearman_fast(X):
    """Spearman correlation matrix via average ranks + Pearson (corrcoef).

    Equivalent to ``scipy.stats.spearmanr(X)[0]`` (Spearman ρ = Pearson on ranks,
    average tie ranks) but ~10-100x faster because it skips the p-value matrix.
    """
    from scipy.stats import rankdata
    Xr = np.apply_along_axis(rankdata, 0, X).astype(np.float32)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.corrcoef(Xr, rowvar=False)


def _corr_matrix(X, graph_mode, n):
    if graph_mode in {"spearman_signed", "spearman_abs"}:
        mat = _spearman_fast(X)
    elif graph_mode in {"pearson_signed", "pearson_abs"}:
        mat = np.corrcoef(X, rowvar=False)
    elif graph_mode == "cosine_knn":
        Z = X - X.mean(axis=0, keepdims=True)
        norm = np.linalg.norm(Z, axis=0, keepdims=True).clip(min=1e-8)
        Z = Z / norm
        mat = Z.T @ Z
    else:
        raise ValueError(f"unknown graph_mode: {graph_mode}")
    mat = np.atleast_2d(np.asarray(mat, dtype=np.float32))
    mat = np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)
    if mat.shape != (n, n):
        mat = np.eye(n, dtype=np.float32)
    np.fill_diagonal(mat, 0.0)
    return mat


def _dense_to_edges(A, n):
    edge_index, edge_w = tgu.dense_to_sparse(torch.from_numpy(np.ascontiguousarray(A)))
    if edge_index.numel() == 0:
        edge_index = torch.stack([torch.arange(n), torch.arange(n)])
        edge_w = torch.ones(n, dtype=torch.float32)
    return edge_index, edge_w.float()


def build_signed_corr_graph(train_df, genes, threshold=0.2, max_cells=None, seed=42):
    """Spearman gene-gene graph from train cells only (back-compat wrapper)."""
    ei, ew, _ = build_graph(train_df, genes, graph_mode="spearman_signed",
                            threshold=threshold, max_cells=max_cells, seed=seed)
    return ei, ew


def build_graph(train_df, genes, graph_mode="spearman_signed", threshold=0.2, max_cells=None, seed=42):
    """Build the only object these experiments are allowed to change: gene topology.

    Node features remain a single scalar expression value per gene per cell.
    Every graph is fit from TRAIN cells only, inside the split.

    Ablation modes (controls for whether the graph/sign carry signal):
      * ``random``       — edge-count-matched random graph (same #edges, random
        pairs and random signed weights): if a model still works, topology is
        decorative.
      * ``sign_shuffle`` — real Spearman topology + magnitudes, but edge signs are
        randomly permuted: isolates whether the SIGN (not just magnitude) matters.
    """
    src = train_df
    if max_cells and len(src) > max_cells:
        src = src.sample(n=max_cells, random_state=seed)
    X = src[genes].to_numpy(dtype=np.float32)
    n = len(genes)
    rng = np.random.default_rng(seed)
    base_info = {"graph_mode": graph_mode, "n_genes": int(n),
                 "train_cells_used_for_graph": int(len(src)), "fit_scope": "train_only"}

    if graph_mode == "identity":
        edge_index = torch.stack([torch.arange(n), torch.arange(n)])
        return edge_index, torch.ones(n, dtype=torch.float32), {**base_info, "n_edges": int(n), "threshold": None}

    if graph_mode in {"random", "sign_shuffle"}:
        base = _corr_matrix(X, "spearman_signed", n)
        A0 = np.where(np.abs(base) >= threshold, base, 0.0).astype(np.float32)
        np.fill_diagonal(A0, 0.0)
        iu = np.triu_indices(n, k=1)
        if graph_mode == "sign_shuffle":
            vals = A0[iu]
            nz = vals != 0
            signs = np.sign(vals)
            signs[nz] = rng.permutation(signs[nz])
            U = np.zeros((n, n), dtype=np.float32)
            U[iu] = np.abs(vals) * signs
        else:  # random: same number of undirected edges, random endpoints + signed weights
            n_edges = int((A0[iu] != 0).sum())
            U = np.zeros((n, n), dtype=np.float32)
            if n_edges > 0:
                pick = rng.choice(len(iu[0]), size=min(n_edges, len(iu[0])), replace=False)
                U[iu[0][pick], iu[1][pick]] = rng.uniform(-1, 1, size=pick.shape).astype(np.float32)
        A = U + U.T
        ei, ew = _dense_to_edges(A, n)
        return ei, ew, {**base_info, "threshold": float(threshold), "n_edges": int(ei.shape[1]), "ablation": True}

    mat = _corr_matrix(X, graph_mode, n)
    if graph_mode.endswith("_abs") or graph_mode == "cosine_knn":
        mat = np.abs(mat)
    if graph_mode == "cosine_knn":
        k = max(1, int(threshold))
        A = np.zeros_like(mat, dtype=np.float32)
        for i in range(n):
            idx = np.argsort(-mat[i])[:k]
            A[i, idx] = mat[i, idx]
        A = np.maximum(A, A.T)
    else:
        A = np.where(np.abs(mat) >= threshold, mat, 0.0).astype(np.float32)
    np.fill_diagonal(A, 0.0)
    ei, ew = _dense_to_edges(A, n)
    return ei, ew, {**base_info, "threshold": float(threshold), "n_edges": int(ei.shape[1])}


def stratified_group_three_way(df, group_col, label_col, test_frac=0.2, val_frac=0.2, seed=42):
    """Class-stratified split over groups when each group has one label."""
    group_labels = df.groupby(group_col)[label_col].nunique()
    bad = group_labels[group_labels > 1]
    if not bad.empty:
        raise ValueError(f"Groups with multiple labels: {bad.index[:5].tolist()}")

    line_table = df.groupby(group_col)[label_col].first().reset_index()
    rng = np.random.default_rng(seed)
    train_groups, val_groups, test_groups = [], [], []
    for _, sub in line_table.groupby(label_col):
        groups = sub[group_col].to_numpy().copy()
        rng.shuffle(groups)
        n = len(groups)
        if n == 1:
            train_groups.extend(groups)
            continue
        n_test = max(1, int(round(n * test_frac)))
        n_val = max(1, int(round(n * val_frac))) if n - n_test >= 2 else 0
        if n_test + n_val >= n:
            n_val = max(0, n - n_test - 1)
        test_groups.extend(groups[:n_test])
        val_groups.extend(groups[n_test:n_test + n_val])
        train_groups.extend(groups[n_test + n_val:])

    def take(groups):
        return df[df[group_col].isin(set(groups))].copy()

    return take(train_groups), take(val_groups), take(test_groups)


def build_model(name, num_genes, num_classes, hidden=64):
    if name == "gcn_meanpool":
        return GCNMeanPool(1, hidden, num_classes)
    if name == "gcn_weighted_meanpool":
        return GCNMeanPool(1, hidden, num_classes, use_edge_weight=True)
    if name == "gat_meanpool":
        return GATMeanPool(1, hidden, num_classes, heads=4)
    if name == "gatv2_meanpool":
        return ConfigurableGNN("gatv2", "mean", num_genes, 1, hidden, num_classes, heads=4)
    if name == "sage_meanpool":
        return ConfigurableGNN("sage", "mean", num_genes, 1, hidden, num_classes)
    if name == "gin_meanpool":
        return ConfigurableGNN("gin", "mean", num_genes, 1, hidden, num_classes)
    if name == "transformer_meanpool":
        return ConfigurableGNN("transformer", "mean", num_genes, 1, hidden, num_classes, heads=4)
    if name == "identity_gnn":
        return IdentityGNN(num_genes, 1, hidden, num_classes)
    if name == "signed_sheaf":
        return SignedSheafGNN(num_genes, 1, 4, num_classes)
    if name == "hyper_meanpool":
        return HyperGNNMeanPool(1, hidden, num_classes)
    if name == "hypergraph_identity":
        return HypergraphIdentity(num_genes, 1, hidden, num_classes)
    if name == "sheafpool_net":
        return SheafPoolNet(1, 3, max(4, hidden // 3), num_classes)
    if name == "hypergraph_sheafpool":
        return HypergraphSheafPoolNet(1, 3, max(4, hidden // 3), num_classes)
    raise ValueError(f"unknown model: {name}")


def _edge_weight(batch, model_name):
    attr = WEIGHT_ATTR[model_name]
    return getattr(batch, attr) if attr else None


def evaluate(model, loader, model_name, device):
    model.eval()
    y_true, y_pred, probs = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            logits = model(batch.x, batch.edge_index, batch.batch, _edge_weight(batch, model_name))
            prob = F.softmax(logits, dim=1)
            y_true.extend(batch.y.detach().cpu().numpy().tolist())
            y_pred.extend(prob.argmax(1).detach().cpu().numpy().tolist())
            probs.append(prob.detach().cpu().numpy())
    return np.asarray(y_true), np.asarray(y_pred), np.vstack(probs)


def metric_payload(y_true, y_pred, prob, classes):
    labels = list(range(len(classes)))
    out = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
    }
    if len(classes) == 2:
        pos = classes.index("Mutant") if "Mutant" in classes else 1
        y_pos = (y_true == pos).astype(int)
        pred_pos = (y_pred == pos).astype(int)
        out["f1_binary_positive"] = float(f1_score(y_pos, pred_pos, pos_label=1, zero_division=0))
        try:
            out["auroc"] = float(roc_auc_score(y_pos, prob[:, pos]))
        except ValueError:
            out["auroc"] = None
        try:
            out["average_precision"] = float(average_precision_score(y_pos, prob[:, pos]))
        except ValueError:
            out["average_precision"] = None
    else:
        y_bin = np.zeros((len(y_true), len(classes)), dtype=int)
        for i, y in enumerate(y_true):
            y_bin[i, int(y)] = 1
        try:
            out["macro_auroc"] = float(roc_auc_score(y_bin, prob, average="macro", multi_class="ovr"))
        except ValueError:
            out["macro_auroc"] = None
        try:
            out["macro_average_precision"] = float(average_precision_score(y_bin, prob, average="macro"))
        except ValueError:
            out["macro_average_precision"] = None
    pr, rc, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    per_class = []
    for i, cls in enumerate(classes):
        per_class.append(
            {
                "class": cls,
                "precision": float(pr[i]),
                "recall": float(rc[i]),
                "f1": float(f1[i]),
                "support": int(support[i]),
            }
        )
    return out, per_class


def line_level_payload(pred_df: pd.DataFrame, classes: list[str], group_col: str = "canonical_cell_line"):
    """Aggregate cell predictions to the independent biological unit: cell line."""
    prob_cols = [f"prob_{cls}" for cls in classes]
    rows = []
    for line, sub in pred_df.groupby(group_col, sort=False):
        y_vals = sorted(set(sub["y_true"].astype(str)))
        if len(y_vals) != 1:
            raise ValueError(f"{group_col}={line} has mixed y_true labels: {y_vals}")
        probs = sub[prob_cols].mean(axis=0).to_numpy(dtype=float)
        pred_idx = int(np.argmax(probs))
        row = {
            group_col: line,
            "y_true": y_vals[0],
            "y_pred": classes[pred_idx],
            "n_cells": int(len(sub)),
        }
        for col, value in zip(prob_cols, probs):
            row[col] = float(value)
        for meta_col in ["Cell_line", "dataset_source", "Cancer_type"]:
            if meta_col in sub.columns:
                row[meta_col] = ";".join(sorted(set(map(str, sub[meta_col]))))
        rows.append(row)
    line_df = pd.DataFrame(rows)
    y_true = line_df["y_true"].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
    y_pred = line_df["y_pred"].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
    prob = line_df[prob_cols].to_numpy(dtype=float)
    metrics, per_class = metric_payload(y_true, y_pred, prob, classes)
    return line_df, metrics, per_class


def categorical_oracle_payload(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    feature_col: str,
    classes: list[str],
    label_col: str = "mutation_status",
):
    """Predict labels from a confounder column only, fit on train and evaluated on test."""
    class_map = {c: i for i, c in enumerate(classes)}
    y_train = train_df[label_col].map(class_map).to_numpy(dtype=int)
    prior_counts = np.bincount(y_train, minlength=len(classes)).astype(float)
    prior = prior_counts / prior_counts.sum()

    table: dict[str, np.ndarray] = {}
    for value, sub in train_df.groupby(feature_col, dropna=False):
        y = sub[label_col].map(class_map).to_numpy(dtype=int)
        counts = np.bincount(y, minlength=len(classes)).astype(float)
        table[str(value)] = counts / counts.sum()

    probs = []
    for value in test_df[feature_col].astype(str):
        probs.append(table.get(value, prior))
    prob = np.vstack(probs)
    y_true = test_df[label_col].map(class_map).to_numpy(dtype=int)
    y_pred = prob.argmax(axis=1)
    cell_metrics, _ = metric_payload(y_true, y_pred, prob, classes)

    pred_df = test_df[["NAME", "Cell_line", "canonical_cell_line", "dataset_source", "Cancer_type"]].copy()
    pred_df["y_true"] = [classes[int(i)] for i in y_true]
    pred_df["y_pred"] = [classes[int(i)] for i in y_pred]
    for i, cls in enumerate(classes):
        pred_df[f"prob_{cls}"] = prob[:, i]
    _, line_metrics, _ = line_level_payload(pred_df, classes)
    return {
        "feature_col": feature_col,
        "cell_level": cell_metrics,
        "line_level": line_metrics,
        "train_categories": sorted(table),
    }


def train_model(model, model_name, loaders, num_classes, epochs, lr, patience, device):
    train_loader, val_loader, test_loader = loaders
    yt = []
    for batch in train_loader:
        yt.extend(batch.y.detach().cpu().numpy().tolist())
    counts = torch.bincount(torch.tensor(yt), minlength=num_classes).float()
    weights = (counts.sum() / (num_classes * counts.clamp_min(1))).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    best_state, best_val, no_imp = None, -1.0, 0
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        losses = []
        for batch in train_loader:
            batch = batch.to(device)
            opt.zero_grad()
            logits = model(batch.x, batch.edge_index, batch.batch, _edge_weight(batch, model_name))
            loss = criterion(logits, batch.y)
            loss.backward()
            opt.step()
            losses.append(float(loss.item()))
        yv, pv, _ = evaluate(model, val_loader, model_name, device)
        val_f1 = float(f1_score(yv, pv, average="macro", zero_division=0)) if len(yv) else 0.0
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_f1_macro": val_f1})
        if epoch == 1 or epoch % 5 == 0:
            print(
                f"[epoch] model={model_name} epoch={epoch}/{epochs} "
                f"loss={float(np.mean(losses)):.5f} val_f1_macro={val_f1:.5f}",
                flush=True,
            )
        if val_f1 > best_val:
            best_val = val_f1
            best_state = copy.deepcopy(model.state_dict())
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                print(
                    f"[early-stop] model={model_name} epoch={epoch} "
                    f"best_val_f1_macro={best_val:.5f}",
                    flush=True,
                )
                break
    if best_state:
        model.load_state_dict(best_state)
    yt, yp, prob = evaluate(model, test_loader, model_name, device)
    return yt, yp, prob, history


def save_results(
    outdir,
    classes,
    y_true,
    y_pred,
    prob,
    metrics,
    per_class,
    history,
    split_summary,
    args,
    metadata: pd.DataFrame | None = None,
):
    outdir.mkdir(parents=True, exist_ok=True)
    pred_df = pd.DataFrame({"y_true": [classes[int(i)] for i in y_true], "y_pred": [classes[int(i)] for i in y_pred]})
    if metadata is not None:
        keep = [c for c in ["NAME", "Cell_line", "canonical_cell_line", "dataset_source", "Cancer_type"] if c in metadata.columns]
        meta = metadata.reset_index(drop=True)[keep].copy()
        if len(meta) != len(pred_df):
            raise ValueError(f"metadata rows ({len(meta)}) != predictions ({len(pred_df)})")
        pred_df = pd.concat([meta, pred_df], axis=1)
    for i, cls in enumerate(classes):
        pred_df[f"prob_{cls}"] = prob[:, i]

    line_metrics = None
    line_per_class = None
    if "canonical_cell_line" in pred_df.columns:
        line_df, line_metrics, line_per_class = line_level_payload(pred_df, classes)
        write_json(outdir / "line_level_summary_metrics.json", line_metrics)
        pd.DataFrame(line_per_class).to_csv(outdir / "line_level_per_class_metrics.csv", index=False)
        line_df.to_csv(outdir / "line_level_predictions.csv", index=False)
        y_line = line_df["y_true"].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
        p_line = line_df["y_pred"].map({c: i for i, c in enumerate(classes)}).to_numpy(dtype=int)
        line_cm = confusion_matrix(y_line, p_line, labels=list(range(len(classes))))
        pd.DataFrame(line_cm, index=classes, columns=classes).to_csv(outdir / "line_level_confusion_matrix.csv")

    write_json(
        outdir / "summary_metrics.json",
        {
            "args": vars(args),
            "classes": classes,
            "metrics": metrics,
            "line_level_metrics": line_metrics,
            "split_summary": split_summary,
            "history": history,
        },
    )
    pd.DataFrame(per_class).to_csv(outdir / "per_class_metrics.csv", index=False)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
    pd.DataFrame(cm, index=classes, columns=classes).to_csv(outdir / "confusion_matrix.csv")
    pred_df.to_csv(outdir / "predictions.csv", index=False)
    pd.DataFrame(history).to_csv(outdir / "training_log.csv", index=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/processed/real_multidataset_target.tsv.gz")
    parser.add_argument("--task", default="multi3", choices=["binary", "multi3", "multiclass", "extended"])
    parser.add_argument("--models", default="hypergraph_identity")
    parser.add_argument("--outdir", default="results/real_multidataset")
    parser.add_argument("--min-lines-per-class", type=int, default=3)
    parser.add_argument("--max-cells-per-line", type=int, default=None)
    parser.add_argument("--graph-max-cells", type=int, default=20000)
    parser.add_argument(
        "--graph-mode",
        default="spearman_signed",
        choices=["spearman_signed", "spearman_abs", "pearson_signed", "pearson_abs",
                 "cosine_knn", "identity", "random", "sign_shuffle"],
    )
    parser.add_argument("--corr-threshold", type=float, default=0.2)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    if args.smoke:
        args.max_cells_per_line = args.max_cells_per_line or 30
        args.graph_max_cells = min(args.graph_max_cells or 500, 500)
        args.epochs = min(args.epochs, 5)
        args.batch_size = min(args.batch_size, 32)

    seed_everything(args.seed)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    print("device:", device)

    df = pd.read_csv(args.data, sep="\t", compression="infer", low_memory=False)
    genes = gene_columns(df, META_COLS)
    task_df, task_audit = task_frame(df, task=args.task, min_lines_per_class=args.min_lines_per_class)
    if args.max_cells_per_line:
        task_df = (
            task_df.groupby("canonical_cell_line", group_keys=False)
            .apply(lambda x: x.sample(min(len(x), args.max_cells_per_line), random_state=args.seed))
            .reset_index(drop=True)
        )

    classes = sorted(task_df["mutation_status"].unique())
    class_map = {c: i for i, c in enumerate(classes)}
    print("task:", args.task, "classes:", classes)
    print("frame:", task_df.shape, "genes:", len(genes), "lines:", task_df["canonical_cell_line"].nunique())

    train_df, val_df, test_df = stratified_group_three_way(
        task_df, "canonical_cell_line", "mutation_status", seed=args.seed
    )
    split_summary = {
        "task_audit": task_audit,
        "train": summarize_labels(train_df),
        "val": summarize_labels(val_df),
        "test": summarize_labels(test_df),
    }
    print(json.dumps(split_summary, indent=2)[:4000])

    edge_index, edge_w, graph_info = build_graph(
        train_df,
        genes,
        graph_mode=args.graph_mode,
        threshold=args.corr_threshold,
        max_cells=args.graph_max_cells,
        seed=args.seed,
    )
    split_summary["graph"] = graph_info
    split_summary["leakage_controls"] = {
        "unit": "cell_graph",
        "node": "gene",
        "node_feature": "single scalar expression value for that gene in that cell",
        "group_split_key": "canonical_cell_line",
        "test_usage": "final evaluation only",
        "early_stopping": "validation macro-F1 only",
        "graph_fit_scope": "train split only",
        "primary_metric_note": "line_level_metrics are the independent-unit metrics; cell-level metrics are secondary",
    }
    split_summary["confound_oracles"] = {}
    for feature_col in ["dataset_source", "Cancer_type"]:
        if feature_col in train_df.columns and feature_col in test_df.columns:
            split_summary["confound_oracles"][feature_col] = categorical_oracle_payload(
                train_df, test_df, feature_col, classes
            )
    print("graph:", json.dumps(graph_info, indent=2))

    def dataset(part):
        X = part[genes].to_numpy(dtype=np.float32)
        y = part["mutation_status"].map(class_map).to_numpy(dtype=np.int64)
        return FixedGraphExpressionDataset(X, y, edge_index, edge_w)

    loaders = (
        DataLoader(dataset(train_df), batch_size=args.batch_size, shuffle=True),
        DataLoader(dataset(val_df), batch_size=max(args.batch_size, 128), shuffle=False),
        DataLoader(dataset(test_df), batch_size=max(args.batch_size, 128), shuffle=False),
    )

    for model_name in [m.strip() for m in args.models.split(",") if m.strip()]:
        seed_everything(args.seed)
        print("running model:", model_name)
        model = build_model(model_name, len(genes), len(classes), hidden=args.hidden).to(device)
        y_true, y_pred, prob, history = train_model(
            model, model_name, loaders, len(classes), args.epochs, args.lr, args.patience, device
        )
        metrics, per_class = metric_payload(y_true, y_pred, prob, classes)
        outdir = Path(args.outdir) / args.task / model_name
        save_results(
            outdir,
            classes,
            y_true,
            y_pred,
            prob,
            metrics,
            per_class,
            history,
            split_summary,
            args,
            metadata=test_df,
        )
        print("saved:", outdir)
        print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

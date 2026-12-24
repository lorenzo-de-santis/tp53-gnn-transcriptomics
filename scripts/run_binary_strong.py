#!/usr/bin/env python3
"""Strong leakage-free TP53 benchmark on the real multi-dataset table.

Primary task is **binary** WT vs Mutant; ``multi3`` and ``multiclass`` remain
available but secondary/exploratory.  Every fold uses:

* grouped CV by ``--group-col`` (default ``canonical_cell_line``) so no cell line
  is shared across train/val/test (asserted explicitly),
* train-only ``StandardScaler`` (z-score) fit per fold,
* train-only gene graph (``--graph-mode``) with an explicit audit,
* test used once for final evaluation,
* line-level metrics (averaging predicted probabilities per cell line) emphasized
  as the independent-unit result, with cell-level metrics reported as secondary,
* confound oracles (``dataset_source``, ``Cancer_type``) and an optional XGBoost
  non-GNN baseline.

This consolidates the honest multi-dataset runner into the main multiclass repo.
The Gambardella-only ``src/run_real_benchmark.py`` pathway is left untouched.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold
from torch_geometric.loader import DataLoader

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from real_multidataset import gene_columns, summarize_labels, task_frame, write_json  # noqa: E402
from run_real_multidataset_benchmark import (  # noqa: E402
    META_COLS,
    FixedGraphBatcher,
    FixedGraphExpressionDataset,
    build_graph,
    build_model,
    categorical_oracle_payload,
    line_level_payload,
    metric_payload,
    save_results,
    train_model,
)
from seeding import seed_everything  # noqa: E402

try:
    import xgboost as xgb  # noqa: E402

    HAVE_XGB = True
except Exception:  # pragma: no cover - xgboost optional
    HAVE_XGB = False


def parse_seeds(raw) -> list[int]:
    if isinstance(raw, list):
        return raw
    return [int(x.strip()) for x in str(raw).split(",") if str(x).strip()]


def _file_sha256(path, buf=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(buf), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def run_manifest(args, genes, device):
    gpu = ""
    try:
        if torch.cuda.is_available():
            gpu = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "data_file": args.data,
        "data_sha256": _file_sha256(args.data) if Path(args.data).exists() else None,
        "gene_list_sha256": _sha("\n".join(genes)),
        "n_genes": len(genes),
        "device": device,
        "gpu_name": gpu,
        "torch_version": torch.__version__,
        "batch_size": args.batch_size,
        "graph_mode": args.graph_mode,
        "seeds": args.seeds,
        "folds": args.folds,
        "epochs": args.epochs,
        "patience": args.patience,
        "fast_loader": getattr(args, "fast_loader", True),
        "args": vars(args),
    }


def fold_manifest(train_df, val_df, test_df, edge_index, edge_w, group_col, graph_secs):
    def names(d):
        return ";".join(sorted(map(str, d[group_col])))
    eg = (edge_index.cpu().numpy().tobytes() + edge_w.cpu().numpy().tobytes())
    return {
        "split_sha256": _sha(names(train_df) + "|" + names(val_df) + "|" + names(test_df)),
        "graph_sha256": hashlib.sha256(eg).hexdigest()[:16],
        "graph_build_seconds": round(graph_secs, 2),
    }


def standardize_train_only(train_df, val_df, test_df, genes):
    """Fit z-score statistics on TRAIN cells only, apply to all splits."""
    mu = train_df[genes].mean(axis=0)
    sigma = train_df[genes].std(axis=0).replace(0, 1.0).fillna(1.0)
    out = []
    for part in (train_df, val_df, test_df):
        part = part.copy()
        part.loc[:, genes] = (part[genes] - mu) / sigma
        out.append(part)
    return out


def grouped_cv(task_df, folds, seed, group_col):
    groups = task_df[group_col].to_numpy()
    labels = task_df["mutation_status"].to_numpy()
    pos = np.arange(len(task_df))
    splitter = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=seed)
    for fold, (train_val_idx, test_idx) in enumerate(splitter.split(pos, labels, groups), start=1):
        tv_groups = groups[train_val_idx]
        tv_labels = labels[train_val_idx]
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + fold)
        inner_train, inner_val = next(gss.split(train_val_idx, tv_labels, tv_groups))
        train_idx = train_val_idx[inner_train]
        val_idx = train_val_idx[inner_val]
        yield fold, task_df.iloc[train_idx].copy(), task_df.iloc[val_idx].copy(), task_df.iloc[test_idx].copy()


def lodo_folds(task_df, seed, group_col, source_col="dataset_source"):
    """Leave-one-DATASET-out: train on all-but-one dataset, test on the held-out one.

    The strongest honest generalization test (transfer to a new lab/protocol). Cell
    lines shared across datasets are removed from TRAIN so the line-level grouping
    stays disjoint (a shared line would otherwise leak its label across datasets).
    """
    sources = sorted(task_df[source_col].astype(str).unique())
    for test_src in sources:
        te = task_df[task_df[source_col].astype(str) == test_src].copy()
        pool = task_df[task_df[source_col].astype(str) != test_src].copy()
        pool = pool[~pool[group_col].isin(set(te[group_col]))].copy()   # drop shared lines from train
        if pool.empty or te.empty or pool["mutation_status"].nunique() < 2 or te["mutation_status"].nunique() < 2:
            continue
        groups = pool[group_col].to_numpy()
        labels = pool["mutation_status"].to_numpy()
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed)
        tr_idx, va_idx = next(gss.split(np.arange(len(pool)), labels, groups))
        yield f"test_{test_src}".replace("/", "_"), pool.iloc[tr_idx].copy(), pool.iloc[va_idx].copy(), te


def permuted_labels_by_line(train_df, group_col, seed, label_col="mutation_status"):
    """Permute labels ACROSS cell lines (the label is constant per line), then
    broadcast back to cells. The permutation null: a model trained on these labels
    must collapse to chance, bounding how much apparent signal is luck."""
    line_lab = train_df.groupby(group_col)[label_col].first()
    rng = np.random.default_rng(seed)
    mapping = dict(zip(line_lab.index, rng.permutation(line_lab.to_numpy())))
    out = train_df.copy()
    out[label_col] = out[group_col].map(mapping).astype(str)
    return out


def assert_group_disjoint(train_df, val_df, test_df, group_col):
    tr = set(train_df[group_col])
    va = set(val_df[group_col])
    te = set(test_df[group_col])
    if tr & va or tr & te or va & te:
        raise RuntimeError(f"{group_col} leakage across train/val/test")


def make_loader(part, genes, class_map, edge_index, edge_w, batch_size, shuffle,
                device="cpu", fast=True):
    X = part[genes].to_numpy(dtype=np.float32)
    y = part["mutation_status"].map(class_map).to_numpy(dtype=np.int64)
    if fast:
        return FixedGraphBatcher(X, y, edge_index, edge_w, batch_size=batch_size,
                                 shuffle=shuffle, device=device)
    ds = FixedGraphExpressionDataset(X, y, edge_index, edge_w)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle)


def graph_audit(edge_index, edge_w, graph_info, n_train_cells):
    """Explicit, auditable record of how the gene graph was built (train-only)."""
    sign = torch.sign(edge_w)
    audit = dict(graph_info)
    audit.update(
        {
            "train_cells_used_for_graph": int(n_train_cells if graph_info.get("train_cells_used_for_graph") is None
                                              else graph_info.get("train_cells_used_for_graph", n_train_cells)),
            "test_cells_used_for_graph": 0,  # graph is NEVER fit on test cells
            "n_edges": int(edge_index.shape[1]),
            "n_pos_edges": int((sign > 0).sum().item()),
            "n_neg_edges": int((sign < 0).sum().item()),
            "n_zero_edges": int((sign == 0).sum().item()),
        }
    )
    return audit


def xgboost_baseline(train_df, test_df, genes, classes, class_map, group_col, seed, save_dir=None):
    """Strong non-GNN baseline. Train-only standardized features are already applied.

    Uses ``scale_pos_weight`` for the binary task. Returns (cell_metrics,
    line_metrics, per_class). If ``save_dir`` is given, writes
    line_level_predictions.csv there so line-level bootstrap CIs are available.
    """
    Xtr = train_df[genes].to_numpy(dtype=np.float32)
    Xte = test_df[genes].to_numpy(dtype=np.float32)
    ytr = train_df["mutation_status"].map(class_map).to_numpy(dtype=int)
    yte = test_df["mutation_status"].map(class_map).to_numpy(dtype=int)

    params = dict(
        n_estimators=400,
        max_depth=6,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        reg_lambda=1.0,
        random_state=seed,
        n_jobs=-1,
        tree_method="hist",
    )
    if len(classes) == 2:
        pos = class_map.get("Mutant", 1)
        n_pos = max(int((ytr == pos).sum()), 1)
        n_neg = max(int((ytr != pos).sum()), 1)
        params.update(objective="binary:logistic", eval_metric="logloss",
                      scale_pos_weight=n_neg / n_pos)
        clf = xgb.XGBClassifier(**params)
        # XGBClassifier expects labels {0,1} with 1 = positive; remap so pos->1.
        ytr01 = (ytr == pos).astype(int)
        clf.fit(Xtr, ytr01)
        p_pos = clf.predict_proba(Xte)[:, 1]
        prob = np.zeros((len(yte), 2), dtype=float)
        prob[:, pos] = p_pos
        prob[:, 1 - pos] = 1.0 - p_pos
    else:
        params.update(objective="multi:softprob", eval_metric="mlogloss",
                      num_class=len(classes))
        clf = xgb.XGBClassifier(**params)
        clf.fit(Xtr, ytr)
        prob = clf.predict_proba(Xte)

    y_pred = prob.argmax(axis=1)
    cell_metrics, per_class = metric_payload(yte, y_pred, prob, classes)

    pred_meta = test_df[["NAME", "Cell_line", group_col, "dataset_source", "Cancer_type"]].reset_index(drop=True).copy()
    pred_df = pd.DataFrame({"y_true": [classes[int(i)] for i in yte], "y_pred": [classes[int(i)] for i in y_pred]})
    pred_df = pd.concat([pred_meta, pred_df], axis=1)
    for i, cls in enumerate(classes):
        pred_df[f"prob_{cls}"] = prob[:, i]
    line_df, line_metrics, _ = line_level_payload(pred_df, classes, group_col=group_col)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        line_df.to_csv(Path(save_dir) / "line_level_predictions.csv", index=False)
    return cell_metrics, line_metrics, per_class


def aggregate_rows(rows):
    if not rows:
        return []
    metric_names = sorted({k for r in rows for k in r if k.startswith(("test_", "line_"))})
    out = []
    for model, sub in pd.DataFrame(rows).groupby("model"):
        rec = {"model": model, "n_folds": int(len(sub))}
        for metric in metric_names:
            vals = pd.to_numeric(sub[metric], errors="coerce")
            rec[f"{metric}_mean"] = float(vals.mean())
            rec[f"{metric}_std"] = float(vals.std(ddof=0))
        out.append(rec)
    return sorted(out, key=lambda r: r.get("line_auroc_mean", r.get("test_auroc_mean", float("-inf"))), reverse=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", "--data-path", dest="data",
                        default="data/processed/real_multidataset_target.tsv.gz")
    parser.add_argument("--group-col", default="canonical_cell_line")
    parser.add_argument("--task", default="binary", choices=["binary", "multi3", "multiclass", "extended"])
    parser.add_argument("--split-mode", default="grouped_cv", choices=["grouped_cv", "lodo"],
                        help="grouped_cv = StratifiedGroupKFold by line; lodo = leave-one-dataset-out")
    parser.add_argument("--filter-col", default=None,
                        help="restrict to one stratum before splitting (e.g. Cancer_type or dataset_source)")
    parser.add_argument("--filter-value", default=None, help="stratum value (e.g. 'Breast Cancer')")
    parser.add_argument("--permute-null", action="store_true",
                        help="add a line-permuted-label XGBoost null baseline per fold")
    parser.add_argument("--outdir", default="results/binary_strong")
    parser.add_argument("--models",
                        default="hypergraph_sheafpool,signed_sheaf,hypergraph_identity,sheafpool_net,identity_gnn,gat_meanpool,gcn_meanpool")
    parser.add_argument("--seeds", default="42")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=160)
    parser.add_argument("--patience", type=int, default=25)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--graph-mode", default="spearman_signed",
                        choices=["spearman_signed", "spearman_abs", "pearson_signed", "pearson_abs",
                                 "cosine_knn", "identity", "random", "sign_shuffle"])
    parser.add_argument("--graph-max-cells", type=int, default=60000)
    parser.add_argument("--corr-threshold", type=float, default=0.15)
    parser.add_argument("--min-lines-per-class", type=int, default=3)
    parser.add_argument("--max-cells-per-line", type=int, default=None)
    parser.add_argument("--xgboost", dest="xgboost", action="store_true", default=True,
                        help="include XGBoost non-GNN baseline (default on if installed)")
    parser.add_argument("--no-xgboost", dest="xgboost", action="store_false")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--fast-loader", dest="fast_loader", action="store_true", default=True,
                        help="use the on-device fixed-graph batcher (default on)")
    parser.add_argument("--no-fast-loader", dest="fast_loader", action="store_false")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()

    args.seeds = parse_seeds(args.seeds)
    if args.smoke:
        args.models = args.models or "hypergraph_sheafpool,signed_sheaf"
        args.seeds = args.seeds[:1]
        args.folds = min(args.folds, 2)
        args.epochs = min(args.epochs, 5)
        args.patience = min(args.patience, 3)
        args.max_cells_per_line = args.max_cells_per_line or 20
        args.graph_max_cells = min(args.graph_max_cells, 500)

    group_col = args.group_col
    seed_everything(args.seeds[0])
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    use_xgb = args.xgboost and HAVE_XGB
    print(f"[binary-strong] task={args.task} device={device} group_col={group_col} "
          f"graph_mode={args.graph_mode} xgboost={use_xgb} outdir={outdir}", flush=True)
    if args.xgboost and not HAVE_XGB:
        print("[binary-strong] WARNING: xgboost requested but not installed; skipping baseline", flush=True)

    df = pd.read_csv(args.data, sep="\t", compression="infer", low_memory=False)
    genes = gene_columns(df, META_COLS)
    task_df, task_audit = task_frame(df, task=args.task, min_lines_per_class=args.min_lines_per_class)
    if args.max_cells_per_line:
        task_df = (
            task_df.groupby(group_col, group_keys=False)
            .apply(lambda x: x.sample(min(len(x), args.max_cells_per_line), random_state=args.seeds[0]))
            .reset_index(drop=True)
        )

    if args.filter_col and args.filter_value is not None:
        before = len(task_df)
        task_df = task_df[task_df[args.filter_col].astype(str) == str(args.filter_value)].copy()
        print(f"[binary-strong] stratum filter {args.filter_col}=={args.filter_value}: "
              f"{before} -> {len(task_df)} cells, {task_df[group_col].nunique()} lines", flush=True)

    classes = sorted(task_df["mutation_status"].unique())
    class_map = {c: i for i, c in enumerate(classes)}
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    dataset_summary = {
        "cells": int(len(task_df)),
        "genes": int(len(genes)),
        "group_col": group_col,
        "n_groups": int(task_df[group_col].nunique()),
        "classes": classes,
        "task_audit": task_audit,
        "labels": summarize_labels(task_df),
        "dataset_sources": sorted(map(str, task_df["dataset_source"].unique())),
    }
    write_json(outdir / "dataset_summary.json", dataset_summary)
    write_json(outdir / "config.json", {**vars(args), "models": models, "device_resolved": device, "use_xgboost": use_xgb})
    write_json(outdir / "manifest.json", run_manifest(args, genes, device))
    print(json.dumps(dataset_summary, indent=2)[:3000], flush=True)

    fold_rows: list[dict] = []
    for seed in args.seeds:
        seed_everything(seed)
        fold_iter = (lodo_folds(task_df, seed, group_col) if args.split_mode == "lodo"
                     else grouped_cv(task_df, args.folds, seed, group_col))
        for fold, train_df, val_df, test_df in fold_iter:
            fnum = fold if isinstance(fold, int) else (sum(ord(c) for c in str(fold)) % 997)
            assert_group_disjoint(train_df, val_df, test_df, group_col)
            train_df, val_df, test_df = standardize_train_only(train_df, val_df, test_df, genes)

            _t = time.time()
            edge_index, edge_w, graph_info = build_graph(
                train_df, genes, graph_mode=args.graph_mode,
                threshold=args.corr_threshold, max_cells=args.graph_max_cells, seed=seed + fnum,
            )
            graph_secs = time.time() - _t
            audit = graph_audit(edge_index, edge_w, graph_info, len(train_df))
            split_summary = {
                "seed": seed,
                "fold": fold,
                "train": summarize_labels(train_df),
                "val": summarize_labels(val_df),
                "test": summarize_labels(test_df),
                "graph": audit,
                "manifest": fold_manifest(train_df, val_df, test_df, edge_index, edge_w, group_col, graph_secs),
                "leakage_controls": {
                    "group_split_key": group_col,
                    "preprocessing": "train-only z-score per fold",
                    "graph_fit_scope": "train cells only",
                    "test_usage": "final evaluation only",
                    "primary_metric_note": "line-level metrics are the independent-unit result",
                },
            }
            split_summary["confound_oracles"] = {}
            for feature_col in ["dataset_source", "Cancer_type"]:
                if feature_col in train_df.columns and feature_col in test_df.columns:
                    split_summary["confound_oracles"][feature_col] = categorical_oracle_payload(
                        train_df, test_df, feature_col, classes
                    )
            print(
                f"[fold] seed={seed} fold={fold} mode={args.split_mode} task={args.task} "
                f"train={len(train_df)} val={len(val_df)} test={len(test_df)} "
                f"edges={audit['n_edges']} (+{audit['n_pos_edges']}/-{audit['n_neg_edges']})",
                flush=True,
            )

            loaders = (
                make_loader(train_df, genes, class_map, edge_index, edge_w, args.batch_size, True,
                            device=device, fast=args.fast_loader),
                make_loader(val_df, genes, class_map, edge_index, edge_w, max(args.batch_size, 128), False,
                            device=device, fast=args.fast_loader),
                make_loader(test_df, genes, class_map, edge_index, edge_w, max(args.batch_size, 128), False,
                            device=device, fast=args.fast_loader),
            )
            for model_name in models:
                seed_everything(seed * 1000 + fnum)
                print(f"[model] seed={seed} fold={fold} model={model_name}", flush=True)
                model = build_model(model_name, len(genes), len(classes), hidden=args.hidden).to(device)
                y_true, y_pred, prob, history = train_model(
                    model, model_name, loaders, len(classes), args.epochs, args.lr, args.patience, device
                )
                metrics, per_class = metric_payload(y_true, y_pred, prob, classes)
                pred_meta = test_df[["NAME", "Cell_line", group_col, "dataset_source", "Cancer_type"]].reset_index(drop=True).copy()
                pred_df = pd.DataFrame({"y_true": [classes[int(i)] for i in y_true], "y_pred": [classes[int(i)] for i in y_pred]})
                pred_df = pd.concat([pred_meta, pred_df], axis=1)
                for i, cls in enumerate(classes):
                    pred_df[f"prob_{cls}"] = prob[:, i]
                _, line_metrics, _ = line_level_payload(pred_df, classes, group_col=group_col)
                fold_dir = outdir / "folds" / f"seed_{seed}" / f"fold_{fold}" / model_name
                save_results(fold_dir, classes, y_true, y_pred, prob, metrics, per_class,
                             history, split_summary, args, metadata=test_df)

                cm = confusion_matrix(y_true, y_pred, labels=list(range(len(classes))))
                fold_rows.append(_row(seed, fold, model_name, len(history), metrics, line_metrics, cm))
                pd.DataFrame(fold_rows).to_csv(outdir / "fold_metrics.csv", index=False)
                write_json(outdir / "aggregate_metrics.json", aggregate_rows(fold_rows))
                print(f"[metrics] {model_name} cell={json.dumps(metrics)} line_auroc={line_metrics.get('auroc')}", flush=True)

            if use_xgb:
                seed_everything(seed * 1000 + fnum)
                print(f"[model] seed={seed} fold={fold} model=xgboost", flush=True)
                fold_dir = outdir / "folds" / f"seed_{seed}" / f"fold_{fold}" / "xgboost"
                fold_dir.mkdir(parents=True, exist_ok=True)
                cell_metrics, line_metrics, per_class = xgboost_baseline(
                    train_df, test_df, genes, classes, class_map, group_col, seed * 1000 + fnum, save_dir=fold_dir
                )
                write_json(fold_dir / "summary_metrics.json",
                           {"classes": classes, "metrics": cell_metrics, "line_level_metrics": line_metrics,
                            "per_class": per_class, "split_summary": split_summary})
                fold_rows.append(_row(seed, fold, "xgboost", 0, cell_metrics, line_metrics, None))
                pd.DataFrame(fold_rows).to_csv(outdir / "fold_metrics.csv", index=False)
                write_json(outdir / "aggregate_metrics.json", aggregate_rows(fold_rows))
                print(f"[metrics] xgboost cell={json.dumps(cell_metrics)} line_auroc={line_metrics.get('auroc')}", flush=True)

            if args.permute_null and HAVE_XGB:
                seed_everything(seed * 1000 + fnum + 7)
                perm_train = permuted_labels_by_line(train_df, group_col, seed * 100 + fnum)
                if perm_train["mutation_status"].nunique() >= 2:
                    pn_dir = outdir / "folds" / f"seed_{seed}" / f"fold_{fold}" / "xgb_permnull"
                    cmn, lmn, _ = xgboost_baseline(perm_train, test_df, genes, classes, class_map,
                                                   group_col, seed * 1000 + fnum + 7, save_dir=pn_dir)
                    fold_rows.append(_row(seed, fold, "xgb_permnull", 0, cmn, lmn, None))
                    pd.DataFrame(fold_rows).to_csv(outdir / "fold_metrics.csv", index=False)
                    write_json(outdir / "aggregate_metrics.json", aggregate_rows(fold_rows))
                    print(f"[metrics] xgb_permnull line_auroc={lmn.get('auroc')} (should be ~0.5)", flush=True)

    aggregate = aggregate_rows(fold_rows)
    write_json(outdir / "aggregate_metrics.json", aggregate)
    with (outdir / "fold_metrics.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fold_rows[0].keys()))
        writer.writeheader()
        writer.writerows(fold_rows)

    _write_report(outdir, dataset_summary, classes, args, aggregate)
    print(f"[done] wrote {outdir / 'BINARY_STRONG_REPORT.md'}", flush=True)


def _row(seed, fold, model, epochs_ran, metrics, line_metrics, cm):
    return {
        "seed": seed,
        "fold": fold,
        "model": model,
        "epochs_ran": epochs_ran,
        "test_accuracy": metrics.get("accuracy"),
        "test_balanced_accuracy": metrics.get("balanced_accuracy"),
        "test_f1_macro": metrics.get("f1_macro"),
        "test_f1_binary_positive": metrics.get("f1_binary_positive"),
        "test_auroc": metrics.get("auroc"),
        "test_average_precision": metrics.get("average_precision"),
        "line_accuracy": line_metrics.get("accuracy"),
        "line_balanced_accuracy": line_metrics.get("balanced_accuracy"),
        "line_f1_macro": line_metrics.get("f1_macro"),
        "line_f1_binary_positive": line_metrics.get("f1_binary_positive"),
        "line_auroc": line_metrics.get("auroc"),
        "line_average_precision": line_metrics.get("average_precision"),
        "confusion_matrix": cm.tolist() if cm is not None else None,
    }


def _write_report(outdir, dataset_summary, classes, args, aggregate):
    lines = [
        "# Binary Strong Benchmark Report",
        "",
        "## Dataset",
        f"- cells: {dataset_summary['cells']}",
        f"- groups ({dataset_summary['group_col']}): {dataset_summary['n_groups']}",
        f"- genes: {dataset_summary['genes']}",
        f"- classes: {', '.join(classes)}",
        f"- dataset sources: {', '.join(dataset_summary['dataset_sources'])}",
        "",
        "## Protocol",
        f"- task: {args.task}",
        f"- split: StratifiedGroupKFold by `{args.group_col}`",
        "- validation: group-disjoint split inside each train fold",
        "- preprocessing: train-only z-score per fold",
        f"- graph: `{args.graph_mode}` gene graph built on train cells only per fold",
        "- primary metrics: line-level; cell-level metrics are secondary",
        "- confound checks: dataset_source and Cancer_type oracles fit on train, evaluated on test",
        f"- seeds: {', '.join(map(str, args.seeds))}",
        f"- folds per seed: {args.folds}",
        f"- epochs max / patience: {args.epochs} / {args.patience}",
        "",
        "## Aggregate Metrics (ranked by line AUROC)",
        "",
        "| model | line AUROC | line AP | line bAcc | line macro F1 | cell AUROC | cell AP | folds |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in aggregate:
        lines.append(
            f"| {row['model']} | {row.get('line_auroc_mean', float('nan')):.4f} +/- {row.get('line_auroc_std', 0):.4f} "
            f"| {row.get('line_average_precision_mean', float('nan')):.4f} +/- {row.get('line_average_precision_std', 0):.4f} "
            f"| {row.get('line_balanced_accuracy_mean', float('nan')):.4f} +/- {row.get('line_balanced_accuracy_std', 0):.4f} "
            f"| {row.get('line_f1_macro_mean', float('nan')):.4f} +/- {row.get('line_f1_macro_std', 0):.4f} "
            f"| {row.get('test_auroc_mean', float('nan')):.4f} +/- {row.get('test_auroc_std', 0):.4f} "
            f"| {row.get('test_average_precision_mean', float('nan')):.4f} +/- {row.get('test_average_precision_std', 0):.4f} "
            f"| {row['n_folds']} |"
        )
    lines += ["", "## Files",
              "- `config.json`, `dataset_summary.json`, `fold_metrics.csv`, `aggregate_metrics.json`",
              "- `folds/seed_*/fold_*/*/summary_metrics.json` (per-fold, per-model)"]
    (outdir / "BINARY_STRONG_REPORT.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()

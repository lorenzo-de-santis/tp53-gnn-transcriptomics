#!/usr/bin/env python3
"""Explainability for the consolidated binary multi-dataset TP53 model.

Honest, leakage-safe: a grouped train/test split (held-out cell lines), train-only
z-score, train-only gene graph. Then:
  * XGBoost gain importance (+ SHAP TreeExplainer if `shap` is installed) on test cells,
  * GNN integrated-gradients attribution toward the Mutant class,
  * p53-axis Fisher enrichment of each top-gene list,
  * restriction-map stats for SignedSheafGNN.

If results/hpo_binary/best_params.json exists, the GNN uses those tuned hyperparameters.

Usage:
  python scripts/explain_binary_strong.py --model signed_sheaf --topk 30
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import xgboost as xgb
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from real_multidataset import gene_columns, task_frame, write_json  # noqa: E402
from run_real_multidataset_benchmark import (  # noqa: E402
    META_COLS, FixedGraphExpressionDataset, build_graph, build_model, train_model,
)
from seeding import seed_everything  # noqa: E402
import explain as ex  # noqa: E402
import run_binary_strong as rbs  # noqa: E402


def grouped_train_val_test(task_df, group_col, seed):
    """Grouped train/validation/test split; validation is not the test set."""
    groups = task_df[group_col].to_numpy()
    labels = task_df["mutation_status"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(iter(skf.split(np.arange(len(task_df)), labels, groups)))
    pool = task_df.iloc[train_val_idx].copy()
    pool_groups = pool[group_col].to_numpy()
    pool_labels = pool["mutation_status"].to_numpy()
    inner = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed + 1)
    train_rel, val_rel = next(iter(inner.split(np.arange(len(pool)), pool_labels, pool_groups)))
    return pool.iloc[train_rel].copy(), pool.iloc[val_rel].copy(), task_df.iloc[test_idx].copy()


def shap_top_genes(clf, X_test, genes, k):
    try:
        import shap
    except Exception as e:
        print(f"[explain] shap unavailable ({e}); using XGB gain importance only", flush=True)
        return None
    expl = shap.TreeExplainer(clf)
    sv = expl.shap_values(X_test)
    if isinstance(sv, list):
        sv = sv[-1]
    mean_abs = np.abs(sv).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:k]
    return [(genes[i], float(mean_abs[i])) for i in order]


def confound_gene_importance(train_df, genes, feature_col, k, seed):
    """Top genes that predict a CONFOUND (Cancer_type / dataset_source), not TP53.

    If the TP53-predictive genes overlap heavily with these, the model is likely
    reading lineage/dataset identity rather than mutation biology.
    """
    cats = sorted(train_df[feature_col].astype(str).unique())
    le = {v: i for i, v in enumerate(cats)}
    y = train_df[feature_col].astype(str).map(le).to_numpy()
    X = train_df[genes].to_numpy(dtype=np.float32)
    params = dict(n_estimators=200, max_depth=5, learning_rate=0.1, tree_method="hist", random_state=seed)
    if len(cats) == 2:
        clf = xgb.XGBClassifier(objective="binary:logistic", eval_metric="logloss", **params)
    else:
        clf = xgb.XGBClassifier(objective="multi:softprob", num_class=len(cats), eval_metric="mlogloss", **params)
    clf.fit(X, y)
    return ex.xgb_feature_importance(clf, genes, k=k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/processed/real_multidataset_target.tsv.gz")
    ap.add_argument("--group-col", default="canonical_cell_line")
    ap.add_argument("--model", default="signed_sheaf")
    ap.add_argument("--outdir", default="results/explain_binary")
    ap.add_argument("--topk", type=int, default=30)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--hidden", type=int, default=128)
    ap.add_argument("--graph-mode", default="spearman_signed")
    ap.add_argument("--corr-threshold", type=float, default=0.15)
    ap.add_argument("--graph-max-cells", type=int, default=40000)
    ap.add_argument("--max-cells-per-line", type=int, default=200)
    ap.add_argument("--ig-cells", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--ignore-hpo", action="store_true",
                    help="explain exactly --model with default hyperparameters, ignoring "
                         "results/hpo_binary/best_params.json (use to explain the headline "
                         "model, e.g. signed_sheaf, rather than the HPO winner)")
    args = ap.parse_args()
    if args.smoke:
        args.epochs = min(args.epochs, 4)
        args.patience = min(args.patience, 2)
        args.max_cells_per_line = min(args.max_cells_per_line or 20, 20)
        args.graph_max_cells = min(args.graph_max_cells, 500)
        args.ig_cells = min(args.ig_cells, 200)
        args.topk = min(args.topk, 15)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    seed_everything(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # Optional tuned hyperparameters from honest HPO.
    hpo = REPO / "results" / "hpo_binary" / "best_params.json"
    if hpo.exists() and not args.ignore_hpo:
        bp = json.loads(hpo.read_text()).get("best_params", {})
        args.model = bp.get("model", args.model)
        args.hidden = bp.get("hidden", args.hidden)
        args.graph_mode = bp.get("graph_mode", args.graph_mode)
        args.corr_threshold = bp.get("corr_threshold", args.corr_threshold)
        print(f"[explain] using HPO best params: model={args.model} hidden={args.hidden} "
              f"graph_mode={args.graph_mode}", flush=True)

    df = pd.read_csv(args.data, sep="\t", compression="infer", low_memory=False)
    genes = gene_columns(df, META_COLS)
    task_df, _ = task_frame(df, task="binary", min_lines_per_class=3)
    if args.max_cells_per_line:
        task_df = (task_df.groupby(args.group_col, group_keys=False)
                   .apply(lambda x: x.sample(min(len(x), args.max_cells_per_line), random_state=args.seed))
                   .reset_index(drop=True))
    classes = sorted(task_df["mutation_status"].unique())
    class_map = {c: i for i, c in enumerate(classes)}
    pos = class_map.get("Mutant", 1)

    train_df, val_df, test_df = grouped_train_val_test(task_df, args.group_col, args.seed)
    rbs.assert_group_disjoint(train_df, val_df, test_df, args.group_col)
    train_df, val_df, test_df = rbs.standardize_train_only(train_df, val_df, test_df, genes)
    ei, ew, graph_info = build_graph(train_df, genes, graph_mode=args.graph_mode,
                                     threshold=args.corr_threshold, max_cells=args.graph_max_cells, seed=args.seed)
    print(f"[explain] train={len(train_df)} val={len(val_df)} test={len(test_df)} genes={len(genes)} "
          f"edges={graph_info['n_edges']}", flush=True)

    payload = {"model": args.model, "classes": classes, "graph": graph_info,
               "n_train_cells": int(len(train_df)), "n_val_cells": int(len(val_df)),
               "n_test_cells": int(len(test_df)),
               "protocol": "grouped train/validation/test; graph and scaler fit on train only"}

    # ---- XGBoost importance + optional SHAP ----
    Xtr = train_df[genes].to_numpy(dtype=np.float32)
    Xte = test_df[genes].to_numpy(dtype=np.float32)
    ytr01 = (train_df["mutation_status"].map(class_map).to_numpy() == pos).astype(int)
    n_pos = max(int(ytr01.sum()), 1)
    n_neg = max(int((ytr01 == 0).sum()), 1)
    clf = xgb.XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.05, subsample=0.9,
                            colsample_bytree=0.9, eval_metric="logloss", tree_method="hist",
                            scale_pos_weight=n_neg / n_pos, random_state=args.seed)
    clf.fit(Xtr, ytr01)
    xgb_gain = ex.xgb_feature_importance(clf, genes, k=args.topk)
    payload["xgb_gain_top_genes"] = xgb_gain
    payload["xgb_gain_enrichment"] = ex.pathway_enrichment([g for g, _ in xgb_gain], genes)
    shap_top = shap_top_genes(clf, Xte[: args.ig_cells], genes, args.topk)
    if shap_top:
        payload["shap_top_genes"] = shap_top
        payload["shap_enrichment"] = ex.pathway_enrichment([g for g, _ in shap_top], genes)
        ex.plot_gene_attribution(shap_top, title="Top genes by mean|SHAP| (XGB, Mutant)",
                                 out_path=str(outdir / "shap_top_genes.png"))

    # ---- GNN integrated gradients ----
    # Fast on-device batcher for training; a Data-object dataset only for IG.
    loaders = (
        rbs.make_loader(train_df, genes, class_map, ei, ew, 256, True, device=device),
        rbs.make_loader(val_df, genes, class_map, ei, ew, 256, False, device=device),
        rbs.make_loader(test_df, genes, class_map, ei, ew, 256, False, device=device),
    )
    g_va = FixedGraphExpressionDataset(Xte, test_df["mutation_status"].map(class_map).to_numpy(), ei, ew)
    model = build_model(args.model, len(genes), len(classes), hidden=args.hidden).to(device)
    train_model(model, args.model, loaders, len(classes), args.epochs, 1e-3, args.patience, device)

    ig_graphs = [g_va[i] for i in range(min(len(g_va), args.ig_cells))]
    attr = ex.integrated_gradients(model, ig_graphs, target_class=pos, steps=32, device=device)
    ig_top = ex.top_genes(attr, genes, k=args.topk, by="abs")
    payload["gnn_ig_top_genes"] = ig_top
    payload["gnn_ig_enrichment"] = ex.pathway_enrichment([g for g, _ in ig_top], genes)
    ex.plot_gene_attribution(ig_top, title=f"Top genes by IG ({args.model}, Mutant)",
                             out_path=str(outdir / "gnn_ig_top_genes.png"))
    rms = ex.restriction_map_stats(model)
    if rms:
        payload["restriction_map_stats"] = rms

    # Confound check: do the TP53-predictive genes overlap with genes that predict
    # tissue/dataset? High overlap => signal may be lineage/dataset, not TP53 biology.
    tp53_genes = {g for g, _ in xgb_gain} | {g for g, _ in ig_top}
    payload["confound_gene_importance"] = {}
    payload["confound_overlap"] = {}
    for feat in ["Cancer_type", "dataset_source"]:
        if feat in train_df.columns and train_df[feat].astype(str).nunique() > 1:
            conf_top = confound_gene_importance(train_df, genes, feat, args.topk, args.seed)
            conf_set = {g for g, _ in conf_top}
            payload["confound_gene_importance"][feat] = conf_top
            ov = sorted(tp53_genes & conf_set)
            payload["confound_overlap"][feat] = {
                "n_overlap": len(ov), "topk": args.topk, "overlap_genes": ov,
                "overlap_frac": round(len(ov) / max(len(tp53_genes), 1), 3),
            }
            print(f"[explain] confound={feat}: {len(ov)}/{args.topk} TP53-top genes also predict {feat} "
                  f"(overlap_frac={payload['confound_overlap'][feat]['overlap_frac']})", flush=True)

    write_json(outdir / "explainability.json", payload)
    print(f"[explain] xgb_gain p53-enrichment p={payload['xgb_gain_enrichment']['p_value']:.3g} "
          f"fold={payload['xgb_gain_enrichment']['fold_enrichment']:.2f}", flush=True)
    print(f"[explain] gnn_ig  p53-enrichment p={payload['gnn_ig_enrichment']['p_value']:.3g} "
          f"fold={payload['gnn_ig_enrichment']['fold_enrichment']:.2f}", flush=True)
    print(f"[explain] wrote {outdir}", flush=True)


if __name__ == "__main__":
    main()

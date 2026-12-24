#!/usr/bin/env python3
"""Honest hyperparameter search for the binary multi-dataset TP53 task.

Protocol (no test leakage):
  1. Hold out a TEST set of canonical cell lines ONCE (grouped, stratified).
  2. Optuna maximizes the mean **validation line-level AUROC** over K grouped
     train/val splits drawn ONLY from the non-test lines. The held-out test set is
     never touched inside the objective.
  3. Retrain the best config on (pool = train+val) and evaluate on the held-out
     test ONCE; write study, best params, and final test metrics.

Search space is read from a JSON config (configs/hpo_binary_search_space.json).
This is the honest-optimization counterpart to scripts/run_binary_strong.py and
reuses its leakage-safe machinery (train-only scaler, train-only graph, grouped CV).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

import optuna  # noqa: E402
from real_multidataset import gene_columns, task_frame, write_json  # noqa: E402
from run_real_multidataset_benchmark import (  # noqa: E402
    META_COLS, build_graph, build_model, line_level_payload, metric_payload, train_model,
)
from seeding import seed_everything  # noqa: E402
import run_binary_strong as rbs  # noqa: E402


def suggest(trial, space):
    out = {}
    for name, cfg in space.items():
        if name.startswith("_"):
            continue
        t = cfg["type"]
        if t == "categorical":
            out[name] = trial.suggest_categorical(name, cfg["choices"])
        elif t == "float":
            out[name] = trial.suggest_float(name, cfg["low"], cfg["high"], log=cfg.get("log", False))
        elif t == "int":
            out[name] = trial.suggest_int(name, cfg["low"], cfg["high"], log=cfg.get("log", False))
        else:
            raise ValueError(f"bad param type {t}")
    return out


def outer_test_split(task_df, group_col, seed, n_splits=5):
    """Carve a single held-out grouped TEST set; return (pool_df, test_df)."""
    groups = task_df[group_col].to_numpy()
    labels = task_df["mutation_status"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    pool_idx, test_idx = next(iter(skf.split(np.arange(len(task_df)), labels, groups)))
    return task_df.iloc[pool_idx].copy(), task_df.iloc[test_idx].copy()


def final_train_val_split(pool_df, group_col, seed, n_splits=5):
    """Split the non-test pool into grouped train/validation for final early stop."""
    groups = pool_df[group_col].to_numpy()
    labels = pool_df["mutation_status"].to_numpy()
    skf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_idx, val_idx = next(iter(skf.split(np.arange(len(pool_df)), labels, groups)))
    return pool_df.iloc[train_idx].copy(), pool_df.iloc[val_idx].copy()


def val_line_auroc(model_name, params, tr, va, genes, classes, class_map, group_col, args, device, seed):
    """Train on tr, score validation line-level AUROC (binary positive=Mutant)."""
    tr, va, _ = rbs.standardize_train_only(tr, va, va, genes)
    ei, ew, _ = build_graph(tr, genes, graph_mode=params["graph_mode"],
                            threshold=params["corr_threshold"], max_cells=args.graph_max_cells, seed=seed)
    loaders = (
        rbs.make_loader(tr, genes, class_map, ei, ew, params["batch_size"], True, device=device),
        rbs.make_loader(va, genes, class_map, ei, ew, max(params["batch_size"], 128), False, device=device),
        rbs.make_loader(va, genes, class_map, ei, ew, max(params["batch_size"], 128), False, device=device),
    )
    model = build_model(model_name, len(genes), len(classes), hidden=params["hidden"]).to(device)
    y_true, y_pred, prob, _ = train_model(model, model_name, loaders, len(classes),
                                          args.epochs, params["lr"], args.patience, device)
    pred = va[["NAME", "Cell_line", group_col, "dataset_source", "Cancer_type"]].reset_index(drop=True).copy()
    pred["y_true"] = [classes[int(i)] for i in y_true]
    pred["y_pred"] = [classes[int(i)] for i in y_pred]
    for i, c in enumerate(classes):
        pred[f"prob_{c}"] = prob[:, i]
    _, line_metrics, _ = line_level_payload(pred, classes, group_col=group_col)
    auroc = line_metrics.get("auroc")
    return float(auroc) if auroc is not None else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", "--data-path", dest="data", default="data/processed/real_multidataset_target.tsv.gz")
    ap.add_argument("--group-col", default="canonical_cell_line")
    ap.add_argument("--search-space", default="configs/hpo_binary_search_space.json")
    ap.add_argument("--outdir", default="results/hpo_binary")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--inner-folds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--graph-max-cells", type=int, default=40000)
    ap.add_argument("--max-cells-per-line", type=int, default=200)
    ap.add_argument("--min-lines-per-class", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.trials = min(args.trials, 3)
        args.inner_folds = min(args.inner_folds, 2)
        args.epochs = min(args.epochs, 4)
        args.patience = min(args.patience, 2)
        args.max_cells_per_line = args.max_cells_per_line or 20
        args.max_cells_per_line = min(args.max_cells_per_line, 20)
        args.graph_max_cells = min(args.graph_max_cells, 500)

    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"
    seed_everything(args.seed)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    space = json.loads(Path(args.search_space).read_text())
    print(f"[hpo] device={device} trials={args.trials} inner_folds={args.inner_folds} outdir={outdir}", flush=True)

    df = pd.read_csv(args.data, sep="\t", compression="infer", low_memory=False)
    genes = gene_columns(df, META_COLS)
    task_df, task_audit = task_frame(df, task="binary", min_lines_per_class=args.min_lines_per_class)
    if args.max_cells_per_line:
        task_df = (task_df.groupby(args.group_col, group_keys=False)
                   .apply(lambda x: x.sample(min(len(x), args.max_cells_per_line), random_state=args.seed))
                   .reset_index(drop=True))
    classes = sorted(task_df["mutation_status"].unique())
    class_map = {c: i for i, c in enumerate(classes)}

    pool_df, test_df = outer_test_split(task_df, args.group_col, args.seed)
    print(f"[hpo] pool lines={pool_df[args.group_col].nunique()} test lines={test_df[args.group_col].nunique()}", flush=True)

    def objective(trial):
        params = suggest(trial, space)
        model_name = params["model"]
        scores = []
        for fold, tr, va, _te in rbs.grouped_cv(pool_df, args.inner_folds, args.seed, args.group_col):
            rbs.assert_group_disjoint(tr, va, _te, args.group_col)
            seed_everything(args.seed * 100 + fold)
            scores.append(val_line_auroc(model_name, params, tr, va, genes, classes, class_map,
                                         args.group_col, args, device, seed=args.seed + fold))
        score = float(np.mean(scores))
        trial.set_user_attr("fold_scores", scores)
        print(f"[trial {trial.number}] {model_name} val_line_auroc={score:.4f} params={params}", flush=True)
        return score

    study = optuna.create_study(direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=args.seed))
    study.optimize(objective, n_trials=args.trials, show_progress_bar=False)

    best = study.best_params
    print(f"[hpo] BEST val_line_auroc={study.best_value:.4f} params={best}", flush=True)

    # Final: train on non-test lines, early-stop on non-test validation lines, then
    # evaluate the held-out test ONCE. Do not pass test as the validation loader.
    final_train, final_val = final_train_val_split(pool_df, args.group_col, args.seed + 999)
    rbs.assert_group_disjoint(final_train, final_val, test_df, args.group_col)
    train_std, val_std, test_std = rbs.standardize_train_only(final_train, final_val, test_df, genes)
    ei, ew, graph_info = build_graph(train_std, genes, graph_mode=best["graph_mode"],
                                     threshold=best["corr_threshold"], max_cells=args.graph_max_cells, seed=args.seed)
    loaders = (
        rbs.make_loader(train_std, genes, class_map, ei, ew, best["batch_size"], True, device=device),
        rbs.make_loader(val_std, genes, class_map, ei, ew, max(best["batch_size"], 128), False, device=device),
        rbs.make_loader(test_std, genes, class_map, ei, ew, max(best["batch_size"], 128), False, device=device),
    )
    model = build_model(best["model"], len(genes), len(classes), hidden=best["hidden"]).to(device)
    y_true, y_pred, prob, history = train_model(model, best["model"], loaders, len(classes),
                                                args.epochs, best["lr"], args.patience, device)
    cell_metrics, per_class = metric_payload(y_true, y_pred, prob, classes)
    pred = test_std[["NAME", "Cell_line", args.group_col, "dataset_source", "Cancer_type"]].reset_index(drop=True).copy()
    pred["y_true"] = [classes[int(i)] for i in y_true]
    pred["y_pred"] = [classes[int(i)] for i in y_pred]
    for i, c in enumerate(classes):
        pred[f"prob_{c}"] = prob[:, i]
    _, line_metrics, _ = line_level_payload(pred, classes, group_col=args.group_col)

    write_json(outdir / "best_params.json", {"best_value_val_line_auroc": study.best_value, "best_params": best})
    write_json(outdir / "final_test_metrics.json", {
        "best_params": best, "classes": classes, "graph": graph_info,
        "test_cell_level": cell_metrics, "test_line_level": line_metrics,
        "final_split": {
            "train_lines": int(final_train[args.group_col].nunique()),
            "val_lines": int(final_val[args.group_col].nunique()),
            "test_lines": int(test_df[args.group_col].nunique()),
        },
        "task_audit": task_audit,
        "protocol": "test lines held out before HPO; objective and final early-stopping use validation lines only",
    })
    study.trials_dataframe().to_csv(outdir / "optuna_trials.csv", index=False)
    pred.to_csv(outdir / "final_test_predictions.csv", index=False)
    print(f"[hpo] FINAL test line_auroc={line_metrics.get('auroc')} cell_auroc={cell_metrics.get('auroc')}", flush=True)
    print(f"[hpo] wrote {outdir}", flush=True)


if __name__ == "__main__":
    main()

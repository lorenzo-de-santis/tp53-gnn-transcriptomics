#!/usr/bin/env python3
"""Leakage-safe out-of-fold (OOF) stacked ensemble over a binary-strong run.

Each base model already produced grouped-CV OOF predictions (one P(Mutant) per
cell line, from the fold where that line was the held-out test). We stack those
per-line OOF scores through a logistic meta-learner that is ITSELF cross-validated
over cell lines (StratifiedKFold on the 206 lines), so the meta-learner never sees
a line's label when predicting it — no double-dipping on the grouped split.

Reports the stacked line-level AUROC + bootstrap CI (over lines) and compares to the
best single base model. Idea ported from sheaf-tp53-benchmark-optimization/ensemble.py.

Usage:
  python scripts/stack_ensemble.py --indir results/binary_multidataset
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

EXCLUDE = {"xgb_permnull"}  # null / oracles are not base learners


def load_oof(indir: Path, model: str) -> pd.DataFrame | None:
    files = list(indir.glob(f"folds/**/{model}/line_level_predictions.csv"))
    if not files:
        return None
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    if "prob_Mutant" not in df.columns:
        return None
    g = df.groupby("canonical_cell_line").agg(
        y=("y_true", "first"), p=("prob_Mutant", "mean"))
    return g


def discover_models(indir: Path) -> list[str]:
    models = set()
    for f in indir.glob("folds/**/line_level_predictions.csv"):
        models.add(f.parent.name)
    return sorted(m for m in models if m not in EXCLUDE and not m.startswith("oracle"))


def auc(y, s):
    yb = (np.asarray(y).astype(str) == "Mutant").astype(int)
    if yb.min() == yb.max():
        return float("nan")
    return float(roc_auc_score(yb, np.asarray(s, dtype=float)))


def boot_ci(y, s, n=2000, seed=0):
    yb = (np.asarray(y).astype(str) == "Mutant").astype(int)
    s = np.asarray(s, dtype=float)
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        idx = rng.integers(0, len(yb), len(yb))
        if yb[idx].min() != yb[idx].max():
            out.append(roc_auc_score(yb[idx], s[idx]))
    return (float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))) if out else (float("nan"),) * 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--indir", required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--folds", type=int, default=5)
    args = ap.parse_args()
    indir = Path(args.indir)

    models = discover_models(indir)
    oof = {m: load_oof(indir, m) for m in models}
    oof = {m: d for m, d in oof.items() if d is not None}
    if len(oof) < 2:
        raise SystemExit(f"need >=2 base models with per-line OOF; found {list(oof)}")

    # align on the common set of lines
    lines = sorted(set.intersection(*[set(d.index) for d in oof.values()]))
    y = oof[models[0] if models[0] in oof else list(oof)[0]].loc[lines, "y"].to_numpy()
    base_models = list(oof)
    X = np.column_stack([oof[m].loc[lines, "p"].to_numpy() for m in base_models])
    yb = (np.asarray(y).astype(str) == "Mutant").astype(int)

    # per-base AUROC
    base_auc = {m: auc(y, X[:, j]) for j, m in enumerate(base_models)}
    best_single = max(base_auc, key=base_auc.get)

    # CV-stacked meta-learner over LINES (no leakage: predict each line from a meta-LR
    # trained on the other lines' base OOF scores)
    skf = StratifiedKFold(n_splits=args.folds, shuffle=True, random_state=args.seed)
    stacked = np.zeros(len(lines))
    for tr, te in skf.split(X, yb):
        lr = LogisticRegression(max_iter=1000, C=1.0)
        lr.fit(X[tr], yb[tr])
        stacked[te] = lr.predict_proba(X[te])[:, 1]
    stack_auc = auc(y, stacked)
    stack_ci = boot_ci(y, stacked)
    best_ci = boot_ci(y, X[:, base_models.index(best_single)])

    # meta-learner weights (refit on all lines, for interpretability only)
    coef = LogisticRegression(max_iter=1000, C=1.0).fit(X, yb).coef_.ravel()
    weights = dict(sorted(zip(base_models, coef.round(3).tolist()), key=lambda kv: -abs(kv[1])))

    payload = {
        "n_lines": len(lines),
        "base_models": base_models,
        "base_line_auroc": {k: round(v, 4) for k, v in sorted(base_auc.items(), key=lambda kv: -kv[1])},
        "best_single_model": best_single,
        "best_single_auroc": round(base_auc[best_single], 4),
        "best_single_ci": [round(c, 4) for c in best_ci],
        "stacked_auroc": round(stack_auc, 4),
        "stacked_ci": [round(c, 4) for c in stack_ci],
        "delta_vs_best_single": round(stack_auc - base_auc[best_single], 4),
        "meta_learner_weights": weights,
        "note": "Stacked = CV logistic meta-learner over cell lines on base OOF P(Mutant). "
                "Overlapping CIs mean the stack is NOT significantly better than the best single model.",
    }
    out = indir / "ensemble_summary.json"
    out.write_text(json.dumps(payload, indent=2))
    print(f"[ensemble] {len(base_models)} base models, {len(lines)} lines")
    print(f"[ensemble] best single = {best_single}: {base_auc[best_single]:.3f} {best_ci}")
    print(f"[ensemble] STACKED      : {stack_auc:.3f} {stack_ci}  (delta {payload['delta_vs_best_single']:+.3f})")
    print(f"[ensemble] top weights  : {list(weights.items())[:4]}")
    print(f"[ensemble] wrote {out}")


if __name__ == "__main__":
    main()

"""Proves the leave-cell-lines-out splitter has ZERO cell-line leakage.

Runs on synthetic data (no real dataset needed). This is the regression test
for the project's central bug: a cell line must never appear in two splits, and
since the label is constant per line, any leak would let a model cheat.

Run:  python tests/test_splits.py   (prints PASS/FAIL, exits non-zero on failure)
"""
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
from splits import (  # noqa: E402
    GROUP_COL,
    LABEL_COL,
    feature_label_columns,
    grouped_cv_folds,
    grouped_train_val_test,
    summarize_split,
)


def make_synthetic(n_lines=40, n_genes=20, classes=("missense", "truncating", "splice"),
                   seed=0):
    """Imbalanced synthetic scRNA-seq-like frame: label is constant per line."""
    rng = np.random.default_rng(seed)
    rows, cells_meta = [], []
    # imbalanced class assignment over lines (mimics Missense dominance)
    probs = np.array([0.6, 0.3, 0.1])
    for li in range(n_lines):
        cls = rng.choice(classes, p=probs)
        line = f"CL_{li:03d}"
        n_cells = int(rng.integers(30, 200))
        # per-line expression offset so cells of a line cluster (the confound)
        offset = rng.normal(0, 3, size=n_genes)
        x = rng.normal(offset, 1.0, size=(n_cells, n_genes))
        for r in x:
            rows.append(r)
            cells_meta.append((line, cls))
    X = np.vstack(rows)
    df = pd.DataFrame(X, columns=[f"g{j}" for j in range(n_genes)])
    df[GROUP_COL] = [m[0] for m in cells_meta]
    df[LABEL_COL] = [m[1] for m in cells_meta]
    return df


def _lines_of(df):
    return set(df[GROUP_COL].unique())


def check_label_constant_per_line(df):
    g = df.groupby(GROUP_COL)[LABEL_COL].nunique()
    assert (g == 1).all(), "synthetic data invalid: a line has >1 label"


def test_three_way_disjoint():
    df = make_synthetic()
    check_label_constant_per_line(df)
    for seed in (1, 7, 42, 123):
        tr, va, te = grouped_train_val_test(df, seed=seed)
        s_tr, s_va, s_te = _lines_of(tr), _lines_of(va), _lines_of(te)
        assert not (s_tr & s_va), f"train/val leak (seed {seed})"
        assert not (s_tr & s_te), f"train/test leak (seed {seed})"
        assert not (s_va & s_te), f"val/test leak (seed {seed})"
        assert s_tr and s_va and s_te, f"empty split (seed {seed})"
        # every cell accounted for exactly once
        assert len(tr) + len(va) + len(te) == len(df)
    print("  [ok] 3-way grouped split: train/val/test cell-lines disjoint, 4 seeds")


def test_cv_folds_disjoint_and_cover():
    df = make_synthetic()
    all_lines = _lines_of(df)
    test_union = set()
    n_folds = 0
    for fold, tr, va, te in grouped_cv_folds(df, n_splits=5, seed=42):
        n_folds += 1
        s_tr, s_va, s_te = _lines_of(tr), _lines_of(va), _lines_of(te)
        assert not (s_tr & s_va), f"fold {fold}: train/val leak"
        assert not (s_tr & s_te), f"fold {fold}: train/test leak"
        assert not (s_va & s_te), f"fold {fold}: val/test leak"
        test_union |= s_te
    assert n_folds == 5
    # outer test folds must partition all cell lines (each line tested once)
    assert test_union == all_lines, "CV test folds do not cover all cell lines"
    print("  [ok] 5-fold grouped CV: per-fold disjoint + test folds cover all lines")


def test_feature_label_columns_drops_group():
    df = make_synthetic(n_genes=5)
    fl = feature_label_columns(df)
    assert GROUP_COL not in fl.columns, "Cell_line must be dropped from features"
    assert fl.columns[-1] == LABEL_COL, "label must stay last"
    assert list(fl.columns[:-1]) == [f"g{j}" for j in range(5)]
    print("  [ok] feature_label_columns: drops Cell_line, keeps label last")


def test_summarize_split_reports_line_counts():
    df = make_synthetic()
    summ = summarize_split("full", df)
    assert summ["n_lines"] == df[GROUP_COL].nunique()
    assert sum(summ["lines_per_class"].values()) == df[GROUP_COL].nunique()
    print(f"  [ok] summarize_split: {summ['n_lines']} lines, "
          f"per-class lines {summ['lines_per_class']}")


if __name__ == "__main__":
    tests = [
        test_three_way_disjoint,
        test_cv_folds_disjoint_and_cover,
        test_feature_label_columns_drops_group,
        test_summarize_split_reports_line_counts,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except AssertionError as e:
            failed += 1
            print(f"  [FAIL] {t.__name__}: {e}")
        except Exception as e:  # pragma: no cover
            failed += 1
            print(f"  [ERROR] {t.__name__}: {type(e).__name__}: {e}")
    if failed:
        print(f"\nFAILED ({failed}/{len(tests)})")
        sys.exit(1)
    print(f"\nPASS ({len(tests)}/{len(tests)}) - leave-cell-lines-out splitter is leakage-free")

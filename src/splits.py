"""Leave-cell-lines-out grouped splitting keyed on Cell_line.

The repo's central flaw is a random PER-CELL split while the TP53 label is a
constant PER-CELL-LINE property, so cells of the same line leak across train/test
and every model re-identifies the line instead of reading the mutation. These
utilities make that impossible: no Cell_line ever appears in two splits, and a
hard assertion verifies it.

DataFrame contract (post-preprocessing patch): columns = [genes..., "Cell_line",
"mutation_status"], i.e. the label is the LAST column and the grouping key is the
second-to-last. Use ``feature_label_columns`` to drop Cell_line before building
features/graphs (it must never become a node or a feature).
"""
from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold

GROUP_COL = "Cell_line"
LABEL_COL = "mutation_status"


def feature_label_columns(df, group_col: str = GROUP_COL, label_col: str = LABEL_COL):
    """Return df reordered as [features..., label], with the group key dropped.

    Keeps the label LAST so downstream code that uses ``obs[:-1]`` for features
    (graph_constructor.create_PyG_graph_from_df_cluster) stays correct.
    """
    feat_cols = [c for c in df.columns if c not in (group_col, label_col)]
    return df[feat_cols + [label_col]].copy()


def _assert_disjoint(groups, *idx_sets) -> None:
    seen = [set(np.unique(groups[np.asarray(i)])) for i in idx_sets]
    for a in range(len(seen)):
        for b in range(a + 1, len(seen)):
            inter = seen[a] & seen[b]
            assert not inter, (
                f"Cell-line leakage between splits {a} and {b}: "
                f"{sorted(map(str, inter))[:5]} (+{max(0, len(inter) - 5)} more)"
            )


def grouped_train_val_test(
    df,
    group_col: str = GROUP_COL,
    label_col: str = LABEL_COL,
    test_size: float = 0.2,
    val_size: float = 0.2,
    seed: int = 42,
):
    """3-way leave-cell-lines-out split. No Cell_line appears in two splits.

    Returns (train_df, val_df, test_df). ``val_size`` is a fraction of the FULL
    dataset (carved from the train+val remainder after the test holdout).
    """
    if group_col not in df.columns:
        raise KeyError(
            f"'{group_col}' not in columns. Re-run preprocessing so the grouping "
            f"key is persisted before splitting."
        )
    groups = df[group_col].to_numpy()
    pos = np.arange(len(df))

    gss1 = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    trainval_pos, test_pos = next(gss1.split(pos, groups=groups))

    rel_val = val_size / (1.0 - test_size)
    gss2 = GroupShuffleSplit(n_splits=1, test_size=rel_val, random_state=seed)
    tr_rel, va_rel = next(gss2.split(trainval_pos, groups=groups[trainval_pos]))
    train_pos, val_pos = trainval_pos[tr_rel], trainval_pos[va_rel]

    _assert_disjoint(groups, train_pos, val_pos, test_pos)
    return df.iloc[train_pos].copy(), df.iloc[val_pos].copy(), df.iloc[test_pos].copy()


def grouped_cv_folds(
    df,
    n_splits: int = 5,
    seed: int = 42,
    group_col: str = GROUP_COL,
    label_col: str = LABEL_COL,
):
    """Yield (fold, train_df, val_df, test_df) for nested leave-cell-lines-out CV.

    Outer test fold = StratifiedGroupKFold (stratifies the per-line class mix
    while keeping lines intact); inner val = a grouped holdout carved from the
    remaining lines. Test is touched once per fold; HPO/early-stopping use val.
    """
    if group_col not in df.columns:
        raise KeyError(f"'{group_col}' not in columns.")
    groups = df[group_col].to_numpy()
    y = df[label_col].to_numpy()
    pos = np.arange(len(df))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for fold, (trainval_pos, test_pos) in enumerate(sgkf.split(pos, y, groups)):
        gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed + fold)
        tr_rel, va_rel = next(gss.split(trainval_pos, groups=groups[trainval_pos]))
        train_pos, val_pos = trainval_pos[tr_rel], trainval_pos[va_rel]
        _assert_disjoint(groups, train_pos, val_pos, test_pos)
        yield (
            fold,
            df.iloc[train_pos].copy(),
            df.iloc[val_pos].copy(),
            df.iloc[test_pos].copy(),
        )


def summarize_split(name, df, group_col: str = GROUP_COL, label_col: str = LABEL_COL):
    """Return a dict describing a split: #cells, #lines, and per-class line counts.

    Per-class *cell-line* count is the honesty metric: a class backed by <2 test
    lines is not estimable under grouping and its F1 must be flagged, not trusted.
    """
    n_cells = len(df)
    n_lines = df[group_col].nunique()
    lines_per_class = (
        df.groupby(label_col)[group_col].nunique().sort_values(ascending=False).to_dict()
    )
    return {
        "split": name,
        "n_cells": int(n_cells),
        "n_lines": int(n_lines),
        "lines_per_class": {str(k): int(v) for k, v in lines_per_class.items()},
    }

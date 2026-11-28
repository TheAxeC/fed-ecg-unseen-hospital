"""AUROC and AUPRC of one class from labels and scores."""
import numpy as np


def auroc(y, s):
    """Mann-Whitney AUROC; None when y has one class only."""
    y = np.asarray(y, bool)
    n_pos, n_neg = y.sum(), (~y).sum()
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty(len(s))
    ranks[order] = np.arange(1, len(s) + 1)
    # average ranks over ties
    s_sorted = np.asarray(s)[order]
    _, start, counts = np.unique(s_sorted, return_index=True, return_counts=True)
    for st, c in zip(start, counts):
        if c > 1:
            ranks[order[st:st + c]] = st + (c + 1) / 2
    return float((ranks[y].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def auprc(y, s):
    """Average precision; None when y has no positive."""
    y = np.asarray(y, bool)
    if y.sum() == 0:
        return None
    order = np.argsort(-np.asarray(s), kind="mergesort")
    hits = y[order]
    precision = np.cumsum(hits) / np.arange(1, len(hits) + 1)
    return float(precision[hits].mean())

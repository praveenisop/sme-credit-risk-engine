"""Evaluation plots for the baseline (matplotlib, non-interactive backend)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

COLOURS = {
    "development": "#7a7a7a",
    "validation": "#1f77b4",
    "test": "#d62728",
    "stress": "#2ca02c",
}


def plot_reliability(tables: dict[str, pd.DataFrame], path: Path) -> None:
    """Mean predicted probability vs observed default rate, quantile bins.

    Error bars are Wilson 95% intervals on the observed rate.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
    for w, rel in tables.items():
        if rel.empty:
            continue
        yerr = np.vstack(
            [
                rel["observed_rate"] - rel["observed_lo"],
                rel["observed_hi"] - rel["observed_rate"],
            ]
        )
        ax.errorbar(
            rel["mean_predicted"],
            rel["observed_rate"],
            yerr=yerr,
            fmt="o-",
            ms=4,
            lw=1,
            capsize=2,
            color=COLOURS[w],
            label=w,
        )
    ax.set_xlabel("mean predicted probability (decile bin)")
    ax.set_ylabel("observed default rate (Wilson 95%)")
    ax.set_title("Reliability diagram, selected baseline")
    ax.set_xlim(0, None)
    ax.set_ylim(0, None)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    """ROC and precision-recall curves per window."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_roc, ax_pr) = plt.subplots(1, 2, figsize=(11, 5))
    for w, (y, p) in curves.items():
        fpr, tpr, _ = roc_curve(y, p)
        ax_roc.plot(fpr, tpr, color=COLOURS[w], lw=1.2, label=w)
        prec, rec, _ = precision_recall_curve(y, p)
        ax_pr.plot(rec, prec, color=COLOURS[w], lw=1.2, label=w)
    ax_roc.plot([0, 1], [0, 1], "k:", lw=1)
    ax_roc.set_xlabel("false positive rate")
    ax_roc.set_ylabel("true positive rate")
    ax_roc.set_title("ROC curves")
    ax_pr.axhline(
        float(np.mean(curves["validation"][0])) if "validation" in curves else 0,
        color="k",
        ls=":",
        lw=1,
        label="base rate (validation)",
    )
    ax_pr.set_xlabel("recall")
    ax_pr.set_ylabel("precision")
    ax_pr.set_title("Precision-recall curves")
    for ax in (ax_roc, ax_pr):
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_selection(comparison: pd.DataFrame, path: Path) -> None:
    """Validation log loss and ROC-AUC for every grid candidate."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, (ax_ll, ax_auc) = plt.subplots(1, 2, figsize=(11, 4.5))
    labels = comparison["model"].tolist()
    x = np.arange(len(labels))
    ax_ll.bar(x, comparison["val_log_loss"], color="#1f77b4")
    ax_ll.set_title("validation log loss (lower is better)")
    ax_auc.bar(x, comparison["val_roc_auc"], color="#ff7f0e")
    ax_auc.set_title("validation ROC-AUC (higher is better)")
    lo = float(comparison["val_roc_auc"].min()) - 0.01
    ax_auc.set_ylim(max(0.0, lo), float(comparison["val_roc_auc"].max()) + 0.01)
    for ax in (ax_ll, ax_auc):
        ax.set_xticks(x)
        ax.set_xticklabels(labels, rotation=60, ha="right", fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)

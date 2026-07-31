"""Plotting utilities for the Fisher LDA mini-project."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.decomposition import PCA

from .evaluate import EvalResult
from .fisher_lda import FisherLDA

sns.set_theme(style="whitegrid", context="notebook")


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_2d_decision(
    X: np.ndarray,
    y: np.ndarray,
    model: FisherLDA,
    sklearn_model,
    title: str,
    out_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X[y == 1, 0], X[y == 1, 1], c="#c0392b", s=28, label="Class 1", alpha=0.85)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], c="#2980b9", s=28, label="Class 0", alpha=0.85)

    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    xs = np.linspace(x_min, x_max, 200)

    try:
        slope, intercept = model.decision_boundary_2d()
        ax.plot(xs, slope * xs + intercept, "g-", lw=2.2, label="Fisher LDA (ours)")
    except ValueError:
        pass

    # sklearn decision boundary: coef·x + intercept = 0
    coef = sklearn_model.coef_[0]
    bias = sklearn_model.intercept_[0]
    if abs(coef[1]) > 1e-12:
        ys_sk = -(coef[0] * xs + bias) / coef[1]
        ax.plot(xs, ys_sk, "k--", lw=2, label="sklearn LDA")

    preds = model.predict(X)
    misses = X[preds != y]
    if len(misses):
        ax.scatter(
            misses[:, 0],
            misses[:, 1],
            facecolors="none",
            edgecolors="#27ae60",
            s=90,
            linewidths=1.6,
            label="Misclassified",
        )

    ax.set_xlim(x_min, x_max)
    ax.set_ylim(X[:, 1].min() - 0.5, X[:, 1].max() + 0.5)
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")
    ax.set_title(title)
    ax.legend(loc="best", frameon=True)
    _save(fig, out_path)


def plot_projection_hist(
    X: np.ndarray,
    y: np.ndarray,
    model: FisherLDA,
    title: str,
    out_path: Path,
) -> None:
    scores = model.decision_function(X)
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(scores[y == 0], bins=30, alpha=0.65, color="#2980b9", label="Class 0")
    ax.hist(scores[y == 1], bins=30, alpha=0.65, color="#c0392b", label="Class 1")
    ax.axvline(model.threshold, color="#111", linestyle="--", lw=2, label=f"Threshold={model.threshold:.3f}")
    ax.set_xlabel("Projected score (wᵀx)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend()
    _save(fig, out_path)


def plot_confusion(result: EvalResult, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        result.confusion,
        annot=True,
        fmt="d",
        cmap="Blues",
        cbar=False,
        ax=ax,
        xticklabels=["Pred 0", "Pred 1"],
        yticklabels=["True 0", "True 1"],
    )
    ax.set_title(f"Confusion Matrix — {result.name}")
    _save(fig, out_path)


def plot_roc(results: list[EvalResult], title: str, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    for r in results:
        ax.plot(r.fpr, r.tpr, lw=2, label=f"{r.name} (AUC={r.auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.6)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    _save(fig, out_path)


def plot_metrics_bars(results: list[EvalResult], title: str, out_path: Path) -> None:
    metrics = ["accuracy", "precision", "recall", "f1", "auc"]
    labels = [r.name for r in results]
    x = np.arange(len(metrics))
    width = 0.8 / max(len(results), 1)

    fig, ax = plt.subplots(figsize=(9, 5))
    for i, r in enumerate(results):
        vals = [getattr(r, m) for m in metrics]
        ax.bar(x + i * width, vals, width=width, label=r.name)

    ax.set_xticks(x + width * (len(results) - 1) / 2)
    ax.set_xticklabels([m.upper() for m in metrics])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.legend()
    _save(fig, out_path)


def plot_spam_pca_overlay(
    X: np.ndarray,
    y: np.ndarray,
    y_pred: np.ndarray,
    title: str,
    out_path: Path,
) -> None:
    """Project high-D spam data to 2-D PCA for visual inspection."""
    coords = PCA(n_components=2, random_state=0).fit_transform(X)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharex=True, sharey=True)

    for ax, labels, subtitle in (
        (axes[0], y, "True labels"),
        (axes[1], y_pred, "Predicted labels"),
    ):
        ax.scatter(coords[labels == 0, 0], coords[labels == 0, 1], c="#2980b9", s=18, alpha=0.7, label="0")
        ax.scatter(coords[labels == 1, 0], coords[labels == 1, 1], c="#c0392b", s=18, alpha=0.7, label="1")
        ax.set_title(subtitle)
        ax.set_xlabel("PC1")
        ax.set_ylabel("PC2")
        ax.legend(markerscale=1.4)

    fig.suptitle(title)
    _save(fig, out_path)


def plot_weight_importance(
    weights: np.ndarray,
    top_k: int,
    title: str,
    out_path: Path,
) -> None:
    idx = np.argsort(np.abs(weights))[::-1][:top_k]
    vals = weights[idx]
    fig, ax = plt.subplots(figsize=(8, 5))
    colors = ["#c0392b" if v >= 0 else "#2980b9" for v in vals]
    ax.barh([f"f{i}" for i in idx][::-1], vals[::-1], color=colors[::-1])
    ax.set_xlabel("LDA weight (w)")
    ax.set_title(title)
    _save(fig, out_path)

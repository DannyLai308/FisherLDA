"""Evaluation metrics and model comparison helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


@dataclass
class EvalResult:
    name: str
    accuracy: float
    precision: float
    recall: float
    f1: float
    auc: float
    confusion: np.ndarray
    fpr: np.ndarray
    tpr: np.ndarray
    thresholds: np.ndarray
    y_true: np.ndarray
    y_pred: np.ndarray
    scores: np.ndarray


def evaluate_binary(
    name: str,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> EvalResult:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    scores = np.asarray(scores, dtype=float)

    # ROC needs scores where higher => positive class
    fpr, tpr, thr = roc_curve(y_true, scores)
    try:
        auc = float(roc_auc_score(y_true, scores))
    except ValueError:
        auc = float("nan")

    return EvalResult(
        name=name,
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, zero_division=0)),
        recall=float(recall_score(y_true, y_pred, zero_division=0)),
        f1=float(f1_score(y_true, y_pred, zero_division=0)),
        auc=auc,
        confusion=confusion_matrix(y_true, y_pred),
        fpr=fpr,
        tpr=tpr,
        thresholds=thr,
        y_true=y_true,
        y_pred=y_pred,
        scores=scores,
    )


def format_report(results: list[EvalResult]) -> str:
    header = f"{'Model':<28} {'Acc':>7} {'Prec':>7} {'Rec':>7} {'F1':>7} {'AUC':>7}"
    lines = [header, "-" * len(header)]
    for r in results:
        lines.append(
            f"{r.name:<28} {r.accuracy:7.3f} {r.precision:7.3f} "
            f"{r.recall:7.3f} {r.f1:7.3f} {r.auc:7.3f}"
        )
    return "\n".join(lines)

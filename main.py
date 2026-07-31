"""Fisher LDA mini-project — train, evaluate, and visualize.

Examples
--------
  python main.py                  # run all experiments
  python main.py --experiment fld
  python main.py --experiment spam --no-show
  python main.py --seed 7 --test-size 0.25
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from src.datasets import load_fld, load_spam, make_synthetic_2d, split_data
from src.evaluate import EvalResult, evaluate_binary, format_report
from src.fisher_lda import FisherLDA
from src.visualize import (
    plot_2d_decision,
    plot_confusion,
    plot_metrics_bars,
    plot_projection_hist,
    plot_roc,
    plot_spam_pca_overlay,
    plot_weight_importance,
)

OUT = ROOT / "outputs"


def _sklearn_scores(model, X: np.ndarray) -> np.ndarray:
    if hasattr(model, "decision_function"):
        return model.decision_function(X)
    return model.predict_proba(X)[:, 1]


def _fit_baselines(X_train: np.ndarray, y_train: np.ndarray):
    lda = LinearDiscriminantAnalysis()
    lda.fit(X_train, y_train)

    qda = make_pipeline(
        StandardScaler(),
        QuadraticDiscriminantAnalysis(reg_param=0.1),
    )
    qda.fit(X_train, y_train)

    logreg = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=2000, random_state=0),
    )
    logreg.fit(X_train, y_train)
    return lda, qda, logreg


def run_2d_experiment(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    test_size: float,
    seed: int,
    show: bool,
) -> list[EvalResult]:
    print(f"\n{'=' * 60}")
    print(f" Experiment: {name}  (2-D visualization)")
    print(f"{'=' * 60}")

    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, seed=seed)

    ours = FisherLDA().fit(X_train, y_train)
    ours.tune_threshold(X_train, y_train)

    sk_lda, qda, logreg = _fit_baselines(X_train, y_train)

    models = [
        ("Fisher LDA (ours)", ours, ours.decision_function(X_test), ours.predict(X_test)),
        ("sklearn LDA", sk_lda, _sklearn_scores(sk_lda, X_test), sk_lda.predict(X_test)),
        ("sklearn QDA", qda, _sklearn_scores(qda, X_test), qda.predict(X_test)),
        ("Logistic Regression", logreg, _sklearn_scores(logreg, X_test), logreg.predict(X_test)),
    ]

    results = [
        evaluate_binary(label, y_test, pred, scores)
        for label, _, scores, pred in models
    ]

    print(f"Train size={len(y_train)}  Test size={len(y_test)}")
    print(f"Fisher projection dim={ours.w_.shape[0]}  threshold={ours.threshold:.4f}")
    try:
        slope, intercept = ours.decision_boundary_2d()
        print(f"Decision line: y = {slope:.4f} x + {intercept:.4f}")
    except ValueError as exc:
        print(f"Decision line: {exc}")
    print()
    print(format_report(results))

    tag = name.lower().replace(" ", "_")
    plot_2d_decision(
        X_test,
        y_test,
        ours,
        sk_lda,
        f"{name}: decision boundaries (test set)",
        OUT / f"{tag}_decision.png",
    )
    plot_projection_hist(
        X_test,
        y_test,
        ours,
        f"{name}: 1-D Fisher projection (test set)",
        OUT / f"{tag}_projection.png",
    )
    plot_roc(results, f"{name}: ROC curves", OUT / f"{tag}_roc.png")
    plot_metrics_bars(results, f"{name}: metric comparison", OUT / f"{tag}_metrics.png")
    plot_confusion(results[0], OUT / f"{tag}_confusion.png")

    print(f"\nFigures saved under {OUT}/")
    if show:
        # Re-open key figure for interactive viewing
        img = plt.imread(OUT / f"{tag}_decision.png")
        plt.figure(figsize=(8, 6))
        plt.imshow(img)
        plt.axis("off")
        plt.title(f"{name} — close window to continue")
        plt.show()

    return results


def run_spam_experiment(test_size: float, seed: int, show: bool) -> list[EvalResult]:
    print(f"\n{'=' * 60}")
    print(" Experiment: Spam classification (57 features)")
    print(f"{'=' * 60}")

    X, y = load_spam()
    X_train, X_test, y_train, y_test = split_data(X, y, test_size=test_size, seed=seed)

    # Scale helps numerical stability for all linear models on spam features
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_test_s = scaler.transform(X_test)

    ours = FisherLDA().fit(X_train_s, y_train)
    ours.tune_threshold(X_train_s, y_train)

    sk_lda, qda, logreg = _fit_baselines(X_train_s, y_train)

    models = [
        ("Fisher LDA (ours)", ours, ours.decision_function(X_test_s), ours.predict(X_test_s)),
        ("sklearn LDA", sk_lda, _sklearn_scores(sk_lda, X_test_s), sk_lda.predict(X_test_s)),
        ("sklearn QDA", qda, _sklearn_scores(qda, X_test_s), qda.predict(X_test_s)),
        ("Logistic Regression", logreg, _sklearn_scores(logreg, X_test_s), logreg.predict(X_test_s)),
    ]

    results = [
        evaluate_binary(label, y_test, pred, scores)
        for label, _, scores, pred in models
    ]

    print(f"Samples={len(y)}  Features={X.shape[1]}")
    print(f"Train size={len(y_train)}  Test size={len(y_test)}")
    print(f"Tuned threshold={ours.threshold:.4f}")
    print()
    print(format_report(results))
    print("\nConfusion matrix (Fisher LDA ours):")
    print(results[0].confusion)

    plot_projection_hist(
        X_test_s,
        y_test,
        ours,
        "Spam: 1-D Fisher projection (test set)",
        OUT / "spam_projection.png",
    )
    plot_roc(results, "Spam: ROC curves", OUT / "spam_roc.png")
    plot_metrics_bars(results, "Spam: metric comparison", OUT / "spam_metrics.png")
    plot_confusion(results[0], OUT / "spam_confusion.png")
    plot_spam_pca_overlay(
        X_test_s,
        y_test,
        results[0].y_pred,
        "Spam: PCA view of test predictions",
        OUT / "spam_pca.png",
    )
    plot_weight_importance(
        ours.w_,
        top_k=15,
        title="Spam: top |LDA weights| (scaled features)",
        out_path=OUT / "spam_weights.png",
    )

    print(f"\nFigures saved under {OUT}/")
    if show:
        img = plt.imread(OUT / "spam_metrics.png")
        plt.figure(figsize=(9, 5))
        plt.imshow(img)
        plt.axis("off")
        plt.title("Spam metrics — close window to continue")
        plt.show()

    return results


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Fisher's LDA mini-project: from-scratch LDA vs sklearn baselines.",
    )
    p.add_argument(
        "--experiment",
        choices=["all", "fld", "synthetic", "spam"],
        default="all",
        help="Which experiment suite to run (default: all).",
    )
    p.add_argument("--test-size", type=float, default=0.3, help="Hold-out fraction.")
    p.add_argument("--seed", type=int, default=42, help="Random seed for splits.")
    p.add_argument(
        "--no-show",
        action="store_true",
        help="Save figures only; do not open interactive windows.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    show = not args.no_show
    OUT.mkdir(parents=True, exist_ok=True)

    print("Fisher's Linear Discriminant Analysis — Mini Project")
    print(f"Output directory: {OUT}")

    if args.experiment in ("all", "fld"):
        X, y = load_fld()
        run_2d_experiment("FLD Toy Data", X, y, args.test_size, args.seed, show)

    if args.experiment in ("all", "synthetic"):
        X, y = make_synthetic_2d(n_samples=500, seed=args.seed)
        run_2d_experiment("Synthetic 2D", X, y, args.test_size, args.seed, show)

    if args.experiment in ("all", "spam"):
        run_spam_experiment(args.test_size, args.seed, show)

    print("\nDone.")


if __name__ == "__main__":
    main()

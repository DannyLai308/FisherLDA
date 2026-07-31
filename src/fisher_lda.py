"""From-scratch Fisher's Linear Discriminant Analysis."""

from __future__ import annotations

import numpy as np


class FisherLDA:
    """Binary Fisher's LDA with optional threshold tuning.

    Finds the projection direction that maximizes the ratio of
    between-class to within-class variance, then classifies by
    thresholding the 1-D projected scores.
    """

    def __init__(self, threshold: float | None = None):
        self.threshold = threshold
        self.w_: np.ndarray | None = None
        self.mean_pos_: np.ndarray | None = None
        self.mean_neg_: np.ndarray | None = None
        self.classes_: np.ndarray | None = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "FisherLDA":
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).astype(int)
        classes = np.unique(y)
        if len(classes) != 2:
            raise ValueError("FisherLDA supports binary classification only.")

        self.classes_ = classes
        pos, neg = classes[1], classes[0]

        X_pos = X[y == pos]
        X_neg = X[y == neg]
        self.mean_pos_ = X_pos.mean(axis=0)
        self.mean_neg_ = X_neg.mean(axis=0)

        S_pos = (X_pos - self.mean_pos_).T @ (X_pos - self.mean_pos_)
        S_neg = (X_neg - self.mean_neg_).T @ (X_neg - self.mean_neg_)
        Sw = S_pos + S_neg

        # Stabilize inversion for near-singular / high-dim cases
        Sw = Sw + 1e-6 * np.eye(Sw.shape[0])
        self.w_ = np.linalg.solve(Sw, self.mean_pos_ - self.mean_neg_)

        # Default threshold: midpoint of projected class means
        if self.threshold is None:
            m_pos = float(self.w_ @ self.mean_pos_)
            m_neg = float(self.w_ @ self.mean_neg_)
            self.threshold = 0.5 * (m_pos + m_neg)

        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.asarray(X, dtype=float) @ self.w_

    def predict(self, X: np.ndarray) -> np.ndarray:
        scores = self.decision_function(X)
        return np.where(scores >= self.threshold, self.classes_[1], self.classes_[0])

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        y = np.asarray(y).astype(int)
        return float(np.mean(self.predict(X) == y))

    def tune_threshold(
        self,
        X: np.ndarray,
        y: np.ndarray,
        grid: np.ndarray | None = None,
    ) -> float:
        """Pick the threshold that minimizes classification error on (X, y)."""
        self._check_fitted()
        y = np.asarray(y).astype(int)
        scores = self.decision_function(X)

        if grid is None:
            lo, hi = scores.min(), scores.max()
            # Include midpoints between sorted unique scores for finer search
            grid = np.linspace(lo, hi, 201)

        best_thresh = self.threshold
        best_err = np.inf
        for t in grid:
            pred = np.where(scores >= t, self.classes_[1], self.classes_[0])
            err = float(np.mean(pred != y))
            if err < best_err:
                best_err = err
                best_thresh = float(t)

        self.threshold = best_thresh
        return best_thresh

    def decision_boundary_2d(self) -> tuple[float, float]:
        """Return (slope, intercept) for the 2-D decision line w·x = threshold."""
        self._check_fitted()
        if self.w_.shape[0] != 2:
            raise ValueError("decision_boundary_2d requires exactly 2 features.")
        w0, w1 = self.w_
        if abs(w1) < 1e-12:
            raise ValueError("Decision boundary is vertical (w1 ≈ 0).")
        slope = -w0 / w1
        intercept = self.threshold / w1
        return float(slope), float(intercept)

    def _check_fitted(self) -> None:
        if self.w_ is None or self.threshold is None or self.classes_ is None:
            raise RuntimeError("Call fit() before using this method.")

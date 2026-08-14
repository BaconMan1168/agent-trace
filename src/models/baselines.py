"""Simple baselines used by the predictive evaluation."""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils.validation import check_is_fitted


class PrevalenceClassifier(ClassifierMixin, BaseEstimator):
    """Predict the success prevalence observed in the training labels."""

    def fit(self, X, y):  # noqa: N803 - scikit-learn API
        labels = np.asarray(y)
        if labels.ndim != 1 or labels.size == 0:
            raise ValueError("y must be a non-empty one-dimensional array")
        if not np.isin(labels, (0, 1)).all():
            raise ValueError("PrevalenceClassifier requires binary 0/1 labels")

        self.classes_ = np.array([0, 1])
        self.success_prevalence_ = float(labels.mean())
        self.n_features_in_ = np.asarray(X).shape[1]
        return self

    def predict_proba(self, X):  # noqa: N803 - scikit-learn API
        check_is_fitted(self, "success_prevalence_")
        n_rows = len(X)
        p_success = np.full(n_rows, self.success_prevalence_, dtype=float)
        return np.column_stack((1.0 - p_success, p_success))

    def predict(self, X):  # noqa: N803 - scikit-learn API
        check_is_fitted(self, "success_prevalence_")
        label = int(self.success_prevalence_ >= 0.5)
        return np.full(len(X), label, dtype=int)

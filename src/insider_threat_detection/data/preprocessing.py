from __future__ import annotations

import numpy as np
from sklearn.preprocessing import StandardScaler


class FeaturePreprocessor:
    """Numeric feature scaler. Fit on training data only, then transform other splits."""

    def __init__(self) -> None:
        self._scaler = StandardScaler()
        self._is_fitted = False
        self.n_features_in_: int | None = None

    def fit(self, train_features: np.ndarray) -> "FeaturePreprocessor":
        values = self._validate(train_features)
        self._scaler.fit(values)
        self.n_features_in_ = values.shape[1]
        self._is_fitted = True
        return self

    def transform(self, features: np.ndarray) -> np.ndarray:
        if not self._is_fitted:
            raise RuntimeError("Preprocessor must be fitted on training data before transform.")
        values = self._validate(features)
        if values.shape[1] != self.n_features_in_:
            raise ValueError("Feature count differs from the fitted training data.")
        return self._scaler.transform(values).astype(np.float32)

    def fit_transform(self, train_features: np.ndarray) -> np.ndarray:
        return self.fit(train_features).transform(train_features)

    @staticmethod
    def _validate(features: np.ndarray) -> np.ndarray:
        values = np.asarray(features, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError("Features must be a 2D array.")
        if values.shape[0] == 0 or values.shape[1] == 0:
            raise ValueError("Features must have at least one row and one column.")
        if not np.isfinite(values).all():
            raise ValueError("Features contain NaN or infinite values.")
        return values

from __future__ import annotations

import numpy as np


def threshold_from_validation_quantile(validation_scores: np.ndarray, quantile: float = 0.95) -> float:
    """Calibrate a threshold using validation anomaly scores, without validation labels."""
    values = np.asarray(validation_scores, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("validation_scores must be a non-empty 1D array.")
    if not np.isfinite(values).all():
        raise ValueError("validation_scores contain NaN or infinite values.")
    if not 0 < quantile < 1:
        raise ValueError("quantile must be between 0 and 1.")
    return float(np.quantile(values, quantile))

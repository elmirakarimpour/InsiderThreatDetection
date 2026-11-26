import numpy as np
import pytest
from insider_threat_detection.data.preprocessing import FeaturePreprocessor


def test_preprocessor_fits_and_transforms():
    train = np.array([[1.0, 10.0], [3.0, 30.0]])
    test = np.array([[5.0, 50.0]])
    processor = FeaturePreprocessor().fit(train)
    transformed = processor.transform(test)
    assert transformed.shape == (1, 2)
    assert transformed.dtype == np.float32
    assert np.allclose(processor._scaler.mean_, [2.0, 20.0])


def test_transform_before_fit_fails():
    with pytest.raises(RuntimeError):
        FeaturePreprocessor().transform(np.array([[1.0]]))

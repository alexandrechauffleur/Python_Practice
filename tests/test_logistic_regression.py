# tests/test_logistic_regression.py
import pytest
import numpy as np
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(__file__)))
from logistic_regression import MyOwnLogisticRegression


def test_logistic_regression_on_synthetic_data():
    # Generate synthetic binary data: two clusters
    np.random.seed(42)
    n_samples = 200
    X_class0 = np.random.randn(n_samples // 2, 2) + [1, 1]
    X_class1 = np.random.randn(n_samples // 2, 2) + [3, 3]
    X = np.vstack([X_class0, X_class1])
    y = np.array([0] * (n_samples // 2) + [1] * (n_samples // 2))

    model = MyOwnLogisticRegression(learning_rate=0.1, n_iters=2000)
    model.fit(X, y)
    predictions = model.predict(X)

    accuracy = np.mean(predictions == y)
    # The two clusters overlap: even the ideal boundary (x1 + x2 = 4)
    # only reaches 0.925 on this data, so 0.95 is unreachable.
    assert accuracy > 0.9


def test_predict_returns_correct_shape():
    model = MyOwnLogisticRegression()
    X = np.array([[1, 2], [2, 3], [3, 4]])
    y = np.array([0, 1, 0])
    model.fit(X, y)
    preds = model.predict(X)
    assert preds.shape == y.shape

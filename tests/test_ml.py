
import numpy as np
import pytest
from sklearn.model_selection import train_test_split

from ml_utils import (
    encode_labels,
    split_and_scale,
    apply_threshold,
    confusion_counts,
    precision_recall,
    f1,
)


# BUG 1: Labels should ignore uppercase and extra spaces
def test_encode_labels():
    assert encode_labels(["Yes", " no ", "YES"]) == [1, 0, 1]


# BUG 2: Scaler must be fitted only on training data
def test_split_and_scale_fits_scaler_on_training_data():
    X = np.array([
        [1.0], [2.0], [3.0], [4.0],
        [5.0], [6.0], [7.0], [1000.0]
    ])
    y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    X_train, X_test, y_train, y_test, scaler = split_and_scale(X, y)

    expected_X_train, expected_X_test, _, _ = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    assert np.allclose(scaler.mean_, expected_X_train.mean(axis=0))


# BUG 3: Probability equal to threshold should return 1
def test_apply_threshold_equal_to_threshold():
    assert apply_threshold([0.5], threshold=0.5) == [1]


# BUG 4: False positives and false negatives should be counted correctly
def test_confusion_counts():
    assert confusion_counts(
        [0, 0, 0, 1, 1],
        [0, 1, 1, 0, 1]
    ) == (1, 2, 1, 1)


# BUG 5: Precision and recall should be 0.0 when denominator is zero
def test_precision_recall_zero_denominator():
    assert precision_recall([0, 0], [0, 0]) == (0.0, 0.0)


# BUG 6: F1 should use the harmonic mean
def test_f1_harmonic_mean():
    assert f1(0.5, 1.0) == 0.667


# Extra test: F1 should be zero when both values are zero
def test_f1_when_both_zero():
    assert f1(0.0, 0.0) == 0.0

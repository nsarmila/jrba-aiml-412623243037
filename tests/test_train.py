import pandas as pd

from sklearn.linear_model import LogisticRegression

from train import split_data, build_pipeline, evaluate


# Test 1: Data should split into 75% training and 25% testing
def test_split_data():
    df = pd.DataFrame({
        "tenure_months": range(40),
        "monthly_fee": range(100, 140),
        "avg_speed_mbps": range(20, 60),
        "outages_last_3m": [1] * 40,
        "support_calls_last_3m": [2] * 40,
        "late_payments_last_6m": [0] * 40,
        "plan": ["Basic", "Premium"] * 20,
        "payment_mode": ["UPI", "Card"] * 20,
        "churned": [0, 1] * 20
    })

    X_train, X_test, y_train, y_test = split_data(df)

    assert len(X_train) == 30
    assert len(X_test) == 10
    assert len(y_train) == 30
    assert len(y_test) == 10


# Test 2: Pipeline should contain preprocessing and model steps
def test_build_pipeline():
    pipe = build_pipeline(LogisticRegression())

    assert "preprocessor" in pipe.named_steps
    assert "model" in pipe.named_steps


# Test 3: Evaluation should return all required metrics
def test_evaluate():
    X = pd.DataFrame({
        "tenure_months": [1, 2, 3, 4, 5, 6, 7, 8],
        "monthly_fee": [100, 200, 100, 200, 100, 200, 100, 200],
        "avg_speed_mbps": [10, 20, 10, 20, 10, 20, 10, 20],
        "outages_last_3m": [0, 1, 0, 1, 0, 1, 0, 1],
        "support_calls_last_3m": [0, 2, 0, 2, 0, 2, 0, 2],
        "late_payments_last_6m": [0, 1, 0, 1, 0, 1, 0, 1],
        "plan": ["Basic", "Premium"] * 4,
        "payment_mode": ["UPI", "Card"] * 4
    })

    y = pd.Series([0, 1] * 4)

    model = build_pipeline(LogisticRegression())
    model.fit(X, y)

    results = evaluate(model, X, y)

    assert "accuracy" in results
    assert "precision" in results
    assert "recall" in results
    assert "f1" in results
    assert "confusion" in results
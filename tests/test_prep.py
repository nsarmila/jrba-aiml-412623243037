import pandas as pd
import pytest

from prep import load_raw, churn_rate_by


# Test 1: CSV values should be loaded as text, preserving empty values
def test_load_raw_preserves_text_and_empty_values(tmp_path):
    csv_file = tmp_path / "customers.csv"
    csv_file.write_text(
        "customer_id,monthly_fee\n001,500\n002,\n",
        encoding="utf-8"
    )

    df = load_raw(csv_file)

    assert df.loc[0, "customer_id"] == "001"
    assert df.loc[0, "monthly_fee"] == "500"
    assert df.loc[1, "monthly_fee"] == ""


# Test 2: Missing file should raise FileNotFoundError
def test_load_raw_missing_file():
    with pytest.raises(FileNotFoundError):
        load_raw("missing_customers.csv")


# Test 3: Churn rate should be calculated correctly
def test_churn_rate_by():
    df = pd.DataFrame({
        "plan": ["Basic", "Basic", "Premium", "Premium"],
        "churned": [1, 0, 1, 1]
    })

    result = churn_rate_by(df, "plan")

    assert result["Basic"] == 50.0
    assert result["Premium"] == 100.0
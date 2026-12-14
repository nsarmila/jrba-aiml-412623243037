
# AI-assisted (ChatGPT), checked by me

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Step 1: Read the original customer CSV file
def load_raw(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False)


# Step 2: Clean the customer data using all 8 rules
def clean_customers(raw):

    # Make a copy so the original data is not changed
    clean = raw.copy(deep=True)

    # R1: Remove spaces at the beginning and end of every value
    for column in clean.columns:
        clean[column] = clean[column].str.strip()

    # R2: Convert plan and area_type into Title Case
    clean["plan"] = clean["plan"].str.title()
    clean["area_type"] = clean["area_type"].str.title()

    # R3: Convert monthly_fee into a whole number
    clean["monthly_fee"] = (
        clean["monthly_fee"]
        .str.replace(r"(?i)rs\s*", "", regex=True)
        .str.replace(",", "", regex=False)
        .astype(int)
    )

    # R4: Convert churned Yes/No into 1/0 and remove unknown values
    clean["churned"] = clean["churned"].str.lower().map(
        {"yes": 1, "no": 0}
    )
    clean = clean.dropna(subset=["churned"])

    # R5: Remove repeated customer IDs, keeping the first row
    clean = clean.drop_duplicates(subset=["customer_id"], keep="first")

    # R6: Remove empty, zero or negative tenure values
    clean["tenure_months"] = pd.to_numeric(
        clean["tenure_months"], errors="coerce"
    )
    clean = clean[
        clean["tenure_months"].notna()
        & (clean["tenure_months"] >= 1)
    ]
    clean["tenure_months"] = clean["tenure_months"].astype(int)

    # R7: Convert average speed into numbers; keep missing values as NaN
    clean["avg_speed_mbps"] = pd.to_numeric(
        clean["avg_speed_mbps"], errors="coerce"
    )

    # R8: Convert the three count columns into integers
    integer_columns = [
        "outages_last_3m",
        "support_calls_last_3m",
        "late_payments_last_6m"
    ]

    for column in integer_columns:
        clean[column] = pd.to_numeric(clean[column]).astype(int)

    # Return columns in original order and reset the index
    clean = clean[raw.columns]
    clean = clean.reset_index(drop=True)

    return clean


# Step 3: Calculate churn percentage for each group
def churn_rate_by(df, column):
    return (
        df.groupby(column)["churned"]
        .mean()
        .mul(100)
        .round(1)
        .sort_index()
    )


# Step 4: Run the complete cleaning and EDA process
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    path = argv[0] if argv else "data/customers.csv"

    # Read original data
    raw = load_raw(path)

    # Clean data
    clean = clean_customers(raw)

    # Create output folder
    output_folder = Path("out")
    output_folder.mkdir(exist_ok=True)

    # Save cleaned data
    clean.to_csv(output_folder / "customers_clean.csv", index=False)

    # Create two bar charts
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    churn_rate_by(clean, "payment_mode").plot(
        kind="bar", ax=axes[0], title="Churn Rate by Payment Mode"
    )
    axes[0].set_ylabel("Churn Rate (%)")
    axes[0].set_xlabel("Payment Mode")

    churn_rate_by(clean, "support_calls_last_3m").plot(
        kind="bar", ax=axes[1], title="Churn Rate by Support Calls"
    )
    axes[1].set_ylabel("Churn Rate (%)")
    axes[1].set_xlabel("Support Calls")

    plt.tight_layout()
    plt.savefig(output_folder / "eda.png")
    plt.close()

    # Print the four required results
    print(f"Raw rows: {len(raw)}")
    print(f"Clean rows: {len(clean)}")
    print(f"Churn rate: {clean['churned'].mean() * 100:.1f}%")
    print(f"Missing avg_speed_mbps: {clean['avg_speed_mbps'].isna().sum()}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

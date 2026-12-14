
# AI-assisted (ChatGPT), checked by me
# Task 2: Churn Model Building, Evaluation and Fairness

import json
from pathlib import Path

import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix
)
from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.tree import DecisionTreeClassifier

from prep import load_raw, clean_customers


# 1. Select the input columns
NUMERIC = [
    "tenure_months",
    "monthly_fee",
    "avg_speed_mbps",
    "outages_last_3m",
    "support_calls_last_3m",
    "late_payments_last_6m"
]

CATEGORICAL = ["plan", "payment_mode"]

FEATURES = NUMERIC + CATEGORICAL

TARGET = "churned"


# 2. Split the data into training and testing sets
def split_data(df, features=FEATURES):
    X = df[features]
    y = df[TARGET]

    return train_test_split(
        X,
        y,
        test_size=0.25,
        stratify=y,
        random_state=42
    )


# 3. Build the preprocessing and model pipeline
def build_pipeline(model, numeric=NUMERIC, categorical=CATEGORICAL):

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numbers", numeric_pipeline, numeric),
        ("categories", categorical_pipeline, categorical)
    ])

    pipe = Pipeline([
        ("preprocessor", preprocessor),
        ("model", model)
    ])

    return pipe


# 4. Evaluate the trained model
def evaluate(pipe, X_test, y_test):

    predictions = pipe.predict(X_test)

    results = {
        "accuracy": round(accuracy_score(y_test, predictions), 3),
        "precision": round(
            precision_score(y_test, predictions, zero_division=0), 3
        ),
        "recall": round(
            recall_score(y_test, predictions, zero_division=0), 3
        ),
        "f1": round(
            f1_score(y_test, predictions, zero_division=0), 3
        ),
        "confusion": confusion_matrix(
            y_test, predictions, labels=[0, 1]
        ).tolist()
    }

    return results


# 5. Compare results in a readable format
def print_results(name, results):

    print(
        f"{name:<22} "
        f"Accuracy {results['accuracy']:.3f} "
        f"Precision {results['precision']:.3f} "
        f"Recall {results['recall']:.3f} "
        f"F1 {results['f1']:.3f} "
        f"Confusion {results['confusion']}"
    )


# 6. Check model performance for each group
def group_report(y_true, y_pred, groups):

    data = pd.DataFrame({
        "actual": list(y_true),
        "predicted": list(y_pred),
        "group": list(groups)
    })

    rows = []

    for group_name, group_data in data.groupby("group", sort=True):

        actual = group_data["actual"]
        predicted = group_data["predicted"]

        actual_churners = int((actual == 1).sum())

        if actual_churners == 0:
            group_recall = 0.0
        else:
            group_recall = recall_score(
                actual, predicted, zero_division=0
            )

        rows.append({
            "group": group_name,
            "customers": len(group_data),
            "actual_churn_pct": round(actual.mean() * 100, 1),
            "predicted_churn_pct": round(predicted.mean() * 100, 1),
            "recall": round(group_recall, 3)
        })

    return pd.DataFrame(rows).set_index("group")


# 7. Main program
def main():

    # Load and clean the original customer data
    raw = load_raw("data/customers.csv")
    df = clean_customers(raw)

    # Split the data
    X_train, X_test, y_train, y_test = split_data(df)

    print("Train rows:", len(X_train))
    print("Test rows:", len(X_test))
    print()

    # Four models required by the assessment
    models = {
        "baseline": DummyClassifier(strategy="most_frequent"),

        "logistic": LogisticRegression(max_iter=1000),

        "logistic_balanced": LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        ),

        "tree": DecisionTreeClassifier(
            max_depth=4,
            random_state=42
        )
    }

    all_results = {}
    trained_models = {}

    # Train and evaluate each model
    for name, model in models.items():

        pipe = build_pipeline(model)

        pipe.fit(X_train, y_train)

        results = evaluate(pipe, X_test, y_test)

        all_results[name] = results
        trained_models[name] = pipe

        print_results(name, results)

    # 8. Five-fold cross-validation for balanced logistic regression
    balanced_model = build_pipeline(
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced"
        )
    )

    folds = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    cv_scores = cross_val_score(
        balanced_model,
        X_train,
        y_train,
        cv=folds,
        scoring="f1"
    )

    print()
    print(
        f"5-fold CV F1: {cv_scores.mean():.3f} "
        f"+/- {cv_scores.std():.3f}"
    )

    # 9. Leakage experiment
    # final_bill_raised is added only for this experiment.
    leakage_features = FEATURES + ["final_bill_raised"]

    X_train_leak, X_test_leak, y_train_leak, y_test_leak = split_data(
        df, leakage_features
    )

    leakage_pipe = build_pipeline(
        LogisticRegression(max_iter=1000),
        numeric=NUMERIC,
        categorical=CATEGORICAL + ["final_bill_raised"]
    )

    leakage_pipe.fit(X_train_leak, y_train_leak)

    leakage_results = evaluate(
        leakage_pipe, X_test_leak, y_test_leak
    )

    all_results["leakage"] = leakage_results

    print()
    print_results("leakage", leakage_results)

    # 10. Fairness report for balanced logistic regression
    balanced_pipe = trained_models["logistic_balanced"]
    balanced_predictions = balanced_pipe.predict(X_test)

    fairness = group_report(
        y_test,
        balanced_predictions,
        df.loc[X_test.index, "area_type"]
    )

    print()
    print("Fairness report:")
    print(fairness)

    # 11. Save all five model results
    output_folder = Path("out")
    output_folder.mkdir(exist_ok=True)

    with open(output_folder / "metrics.json", "w") as file:
        json.dump(all_results, file, indent=4)

    print()
    print("Results saved to out/metrics.json")


if __name__ == "__main__":
    main()

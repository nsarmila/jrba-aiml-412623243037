
# AI-assisted (ChatGPT), checked by me

import sys
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score


CATEGORIES = [
    "billing",
    "installation",
    "no_connection",
    "slow_speed"
]


# 1. Clean ticket text
def clean_text(text):
    text = str(text).lower()

    cleaned = ""

    for char in text:
        if ("a" <= char <= "z") or ("0" <= char <= "9") or char == " ":
            cleaned += char
        else:
            cleaned += " "

    cleaned = " ".join(cleaned.split())

    return cleaned


# 2. Build the text classification model
def build_text_model():
    return Pipeline([
        ("tfidf", TfidfVectorizer(
            preprocessor=clean_text,
            ngram_range=(1, 2)
        )),
        ("nb", MultinomialNB(alpha=0.1))
    ])


# 3. Train and evaluate the model
def train_and_evaluate(df):
    X_train, X_test, y_train, y_test = train_test_split(
        df["text"],
        df["category"],
        test_size=0.25,
        stratify=df["category"],
        random_state=42
    )

    model = build_text_model()

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    metrics = {
        "accuracy": round(
            accuracy_score(y_test, predictions), 3
        ),
        "macro_f1": round(
            f1_score(
                y_test,
                predictions,
                average="macro"
            ), 3
        )
    }

    return model, metrics, X_test, y_test


# 4. Find the top words for each category
def top_words(model, category, n=5):
    tfidf = model.named_steps["tfidf"]
    nb = model.named_steps["nb"]

    words = tfidf.get_feature_names_out()

    category_index = list(nb.classes_).index(category)

    scores = nb.feature_log_prob_[category_index]

    ranked = sorted(
        zip(words, scores),
        key=lambda item: (-item[1], item[0])
    )

    return [
        word for word, score in ranked[:n]
    ]


# 5. Predict a new ticket
def predict_ticket(model, text, min_confidence=0.5):
    probabilities = model.predict_proba([text])[0]

    best_index = probabilities.argmax()

    probability = round(
        float(probabilities[best_index]), 2
    )

    category = model.classes_[best_index]

    if probability < min_confidence:
        category = "needs_human"

    return category, probability


# 6. Main program
def main(argv=None):

    if argv is None:
        argv = sys.argv[1:]

    if not argv:
        print(
            'Usage: python tickets.py "<ticket text>"',
            file=sys.stderr
        )
        return 1

    # Read ticket dataset
    df = pd.read_csv("data/tickets.csv")

    # Evaluate using training and testing split
    evaluated_model, metrics, X_test, y_test = train_and_evaluate(df)

    # Train final model using all available ticket records
    final_model = build_text_model()

    final_model.fit(
        df["text"],
        df["category"]
    )

    # Get the input ticket
    text = " ".join(argv)

    # Predict category
    category, probability = predict_ticket(
        final_model,
        text
    )

    # Display prediction
    if category == "needs_human":
        print(
            f"{category} ({probability:.2f}) - "
            "send to a support agent"
        )
    else:
        print(f"{category} ({probability:.2f})")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import os
import re
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

FAKE_FILE = "Fake.csv"
TRUE_FILE = "True.csv"
MODEL_FILE = "fake_news_model.pkl"


def clean_text(value):
    """Basic text cleaning. TF-IDF handles tokenization and stop words."""
    if pd.isna(value):
        return ""
    value = str(value)
    value = re.sub(r"http\S+|www\S+", " ", value)
    value = re.sub(r"[^a-zA-Z\s]", " ", value)
    value = re.sub(r"\s+", " ", value)
    return value.strip().lower()


def load_dataset():
    if not os.path.exists(FAKE_FILE) or not os.path.exists(TRUE_FILE):
        raise FileNotFoundError(
            "Fake.csv and True.csv must be placed in the project folder."
        )

    fake = pd.read_csv(FAKE_FILE)
    real = pd.read_csv(TRUE_FILE)

    # These datasets commonly contain title and text columns.
    for frame in (fake, real):
        if "text" not in frame.columns:
            raise ValueError("Dataset must contain a 'text' column.")

    fake_text = (
        fake.get("title", pd.Series("", index=fake.index)).fillna("").astype(str)
        + " " + fake["text"].fillna("").astype(str)
    )
    real_text = (
        real.get("title", pd.Series("", index=real.index)).fillna("").astype(str)
        + " " + real["text"].fillna("").astype(str)
    )

    data = pd.DataFrame({
        "content": pd.concat([fake_text, real_text], ignore_index=True),
        "label": ["FAKE"] * len(fake) + ["REAL"] * len(real)
    })
    data["content"] = data["content"].apply(clean_text)
    data = data[data["content"].str.len() > 0]
    return data


def train_and_save_model():
    data = load_dataset()
    X_train, X_test, y_train, y_test = train_test_split(
        data["content"],
        data["label"],
        test_size=0.20,
        random_state=42,
        stratify=data["label"]
    )

    model = Pipeline([
        ("tfidf", TfidfVectorizer(
            stop_words="english",
            max_df=0.7,
            ngram_range=(1, 2),
            max_features=50000
        )),
        ("classifier", LogisticRegression(max_iter=1000))
    ])

    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    print(f"Accuracy: {accuracy_score(y_test, predictions):.4f}")
    print("\nClassification report:")
    print(classification_report(y_test, predictions))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, predictions))

    joblib.dump(model, MODEL_FILE)
    print(f"\nModel saved as {MODEL_FILE}")
    return model


if __name__ == "__main__":
    train_and_save_model()

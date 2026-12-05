# Fake News Detection System

A beginner-friendly machine-learning project using:
- Python
- Pandas
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression
- Streamlit

## 1. Project files

Keep these files in one folder:

- `app.py`
- `train_model.py`
- `requirements.txt`
- `Fake.csv`
- `True.csv`

The dataset files are not included in this source-code package. Download/place the
Kaggle Fake and True news CSV files in this folder. Both files should have a
`text` column. A `title` column is optional.

## 2. Install dependencies

Open the terminal in this folder and run:

```bash
pip install -r requirements.txt
```

## 3. Train the model

```bash
python train_model.py
```

This trains a TF-IDF + Logistic Regression pipeline, prints evaluation metrics,
and saves `fake_news_model.pkl`.

## 4. Run the web application

```bash
streamlit run app.py
```

Streamlit will show a local address in the terminal (commonly
`http://localhost:8501`). Open it in your browser.

If the saved model does not exist, the app attempts to train it automatically.
Make sure both CSV datasets are present.

## How it works

1. Loads fake and real news datasets.
2. Assigns labels: `FAKE` and `REAL`.
3. Combines headline and article text.
4. Cleans text.
5. Converts words and word-pairs into numerical TF-IDF features.
6. Trains a Logistic Regression classifier.
7. Predicts the label for text entered in the Streamlit interface.

## Important limitation

The model learns patterns from its training dataset. It can make mistakes and
does not independently verify whether a claim is true. Treat its output as an
educational prediction, not a definitive fact-check.

import os
import streamlit as st
import joblib

from train_model import MODEL_FILE, train_and_save_model, clean_text

st.set_page_config(
    page_title="Fake News Detection",
    page_icon="📰",
    layout="centered"
)

@st.cache_resource
def get_model():
    if os.path.exists(MODEL_FILE):
        return joblib.load(MODEL_FILE)
    # Train automatically if the saved model is not present.
    return train_and_save_model()


st.title("📰 Fake News Detection System")
st.write(
    "Enter a news headline or article below. The machine-learning model "
    "will classify its text as FAKE or REAL."
)

try:
    model = get_model()
except Exception as error:
    st.error(f"Could not load/train the model: {error}")
    st.info("Keep Fake.csv and True.csv in the same folder as app.py.")
    st.stop()

news_text = st.text_area(
    "Enter news content",
    height=220,
    placeholder="Paste the news headline or article here..."
)

if st.button("Check News", type="primary"):
    cleaned = clean_text(news_text)

    if len(cleaned) < 20:
        st.warning("Please enter a little more news text.")
    else:
        prediction = model.predict([cleaned])[0]

        if hasattr(model, "predict_proba"):
            probabilities = model.predict_proba([cleaned])[0]
            confidence = float(max(probabilities)) * 100
        else:
            confidence = None

        if prediction == "FAKE":
            st.error("Prediction: FAKE NEWS")
        else:
            st.success("Prediction: REAL NEWS")

        if confidence is not None:
            st.metric("Model confidence", f"{confidence:.2f}%")

        st.caption(
            "Note: This is an educational machine-learning prediction, "
            "not a fact-checking guarantee. Verify important claims using "
            "reliable independent sources."
        )

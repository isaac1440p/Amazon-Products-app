"""Streamlit app: Amazon product category classifier.

Loads the SAVED model + vectorizer (no retraining) and applies the SAME
preprocessing (preprocess.clean_text) that was used during training.
"""
import json
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from preprocess import clean_text

BASE = Path(__file__).parent

st.set_page_config(page_title="Amazon Product Category Classifier", page_icon="🛒", layout="centered")

EXAMPLES = {
    "Choose an example...": "",
    "Laptop": "Lenovo IdeaPad 15.6 inch FHD Laptop, Intel Core i5, 16GB RAM, 512GB SSD, Windows 11",
    "Camera": "Canon EOS R50 Mirrorless Vlogging Camera with RF-S18-45mm Lens Kit, 4K Video",
    "Storage": "SanDisk 1TB Extreme Portable SSD External Drive, USB 3.2",
    "Printer": "Epson EcoTank ET-2850 Wireless Color All-in-One Cartridge-Free Supertank Printer",
    "TV": "Roku 50-Inch Select Series 4K Smart TV with HDR",
    "Router": "TP-Link AX1800 WiFi 6 Router, Dual Band Gigabit Wireless Router",
}


@st.cache_resource
def load_artifacts():
    model = joblib.load(BASE / "model.pkl")
    vectorizer = joblib.load(BASE / "vectorizer.pkl")
    meta = json.loads((BASE / "evaluation" / "metrics.json").read_text())
    return model, vectorizer, meta


def reset():
    st.session_state["user_text"] = ""
    st.session_state["example"] = "Choose an example..."


def use_example():
    st.session_state["user_text"] = EXAMPLES[st.session_state["example"]]


st.markdown(
    """
    <style>
      .result-card {background:#eef4fb;border-left:6px solid #3b6ea5;padding:18px 22px;border-radius:8px;margin:12px 0;}
      .result-card h2 {margin:0;color:#1f3b5c;}
      .result-card p {margin:4px 0 0 0;color:#445;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("🛒 Amazon Product Category Classifier")
st.write(
    "Type or paste an Amazon **product title**. The app predicts which of the "
    "dataset's product categories it belongs to, using a trained NLP model "
    "(TF-IDF + a machine-learning classifier)."
)

try:
    model, vectorizer, meta = load_artifacts()
except Exception as e:  # missing / incompatible files
    st.error(
        "Could not load `model.pkl` / `vectorizer.pkl`. Make sure they are in the same folder as app.py "
        "and that the scikit-learn version in requirements.txt matches the one used for training.\n\n"
        f"Details: {e}"
    )
    st.stop()

with st.sidebar:
    st.header("About the model")
    st.write(f"**Model:** {meta['model_name']}")
    st.write(f"**Classes:** {meta['n_classes']}")
    st.write(f"**Training titles:** {meta['n_train']:,}")
    st.write(f"**Test accuracy:** {meta['test_accuracy']:.1%}")
    st.write(f"**Test macro-F1:** {meta['test_f1_macro']:.3f}")
    with st.expander("Categories"):
        for c in meta["classes"]:
            st.write("•", c)
    st.caption(
        "The categories come from the dataset's `product_category` column, which reflects the Amazon "
        "search category each listing was collected under. Predictions follow that labelling, so they can "
        "differ from the 'true' product type."
    )

st.selectbox("Try an example (optional)", list(EXAMPLES.keys()), key="example", on_change=use_example)
text = st.text_area("Product title", key="user_text", height=120,
                    placeholder="e.g. Apple MacBook Air 13-inch Laptop with M2 chip, 8GB RAM, 256GB SSD")

col1, col2, _ = st.columns([1, 1, 3])
predict_clicked = col1.button("Predict", type="primary", width="stretch")
col2.button("Clear", on_click=reset, width="stretch")

if predict_clicked:
    if not text.strip():
        st.warning("Please enter a product title first.")
    else:
        try:
            cleaned = clean_text(text)
            if not cleaned:
                st.warning("After cleaning, no usable words remain. Please enter a longer product title.")
            else:
                X = vectorizer.transform([cleaned])
                if X.nnz == 0:
                    st.warning("None of the words in this text were seen during training, so the model "
                               "cannot make a reliable prediction. Try a more descriptive title.")
                else:
                    proba = model.predict_proba(X)[0]       # real probabilities (Logistic Regression)
                    order = proba.argsort()[::-1]
                    top = model.classes_[order[0]]
                    st.markdown(
                        f"<div class='result-card'><p>Predicted category</p><h2>{top}</h2>"
                        f"<p>Probability: <b>{proba[order[0]]:.1%}</b></p></div>",
                        unsafe_allow_html=True,
                    )
                    if proba[order[0]] < 0.5:
                        st.info("The model is not very confident about this title.")

                    scores = pd.DataFrame({"Category": model.classes_[order], "Probability": proba[order]})
                    st.subheader("Class probabilities")
                    st.bar_chart(scores.set_index("Category")["Probability"], horizontal=True)
                    st.dataframe(
                        scores.assign(Probability=(scores["Probability"] * 100).round(2).astype(str) + " %"),
                        hide_index=True, width="stretch",
                    )
                    with st.expander("See the preprocessed text the model received"):
                        st.code(cleaned)
        except Exception as e:
            st.error(f"Something went wrong while predicting: {e}")

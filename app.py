from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

MODEL_PATH = Path(__file__).parent / "model.joblib"


@st.cache_resource
def load_bundle():
    return joblib.load(MODEL_PATH)


st.set_page_config(page_title="King County House Price Estimator")
st.title("King County House Price Estimator")
st.write("Enter all model inputs to estimate a house price.")

try:
    bundle = load_bundle()
except FileNotFoundError:
    st.error("Model file not found. Run `python train_model.py` first.")
    st.stop()



values = {}
with st.form("house_inputs"):
    for feature in bundle["feature_cols"]:
        values[feature] = st.number_input(
            feature.replace("_", " ").title(),
            value=None,
            placeholder="Enter a value",
        )
    submitted = st.form_submit_button("Estimate price")

if submitted:
    missing = [
        name.replace("_", " ").title()
        for name, value in values.items()
        if value is None
    ]
    if missing:
        st.error("Please enter a value for every field before estimating.")
        st.stop()

    row = pd.DataFrame(
        [[values[name] for name in bundle["feature_cols"]]],
        columns=bundle["feature_cols"],
    )
    prediction = bundle["model"].predict(row)[0]
    st.metric("Estimated price", f"${prediction:,.0f}")

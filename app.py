import os
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

FEATURES = ["pclass", "sex", "age", "fare"]


@st.cache_resource
def load_model(model_path: str = "model.joblib"):
    """Load the serialized Scikit-Learn model once and cache it across reruns."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file '{model_path}' was not found.")
    return joblib.load(model_path)


st.title("🚢 Titanic Passenger Survival Predictor")
st.write(
    "Enter passenger details below to estimate the probability of survival using a "
    "Scikit-Learn **Decision Tree Classifier** (`max_depth=4`) trained on historical Titanic passenger data."
)

st.divider()

col1, col2 = st.columns(2)

with col1:
    pclass = st.selectbox(
        "Passenger Ticket Class",
        options=[1, 2, 3],
        index=1,
        format_func=lambda x: {1: "1st Class (Upper)", 2: "2nd Class (Middle)", 3: "3rd Class (Lower)"}[x],
        help="Socioeconomic ticket tier aboard the Titanic."
    )
    sex = st.radio(
        "Passenger Sex",
        options=["female", "male"],
        horizontal=True
    )

with col2:
    age = st.slider(
        "Age (Years)",
        min_value=1,
        max_value=80,
        value=29,
        step=1
    )
    fare = st.slider(
        "Ticket Fare Paid (USD)",
        min_value=0,
        max_value=500,
        value=32,
        step=1
    )

st.divider()

if st.button("Predict Survival Probability", type="primary", use_container_width=True):
    # Validate inputs defensively
    if not (1 <= age <= 80) or not (0 <= fare <= 500):
        st.warning("Please provide valid numeric values within the supported slider ranges.")
        st.stop()

    try:
        model = load_model("model.joblib")
    except FileNotFoundError:
        st.error("Model file (`model.joblib`) is missing. Please run the training script or upload `model.joblib` to the repository.")
        st.stop()
    except Exception as exc:
        st.error(f"Unable to load the trained model: {exc}")
        st.stop()

    # Build a single-row DataFrame matching exact training feature order
    sex_encoded = 1 if sex == "female" else 0
    input_df = pd.DataFrame(
        [[pclass, sex_encoded, float(age), float(fare)]],
        columns=FEATURES
    )

    try:
        survival_prob = float(model.predict_proba(input_df)[0][1])
        predicted_class = int(model.predict(input_df)[0])
    except Exception as exc:
        st.error(f"Prediction failed due to invalid input format: {exc}")
        st.stop()

    res_col1, res_col2 = st.columns(2)
    with res_col1:
        st.metric(
            label="Estimated Survival Probability",
            value=f"{survival_prob:.1%}"
        )
    with res_col2:
        st.metric(
            label="Predicted Outcome",
            value="Likely Survived" if predicted_class == 1 else "Did Not Survive"
        )

    st.progress(min(max(survival_prob, 0.0), 1.0))

    st.caption(
        "Disclaimer: This interactive app uses a Decision Tree Classifier trained on historical Titanic passenger "
        "records (`pclass`, `sex`, `age`, `fare`). It is an educational machine learning demonstration only and not real-world advice."
    )

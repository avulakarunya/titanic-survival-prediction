
import streamlit as st
import pandas as pd
import joblib
from pathlib import Path

# Feature order used during model training
FEATURES = ["pclass", "sex", "age", "fare"]

# Page configuration
st.set_page_config(
    page_title="Titanic Survival Predictor",
    page_icon="🚢",
    layout="centered"
)

# Model file location
MODEL_PATH = Path(__file__).parent / "model.joblib"


# Load model once
@st.cache_resource
def load_model():
    if not MODEL_PATH.exists():
        raise FileNotFoundError("model.joblib is missing")

    return joblib.load(MODEL_PATH)


# App heading
st.title("🚢 Titanic Survival Predictor")

st.write(
    "Enter passenger details to estimate "
    "the survival probability."
)

st.divider()

# Input section
st.subheader("Passenger Details")

pclass = st.selectbox(
    "Ticket Class",
    [1, 2, 3]
)

sex = st.radio(
    "Sex",
    ["female", "male"],
    horizontal=True
)

age = st.slider(
    "Age",
    min_value=0,
    max_value=80,
    value=30
)

fare = st.slider(
    "Ticket Fare",
    min_value=0.0,
    max_value=512.0,
    value=30.0
)

st.divider()

# Prediction section
if st.button("Predict Survival", type="primary"):

    try:
        model = load_model()

        # Create one-row input DataFrame
        input_data = pd.DataFrame(
            [[pclass, sex, age, fare]],
            columns=FEATURES
        )

        # Calculate probabilities
        probabilities = model.predict_proba(input_data)[0]

        # Get probability for survived = 1
        classes = list(model.classes_)
        survived_index = classes.index(1)

        chance = probabilities[survived_index]

        # Display prediction
        st.subheader("Prediction Result")

        st.metric(
            "Estimated Chance of Survival",
            f"{chance:.1%}"
        )

        st.progress(float(chance))

        if chance >= 0.5:
            st.success("The model predicts the survived class.")
        else:
            st.warning("The model predicts the not-survived class.")

        st.caption(
            "This educational model uses historical Titanic "
            "passenger data. It is not a real-world prediction "
            "or advice."
        )

    except FileNotFoundError:
        st.error(
            "model.joblib is missing. Please add it to the project folder."
        )

    except Exception as error:
        st.error("Prediction could not be completed.")
        st.code(str(error))

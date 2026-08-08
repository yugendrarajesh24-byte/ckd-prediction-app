import streamlit as st
import pandas as pd

from utils.models import MODEL_DEFINITIONS
from utils.dataset_state import ensure_dataset_state

st.set_page_config(page_title="Prediction", page_icon="🔮", layout="wide")

st.title("🔮 Prediction")
ensure_dataset_state()

if st.session_state.prepared_data is None:
    st.warning("Please load a dataset first, then preprocess and train a model before predicting.")
    st.stop()

prepared = st.session_state.prepared_data
metadata = prepared["metadata"]
feature_columns = metadata["raw_feature_columns"]

st.subheader("Manual Patient Input")
input_data = {}
for column in feature_columns:
    if column == st.session_state.get("target_column", None):
        continue
    input_data[column] = st.text_input(column, value="")

if st.button("Predict"):
    try:
        if not any(value for value in input_data.values()):
            st.warning("Enter at least one feature value.")
            st.stop()

        input_df = pd.DataFrame([input_data])
        for col in input_df.columns:
            try:
                input_df[col] = pd.to_numeric(input_df[col])
            except Exception:
                pass

        model_name = st.session_state.selected_model_name or list(MODEL_DEFINITIONS.keys())[0]
        result = None
        for item in st.session_state.model_results:
            if item["model_name"] == model_name:
                result = item
                break

        if result is None:
            st.error("Please train a model first.")
            st.stop()

        model = result["model"]
        transformed = metadata["preprocessor"].transform(input_df)
        prediction = model.predict(transformed)[0]
        probability = model.predict_proba(transformed)[0][1]
        st.session_state.last_prediction = {"prediction": prediction, "probability": probability}

        label = "CKD" if prediction == 1 else "Not CKD"
        st.success(f"Prediction: {label}")
        st.metric("Prediction Probability", f"{probability * 100:.2f}%")
        if probability < 0.4:
            st.info("Risk Indicator: Low Risk")
        elif probability < 0.7:
            st.info("Risk Indicator: Medium Risk")
        else:
            st.warning("Risk Indicator: High Risk")

        st.session_state.prediction_results = pd.DataFrame([{"Prediction": label, "Probability": probability}])
    except Exception as exc:
        st.error(str(exc))

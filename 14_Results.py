import pandas as pd
import streamlit as st

from utils.dataset_state import ensure_dataset_state

st.set_page_config(page_title="Results", page_icon="📋", layout="wide")
st.title("📋 Results")
ensure_dataset_state()

if not st.session_state.model_results:
    st.warning("No model results available. Please train a model first.")
    st.stop()

selected_model_name = st.selectbox("Select model", [item["model_name"] for item in st.session_state.model_results])
selected_result = next(item for item in st.session_state.model_results if item["model_name"] == selected_model_name)
metrics = selected_result["metrics"]

st.subheader("Selected Algorithm")
st.write(selected_model_name)

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Accuracy", metrics["accuracy"])
with col2:
    st.metric("Precision", metrics["precision"])
with col3:
    st.metric("Recall", metrics["recall"])
with col4:
    st.metric("F1 Score", metrics["f1"])

st.metric("ROC-AUC", metrics["roc_auc"])
st.metric("Training Time", selected_result["training_time"])
st.metric("Prediction Time", selected_result["prediction_time"])

st.subheader("Confusion Matrix")
st.write(metrics["confusion_matrix"])

st.subheader("Prediction Table")
if st.session_state.prediction_results is not None:
    st.dataframe(st.session_state.prediction_results)
else:
    st.info("No predictions have been recorded yet.")

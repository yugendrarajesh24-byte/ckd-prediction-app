import streamlit as st

from utils.theme import apply_theme
from utils.dataset_state import ensure_dataset_state

st.set_page_config(
    page_title="CKD Prediction System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_theme()
ensure_dataset_state()

st.title("🧠 Chronic Kidney Disease Prediction System")
st.markdown("A professional, end-to-end Streamlit application for uploading CKD datasets, preprocessing data, training ML models, and predicting kidney disease risk.")

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Status", "Ready")
with col2:
    st.metric("Dataset", "Not Uploaded")
with col3:
    st.metric("Models", "7 Available")
with col4:
    st.metric("Prediction", "Manual / Batch")

st.markdown("### What this application does")
st.info("Upload a CKD dataset, preprocess it, train and compare models, inspect visual insights, and download reports or a trained model.")

st.markdown("### Quick start")
steps = [
    "1. Upload a CSV, XLS, XLSX, or ARFF dataset from the Upload Dataset page.",
    "2. Review the dataset and preprocessing summary.",
    "3. Train a model or compare all available algorithms.",
    "4. Make predictions manually or explore results and download a report.",
]
for step in steps:
    st.write(step)

st.markdown("### Included capabilities")
cols = st.columns(3)
with cols[0]:
    st.success("Dataset upload and inspection")
    st.success("Missing value handling and encoding")
with cols[1]:
    st.success("Model training and evaluation")
    st.success("Interactive charts and confusion matrices")
with cols[2]:
    st.success("Manual prediction and report download")
    st.success("Session-based workflow")

import streamlit as st
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata

st.set_page_config(page_title="Dashboard", page_icon="📊", layout="wide")

st.title("📊 Dashboard")
ensure_dataset_state()
st.markdown("Welcome to the Chronic Kidney Disease Prediction System dashboard.")

if get_dataset() is not None:
    dataset = get_dataset()
    dataset_info = get_dataset_metadata() or {}
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Dataset", dataset.shape[0])
    with col2:
        st.metric("Columns", dataset.shape[1])
    with col3:
        st.metric("Missing Values", int(dataset.isna().sum().sum()))
    with col4:
        st.metric("Target Column", dataset_info.get("class_attribute") or "Not selected")
else:
    st.warning("Please load a dataset first.")

st.markdown("### Model Summary")
if st.session_state.model_results:
    results = st.session_state.model_results
    best = max(results, key=lambda item: item["metrics"]["accuracy"])
    st.success(f"Best model: {best['model_name']} with accuracy {best['metrics']['accuracy']}")
else:
    st.info("Train models from the Model Training page to see a summary here.")

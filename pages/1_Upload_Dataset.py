import streamlit as st
import pandas as pd
import os

from utils.dataset_state import ensure_dataset_state

ensure_dataset_state()

st.title("📤 Upload CKD Dataset")

st.write("Upload your CKD dataset in CSV, XLS, XLSX, or ARFF format.")

uploaded_file = st.file_uploader(
    "Choose a dataset file",
    type=["csv", "xls", "xlsx", "arff"]
)

if uploaded_file is not None:

    file_name = uploaded_file.name
    st.success(f"Uploaded: {file_name}")

    try:
        if file_name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)

        elif file_name.endswith((".xls", ".xlsx")):
            df = pd.read_excel(uploaded_file)

        else:
            st.warning("ARFF file detected. ARFF support will be added next.")
            df = None

        if df is not None:
            st.session_state.dataset = df

            st.subheader("Dataset Preview")
            st.dataframe(df.head())

            st.write("Rows:", df.shape[0])
            st.write("Columns:", df.shape[1])

            st.success("Dataset loaded successfully!")

    except Exception as e:
        st.error(f"Error loading dataset: {e}")

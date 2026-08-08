import streamlit as st
import pandas as pd

from utils.dataset_state import ensure_dataset_state

ensure_dataset_state()

st.title("🧹 Data Preprocessing")

if st.session_state.dataset is None:
    st.warning("Please upload a dataset first from the Upload Dataset page.")
else:
    df = st.session_state.dataset.copy()

    st.subheader("Original Dataset")
    st.dataframe(df.head())

    st.write("Rows:", df.shape[0])
    st.write("Columns:", df.shape[1])

    st.subheader("Missing Values")
    missing = df.isnull().sum()
    st.dataframe(missing[missing > 0])

    if st.button("Handle Missing Values"):
        for col in df.columns:
            if df[col].dtype == "object":
                df[col] = df[col].fillna(df[col].mode()[0])
            else:
                df[col] = df[col].fillna(df[col].median())

        st.session_state.dataset = df

        st.success("Missing values handled successfully!")

        st.subheader("Processed Dataset")
        st.dataframe(df.head())

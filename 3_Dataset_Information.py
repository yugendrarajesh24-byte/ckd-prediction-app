import streamlit as st
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata

st.set_page_config(page_title="Dataset Information", page_icon="🧾", layout="wide")

st.title("🧾 Dataset Information")
ensure_dataset_state()

if get_dataset() is None:
    st.warning("Please load a dataset first.")
    st.stop()


df = get_dataset()
metadata = get_dataset_metadata() or {}

st.subheader("Dataset Summary")
st.caption(f"Dataset: {metadata.get('name', 'Uploaded dataset')} · Class attribute: {metadata.get('class_attribute') or 'Not selected'}")
st.dataframe(df.head(10))

col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric("Rows", df.shape[0])
with col2:
    st.metric("Columns", df.shape[1])
with col3:
    st.metric("Numeric Columns", int(df.select_dtypes(include=['number']).shape[1]))
with col4:
    st.metric("Categorical Columns", int(df.select_dtypes(exclude=['number']).shape[1]))

st.subheader("Missing Values")
st.bar_chart(df.isna().sum())

st.subheader("Column Names")
st.write(df.columns.tolist())

st.subheader("Data Types")
st.dataframe(df.dtypes.to_frame("dtype"))

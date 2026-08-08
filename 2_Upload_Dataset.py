import streamlit as st
from pathlib import Path

from utils.file_loader import load_dataset, load_dataset_path
from utils.dataset_state import discover_builtin_datasets, ensure_dataset_state, set_dataset
from utils.preprocessing import detect_target_column

st.set_page_config(page_title="Upload Dataset", page_icon="📤", layout="wide")

st.title("📤 Upload Dataset")
ensure_dataset_state()
st.markdown("Upload a CKD dataset in CSV, XLS, XLSX, or ARFF format.")

builtin_datasets = discover_builtin_datasets(Path(__file__).resolve().parents[1])
if builtin_datasets:
    st.subheader("Project datasets")
    selected_builtin = st.selectbox("Select an existing project dataset", builtin_datasets, format_func=lambda path: path.name)
    if st.button("Load selected project dataset"):
        try:
            df, file_name = load_dataset_path(str(selected_builtin))
            set_dataset(df, file_name, detect_target_column(df))
            st.success(f"Project dataset loaded: {file_name}")
        except Exception as exc:
            st.error(str(exc))

uploaded_file = st.file_uploader(
    "Choose a dataset file",
    type=["csv", "xls", "xlsx", "arff"],
    accept_multiple_files=False,
)

if uploaded_file is not None:
    try:
        df, file_name = load_dataset(uploaded_file)
        set_dataset(df, file_name, detect_target_column(df))
        st.success(f"Dataset uploaded successfully: {file_name}")
        st.info(f"Suggested class attribute: {st.session_state.target_column}. You can change it on the Data Preprocessing page.")

        st.subheader("Dataset Overview")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Dataset Name", file_name)
        with col2:
            st.metric("Rows", df.shape[0])
        with col3:
            st.metric("Columns", df.shape[1])
        with col4:
            st.metric("Missing Values", int(df.isna().sum().sum()))

        st.subheader("Preview")
        st.dataframe(df.head(10))

        st.subheader("Columns")
        st.write(df.columns.tolist())

        st.subheader("Missing Values")
        st.dataframe(df.isna().sum().to_frame("missing_values"))

        st.subheader("Data Types")
        st.dataframe(df.dtypes.to_frame("dtype"))

        st.subheader("Statistical Summary")
        st.dataframe(df.describe(include="all"))
    except Exception as exc:
        st.error(str(exc))

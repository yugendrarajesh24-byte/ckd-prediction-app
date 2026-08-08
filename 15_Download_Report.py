from io import BytesIO

import pandas as pd
import streamlit as st

from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata
from utils.report_generator import generate_evaluation_report

st.set_page_config(page_title="Download Report", page_icon="⬇️", layout="wide")
st.title("⬇️ Download Report")
ensure_dataset_state()

if st.session_state.model_results:
    results = st.session_state.model_results
    if st.button("Generate PDF Report"):
        dataset_info = get_dataset_metadata() or {}
        buffer = generate_evaluation_report(
            results,
            dataset_info.get("name", "Uploaded Dataset"),
            st.session_state.get("target_column", "target"),
        )
        st.download_button("Download Evaluation Report PDF", data=buffer, file_name="ckd_evaluation_report.pdf", mime="application/pdf")

    if st.session_state.prediction_results is not None:
        csv_buffer = BytesIO()
        st.session_state.prediction_results.to_csv(csv_buffer, index=False)
        st.download_button("Download Prediction Results CSV", data=csv_buffer.getvalue(), file_name="prediction_results.csv", mime="text/csv")

    current_dataset = get_dataset()
    processed_data = current_dataset.copy() if current_dataset is not None else pd.DataFrame()
    processed_buffer = BytesIO()
    processed_data.to_csv(processed_buffer, index=False)
    st.download_button("Download Processed Dataset CSV", data=processed_buffer.getvalue(), file_name="processed_dataset.csv", mime="text/csv")
else:
    st.warning("Train models before generating reports.")

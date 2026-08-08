import streamlit as st

st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")

st.title("ℹ️ About")
st.markdown("### Chronic Kidney Disease Prediction System")
st.markdown("This application demonstrates an end-to-end machine learning workflow for chronic kidney disease prediction using only Python and Streamlit.")

st.markdown("### Features")
features = [
    "Upload CSV, XLS, XLSX, and ARFF datasets",
    "Inspect dataset rows, columns, missing values, and types",
    "Preprocess data with missing value handling, encoding, scaling, and splitting",
    "Train and compare multiple classification algorithms",
    "Visualize class distribution, feature importance, confusion matrix, and ROC analysis",
    "Predict CKD risk from manual patient input",
    "Download reports and processed datasets",
]
for feature in features:
    st.write(f"- {feature}")

st.markdown("### Technology Stack")
st.write("Python, Streamlit, Pandas, NumPy, Scikit-learn, Plotly, Matplotlib, SciPy, ReportLab")

import streamlit as st

def ensure_dataset_state():
    if "dataset" not in st.session_state:
        st.session_state.dataset = None

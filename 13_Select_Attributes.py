import plotly.express as px
import streamlit as st

from utils.workbench import attribute_ranking
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata

st.set_page_config(page_title="Select Attributes | ML Workbench", page_icon="🎯", layout="wide")
st.title("Select Attributes")
ensure_dataset_state()
prepared = st.session_state.get("prepared_data")
if prepared is None:
    st.warning("Please load a dataset first, then run preprocessing before selecting attributes.")
    st.stop()
st.caption("Mutual Information ranking estimates how informative each preprocessed attribute is for the selected class.")
dataset_info = get_dataset_metadata() or {}
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", dataset_info.get("name", "Uploaded dataset"))
    c2.metric("Instances", len(prepared["y"]))
    c3.metric("Class attribute", prepared["metadata"]["target_column"])
    c4.metric("Candidate attributes", len(prepared["metadata"]["feature_names"]))
top_n = st.slider("Number of top attributes", 1, min(100, len(prepared["metadata"]["feature_names"])), min(20, len(prepared["metadata"]["feature_names"])))
if st.button("Rank attributes", type="primary"):
    try:
        with st.spinner("Calculating mutual information…"):
            st.session_state.attribute_ranking = attribute_ranking(prepared["X"], prepared["y"], prepared["metadata"]["feature_names"])
    except Exception as exc:
        st.error(str(exc))
ranking = st.session_state.get("attribute_ranking")
if ranking is not None:
    selected = ranking.head(top_n)
    cards = st.columns(3)
    cards[0].metric("Evaluator", "Mutual Information")
    cards[1].metric("Selected", len(selected))
    cards[2].metric("Removed", max(0, len(ranking) - len(selected)))
    tabs = st.tabs(["Ranking", "Selected Attributes", "Visualization"])
    with tabs[0]:
        st.dataframe(ranking, use_container_width=True, hide_index=True, height=420)
    with tabs[1]:
        st.dataframe(selected, use_container_width=True, hide_index=True)
        st.download_button("Export selected attributes", selected.to_csv(index=False).encode(), "selected_attributes.csv", "text/csv")
    with tabs[2]:
        st.plotly_chart(px.bar(selected.sort_values("Score"), x="Score", y="Attribute", orientation="h", title="Top attribute scores"), use_container_width=True)
    with st.expander("Weka-style Output"):
        output = f"=== Attribute Selection ===\nRelation: {dataset_info.get('name', 'Uploaded dataset')}\nInstances: {len(prepared['y'])}\nClass: {prepared['metadata']['target_column']}\nEvaluator: Mutual Information\nSearch method: Ranker\nSelected attributes: {len(selected)}\n\n=== Ranked attributes ===\n"
        output += "\n".join(f"{index + 1:>3}. {row.Attribute}: {row.Score:.6f}" for index, row in selected.iterrows())
        st.code(output, language="text")
        st.download_button("Download attribute-selection output", output, "attribute_selection_output.txt", "text/plain")

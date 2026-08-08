import streamlit as st
import plotly.express as px
from utils.dataset_state import ensure_dataset_state, get_dataset

from utils.plots import (
    plot_class_distribution,
    plot_confusion_matrix,
    plot_correlation_heatmap,
    plot_feature_importance,
    plot_missing_values,
    plot_model_comparison,
    plot_precision_recall_curve,
    plot_prediction_probability,
    plot_roc_curve,
    plot_interactive_decision_tree,
)

st.set_page_config(page_title="Visualizations", page_icon="📈", layout="wide")

st.title("📈 Visualizations")
ensure_dataset_state()

if get_dataset() is None:
    st.warning("Please load a dataset first.")
    st.stop()

df = get_dataset()

st.subheader("Visualize")
visual_tabs = st.tabs(["Scatter", "Histogram", "Box Plot", "Correlation"])
numeric_columns = df.select_dtypes(include=["number"]).columns.tolist()
with visual_tabs[0]:
    if len(numeric_columns) < 2:
        st.info("Scatter plots require at least two numeric attributes.")
    else:
        col1, col2, col3 = st.columns(3)
        x_attr = col1.selectbox("X attribute", numeric_columns, key="viz_x")
        y_attr = col2.selectbox("Y attribute", numeric_columns, index=min(1, len(numeric_columns) - 1), key="viz_y")
        color_attr = col3.selectbox("Color", ["None"] + df.columns.tolist(), key="viz_color")
        st.plotly_chart(px.scatter(df, x=x_attr, y=y_attr, color=None if color_attr == "None" else color_attr, title=f"{y_attr} vs {x_attr}"), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
with visual_tabs[1]:
    column = st.selectbox("Attribute", df.columns.tolist(), key="hist_attr")
    st.plotly_chart(px.histogram(df, x=column, color=st.session_state.get("target_column") if st.session_state.get("target_column") in df.columns else None, title=f"Distribution of {column}"), use_container_width=True)
with visual_tabs[2]:
    if not numeric_columns:
        st.info("Box plots require numeric attributes.")
    else:
        column = st.selectbox("Numeric attribute", numeric_columns, key="box_attr")
        class_attr = st.session_state.get("target_column")
        st.plotly_chart(px.box(df, x=class_attr if class_attr in df.columns else None, y=column, color=class_attr if class_attr in df.columns else None, title=f"{column} by class"), use_container_width=True)
with visual_tabs[3]:
    if len(numeric_columns) < 2:
        st.info("Correlation needs at least two numeric attributes.")
    else:
        st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)

st.divider()
st.subheader("Model Visualizations")

if st.session_state.prepared_data is not None and st.session_state.model_results:
    result = st.session_state.model_results[0]
    st.plotly_chart(plot_class_distribution(df.iloc[:, -1]), use_container_width=True)
    st.plotly_chart(plot_missing_values(df), use_container_width=True)
    st.plotly_chart(plot_correlation_heatmap(df), use_container_width=True)
    st.plotly_chart(plot_feature_importance(result["model"], st.session_state.prepared_data["metadata"]["feature_names"]), use_container_width=True)
    st.plotly_chart(
        plot_confusion_matrix(result["metrics"]["confusion_matrix"], st.session_state.prepared_data["metadata"]["target_classes"]),
        use_container_width=True,
    )
    tree_results = [item for item in st.session_state.model_results if item["model_name"].startswith("Decision Tree")]
    if tree_results:
        st.subheader("Interactive Weka-Style Tree")
        tree_name = st.selectbox("Choose a decision tree", [item["model_name"] for item in tree_results], key="visual_tree_model")
        tree_result = next(item for item in tree_results if item["model_name"] == tree_name)
        st.plotly_chart(
            plot_interactive_decision_tree(
                tree_result["model"],
                st.session_state.prepared_data["metadata"]["feature_names"],
                st.session_state.prepared_data["metadata"]["target_classes"],
            ),
            use_container_width=True,
            config={"scrollZoom": True, "displaylogo": False},
        )
    if st.session_state.last_prediction is not None:
        st.plotly_chart(plot_prediction_probability([st.session_state.last_prediction["probability"]]), use_container_width=True)
else:
    st.info("Train a model to unlock the advanced visualization charts.")

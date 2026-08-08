import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

from utils.workbench import run_kmeans
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata

st.set_page_config(page_title="Cluster | ML Workbench", page_icon="🔵", layout="wide")
st.title("Cluster")
ensure_dataset_state()
prepared = st.session_state.get("prepared_data")
if prepared is None:
    st.warning("Please load a dataset first, then run preprocessing before clustering.")
    st.stop()

df, metadata = get_dataset(), prepared["metadata"]
dataset_info = get_dataset_metadata() or {}
if len(df) < 2:
    st.error("Clustering requires at least two instances.")
    st.stop()
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", dataset_info.get("name", "Uploaded dataset"))
    c2.metric("Instances", len(df))
    c3.metric("Encoded attributes", prepared["X"].shape[1])
    c4.metric("Numeric source attributes", len(metadata["numeric_features"]))

left, right = st.columns([1, 2])
with left:
    st.subheader("SimpleKMeans setup")
    k = st.number_input("Number of clusters (K)", 2, max(2, len(df)), min(3, len(df)))
    max_iter = st.number_input("Maximum iterations", 10, 2000, 300)
    seed = st.number_input("Random seed", 0, value=42)
    run = st.button("Run SimpleKMeans", type="primary", use_container_width=True)
with right:
    st.info("K-Means uses the existing preprocessed feature matrix. The uploaded dataset remains unchanged.")
    st.write("**Distance metric:** Euclidean (scikit-learn SimpleKMeans equivalent)")

if run:
    try:
        with st.spinner("Computing clusters…"):
            st.session_state.workbench_cluster = run_kmeans(prepared["X"], int(k), int(max_iter), int(seed))
        st.success("Clustering complete.")
    except Exception as exc:
        st.error(str(exc))

result = st.session_state.get("workbench_cluster")
if result:
    labels = result["labels"]
    sizes = pd.Series(labels).value_counts().sort_index()
    st.divider()
    st.subheader("Results — SimpleKMeans")
    cards = st.columns(4)
    cards[0].metric("Clusters", result["model"].n_clusters)
    cards[1].metric("Instances", len(labels))
    cards[2].metric("Iterations", result["model"].n_iter_)
    cards[3].metric("Execution", f"{result['time']:.3f}s")
    st.caption(f"Within-cluster sum of squared errors (inertia): {result['model'].inertia_:.4f}")
    tabs = st.tabs(["Summary", "Cluster Assignments", "Centroids", "Cluster Visualization", "Statistics"])
    with tabs[0]:
        summary = pd.DataFrame({"Cluster": [f"Cluster {x}" for x in sizes.index], "Instances": sizes.values, "Percentage": (sizes.values / len(labels) * 100).round(2)})
        st.dataframe(summary, use_container_width=True, hide_index=True)
    with tabs[1]:
        assignments = pd.DataFrame({"Instance": np.arange(1, len(labels) + 1), "Cluster": [f"Cluster {x}" for x in labels], "Distance": result["distances"].round(4)})
        cluster_filter = st.multiselect("Filter clusters", assignments["Cluster"].unique(), default=assignments["Cluster"].unique())
        shown = assignments[assignments["Cluster"].isin(cluster_filter)]
        st.dataframe(shown, use_container_width=True, hide_index=True, height=420)
        st.download_button("Export cluster assignments", shown.to_csv(index=False).encode(), "cluster_assignments.csv", "text/csv")
    with tabs[2]:
        centroids = pd.DataFrame(result["model"].cluster_centers_.T, index=metadata["feature_names"], columns=[f"Cluster {i}" for i in range(result["model"].n_clusters)])
        st.dataframe(centroids, use_container_width=True, height=420)
    with tabs[3]:
        numeric = metadata["numeric_features"]
        if len(numeric) < 2:
            st.info("Cluster scatter plot requires at least two numeric source attributes.")
        else:
            x_col, y_col = st.columns(2)
            x_name = x_col.selectbox("X attribute", numeric, key="cluster_x")
            y_name = y_col.selectbox("Y attribute", numeric, index=min(1, len(numeric) - 1), key="cluster_y")
            jitter = st.slider("Jitter", 0.0, 0.20, 0.0, 0.01)
            plot_data = df[[x_name, y_name]].copy()
            if jitter:
                rng = np.random.default_rng(42)
                plot_data[x_name] = pd.to_numeric(plot_data[x_name], errors="coerce") + rng.normal(0, jitter, len(plot_data))
                plot_data[y_name] = pd.to_numeric(plot_data[y_name], errors="coerce") + rng.normal(0, jitter, len(plot_data))
            plot_data["Cluster"] = [f"Cluster {value}" for value in labels]
            plot_data["Instance"] = np.arange(1, len(plot_data) + 1)
            st.plotly_chart(px.scatter(plot_data, x=x_name, y=y_name, color="Cluster", hover_data=["Instance"], title="Cluster Visualize"), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
    with tabs[4]:
        st.bar_chart(sizes)
        st.caption("Cluster size distribution")
    with st.expander("Weka-style Clusterer Output"):
        output = f"=== Run information ===\nScheme: SimpleKMeans\nRelation: {dataset_info.get('name', 'Uploaded dataset')}\nInstances: {len(labels)}\nClusters: {result['model'].n_clusters}\nIterations: {result['model'].n_iter_}\nWithin cluster SSE: {result['model'].inertia_:.6f}\n\n=== Clustered Instances ===\n"
        output += "\n".join(f"Cluster {cluster}: {count} ({count / len(labels) * 100:.2f}%)" for cluster, count in sizes.items())
        st.code(output, language="text")
        st.download_button("Download clusterer output", output, "weka_clusterer_output.txt", "text/plain")

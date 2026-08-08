import pandas as pd
import streamlit as st

from utils.file_loader import load_dataset
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata
from utils.plots import plot_interactive_decision_tree, plot_precision_recall_workbench, plot_roc_threshold, plot_workbench_confusion_matrix
from utils.workbench import CLASSIFIERS, curve_data, run_classifier

st.set_page_config(page_title="Classify | ML Workbench", page_icon="🤖", layout="wide")
st.title("Classify")
st.caption("A modern Weka-inspired classifier workspace. Results always use actual model predictions.")
ensure_dataset_state()
prepared = st.session_state.get("prepared_data")
if prepared is None:
    st.warning("Please load a dataset first, then run preprocessing before classification.")
    st.stop()

metadata = prepared["metadata"]
dataset = get_dataset()
dataset_info = get_dataset_metadata() or {}
with st.container(border=True):
    a, b, c, d, e = st.columns(5)
    a.metric("Dataset", dataset_info.get("name", "Uploaded dataset"))
    b.metric("Instances", len(prepared["y"]))
    c.metric("Attributes", len(metadata["feature_names"]))
    d.metric("Missing values", int(dataset.isna().sum().sum()))
    e.metric("Class", metadata["target_column"])

left, right = st.columns([1, 2])
with left:
    st.subheader("Classifier setup")
    algorithm = st.selectbox("Algorithm", list(CLASSIFIERS))
    evaluation = st.selectbox("Evaluation method", ["Cross-validation", "Percentage split", "Use training set", "Supplied test set"])
    folds = st.slider("Cross-validation folds", 2, 15, 10, disabled=evaluation != "Cross-validation")
    split_percent = st.slider("Training percentage", 50, 90, 75, disabled=evaluation != "Percentage split")
    seed = st.number_input("Random seed", min_value=0, value=42)
    params = {"seed": int(seed)}
    if algorithm in {"ID3 (Entropy Tree)", "J48 (Pruned Tree)"}:
        max_depth = st.number_input("Maximum tree depth (0 = unlimited)", 0, 100, 0)
        params["max_depth"] = None if max_depth == 0 else int(max_depth)
    if algorithm == "J48 (Pruned Tree)":
        params["min_samples_leaf"] = st.number_input("Minimum samples per leaf", 1, 100, 2)
    if algorithm == "KNN (IBk)":
        params["n_neighbors"] = st.number_input("K neighbors", 1, 50, 5)
    if algorithm == "Random Forest":
        params["n_estimators"] = st.number_input("Number of trees", 10, 1000, 120, step=10)
    supplied = None
    if evaluation == "Supplied test set":
        test_file = st.file_uploader("Supplied test dataset", type=["csv", "xls", "xlsx", "arff"])
        if test_file is not None:
            try:
                test_df, _ = load_dataset(test_file)
                if metadata["target_column"] not in test_df:
                    raise ValueError(f"Test data must contain '{metadata['target_column']}'.")
                X_supplied = metadata["preprocessor"].transform(test_df[metadata["raw_feature_columns"]])
                y_supplied = metadata["target_encoder"].transform(test_df[metadata["target_column"]].astype(str))
                supplied = (X_supplied, y_supplied)
            except Exception as exc:
                st.error(f"Test data is incompatible: {exc}")
    run = st.button("Run classifier", type="primary", use_container_width=True)
with right:
    st.subheader("Dataset summary")
    st.write(f"**Class distribution:** {dataset[metadata['target_column']].value_counts().to_dict()}")
    st.write(f"**Numeric attributes:** {len(metadata['numeric_features'])} · **Nominal attributes:** {len(metadata['categorical_features'])}")
    st.info("Choose a classifier and evaluation method, then run it. The original uploaded dataset is never modified.")

if run:
    try:
        with st.spinner(f"Running {algorithm}…"):
            result = run_classifier(algorithm, prepared["X"], prepared["y"], params, evaluation, folds, 1 - split_percent / 100, supplied)
        st.session_state.workbench_classification = result
        st.success("Classifier run completed.")
    except Exception as exc:
        st.error(str(exc))

result = st.session_state.get("workbench_classification")
if result:
    names = metadata["target_classes"]
    summary = result["summary"]
    st.divider()
    st.subheader(f"Results — {result['name']}")
    cards = st.columns(5)
    cards[0].metric("Accuracy", f"{summary['accuracy'] * 100:.2f}%")
    cards[1].metric("Error", f"{summary['error'] * 100:.2f}%")
    cards[2].metric("Kappa", f"{summary['kappa']:.4f}")
    cards[3].metric("RMSE", f"{summary['rmse']:.4f}")
    cards[4].metric("Execution", f"{summary['time']:.3f}s")
    tabs = st.tabs(["Summary", "Detailed Accuracy", "Confusion Matrix", "ROC / Threshold", "Precision-Recall", "Predictions", "Visualization", "Model Details"])
    with tabs[0]:
        st.json({"dataset": getattr(dataset, "name", "Uploaded dataset"), "algorithm": result["name"], "parameters": result["params"], "evaluation": result["evaluation"], "folds": result["folds"] if result["evaluation"] == "Cross-validation" else "N/A", "class_attribute": metadata["target_column"], "correct": summary["correct"], "incorrect": summary["incorrect"], "instances": summary["instances"], "MAE": summary["mae"], "RMSE": summary["rmse"]})
    with tabs[1]:
        detail = result["details"].copy()
        detail["Class"] = detail["Class"].map(lambda value: names[int(value)] if isinstance(value, (int, float)) and not pd.isna(value) else value)
        st.dataframe(detail, use_container_width=True, hide_index=True)
    with tabs[2]:
        as_percentage = st.toggle("Show percentages", key="cm_percentage")
        labels = [names[int(label)] for label in result["labels"]]
        st.plotly_chart(plot_workbench_confusion_matrix(result["confusion_matrix"], labels, as_percentage), use_container_width=True)
    with tabs[3]:
        class_id = st.selectbox("Positive class", result["labels"].tolist(), format_func=lambda item: names[int(item)], key="roc_class")
        table, curve = curve_data(result, int(class_id))
        if curve is None:
            st.info("N/A — ROC requires probability or decision scores and both outcomes for the selected class.")
        else:
            st.plotly_chart(plot_roc_threshold(curve, names[int(class_id)]), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
            with st.expander("Threshold points"):
                st.dataframe(table, use_container_width=True, hide_index=True)
    with tabs[4]:
        class_id = st.selectbox("Positive class", result["labels"].tolist(), format_func=lambda item: names[int(item)], key="pr_class")
        _, curve = curve_data(result, int(class_id))
        if curve is None:
            st.info("N/A — precision-recall data is unavailable for this run.")
        else:
            st.plotly_chart(plot_precision_recall_workbench(curve, names[int(class_id)]), use_container_width=True)
    with tabs[5]:
        prediction_df = pd.DataFrame({"Instance": result["indices"] + 1, "Actual": [names[int(x)] for x in result["y_true"]], "Predicted": [names[int(x)] for x in result["y_pred"]]})
        prediction_df["Correct"] = prediction_df["Actual"] == prediction_df["Predicted"]
        prediction_df["Confidence"] = result["scores"].max(axis=1) if result["scores"] is not None else pd.NA
        errors_only = st.toggle("Show errors only", key="errors_only")
        shown = prediction_df.loc[~prediction_df["Correct"]] if errors_only else prediction_df
        st.dataframe(shown, use_container_width=True, hide_index=True)
        st.download_button("Export predictions CSV", shown.to_csv(index=False).encode(), "classifier_predictions.csv", "text/csv")
    with tabs[6]:
        if result["name"] in {"ID3 (Entropy Tree)", "J48 (Pruned Tree)", "Decision Stump"}:
            st.plotly_chart(plot_interactive_decision_tree(result["model"], metadata["feature_names"], names), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
            st.caption("Use Plotly's home button to fit the full tree, drag to pan, and use the mouse wheel to zoom.")
        elif result["name"] == "KNN (IBk)":
            numeric = metadata["numeric_features"]
            if len(numeric) < 2:
                st.info("Feature-space visualization requires at least two numeric source attributes.")
            else:
                import plotly.express as px
                x_name, y_name = st.columns(2)
                x_name = x_name.selectbox("X feature", numeric, key="knn_x")
                y_name = y_name.selectbox("Y feature", numeric, index=min(1, len(numeric) - 1), key="knn_y")
                view = dataset[[x_name, y_name, metadata["target_column"]]].copy()
                view["Instance"] = range(1, len(view) + 1)
                selected_index = st.selectbox("Inspect evaluated instance", result["indices"].tolist(), format_func=lambda value: f"Instance {value + 1}", key="knn_instance")
                st.plotly_chart(px.scatter(view, x=x_name, y=y_name, color=metadata["target_column"], hover_data=["Instance"], title="KNN feature space"), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
                try:
                    distances, _ = result["model"].kneighbors(prepared["X"][selected_index:selected_index + 1], n_neighbors=result["model"].n_neighbors)
                    st.dataframe(pd.DataFrame({"Neighbor rank": range(1, len(distances[0]) + 1), "Distance": distances[0]}), hide_index=True, use_container_width=True)
                except Exception as exc:
                    st.info(f"Nearest-neighbor distances are unavailable for this evaluation run: {exc}")
        elif result["name"] == "Naive Bayes":
            if result["scores"] is None:
                st.info("N/A — this model did not provide class probabilities.")
            else:
                import plotly.express as px
                row = st.selectbox("Inspect evaluated prediction", list(range(len(result["y_true"]))), format_func=lambda value: f"Instance {result['indices'][value] + 1}", key="nb_instance")
                probabilities = pd.DataFrame({"Class": names, "Probability": result["scores"][row]})
                st.plotly_chart(px.bar(probabilities, x="Class", y="Probability", range_y=[0, 1], title="Class probability distribution"), use_container_width=True)
        elif result["name"] == "Random Forest":
            import plotly.express as px
            importance = pd.DataFrame({"Feature": metadata["feature_names"], "Importance": result["model"].feature_importances_}).sort_values("Importance", ascending=False).head(20)
            st.plotly_chart(px.bar(importance, x="Importance", y="Feature", orientation="h", title="Feature importance"), use_container_width=True)
            selected_tree = st.slider("Inspect forest tree", 1, len(result["model"].estimators_), 1)
            st.plotly_chart(plot_interactive_decision_tree(result["model"].estimators_[selected_tree - 1], metadata["feature_names"], names), use_container_width=True, config={"scrollZoom": True, "displaylogo": False})
        else:
            st.info("This algorithm has no tree structure. Use the ROC, probability, and prediction tabs for its supported views.")
    with tabs[7]:
        model = result["model"]
        if hasattr(model, "tree_"):
            st.json({"nodes": int(model.tree_.node_count), "leaves": int(model.tree_.n_leaves), "depth": int(model.tree_.max_depth)})
        elif result["name"] == "KNN (IBk)":
            st.json({"k": model.n_neighbors, "training_instances": len(model._y), "distance_metric": str(model.metric)})
        elif result["name"] == "Random Forest":
            st.json({"trees": len(model.estimators_), "features": model.n_features_in_})
        elif result["name"] == "Naive Bayes":
            st.json({"class_priors": model.class_prior_.tolist()})
        else:
            st.write(repr(model))
    with st.expander("Weka-style Output"):
        output = f"=== Run information ===\nScheme: {result['name']}\nRelation: {getattr(dataset, 'name', 'Uploaded dataset')}\nInstances: {summary['instances']}\nTest mode: {result['evaluation']}\n\n=== Summary ===\nCorrectly Classified Instances  {summary['correct']}\nIncorrectly Classified Instances {summary['incorrect']}\nKappa statistic {summary['kappa']:.4f}\nMean absolute error {summary['mae']:.4f}\nRoot mean squared error {summary['rmse']:.4f}\n"
        st.code(output, language="text")
        st.download_button("Download output", output, "weka_classifier_output.txt", "text/plain")

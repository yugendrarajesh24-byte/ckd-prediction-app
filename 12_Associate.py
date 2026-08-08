import plotly.express as px
import streamlit as st

from utils.workbench import apriori_rules
from utils.dataset_state import ensure_dataset_state, get_dataset, get_dataset_metadata

st.set_page_config(page_title="Associate | ML Workbench", page_icon="🔗", layout="wide")
st.title("Associate")
ensure_dataset_state()
df = get_dataset()
dataset_info = get_dataset_metadata() or {}
if df is None:
    st.warning("Please load a dataset first.")
    st.stop()
st.caption("Apriori converts each row into attribute=value items. Results use the uploaded data directly and do not alter it.")
with st.container(border=True):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Dataset", dataset_info.get("name", "Uploaded dataset"))
    c2.metric("Instances", len(df))
    c3.metric("Attributes", len(df.columns))
    c4.metric("Missing values", int(df.isna().sum().sum()))

left, right = st.columns([1, 2])
with left:
    columns = st.multiselect("Attributes", df.columns.tolist(), default=df.columns.tolist()[:min(5, len(df.columns))])
    support = st.slider("Minimum support", 0.01, 1.0, 0.10, 0.01)
    confidence = st.slider("Minimum confidence", 0.01, 1.0, 0.60, 0.01)
    rule_limit = st.slider("Number of rules", 1, 100, 20)
    run = st.button("Run Apriori", type="primary", use_container_width=True)
with right:
    st.info("Rules are limited to itemsets of up to three items to keep this interactive web workspace responsive.")

if run:
    if len(columns) < 2:
        st.error("Select at least two attributes.")
    else:
        with st.spinner("Finding association rules…"):
            st.session_state.workbench_association = apriori_rules(df, columns, support, confidence, rule_limit)
        st.success("Association analysis complete.")

rules = st.session_state.get("workbench_association")
if rules is not None:
    st.divider()
    st.subheader("Results — Apriori")
    cards = st.columns(3)
    cards[0].metric("Rules generated", len(rules))
    cards[1].metric("Minimum support", f"{support:.2f}")
    cards[2].metric("Minimum confidence", f"{confidence:.2f}")
    tabs = st.tabs(["Rules", "Rule Statistics", "Visualization"])
    with tabs[0]:
        query = st.text_input("Search rules")
        shown = rules[rules["Rule"].str.contains(query, case=False, na=False)] if query else rules
        st.dataframe(shown, use_container_width=True, hide_index=True, height=420)
        st.download_button("Export rules CSV", shown.to_csv(index=False).encode(), "apriori_rules.csv", "text/csv")
    with tabs[1]:
        st.dataframe(rules.describe().T, use_container_width=True)
    with tabs[2]:
        if rules.empty:
            st.info("No rules meet the selected support and confidence values.")
        else:
            st.plotly_chart(px.scatter(rules, x="Support", y="Confidence", size="Lift", color="Lift", hover_name="Rule", title="Support vs Confidence"), use_container_width=True)
    with st.expander("Weka-style Association Output"):
        output = f"=== Association Rules ===\nScheme: Apriori\nRelation: {dataset_info.get('name', 'Uploaded dataset')}\nInstances: {len(df)}\nMinimum support: {support:.4f}\nMinimum confidence: {confidence:.4f}\nRules generated: {len(rules)}\n\n"
        output += "\n".join(f"{index + 1}. {row.Rule}\n   support={row.Support:.4f}, confidence={row.Confidence:.4f}, lift={row.Lift:.4f}" for index, row in rules.iterrows())
        st.code(output, language="text")
        st.download_button("Download association output", output, "weka_association_output.txt", "text/plain")

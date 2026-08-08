import streamlit as st
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report

from utils.dataset_state import ensure_dataset_state

ensure_dataset_state()

st.title("🤖 Model Training")

if st.session_state.dataset is None:
    st.warning("Please upload and preprocess a dataset first.")
else:
    df = st.session_state.dataset.copy()

    st.subheader("Training Dataset")
    st.dataframe(df.head())

    target = st.selectbox(
        "Select Target Column",
        df.columns
    )

    if st.button("Train Model"):

        X = df.drop(columns=[target])
        y = df[target]

        # Encode categorical columns
        for col in X.columns:
            if X[col].dtype == "object":
                encoder = LabelEncoder()
                X[col] = encoder.fit_transform(X[col].astype(str))

        # Encode target if categorical
        if y.dtype == "object":
            target_encoder = LabelEncoder()
            y = target_encoder.fit_transform(y.astype(str))

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        model = RandomForestClassifier(
            n_estimators=100,
            random_state=42
        )

        model.fit(X_train, y_train)

        predictions = model.predict(X_test)

        accuracy = accuracy_score(y_test, predictions)

        st.session_state.model = model
        st.session_state.accuracy = accuracy

        st.success("Model trained successfully!")

        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

        st.subheader("Classification Report")

        report = classification_report(
            y_test,
            predictions,
            output_dict=True
        )

        st.dataframe(
            pd.DataFrame(report).transpose()
        )

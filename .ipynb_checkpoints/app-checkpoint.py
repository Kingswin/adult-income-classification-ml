import streamlit as st
import pandas as pd
import numpy as np
import joblib

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    classification_report,
    confusion_matrix
)

st.set_page_config(
    page_title="Adult Income Classification",
    page_icon="📊",
    layout="wide"
)

st.title("Adult Income Classification")

st.write(
    "Machine Learning application for predicting whether annual income "
    "is <=50K or >50K."
)


# Load model
# Available models

MODEL_PATHS = {
    "Logistic Regression": "model/logistic_regression_pipeline.joblib",
    "Decision Tree": "model/decision_tree_pipeline.joblib",
    "K-Nearest Neighbour": "model/knn_pipeline.joblib",
    "Gaussian Naive Bayes": "model/naive_bayes_pipeline.joblib",
    "Random Forest": "model/random_forest_pipeline.joblib"
}


# Model selection
st.subheader("Model Selection")

selected_model_name = st.selectbox(
    "Select a classification model",
    list(MODEL_PATHS.keys()),
    index=4
)


@st.cache_resource
def load_model(model_path):
    return joblib.load(model_path)


model = load_model(
    MODEL_PATHS[selected_model_name]
)

st.success(
    f"{selected_model_name} model loaded successfully."
)

st.subheader("Model Information")

st.write(f"**Model:** {selected_model_name}")
st.write("**Task:** Binary Classification")
st.write("**Dataset:** Adult Income Dataset")
st.write("**Target:** Income")
st.write("**Classes:** <=50K and >50K")

# Upload CSV
st.header("Upload Test Dataset")

uploaded_file = st.file_uploader(
    "Upload a CSV file",
    type=["csv"]
)


# Prediction Summary of Uploaded file
if uploaded_file is not None:

    # Read CSV
    test_data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Dataset")

    st.write("Dataset shape:", test_data.shape)

    st.dataframe(test_data.head())


    # Validate columns
    required_columns = [
        "age",
        "workclass",
        "fnlwgt",
        "education",
        "education-num",
        "marital-status",
        "occupation",
        "relationship",
        "race",
        "sex",
        "capital-gain",
        "capital-loss",
        "hours-per-week",
        "native-country",
        "income"
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in test_data.columns
    ]

    if missing_columns:

        st.error(
            f"Invalid CSV. Missing columns: {missing_columns}"
        )

        st.stop()


    st.success("CSV structure validated successfully.")


    # Separate features and target
    X_uploaded = test_data.drop(
        columns=["income"]
    )

    y_uploaded = test_data["income"]


    st.write("Feature shape:", X_uploaded.shape)

    st.write("Target shape:", y_uploaded.shape)


    # Generate predictions
    predictions = model.predict(
        X_uploaded
    )

    probabilities = model.predict_proba(
        X_uploaded
    )[:, 1]


    st.success(
        "Predictions generated successfully."
    )


    # Prediction summary
    prediction_counts = pd.Series(
        predictions
    ).value_counts()


    st.subheader("Prediction Summary")


    col1, col2 = st.columns(2)


    with col1:

        st.metric(
            "Predicted <=50K",
            int(prediction_counts.get(0, 0))
        )


    with col2:

        st.metric(
            "Predicted >50K",
            int(prediction_counts.get(1, 0))
        )


    # Evaluation metrics
    accuracy = accuracy_score(
        y_uploaded,
        predictions
    )

    auc = roc_auc_score(
        y_uploaded,
        probabilities
    )

    precision = precision_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        y_uploaded,
        predictions,
        zero_division=0
    )

    mcc = matthews_corrcoef(
        y_uploaded,
        predictions
    )


    st.subheader(
        "Model Evaluation Metrics"
    )


    col1, col2, col3 = st.columns(3)


    with col1:

        st.metric(
            "Accuracy",
            f"{accuracy:.4f}"
        )

        st.metric(
            "Precision",
            f"{precision:.4f}"
        )


    with col2:

        st.metric(
            "AUC",
            f"{auc:.4f}"
        )

        st.metric(
            "Recall",
            f"{recall:.4f}"
        )


    with col3:

        st.metric(
            "F1 Score",
            f"{f1:.4f}"
        )

        st.metric(
            "MCC",
            f"{mcc:.4f}"
        )

    st.subheader("Final Model Performance")

    performance_data = {
        "Metric": [
            "Accuracy",
            "AUC",
            "Precision",
            "Recall",
            "F1 Score",
            "MCC"
        ],
        "Score": [
            accuracy,
            auc,
            precision,
            recall,
            f1,
            mcc
        ]
    }
    
    performance_df = pd.DataFrame(performance_data)
    
    st.dataframe(
        performance_df.style.format({
            "Score": "{:.4f}"
        }),
        use_container_width=True
    )


    # Classification report
    st.subheader(
        "Classification Report"
    )


    report = classification_report(
        y_uploaded,
        predictions,
        target_names=["<=50K", ">50K"],
        output_dict=True,
        zero_division=0
    )


    report_df = pd.DataFrame(
        report
    ).transpose()


    st.dataframe(
        report_df.style.format({
            "precision": "{:.4f}",
            "recall": "{:.4f}",
            "f1-score": "{:.4f}"
        })
    )


    # Confusion matrix
    st.subheader(
        "Confusion Matrix"
    )


    cm = confusion_matrix(
        y_uploaded,
        predictions
    )


    cm_df = pd.DataFrame(
        cm,
        index=["Actual <=50K", "Actual >50K"],
        columns=["Predicted <=50K", "Predicted >50K"]
    )


    st.dataframe(
        cm_df
    )


    # Confusion matrix visualization
    st.subheader(
        "Confusion Matrix Visualization"
    )


    import matplotlib.pyplot as plt
    import seaborn as sns


    fig, ax = plt.subplots(
        figsize=(6, 5)
    )


    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["<=50K", ">50K"],
        yticklabels=["<=50K", ">50K"],
        ax=ax
    )


    ax.set_xlabel(
        "Predicted Income"
    )

    ax.set_ylabel(
        "Actual Income"
    )

    ax.set_title(
        f"{selected_model_name} Confusion Matrix"
    )


    st.pyplot(fig)


    # Prediction results
    st.subheader(
        "Prediction Results"
    )


    results_df = X_uploaded.copy()


    results_df["Actual Income"] = (
        y_uploaded.values
    )


    results_df["Predicted Income"] = np.where(
        predictions == 1,
        ">50K",
        "<=50K"
    )


    results_df["Probability >50K"] = (
        probabilities
    )


    st.dataframe(
        results_df
    )


    # Download predictions
    csv_results = results_df.to_csv(
        index=False
    )


    st.download_button(
        label="Download Prediction Results",
        data=csv_results,
        file_name="income_predictions.csv",
        mime="text/csv"
    )
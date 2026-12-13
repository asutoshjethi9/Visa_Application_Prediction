import os
import json
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from data import load_csv
from metrics import scores

st.set_page_config(page_title="Visa Approval", page_icon="📊", layout="wide")
st.title("Visa Decision")
st.caption("US work-visa application data")
DATA_PATH = "Visadataset.csv"
MODEL_DIR = "saved_models"
MODEL_FILES = {
    "Logistic Regression": "logistic_regression.joblib",
    "Decision Tree": "decision_tree.joblib",
    "Random Forest": "random_forest.joblib",
    "Gradient Boosting": "gradient_boosting.joblib"
}

@st.cache_data
def get_dataset(path):
    return load_csv(path)

@st.cache_resource
def get_model(path, modified):
    return joblib.load(path)


def model_exists():
    return all(os.path.isfile(os.path.join(MODEL_DIR, filename)) for filename in MODEL_FILES.values())

if not os.path.isfile(DATA_PATH):
    st.error("Visadataset.csv is missing. Keep it in the same folder as app.py.")
    st.stop()

try:
    rows, y = get_dataset(DATA_PATH)
except Exception as exc:
    st.error(f"Dataset loading failed: {exc}")
    st.stop()

df = pd.DataFrame(rows)
with st.sidebar:
    st.header("Model controls")
    if model_exists():
        st.success("Saved models found")
    else:
        st.warning("Models have not been trained yet")
    #st.markdown("Run `python train_models.py` in the project terminal to train and save all four models.")
    if st.button("Refresh saved model list"):
        st.cache_resource.clear()
        st.rerun()
    selected_model = st.selectbox("Choose saved model", list(MODEL_FILES))
    threshold = st.slider("Prediction threshold", 0.10, 0.90, 0.50, 0.01)

if not model_exists():
    st.title("Model training required")
    st.info("First train and save the models. This is a one-time step unless you change the dataset or model code.")
    st.code("python train_models.py", language="powershell")
    st.stop()

model_path = os.path.join(MODEL_DIR, MODEL_FILES[selected_model])
try:
    payload = get_model(model_path, os.path.getmtime(model_path))
except Exception as exc:
    st.error(f"Could not load saved model: {exc}")
    st.stop()

model = payload["model"]
builder = payload["feature_builder"]
p_test = np.asarray(payload["test_probabilities"])
y_test = np.asarray(payload["test_labels"])
metric = scores(y_test, p_test, threshold)

m1, m2, m3, m4 = st.columns(4)
m1.metric("Dataset applications", f"{len(rows):,}")
m2.metric("Test accuracy", f"{metric['accuracy'] * 100:.1f}%")
m3.metric("ROC AUC", f"{metric['auc']:.3f}")
m4.metric("Log loss", f"{metric['log_loss']:.3f}")
st.caption(f"Loaded from `{model_path}` · {len(payload['feature_names'])} features · trained on {payload['trained_rows']:,} rows")

tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Model evaluation", "Try a prediction", "Dataset"])
with tab1:
    st.subheader("Dataset overview")
    a, b, c = st.columns(3)
    a.metric("Certified", f"{np.mean(y) * 100:.1f}%")
    b.metric("Denied", f"{(1 - np.mean(y)) * 100:.1f}%")
    c.metric("Input features", len(builder.feature_names))
    left, right = st.columns(2)
    with left:
        counts = pd.Series(["Certified" if value == 1 else "Denied" for value in y]).value_counts()
        fig, ax = plt.subplots()
        ax.pie(counts.values, labels=counts.index, autopct="%1.1f%%")
        ax.set_title("Historical outcome distribution")
        st.pyplot(fig)
        plt.close(fig)
    with right:
        rates = df.assign(target=y).groupby("education_of_employee")["target"].mean().sort_values()
        fig, ax = plt.subplots()
        rates.plot(kind="bar", ax=ax)
        ax.set_ylim(0, 1)
        ax.set_ylabel("Historical certified rate")
        ax.set_title("Outcome by education category")
        st.pyplot(fig)
        plt.close(fig)
    #st.info("These are descriptive patterns in historical records, not causal explanations or evidence of fairness.")

with tab2:
    st.subheader(f"{selected_model} evaluation")
    st.json({key: value for key, value in metric.items() if key != "confusion_matrix"})
    cm = metric["confusion_matrix"]
    fig, ax = plt.subplots()
    ax.imshow(cm)
    ax.set_xticks([0, 1], ["Predicted Denied", "Predicted Certified"])
    ax.set_yticks([0, 1], ["Actual Denied", "Actual Certified"])
    ax.set_title("Confusion matrix")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center")
    st.pyplot(fig)
    plt.close(fig)
    result = pd.DataFrame({"Actual": np.where(y_test == 1, "Certified", "Denied"), "Predicted probability": p_test, "Predicted class": np.where(p_test >= threshold, "Certified", "Denied")})
    st.download_button("Download test predictions", result.to_csv(index=False).encode("utf-8"), "test_predictions.csv", "text/csv")

with tab3:
    st.subheader("Score one dataset application")
    st.caption("This scores an existing historical row; it is not an individual visa assessment.")
    selected = st.number_input("Dataset row number", min_value=0, max_value=len(rows) - 1, value=0, step=1)
    row = rows[int(selected)]
    try:
        x_one = builder.transform([row])
        probability = float(model.predict_proba(x_one)[0])
        p1, p2, p3 = st.columns(3)
        p1.metric("Model certified probability", f"{probability * 100:.1f}%")
        p2.metric("Model output at selected threshold", "Certified" if probability >= threshold else "Denied")
        p3.metric("Recorded historical outcome", row["case_status"])
        st.dataframe(pd.DataFrame([row]).T.rename(columns={0: "Value"}), use_container_width=True)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")

with tab4:
    st.subheader("Dataset preview")
    st.dataframe(df.head(100), use_container_width=True)
    st.download_button("Download dataset preview", df.head(100).to_csv(index=False).encode("utf-8"), "visa_dataset_preview.csv", "text/csv")

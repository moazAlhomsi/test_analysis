"""Breast cancer classification: three models, one dataset, no hidden numbers."""
import pandas as pd
import streamlit as st

from app1 import load_data, logistic_regression, naive_bayes, random_forest
from ui import hero, inject_theme

st.set_page_config(page_title="Breast cancer models", page_icon="◎", layout="wide")
inject_theme()

x, y, x_train, x_test, y_train, y_test = load_data()
malignant = int((y == "malignant").sum())
benign = int((y == "benign").sum())

hero(
    "Three classifiers, one diagnostic dataset",
    "Fine-needle aspiration measurements from 569 breast masses, split 70/30 and held fixed at "
    "seed 42. Each model is scored on the same test set, and the metric that matters is how many "
    "malignant cases it finds, not overall accuracy.",
)

col1, col2, col3, col4 = st.columns(4)
col1.metric("Samples", f"{len(x):,}")
col2.metric("Features", x.shape[1])
col3.metric("Malignant", f"{malignant}")
col4.metric("Benign", f"{benign}")

tabs = st.tabs(["Overview", "Logistic regression", "Random forest", "Gaussian NB"])

with tabs[0]:
    st.markdown("### What is in the data")
    st.markdown(
        "Each row describes one cell nucleus: radius, texture, perimeter, area, smoothness and "
        "five more shape statistics, each reported as a mean, a standard error and a worst value. "
        "The target is the diagnosis, confirmed by biopsy."
    )
    st.markdown(
        "The split is stratified, so the malignant share is the same in train and test. That "
        "matters here because a model that predicts benign for everything would still be right "
        "about 63% of the time."
    )

    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown("#### Class balance")
        balance = pd.DataFrame(
            {"diagnosis": ["malignant", "benign"], "count": [malignant, benign]}
        ).set_index("diagnosis")
        balance["share"] = (balance["count"] / len(x)).map(lambda v: f"{v:.1%}")
        st.dataframe(balance, width="stretch")
    with col_b:
        st.markdown("#### Split sizes")
        split = pd.DataFrame(
            {
                "set": ["train", "test"],
                "rows": [len(x_train), len(x_test)],
                "malignant": [int((y_train == "malignant").sum()), int((y_test == "malignant").sum())],
            }
        ).set_index("set")
        st.dataframe(split, width="stretch")

    with st.expander("Feature list (30)"):
        st.write(", ".join(x.columns))

    st.markdown("---")
    st.caption(
        "Data: UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic). "
        "The models are trained when the app starts, not loaded from a pickle, so the version "
        "of scikit-learn in requirements.txt is the version that produced these numbers."
    )

with tabs[1]:
    logistic_regression()

with tabs[2]:
    random_forest()

with tabs[3]:
    naive_bayes()

st.markdown("---")
st.caption(
    "A high test score on 569 rows is not a clinical result. This app exists to show the "
    "comparison, not to diagnose anyone."
)

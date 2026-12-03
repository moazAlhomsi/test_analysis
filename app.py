"""Breast cancer classification: three models, one dataset, no hidden numbers."""
import pandas as pd
import streamlit as st

from app1 import compare_models, load_data, logistic_regression, naive_bayes, random_forest
from ui import hero, inject_theme, kpi_band, method_note, section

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

kpi_band(
    [
        ("samples", f"{len(x):,}", "one row per biopsied mass"),
        ("features", str(x.shape[1]), "mean, standard error, worst"),
        ("malignant", f"{malignant}", f"{malignant / len(x):.1%} of the sample"),
        ("benign", f"{benign}", f"{benign / len(x):.1%} of the sample"),
        ("test rows", f"{len(x_test)}", "stratified, seed 42"),
    ]
)

section("01", "The comparison")
st.markdown(
    "Every model below is trained when this page loads, on the same split, and scored on the "
    "same held-out rows. If one number moves, they all move together."
)
comparison = compare_models()
st.dataframe(
    comparison.round(3),
    width="stretch",
)
st.caption(
    "Malignant recall is the share of true cancers the model catches. A model that calls every "
    "mass benign still scores about 63% accuracy and is useless, which is why accuracy is the "
    "last column to read, not the first."
)

section("02", "What is in the data")
st.markdown(
    "Each row describes one cell nucleus: radius, texture, perimeter, area, smoothness and five "
    "more shape statistics, each reported as a mean, a standard error and a worst value. The "
    "target is the diagnosis, confirmed by biopsy."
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

with st.expander("// feature list (30)"):
    st.write(", ".join(x.columns))

section("03", "Each model, one at a time")
st.markdown(
    "Open a tab to see the metrics, the confusion matrix, the classification report and the ROC "
    "curve for that model. The train-test gap is printed with each one: a model that is much "
    "better on the rows it memorised is telling you something."
)

tabs = st.tabs(["Logistic regression", "Random forest", "Gaussian NB"])

with tabs[0]:
    logistic_regression()

with tabs[1]:
    random_forest()

with tabs[2]:
    naive_bayes()

method_note(
    "method",
    "Data: UCI Machine Learning Repository, Breast Cancer Wisconsin (Diagnostic), 569 rows and "
    "30 features. The split is stratified 70/30 at seed 42. Models are fitted at runtime with the "
    "versions pinned in requirements.txt, so the number you see is produced by the code you are "
    "running. Nothing is loaded from a pickle and nothing is typed in by hand.",
)

st.caption(
    "A high test score on 569 rows is not a clinical result. This app exists to show the "
    "comparison, not to diagnose anyone."
)

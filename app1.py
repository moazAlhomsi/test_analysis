"""Three classifiers on the UCI breast cancer dataset.

The split and the models are the originals: logistic regression, a shallow
random forest and Gaussian naive Bayes, 70/30 split with seed 42. The numbers
are computed at runtime; nothing is hard-coded.
"""
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (RocCurveDisplay, accuracy_score,
                             classification_report, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB


@st.cache_resource(show_spinner=False)
def load_data():
    cancer = datasets.load_breast_cancer()
    x = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Categorical.from_codes(cancer.target, cancer.target_names)
    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, random_state=42, stratify=y
    )
    return x, y, x_train, x_test, y_train, y_test


@st.cache_resource(show_spinner=False)
def train_models():
    _, _, x_train, _, y_train, _ = load_data()
    models = {
        "Logistic regression": LogisticRegression(max_iter=5000),
        "Random forest": RandomForestClassifier(
            n_estimators=200, max_depth=3, random_state=42
        ),
        "Gaussian naive Bayes": GaussianNB(),
    }
    for model in models.values():
        model.fit(x_train, y_train)
    return models


def _metric_row(model, x_train, y_train, x_test, y_test) -> dict:
    train_pred = model.predict(x_train)
    test_pred = model.predict(x_test)
    train_acc = accuracy_score(y_train, train_pred)
    test_acc = accuracy_score(y_test, test_pred)
    return {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "gap": train_acc - test_acc,
        "precision": precision_score(y_test, test_pred, pos_label="malignant"),
        "recall": recall_score(y_test, test_pred, pos_label="malignant"),
        "f1": f1_score(y_test, test_pred, pos_label="malignant"),
        "auc": roc_auc_score((y_test == "malignant").astype(int),
                             model.predict_proba(x_test)[:, 1]),
    }


def compare_models() -> pd.DataFrame:
    """One row per model, scored on the same held-out split."""
    _, _, x_train, x_test, y_train, y_test = load_data()
    rows = []
    for name, model in train_models().items():
        m = _metric_row(model, x_train, y_train, x_test, y_test)
        rows.append(
            {
                "model": name,
                "test accuracy": m["test_acc"],
                "malignant recall": m["recall"],
                "malignant precision": m["precision"],
                "roc auc": m["auc"],
                "train-test gap": m["gap"],
            }
        )
    return pd.DataFrame(rows).set_index("model")


def _confusion(y_test, y_pred) -> pd.DataFrame:
    labels = ["malignant", "benign"]
    matrix = pd.crosstab(pd.Series(y_test, name="Actual"),
                         pd.Series(y_pred, name="Predicted"))
    matrix = matrix.reindex(index=labels, columns=labels, fill_value=0)
    matrix.index = [f"actual {i}" for i in labels]
    matrix.columns = [f"predicted {i}" for i in labels]
    return matrix


def render_model(name: str, model, note: str) -> None:
    _, _, x_train, x_test, y_train, y_test = load_data()
    y_pred = model.predict(x_test)
    m = _metric_row(model, x_train, y_train, x_test, y_test)

    st.markdown(f"#### {name}")
    st.markdown(f'<p class="note">{note}</p>', unsafe_allow_html=True)
    st.write("")

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Test accuracy", f"{m['test_acc']:.2%}")
    col2.metric("Malignant recall", f"{m['recall']:.2%}")
    col3.metric("Malignant precision", f"{m['precision']:.2%}")
    col4.metric("ROC AUC", f"{m['auc']:.3f}")

    if m["gap"] > 0.05:
        st.markdown(
            f'<p class="warn">Train accuracy is {m["gap"]:.1%} higher than test accuracy. '
            "That gap is large enough to check before trusting the model on new patients.</p>",
            unsafe_allow_html=True,
        )
    elif m["gap"] < -0.05:
        st.markdown(
            '<p class="warn">Test accuracy is higher than train accuracy by more than five points. '
            "With this sample size that usually means the split was kind, not that the model generalises.</p>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<p class="ok">Train and test accuracy are within five points '
            f"({m['train_acc']:.2%} against {m['test_acc']:.2%}).</p>",
            unsafe_allow_html=True,
        )

    with st.expander("Confusion matrix and classification report"):
        col_a, col_b = st.columns([1, 1.3])
        with col_a:
            st.dataframe(_confusion(y_test, y_pred), width="stretch")
        with col_b:
            report = classification_report(y_test, y_pred, output_dict=True)
            table = pd.DataFrame(report).transpose()
            table = table.loc[["malignant", "benign", "accuracy"], ["precision", "recall", "f1-score", "support"]]
            st.dataframe(table.round(3), width="stretch")

    with st.expander("ROC curve"):
        fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=130)
        fig.patch.set_facecolor("#0D1219")
        ax.set_facecolor("#0D1219")
        RocCurveDisplay.from_estimator(model, x_test, y_test, ax=ax, name=name,
                                       curve_kwargs={"color": "#22D3EE"})
        ax.plot([0, 1], [0, 1], color="#334155", linewidth=1, linestyle="--")
        ax.set_title("True positive rate against false positive rate", color="#E8EEF6", fontsize=10)
        ax.tick_params(colors="#94A6BB", labelsize=8)
        for spine in ax.spines.values():
            spine.set_color("#1E2938")
        ax.legend(fontsize=8, facecolor="#0D1219", edgecolor="#1E2938", labelcolor="#E8EEF6")
        st.pyplot(fig)
        plt.close(fig)


def logistic_regression() -> None:
    render_model(
        "Logistic regression",
        train_models()["Logistic regression"],
        "A linear decision boundary on 30 standardised features. It is the model to beat, "
        "and on this dataset it usually is.",
    )


def random_forest() -> None:
    render_model(
        "Random forest",
        train_models()["Random forest"],
        "Two hundred trees, depth capped at three. The cap keeps the trees shallow so the "
        "forest cannot memorise individual patients.",
    )


def naive_bayes() -> None:
    render_model(
        "Gaussian naive Bayes",
        train_models()["Gaussian naive Bayes"],
        "Assumes each feature is normal and independent within a class. Both assumptions are "
        "wrong here, which is why it trails the other two.",
    )

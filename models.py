"""Dataset and classifier layer for the breast-cancer report.

The split and the three models are the originals: logistic regression, a
depth-three random forest and Gaussian naive Bayes, with a stratified 70/30
split at seed 42. Everything in this module is computed from the data at
runtime. No metric is transcribed by hand.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn import datasets
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

RANDOM_STATE = 42
TEST_SIZE = 0.30
POSITIVE_LABEL = "malignant"
MODEL_NAMES = ("Logistic regression", "Random forest", "Gaussian naive Bayes")
MODEL_NOTES = {
    "Logistic regression": (
        "A linear log-odds boundary on the 30 raw measurements. It is the "
        "parsimonious baseline and is usually the model to beat here."
    ),
    "Random forest": (
        "Two hundred trees, each capped at depth three. The cap keeps the "
        "ensemble from memorising individual patients."
    ),
    "Gaussian naive Bayes": (
        "A normal likelihood with a conditional-independence assumption. "
        "The features are correlated, so this is a deliberately fallible "
        "benchmark rather than a claim of biological independence."
    ),
}


@dataclass(frozen=True)
class DataBundle:
    """One immutable view of the dataset and its fixed holdout split."""

    x: pd.DataFrame
    y: pd.Series
    x_train: pd.DataFrame
    x_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series

    @property
    def n_samples(self) -> int:
        return len(self.x)

    @property
    def n_features(self) -> int:
        return self.x.shape[1]


def load_data() -> DataBundle:
    """Load the UCI diagnostic data and reproduce the fixed split."""
    cancer = datasets.load_breast_cancer()
    x = pd.DataFrame(cancer.data, columns=cancer.feature_names)
    y = pd.Series(cancer.target_names[cancer.target], name="diagnosis")
    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    return DataBundle(x, y, x_train, x_test, y_train, y_test)


def model_specs() -> dict[str, object]:
    """Return fresh estimators with the original hyperparameters."""
    return {
        "Logistic regression": LogisticRegression(max_iter=5000),
        "Random forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=3,
            random_state=RANDOM_STATE,
        ),
        "Gaussian naive Bayes": GaussianNB(),
    }


def train_models(bundle: DataBundle) -> dict[str, object]:
    """Fit all three classifiers on the same training rows."""
    models = model_specs()
    for model in models.values():
        model.fit(bundle.x_train, bundle.y_train)
    return models


def _positive_scores(model: object, x: pd.DataFrame) -> np.ndarray:
    """Return P(malignant) without assuming a column order."""
    probabilities = model.predict_proba(x)
    classes = list(model.classes_)
    positive_index = classes.index(POSITIVE_LABEL)
    return np.asarray(probabilities[:, positive_index], dtype=float)


def metric_row(model: object, bundle: DataBundle) -> dict[str, float]:
    """Score one fitted model on the shared train and test rows."""
    train_pred = model.predict(bundle.x_train)
    test_pred = model.predict(bundle.x_test)
    train_accuracy = accuracy_score(bundle.y_train, train_pred)
    test_accuracy = accuracy_score(bundle.y_test, test_pred)
    return {
        "train_accuracy": float(train_accuracy),
        "test_accuracy": float(test_accuracy),
        "train_test_gap": float(train_accuracy - test_accuracy),
        "malignant_precision": float(
            precision_score(
                bundle.y_test,
                test_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "malignant_recall": float(
            recall_score(
                bundle.y_test,
                test_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "malignant_f1": float(
            f1_score(
                bundle.y_test,
                test_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": float(
            roc_auc_score(
                (bundle.y_test == POSITIVE_LABEL).astype(int),
                _positive_scores(model, bundle.x_test),
            )
        ),
    }


def comparison_table(models: dict[str, object], bundle: DataBundle) -> pd.DataFrame:
    """Build the original comparison table with explicit column names."""
    rows = []
    for name, model in models.items():
        metrics = metric_row(model, bundle)
        rows.append(
            {
                "model": name,
                "test accuracy": metrics["test_accuracy"],
                "malignant recall": metrics["malignant_recall"],
                "malignant precision": metrics["malignant_precision"],
                "ROC AUC": metrics["roc_auc"],
                "train-test gap": metrics["train_test_gap"],
            }
        )
    return pd.DataFrame(rows).set_index("model")


def confusion_table(model: object, bundle: DataBundle) -> pd.DataFrame:
    """Return an explicitly ordered confusion matrix."""
    labels = ["malignant", "benign"]
    prediction = model.predict(bundle.x_test)
    matrix = confusion_matrix(bundle.y_test, prediction, labels=labels)
    frame = pd.DataFrame(
        matrix,
        index=[f"actual {label}" for label in labels],
        columns=[f"predicted {label}" for label in labels],
    )
    return frame


def report_table(model: object, bundle: DataBundle) -> pd.DataFrame:
    """Return precision, recall, F1 and support for the held-out rows."""
    prediction = model.predict(bundle.x_test)
    report = classification_report(
        bundle.y_test,
        prediction,
        output_dict=True,
        zero_division=0,
    )
    frame = pd.DataFrame(report).transpose()
    keep = [POSITIVE_LABEL, "benign", "accuracy", "macro avg", "weighted avg"]
    keep = [row for row in keep if row in frame.index]
    return frame.loc[keep, ["precision", "recall", "f1-score", "support"]]


def roc_data(model: object, bundle: DataBundle) -> tuple[np.ndarray, np.ndarray, float]:
    """Return false-positive rate, true-positive rate and AUC for a model."""
    truth = (bundle.y_test == POSITIVE_LABEL).astype(int)
    false_positive, true_positive, _ = roc_curve(
        truth,
        _positive_scores(model, bundle.x_test),
    )
    auc = roc_auc_score(truth, _positive_scores(model, bundle.x_test))
    return false_positive, true_positive, float(auc)


def feature_importance(
    model: object,
    feature_names: pd.Index,
    limit: int = 10,
) -> pd.DataFrame:
    """Return tree importances or absolute linear coefficients, ranked."""
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
        label = "relative importance"
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
        label = "absolute coefficient"
    else:
        return pd.DataFrame(columns=["feature", "value"])
    frame = pd.DataFrame({"feature": list(feature_names), "value": values})
    frame = frame.sort_values("value", ascending=False).head(limit)
    frame = frame.reset_index(drop=True)
    frame = frame.rename(columns={"value": label})
    return frame


def split_table(bundle: DataBundle) -> pd.DataFrame:
    """Summarise class counts in each side of the fixed split."""
    rows = []
    for name, labels in (
        ("train", bundle.y_train),
        ("test", bundle.y_test),
    ):
        rows.append(
            {
                "set": name,
                "rows": int(len(labels)),
                "malignant": int((labels == POSITIVE_LABEL).sum()),
                "benign": int((labels == "benign").sum()),
            }
        )
    return pd.DataFrame(rows).set_index("set")


def class_balance(bundle: DataBundle) -> pd.DataFrame:
    """Return class counts and shares for the full dataset."""
    counts = bundle.y.value_counts()
    frame = pd.DataFrame(
        {
            "diagnosis": ["malignant", "benign"],
            "count": [int(counts.get("malignant", 0)), int(counts.get("benign", 0))],
        }
    )
    frame["share"] = frame["count"] / len(bundle.y)
    return frame.set_index("diagnosis")

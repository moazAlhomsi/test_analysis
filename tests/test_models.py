"""Tests for the original modeling layer that the report must preserve."""
from __future__ import annotations

import numpy as np
import pytest

import models


def test_fixed_split_and_counts() -> None:
    bundle = models.load_data()
    assert bundle.n_samples == 569
    assert bundle.n_features == 30
    assert int((bundle.y == "malignant").sum()) == 212
    assert int((bundle.y == "benign").sum()) == 357
    assert len(bundle.x_train) == 398
    assert len(bundle.x_test) == 171
    assert int((bundle.y_test == "malignant").sum()) == 64
    assert int((bundle.y_test == "benign").sum()) == 107
    assert list(bundle.x_train.columns) == list(bundle.x.columns)


def test_original_three_models_and_metrics() -> None:
    bundle = models.load_data()
    trained = models.train_models(bundle)
    assert list(trained) == list(models.MODEL_NAMES)
    assert trained["Random forest"].max_depth == 3
    assert trained["Random forest"].n_estimators == 200
    table = models.comparison_table(trained, bundle)
    assert list(table.index) == list(models.MODEL_NAMES)
    assert list(table.columns) == [
        "test accuracy",
        "malignant recall",
        "malignant precision",
        "ROC AUC",
        "train-test gap",
    ]
    assert table["test accuracy"].between(0.0, 1.0).all()
    assert table["malignant recall"].between(0.0, 1.0).all()
    assert table["ROC AUC"].between(0.5, 1.0).all()


def test_confusion_and_report_have_the_original_classes() -> None:
    bundle = models.load_data()
    model = models.train_models(bundle)["Logistic regression"]
    confusion = models.confusion_table(model, bundle)
    assert list(confusion.index) == ["actual malignant", "actual benign"]
    assert list(confusion.columns) == ["predicted malignant", "predicted benign"]
    assert int(confusion.to_numpy().sum()) == len(bundle.y_test)
    report = models.report_table(model, bundle)
    assert "malignant" in report.index
    assert "benign" in report.index
    assert list(report.columns) == ["precision", "recall", "f1-score", "support"]


def test_roc_and_feature_importance_are_computed() -> None:
    bundle = models.load_data()
    trained = models.train_models(bundle)
    false_positive, true_positive, auc_value = models.roc_data(
        trained["Logistic regression"],
        bundle,
    )
    assert len(false_positive) == len(true_positive)
    assert false_positive[0] == 0.0
    assert true_positive[-1] == 1.0
    assert 0.5 <= auc_value <= 1.0
    importance = models.feature_importance(
        trained["Random forest"],
        bundle.x.columns,
        limit=8,
    )
    assert len(importance) == 8
    assert "relative importance" in importance.columns
    assert importance["relative importance"].is_monotonic_decreasing


def test_class_balance_and_split_tables() -> None:
    bundle = models.load_data()
    balance = models.class_balance(bundle)
    assert balance.loc["malignant", "count"] == 212
    assert balance.loc["benign", "count"] == 357
    assert balance["share"].sum() == pytest.approx(1.0)
    split = models.split_table(bundle)
    assert split.loc["train", "rows"] == 398
    assert split.loc["test", "rows"] == 171
    assert split.loc["train", "malignant"] + split.loc["test", "malignant"] == 212

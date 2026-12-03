"""Tests for the committed precomputed inference artifact."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "artifacts" / "inference_results.json"


def load_artifact() -> dict[str, object]:
    return json.loads(ARTIFACT.read_text(encoding="utf-8"))


def test_artifact_exists_and_has_expected_shape() -> None:
    assert ARTIFACT.is_file()
    artifact = load_artifact()
    assert artifact["schema_version"] == 1
    assert artifact["dataset"]["n_samples"] == 569
    assert artifact["dataset"]["n_features"] == 30
    assert len(artifact["dataset"]["features"]) == 30
    assert artifact["split"]["test_size"] == 0.30
    assert artifact["split"]["random_state"] == 42
    assert artifact["split"]["train_rows"] == 398
    assert artifact["split"]["test_rows"] == 171
    assert artifact["groups"]["counts"] == {"malignant": 212, "benign": 357}
    assert artifact["protocol"]["permutations"] == 10_000
    assert artifact["protocol"]["bootstrap"] == 10_000
    assert artifact["protocol"]["bootstrap_interval"] == "BCa 95%"
    assert artifact["software"]["python"] == "3.12"


def test_artifact_has_all_feature_results_and_finite_numbers() -> None:
    artifact = load_artifact()
    features = artifact["features"]
    assert len(features) == 30
    assert len({feature["feature"] for feature in features}) == 30
    assert {feature["family"] for feature in features} == {
        "Mean",
        "Standard error",
        "Worst",
    }
    for feature in features:
        assert feature["tests"]["permutation"]["n_permutations"] == 10_000
        assert feature["difference"]["bca"]["n_bootstrap"] == 10_000
        assert 0.0 <= feature["tests"]["welch"]["p"] <= 1.0
        assert 0.0 <= feature["tests"]["mann_whitney"]["p"] <= 1.0
        assert 0.0 <= feature["tests"]["kruskal_wallis"]["p"] <= 1.0
        assert 0.0 <= feature["tests"]["permutation"]["p"] <= 1.0
        assert feature["difference"]["bca"]["low"] <= feature["difference"]["bca"]["high"]
        assert math.isfinite(feature["effect_sizes"]["hedges_g"])
        assert 0.0 <= feature["effect_sizes"]["eta_squared"] <= 1.0
        assert feature["assumptions"]["selected_test"] in {
            "Welch t-test",
            "Mann–Whitney U",
        }
        assert feature["adjusted"]["kruskal_wallis"]["holm"] >= feature["tests"]["kruskal_wallis"]["p"] - 1e-12
        for key in ("group_a", "group_b"):
            qq = feature["assumptions"][key]["qq"]
            assert len(qq["points"]) == 60
            assert all(math.isfinite(float(value)) for point in qq["points"] for value in point)


def test_adjusted_p_values_are_monotone_and_counts_match() -> None:
    artifact = load_artifact()
    features = artifact["features"]
    for feature in features:
        adjusted = feature["adjusted"]
        for test_name in ("welch", "mann_whitney", "kruskal_wallis", "permutation"):
            raw = feature["tests"][test_name]["p"]
            assert adjusted[test_name]["holm"] >= raw - 1e-12
            assert adjusted[test_name]["bh"] >= raw - 1e-12
            assert adjusted[test_name]["holm"] <= 1.0
            assert adjusted[test_name]["bh"] <= 1.0
    counts = artifact["multiple_testing"]["significant_counts"]
    raw_welch = sum(
        1 for feature in features if feature["tests"]["welch"]["p"] < 0.05
    )
    assert counts["welch_raw"] == raw_welch
    assert counts["welch_holm"] <= counts["welch_raw"]
    assert counts["welch_bh"] <= 30
    raw_kruskal = sum(
        1 for feature in features if feature["tests"]["kruskal_wallis"]["p"] < 0.05
    )
    assert counts["kruskal_wallis_raw"] == raw_kruskal
    assert counts["kruskal_wallis_holm"] <= counts["kruskal_wallis_raw"]


def test_artifact_contains_no_nonfinite_json_constants() -> None:
    text = ARTIFACT.read_text(encoding="utf-8")

    def reject(value: str) -> None:
        raise AssertionError(f"Non-finite JSON constant: {value}")

    json.loads(text, parse_constant=reject)
    assert "Infinity" not in text
    assert "NaN" not in text


def test_assumption_summary_is_internally_consistent() -> None:
    artifact = load_artifact()
    summary = artifact["assumption_summary"]
    assert summary["normality_flag_count"] == sum(
        1 for feature in artifact["features"] if feature["assumptions"]["normality_flag"]
    )
    assert summary["variance_flag_count"] == sum(
        1 for feature in artifact["features"] if feature["assumptions"]["variance_flag"]
    )
    selected = summary["selected_test_counts"]
    assert selected["Welch t-test"] + selected["Mann–Whitney U"] == 30

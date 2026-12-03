"""Statistical engine tests: known results, reproducibility and edge cases."""
from __future__ import annotations

import math

import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

import inference as inf


def test_effect_sizes_are_signed_and_finite() -> None:
    group_a = np.array([10.0, 11.0, 12.0, 13.0, 14.0])
    group_b = np.array([4.0, 5.0, 6.0, 7.0, 8.0])
    effects = inf.effect_sizes(group_a, group_b)
    assert effects["cohens_d"] > 1.0
    assert effects["hedges_g"] > 1.0
    assert effects["cliffs_delta"] == pytest.approx(1.0)
    assert effects["rank_biserial"] == pytest.approx(1.0)
    assert 0.0 <= effects["eta_squared"] <= 1.0
    for value in effects.values():
        assert math.isfinite(value)


def test_welch_matches_scipy() -> None:
    group_a = np.array([1.0, 2.0, 2.5, 3.0, 4.0, 5.0])
    group_b = np.array([0.5, 1.0, 1.5, 2.0, 2.2])
    result = inf.welch_ttest(group_a, group_b)
    reference = stats.ttest_ind(group_a, group_b, equal_var=False)
    assert result["t"] == pytest.approx(float(reference.statistic), rel=1e-10)
    assert result["p"] == pytest.approx(float(reference.pvalue), rel=1e-10)
    assert result["ci_low"] < result["difference"] < result["ci_high"]


def test_mann_whitney_direction_and_rank_biserial() -> None:
    group_a = np.array([20.0, 21.0, 22.0, 23.0, 24.0])
    group_b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = inf.mann_whitney(group_a, group_b)
    assert result["u"] == pytest.approx(25.0)
    assert result["p"] < 0.05
    assert result["rank_biserial"] == pytest.approx(1.0)


def test_kruskal_wallis_matches_scipy() -> None:
    group_a = np.array([20.0, 21.0, 22.0, 23.0, 24.0])
    group_b = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    result = inf.kruskal_wallis(group_a, group_b)
    reference = stats.kruskal(group_a, group_b)
    assert result["h"] == pytest.approx(float(reference.statistic))
    assert result["p"] == pytest.approx(float(reference.pvalue))


def test_permutation_is_reproducible() -> None:
    group_a = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    group_b = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    first = inf.permutation_test(group_a, group_b, n_permutations=1_000, seed=77)
    second = inf.permutation_test(group_a, group_b, n_permutations=1_000, seed=77)
    other = inf.permutation_test(group_a, group_b, n_permutations=1_000, seed=78)
    assert first == second
    assert 0.0 < first["p"] < 1.0
    assert first["n_permutations"] == 1_000
    assert isinstance(other["p"], float)


def test_bca_interval_contains_observed_difference() -> None:
    rng = np.random.default_rng(9)
    group_a = rng.normal(1.0, 1.0, 60)
    group_b = rng.normal(0.0, 1.0, 60)
    result = inf.bca_ci(group_a, group_b, n_bootstrap=800, seed=31)
    observed = float(np.mean(group_a) - np.mean(group_b))
    assert result["low"] < result["high"]
    assert result["low"] <= observed <= result["high"]
    assert result["level"] == pytest.approx(0.95)
    assert result["n_bootstrap"] == 800


def test_assumption_gate_contains_diagnostics_and_selection() -> None:
    rng = np.random.default_rng(5)
    group_a = rng.normal(0.0, 1.0, 80)
    group_b = rng.normal(0.0, 1.0, 80)
    gate = inf.assumption_gate(group_a, group_b, alpha=0.05, qq_size=24)
    for key in ("group_a", "group_b"):
        assert "shapiro" in gate[key]
        assert "anderson_darling" in gate[key]
        assert len(gate[key]["qq"]["points"]) <= 24
        assert all(math.isfinite(value) for point in gate[key]["qq"]["points"] for value in point)
    assert gate["levene"]["p"] >= 0.0
    assert gate["brown_forsythe"]["p"] >= 0.0
    assert gate["selected_test"] in {"Welch t-test", "Mann–Whitney U"}
    assert isinstance(gate["normality_flag"], bool)
    assert isinstance(gate["variance_flag"], bool)


def test_holm_and_bh_match_statsmodels() -> None:
    p_values = [0.001, 0.008, 0.039, 0.041, 0.06, 0.20]
    adjusted = inf.adjust_pvalues(p_values)
    holm = multipletests(p_values, method="holm")[1]
    bh = multipletests(p_values, method="fdr_bh")[1]
    assert adjusted["holm"] == pytest.approx(list(holm))
    assert adjusted["bh"] == pytest.approx(list(bh))
    assert all(value >= raw for value, raw in zip(adjusted["holm"], p_values))


def test_power_required_n_and_mde_are_consistent() -> None:
    design = inf.power_design(0.5, 64, alpha=0.05, target_power=0.80)
    assert design["required_n1"] > 2
    assert design["required_total"] == design["required_n1"] + design["required_n2"]
    assert 0.0 <= design["achieved_power"] <= 1.0
    assert design["mde"] > 0.0
    larger = inf.power_design(0.5, 128, alpha=0.05, target_power=0.80)
    assert larger["mde"] < design["mde"]
    assert larger["achieved_power"] > design["achieved_power"]
    curve = inf.power_curve(2.2, 200, alpha=0.05)
    assert len(curve["n"]) == len(curve["power"])
    assert all(math.isfinite(value) for value in curve["power"])
    assert all(0.0 <= value <= 1.0 for value in curve["power"])
    one_sided = inf.power_curve(
        0.4,
        200,
        alpha=0.05,
        alternative="greater",
    )
    two_sided = inf.power_curve(0.4, 200, alpha=0.05)
    assert one_sided["alternative"] == "greater"
    assert all(
        directional >= two_tailed
        for directional, two_tailed in zip(one_sided["power"], two_sided["power"])
    )
    extreme = inf.power_design(3.0, 100, alpha=0.001, target_power=0.95)
    assert math.isfinite(extreme["required_n1"])
    assert math.isfinite(extreme["achieved_power"])
    assert math.isfinite(extreme["mde"])


def test_zero_variance_is_explicit_and_not_a_false_null() -> None:
    different = inf.welch_ttest([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert different["degenerate"] is True
    assert different["p"] == 0.0
    assert math.isinf(different["t"])
    assert different["ci_low"] == different["ci_high"] == -1.0
    effects = inf.effect_sizes([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert math.isnan(effects["hedges_g"])
    assert effects["cliffs_delta"] == -1.0
    assert effects["rank_biserial"] == -1.0
    assert effects["eta_squared"] == 1.0
    identical = inf.welch_ttest([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert identical["degenerate"] is True
    assert identical["p"] == 1.0
    assert identical["t"] == 0.0
    summary = inf.summary_test(10, 1.0, 0.0, 10, 2.0, 0.0)
    assert summary["welch"]["degenerate"] is True
    assert summary["welch"]["p"] == 0.0
    assert math.isinf(summary["welch"]["t"])
    assert math.isnan(summary["effect_sizes"]["hedges_g"])
    design = inf.power_design(float("nan"), 10)
    assert math.isnan(design["effect_size"])
    assert design["required_n1"] == 0
    assert math.isnan(design["achieved_power"])
    assert math.isnan(design["mde"])
    assert inf.power_curve(float("nan"), 100)["n"] == []
    gate = inf.assumption_gate([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])
    assert gate["selected_test"] == "Mann–Whitney U"
    assert gate["group_a"]["shapiro"]["p"] == 1.0
    assert gate["group_a"]["anderson_darling"]["p"] == 0.0


def test_summary_test_matches_direct_welch() -> None:
    summary = inf.summary_test(40, 1.5, 0.8, 45, 0.9, 0.7)
    welch = summary["welch"]
    direct = stats.ttest_ind_from_stats(
        1.5,
        0.8,
        40,
        0.9,
        0.7,
        45,
        equal_var=False,
    )
    assert welch["t"] == pytest.approx(float(direct.statistic), rel=1e-10)
    assert welch["p"] == pytest.approx(float(direct.pvalue), rel=1e-10)
    assert welch["ci_low"] < welch["difference"] < welch["ci_high"]
    assert summary["effect_sizes"]["hedges_g"] > 0


def test_short_groups_are_rejected() -> None:
    with pytest.raises(ValueError):
        inf.clean_groups([1.0, 2.0], [3.0, 4.0])

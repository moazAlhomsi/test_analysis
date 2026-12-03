"""Statistical inference for two independent groups.

Every number in the live calculator comes from SciPy, statsmodels or a
seeded NumPy resampling routine in this module. The precomputed artifact is
written by scripts/precompute_inference.py, which calls the same functions.
"""
from __future__ import annotations

import math
import warnings
from typing import Iterable

import numpy as np
from scipy import stats
from statsmodels.stats.diagnostic import normal_ad
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.power import TTestIndPower

DEFAULT_ALPHA = 0.05
DEFAULT_PERMUTATIONS = 10_000
DEFAULT_BOOTSTRAP = 10_000
DEFAULT_SEED = 20261203
ALTERNATIVES = ("two-sided", "greater", "less")
POWER_ALTERNATIVES = {"two-sided": "two-sided", "greater": "larger", "less": "smaller"}


def clean_groups(a: Iterable[float], b: Iterable[float]) -> tuple[np.ndarray, np.ndarray]:
    """Return finite float arrays and reject a comparison that cannot be made."""
    group_a = np.asarray(list(a), dtype=float).ravel()
    group_b = np.asarray(list(b), dtype=float).ravel()
    group_a = group_a[np.isfinite(group_a)]
    group_b = group_b[np.isfinite(group_b)]
    if len(group_a) < 3 or len(group_b) < 3:
        raise ValueError("Each group needs at least three finite observations.")
    return group_a, group_b


def descriptive(values: Iterable[float]) -> dict[str, float | int]:
    """Summarise a group without hiding its centre and spread."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) == 0:
        raise ValueError("A group cannot be empty.")
    q1, median, q3 = np.quantile(array, [0.25, 0.5, 0.75])
    return {
        "n": int(len(array)),
        "mean": float(np.mean(array)),
        "sd": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        "median": float(median),
        "q1": float(q1),
        "q3": float(q3),
        "min": float(np.min(array)),
        "max": float(np.max(array)),
    }


def cohens_d(a: Iterable[float], b: Iterable[float]) -> float:
    """Standardised mean difference, positive when group A is larger."""
    group_a, group_b = clean_groups(a, b)
    pooled_variance = (
        (len(group_a) - 1) * np.var(group_a, ddof=1)
        + (len(group_b) - 1) * np.var(group_b, ddof=1)
    ) / (len(group_a) + len(group_b) - 2)
    if pooled_variance <= 0:
        return float("nan")
    return float((np.mean(group_a) - np.mean(group_b)) / math.sqrt(pooled_variance))


def hedges_g(a: Iterable[float], b: Iterable[float]) -> float:
    """Bias-corrected standardised mean difference."""
    group_a, group_b = clean_groups(a, b)
    d = cohens_d(group_a, group_b)
    correction = 1.0 - (3.0 / (4.0 * (len(group_a) + len(group_b)) - 9.0))
    return float(d * correction)


def _cliffs_delta(a: np.ndarray, b: np.ndarray) -> float:
    greater = np.count_nonzero(np.subtract.outer(a, b) > 0)
    less = np.count_nonzero(np.subtract.outer(a, b) < 0)
    return float((greater - less) / (len(a) * len(b)))


def effect_sizes(a: Iterable[float], b: Iterable[float]) -> dict[str, float]:
    """Return all requested magnitude measures for the A-minus-B contrast."""
    group_a, group_b = clean_groups(a, b)
    d = cohens_d(group_a, group_b)
    g = hedges_g(group_a, group_b)
    u_result = stats.mannwhitneyu(
        group_a,
        group_b,
        alternative="two-sided",
        method="auto",
    )
    u_value = float(u_result.statistic)
    rank_biserial = (2.0 * u_value / (len(group_a) * len(group_b))) - 1.0
    cliffs = _cliffs_delta(group_a, group_b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        anova = stats.f_oneway(group_a, group_b)
    grand_mean = np.mean(np.concatenate([group_a, group_b]))
    ss_between = (
        len(group_a) * (np.mean(group_a) - grand_mean) ** 2
        + len(group_b) * (np.mean(group_b) - grand_mean) ** 2
    )
    ss_total = np.sum((np.concatenate([group_a, group_b]) - grand_mean) ** 2)
    eta_squared = float(ss_between / ss_total) if ss_total > 0 else 0.0
    return {
        "cohens_d": float(d),
        "hedges_g": float(g),
        "cliffs_delta": float(cliffs),
        "rank_biserial": float(rank_biserial),
        "eta_squared": eta_squared,
        "anova_f": float(anova.statistic),
        "anova_p": float(anova.pvalue),
    }


def welch_ttest(
    a: Iterable[float],
    b: Iterable[float],
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, object]:
    """Welch's unequal-variance t-test with a confidence interval for A minus B."""
    group_a, group_b = clean_groups(a, b)
    n_a, n_b = len(group_a), len(group_b)
    var_a = float(np.var(group_a, ddof=1))
    var_b = float(np.var(group_b, ddof=1))
    difference = float(np.mean(group_a) - np.mean(group_b))
    standard_error_squared = (var_a / n_a) + (var_b / n_b)
    if standard_error_squared <= 0:
        degrees_freedom = float(n_a + n_b - 2)
        standard_error = 0.0
        degenerate = True
        if abs(difference) <= 1e-12:
            statistic = 0.0
            p_value = 1.0
        else:
            statistic = math.copysign(math.inf, difference)
            p_value = 0.0
        ci_low = difference
        ci_high = difference
    else:
        standard_error = float(math.sqrt(standard_error_squared))
        statistic = float(difference / standard_error)
        numerator = standard_error_squared**2
        denominator = ((var_a / n_a) ** 2) / (n_a - 1) + ((var_b / n_b) ** 2) / (n_b - 1)
        degrees_freedom = float(numerator / denominator) if denominator > 0 else float(n_a + n_b - 2)
        p_value = float(2.0 * stats.t.sf(abs(statistic), degrees_freedom))
        critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees_freedom))
        ci_low = difference - critical * standard_error
        ci_high = difference + critical * standard_error
        degenerate = False
    return {
        "t": statistic,
        "df": degrees_freedom,
        "p": p_value,
        "difference": difference,
        "standard_error": standard_error,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "alpha": float(alpha),
        "degenerate": degenerate,
    }


def mann_whitney(a: Iterable[float], b: Iterable[float]) -> dict[str, float]:
    """Two-sided Mann-Whitney U test and its rank effect size."""
    group_a, group_b = clean_groups(a, b)
    result = stats.mannwhitneyu(
        group_a,
        group_b,
        alternative="two-sided",
        method="auto",
    )
    u_value = float(result.statistic)
    rank_biserial = (2.0 * u_value / (len(group_a) * len(group_b))) - 1.0
    return {
        "u": u_value,
        "p": float(result.pvalue),
        "rank_biserial": float(rank_biserial),
    }


def kruskal_wallis(a: Iterable[float], b: Iterable[float]) -> dict[str, float]:
    """Two-group Kruskal-Wallis H test, the multi-group rank analogue."""
    group_a, group_b = clean_groups(a, b)
    result = stats.kruskal(group_a, group_b)
    return {
        "h": float(result.statistic),
        "p": float(result.pvalue),
    }


def permutation_test(
    a: Iterable[float],
    b: Iterable[float],
    n_permutations: int = DEFAULT_PERMUTATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, float | int]:
    """Two-sided permutation test of the difference in means.

    This is a seeded Monte Carlo permutation test, not an exhaustive
    enumeration of every relabelling. The plus-one correction avoids
    reporting a zero p-value from a finite number of draws.
    """
    group_a, group_b = clean_groups(a, b)
    if n_permutations < 100:
        raise ValueError("At least 100 permutations are required.")
    combined = np.concatenate([group_a, group_b])
    n_a = len(group_a)
    observed = float(np.mean(group_a) - np.mean(group_b))
    rng = np.random.default_rng(seed)
    extreme = 0
    completed = 0
    chunk = 500
    while completed < n_permutations:
        size = min(chunk, n_permutations - completed)
        shuffled = rng.permuted(np.tile(combined, (size, 1)), axis=1)
        differences = np.mean(shuffled[:, :n_a], axis=1) - np.mean(shuffled[:, n_a:], axis=1)
        extreme += int(np.count_nonzero(np.abs(differences) >= abs(observed) - 1e-12))
        completed += size
    p_value = (extreme + 1.0) / (n_permutations + 1.0)
    return {
        "statistic": observed,
        "p": float(p_value),
        "n_permutations": int(n_permutations),
        "seed": int(seed),
    }


def _jackknife_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    mean_a = float(np.mean(a))
    mean_b = float(np.mean(b))
    leave_a = (np.sum(a) - a) / (len(a) - 1)
    leave_b = (np.sum(b) - b) / (len(b) - 1)
    return np.concatenate([leave_a - mean_b, mean_a - leave_b])


def bca_ci(
    a: Iterable[float],
    b: Iterable[float],
    n_bootstrap: int = DEFAULT_BOOTSTRAP,
    alpha: float = DEFAULT_ALPHA,
    seed: int = DEFAULT_SEED,
) -> dict[str, object]:
    """Bias-corrected and accelerated bootstrap interval for A minus B."""
    group_a, group_b = clean_groups(a, b)
    if n_bootstrap < 100:
        raise ValueError("At least 100 bootstrap resamples are required.")
    observed = float(np.mean(group_a) - np.mean(group_b))
    rng = np.random.default_rng(seed)
    boot = np.empty(n_bootstrap, dtype=float)
    completed = 0
    chunk = 1000
    while completed < n_bootstrap:
        size = min(chunk, n_bootstrap - completed)
        index_a = rng.integers(0, len(group_a), size=(size, len(group_a)))
        index_b = rng.integers(0, len(group_b), size=(size, len(group_b)))
        boot[completed : completed + size] = (
            np.mean(group_a[index_a], axis=1) - np.mean(group_b[index_b], axis=1)
        )
        completed += size
    proportion_less = (np.count_nonzero(boot < observed) + 0.5) / (n_bootstrap + 1.0)
    z_zero = float(stats.norm.ppf(proportion_less))
    jackknife = _jackknife_difference(group_a, group_b)
    centered = np.mean(jackknife) - jackknife
    denominator = 6.0 * (np.sum(centered**2) ** 1.5)
    acceleration = float(np.sum(centered**3) / denominator) if denominator > 0 else 0.0
    z_low = float(stats.norm.ppf(alpha / 2.0))
    z_high = float(stats.norm.ppf(1.0 - alpha / 2.0))

    def adjusted_probability(z_value: float) -> float:
        numerator = z_zero + z_value
        denominator_value = 1.0 - acceleration * numerator
        if denominator_value <= 0:
            return float(stats.norm.cdf(z_zero + z_value))
        return float(stats.norm.cdf(z_zero + numerator / denominator_value))

    low_probability = adjusted_probability(z_low)
    high_probability = adjusted_probability(z_high)
    low_probability = float(np.clip(low_probability, 0.0005, 0.9995))
    high_probability = float(np.clip(high_probability, 0.0005, 0.9995))
    if low_probability >= high_probability:
        low_probability, high_probability = alpha / 2.0, 1.0 - alpha / 2.0
    ci_low, ci_high = np.quantile(boot, [low_probability, high_probability])
    return {
        "low": float(ci_low),
        "high": float(ci_high),
        "level": float(1.0 - alpha),
        "bootstrap_mean": float(np.mean(boot)),
        "bias_correction": z_zero,
        "acceleration": acceleration,
        "n_bootstrap": int(n_bootstrap),
        "seed": int(seed),
    }


def _safe_test(test) -> dict[str, float | None]:
    """Normalise SciPy result objects and statsmodels result tuples."""
    if isinstance(test, tuple):
        statistic, p_value = test[0], test[1]
    else:
        statistic, p_value = test.statistic, test.pvalue
    finite_statistic = float(statistic)
    return {
        "statistic": finite_statistic if math.isfinite(finite_statistic) else None,
        "p": float(p_value),
    }


def assumption_gate(
    a: Iterable[float],
    b: Iterable[float],
    alpha: float = DEFAULT_ALPHA,
    qq_size: int = 60,
) -> dict[str, object]:
    """Run formal normality and variance diagnostics and select a test."""
    group_a, group_b = clean_groups(a, b)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        shapiro_a = _safe_test(stats.shapiro(group_a))
        shapiro_b = _safe_test(stats.shapiro(group_b))
        anderson_a = _safe_test(normal_ad(group_a))
        anderson_b = _safe_test(normal_ad(group_b))
        levene = _safe_test(stats.levene(group_a, group_b, center="mean"))
        brown_forsythe = _safe_test(stats.levene(group_a, group_b, center="median"))
    normality_flags = [
        shapiro_a["p"] < alpha,
        shapiro_b["p"] < alpha,
        anderson_a["p"] < alpha,
        anderson_b["p"] < alpha,
    ]
    variance_flags = [
        levene["p"] < alpha,
        brown_forsythe["p"] < alpha,
    ]
    normality_flag = bool(any(normality_flags))
    variance_flag = bool(any(variance_flags))
    selected = "Mann–Whitney U" if normality_flag else "Welch t-test"
    if normality_flag:
        rationale = (
            "At least one Shapiro–Wilk or Anderson–Darling diagnostic rejects "
            "normality at the chosen alpha. The rank-based test is the "
            "pre-specified fallback; the Welch result remains visible for comparison."
        )
    else:
        rationale = (
            "Neither group rejects normality at the chosen alpha. Welch's "
            "t-test is retained because it does not assume equal variances."
        )
    if variance_flag:
        rationale += (
            " Levene or Brown–Forsythe flags unequal variance; Welch's "
            "standard error handles that without pooling."
        )
    return {
        "alpha": float(alpha),
        "group_a": {
            "shapiro": shapiro_a,
            "anderson_darling": anderson_a,
            "qq": qq_diagnostics(group_a, qq_size),
        },
        "group_b": {
            "shapiro": shapiro_b,
            "anderson_darling": anderson_b,
            "qq": qq_diagnostics(group_b, qq_size),
        },
        "levene": levene,
        "brown_forsythe": brown_forsythe,
        "normality_flag": normality_flag,
        "variance_flag": variance_flag,
        "selected_test": selected,
        "rationale": rationale,
    }


def qq_diagnostics(values: Iterable[float], size: int = 60) -> dict[str, object]:
    """Return a compact normal Q-Q diagnostic for plotting."""
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if len(array) < 3:
        return {"points": [], "slope": 0.0, "intercept": 0.0, "r": 0.0}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        (osm, osr), (slope, intercept, correlation) = stats.probplot(array, dist="norm")
    count = min(int(size), len(array))
    indices = np.linspace(0, len(array) - 1, count).astype(int)
    points = [
        [float(osm[index]), float(osr[index])]
        for index in indices
    ]
    return {
        "points": points,
        "slope": float(slope),
        "intercept": float(intercept),
        "r": float(correlation),
    }


def adjust_pvalues(p_values: Iterable[float]) -> dict[str, list[float]]:
    """Holm and Benjamini-Hochberg adjustments for a family of tests."""
    values = np.asarray(list(p_values), dtype=float)
    if len(values) == 0:
        return {"holm": [], "bh": []}
    values = np.clip(values, 0.0, 1.0)
    holm = multipletests(values, method="holm")[1]
    bh = multipletests(values, method="fdr_bh")[1]
    return {
        "holm": [float(value) for value in holm],
        "bh": [float(value) for value in bh],
    }


def analyze_groups(
    a: Iterable[float],
    b: Iterable[float],
    alpha: float = DEFAULT_ALPHA,
    n_permutations: int = 2_000,
    n_bootstrap: int = 2_000,
    seed: int = DEFAULT_SEED,
    qq_size: int = 60,
) -> dict[str, object]:
    """Run the complete two-group suite used by the live calculator."""
    group_a, group_b = clean_groups(a, b)
    return {
        "group_a": descriptive(group_a),
        "group_b": descriptive(group_b),
        "tests": {
            "welch": welch_ttest(group_a, group_b, alpha),
            "mann_whitney": mann_whitney(group_a, group_b),
            "kruskal_wallis": kruskal_wallis(group_a, group_b),
            "permutation": permutation_test(
                group_a,
                group_b,
                n_permutations=n_permutations,
                seed=seed,
            ),
        },
        "effect_sizes": effect_sizes(group_a, group_b),
        "difference": {
            "mean": float(np.mean(group_a) - np.mean(group_b)),
            "bca": bca_ci(
                group_a,
                group_b,
                n_bootstrap=n_bootstrap,
                alpha=alpha,
                seed=seed + 1,
            ),
        },
        "assumptions": assumption_gate(group_a, group_b, alpha=alpha, qq_size=qq_size),
        "alpha": float(alpha),
    }


def summary_test(
    n_a: int,
    mean_a: float,
    sd_a: float,
    n_b: int,
    mean_b: float,
    sd_b: float,
    alpha: float = DEFAULT_ALPHA,
) -> dict[str, object]:
    """Welch inference from summary statistics when raw rows are unavailable."""
    n_a = int(n_a)
    n_b = int(n_b)
    if n_a < 2 or n_b < 2:
        raise ValueError("Each summary group needs at least two observations.")
    if sd_a < 0 or sd_b < 0:
        raise ValueError("Standard deviations cannot be negative.")
    difference = float(mean_a - mean_b)
    variance_a = float(sd_a**2)
    variance_b = float(sd_b**2)
    standard_error_squared = variance_a / n_a + variance_b / n_b
    degenerate = standard_error_squared <= 0
    if degenerate:
        degrees_freedom = float(n_a + n_b - 2)
        standard_error = 0.0
        if abs(difference) <= 1e-12:
            t_value = 0.0
            p_value = 1.0
        else:
            t_value = math.copysign(math.inf, difference)
            p_value = 0.0
        critical = 0.0
    else:
        standard_error = float(math.sqrt(standard_error_squared))
        t_value = float(difference / standard_error)
        numerator = standard_error_squared**2
        denominator = ((variance_a / n_a) ** 2) / (n_a - 1) + ((variance_b / n_b) ** 2) / (n_b - 1)
        degrees_freedom = float(numerator / denominator) if denominator > 0 else float(n_a + n_b - 2)
        p_value = float(2.0 * stats.t.sf(abs(t_value), degrees_freedom))
        critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees_freedom))
    pooled_variance = (
        (n_a - 1) * variance_a + (n_b - 1) * variance_b
    ) / (n_a + n_b - 2)
    if pooled_variance > 0:
        d_value = float(difference / math.sqrt(pooled_variance))
        g_value = d_value * (1.0 - (3.0 / (4.0 * (n_a + n_b) - 9.0)))
    else:
        d_value = float("nan")
        g_value = float("nan")
    return {
        "welch": {
            "t": t_value,
            "df": degrees_freedom,
            "p": p_value,
            "difference": difference,
            "standard_error": standard_error,
            "ci_low": difference - critical * standard_error,
            "ci_high": difference + critical * standard_error,
            "alpha": float(alpha),
            "degenerate": degenerate,
        },
        "effect_sizes": {
            "cohens_d": d_value,
            "hedges_g": float(g_value),
        },
        "group_a": {"n": n_a, "mean": float(mean_a), "sd": float(sd_a)},
        "group_b": {"n": n_b, "mean": float(mean_b), "sd": float(sd_b)},
    }


def power_design(
    effect_size: float,
    n1: int,
    alpha: float = DEFAULT_ALPHA,
    target_power: float = 0.80,
    ratio: float = 1.0,
    alternative: str = "two-sided",
) -> dict[str, float | int]:
    """Required n, achieved power and MDE for a two-sample design."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"Unknown alternative: {alternative}")
    power_alternative = POWER_ALTERNATIVES[alternative]
    alpha = float(np.clip(alpha, 0.001, 0.20))
    target_power = float(np.clip(target_power, 0.50, 0.99))
    ratio = float(max(ratio, 0.10))
    n1 = int(max(n1, 2))
    effect = abs(float(effect_size))
    if not math.isfinite(effect):
        return {
            "effect_size": float("nan"),
            "n1": n1,
            "n2": int(math.ceil(n1 * ratio)),
            "required_n1": 0,
            "required_n2": 0,
            "required_total": 0,
            "achieved_power": float("nan"),
            "mde": float("nan"),
            "alpha": alpha,
            "target_power": target_power,
            "ratio": ratio,
            "alternative": alternative,
        }
    if effect < 1e-6:
        return {
            "effect_size": effect,
            "n1": n1,
            "n2": int(math.ceil(n1 * ratio)),
            "required_n1": 0,
            "required_n2": 0,
            "required_total": 0,
            "achieved_power": 0.0,
            "mde": 0.0,
            "alpha": alpha,
            "target_power": target_power,
            "ratio": ratio,
            "alternative": alternative,
        }
    solver = TTestIndPower()
    required_n1 = float(
        solver.solve_power(
            effect_size=effect,
            nobs1=None,
            alpha=alpha,
            power=target_power,
            ratio=ratio,
            alternative=power_alternative,
        )
    )
    if not math.isfinite(required_n1):
        required_n1 = 2.0
    achieved = float(
        solver.solve_power(
            effect_size=effect,
            nobs1=n1,
            alpha=alpha,
            power=None,
            ratio=ratio,
            alternative=power_alternative,
        )
    )
    if not math.isfinite(achieved):
        achieved = 1.0
    mde = float(
        solver.solve_power(
            effect_size=None,
            nobs1=n1,
            alpha=alpha,
            power=target_power,
            ratio=ratio,
            alternative=power_alternative,
        )
    )
    if not math.isfinite(mde):
        mde = 0.0
    return {
        "effect_size": effect,
        "n1": n1,
        "n2": int(math.ceil(n1 * ratio)),
        "required_n1": int(math.ceil(required_n1)),
        "required_n2": int(math.ceil(required_n1 * ratio)),
        "required_total": int(math.ceil(required_n1) + math.ceil(required_n1 * ratio)),
        "achieved_power": achieved,
        "mde": mde,
        "alpha": alpha,
        "target_power": target_power,
        "ratio": ratio,
        "alternative": alternative,
    }


def power_curve(
    effect_size: float,
    max_n: int,
    alpha: float = DEFAULT_ALPHA,
    ratio: float = 1.0,
    alternative: str = "two-sided",
    points: int = 32,
) -> dict[str, object]:
    """Return a deterministic power curve for the two-sample t design."""
    if alternative not in ALTERNATIVES:
        raise ValueError(f"Unknown alternative: {alternative}")
    power_alternative = POWER_ALTERNATIVES[alternative]
    solver = TTestIndPower()
    effects = abs(float(effect_size))
    if not math.isfinite(effects):
        return {"n": [], "power": [], "alternative": alternative}
    n_values = np.unique(
        np.linspace(5, max(10, int(max_n)), int(max(12, min(points, 60)))).astype(int)
    )
    powers = []
    for n in n_values:
        value = float(
            solver.solve_power(
                effect_size=effects,
                nobs1=int(n),
                alpha=alpha,
                power=None,
                ratio=ratio,
                alternative=power_alternative,
            )
        )
        if not math.isfinite(value):
            value = 1.0
        powers.append(float(np.clip(value, 0.0, 1.0)))
    return {
        "n": [int(n) for n in n_values],
        "power": powers,
        "alternative": alternative,
    }


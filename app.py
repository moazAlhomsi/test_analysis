"""Breast-cancer evidence report and live statistical calculator."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

import charts
import dataio
import inference as inf
import models
import ui

ROOT = Path(__file__).resolve().parent
ARTIFACT_PATH = ROOT / "artifacts" / "inference_results.json"

st.set_page_config(
    page_title="Breast cancer evidence",
    page_icon="◐",
    layout="wide",
    initial_sidebar_state="collapsed",
)
ui.inject_theme()


@st.cache_data(show_spinner=False)
def get_bundle() -> models.DataBundle:
    return models.load_data()


@st.cache_data(show_spinner=False)
def get_artifact() -> dict[str, object]:
    return json.loads(ARTIFACT_PATH.read_text(encoding="utf-8"))


@st.cache_resource(show_spinner=False)
def get_models() -> dict[str, object]:
    return models.train_models(get_bundle())


def p_text(value: float | None) -> str:
    """Format p-values without pretending a finite resample is exact zero."""
    if value is None:
        return "not available"
    if not np.isfinite(value):
        return "not estimable"
    if value < 1e-300:
        return "below 1e-300"
    if value < 0.0001:
        return f"{value:.2e}"
    return f"{value:.4f}"


def number(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "not estimable"
    return f"{value:,.{digits}f}"


def percent(value: float | None, digits: int = 1) -> str:
    if value is None or not np.isfinite(value):
        return "not estimable"
    return f"{value * 100:.{digits}f}%"


def signed(value: float | None, digits: int = 3) -> str:
    if value is None or not np.isfinite(value):
        return "not estimable"
    return f"{value:+,.{digits}f}"


def statistic_text(value: float | None) -> str:
    """Format a test statistic without rendering infinity in the table."""
    if value is None or not np.isfinite(value):
        return "not estimable"
    return f"{value:.3f}"


def feature_rows(artifact: dict[str, object]) -> pd.DataFrame:
    """Build the multiplicity table from the immutable artifact."""
    rows = []
    for feature in artifact["features"]:
        tests = feature["tests"]
        effects = feature["effect_sizes"]
        adjusted = feature["adjusted"]
        rows.append(
            {
                "Feature": feature["display_name"],
                "Family": feature["family"],
                "Difference": feature["difference"]["mean"],
                "Hedges g": effects["hedges_g"],
                "Cohen d": effects["cohens_d"],
                "Cliff δ": effects["cliffs_delta"],
                "Rank r": effects["rank_biserial"],
                "Eta squared": effects["eta_squared"],
                "BCa 95%": (
                    f"{feature['difference']['bca']['low']:.3f} to "
                    f"{feature['difference']['bca']['high']:.3f}"
                ),
                "Welch p": tests["welch"]["p"],
                "Welch Holm": adjusted["welch"]["holm"],
                "Welch BH": adjusted["welch"]["bh"],
                "Mann-Whitney p": tests["mann_whitney"]["p"],
                "Mann-Whitney Holm": adjusted["mann_whitney"]["holm"],
                "Mann-Whitney BH": adjusted["mann_whitney"]["bh"],
                "Kruskal-Wallis p": tests["kruskal_wallis"]["p"],
                "Kruskal-Wallis Holm": adjusted["kruskal_wallis"]["holm"],
                "Kruskal-Wallis BH": adjusted["kruskal_wallis"]["bh"],
                "Permutation p": tests["permutation"]["p"],
                "Permutation Holm": adjusted["permutation"]["holm"],
                "Permutation BH": adjusted["permutation"]["bh"],
            }
        )
    return pd.DataFrame(rows)


def load_uploaded_groups(uploaded) -> tuple[np.ndarray, np.ndarray, tuple[str, str]] | None:
    """Read and validate a two-group CSV, keeping UI messaging in the app."""
    if uploaded is None:
        return None
    try:
        frame = pd.read_csv(uploaded)
    except Exception:
        st.error("The upload could not be parsed as CSV.")
        return None
    try:
        parsed = dataio.parse_group_frame(frame)
    except ValueError as exc:
        st.error(str(exc))
        return None
    if parsed.truncated:
        st.warning("Only the first 5,000 valid rows were used.")
    return parsed.group_a, parsed.group_b, parsed.labels


bundle = get_bundle()
artifact = get_artifact()
malignant = int((bundle.y == "malignant").sum())
benign = int((bundle.y == "benign").sum())
held_out = len(bundle.y_test)
features = artifact["dataset"]["n_features"]

ui.topbar()
ui.hero(
    "A classifier score is not a diagnosis.",
    "The original three classifiers remain intact. This report adds the question "
    "the accuracy table cannot answer: are the feature distributions different enough "
    "to support a claim, which test survives the assumptions, and how much evidence "
    "would the next study need?",
    "UCI BREAST CANCER DIAGNOSTIC DATASET",
    meta=(
        ("Data", "569 fine-needle aspirates"),
        ("Split", "70 / 30, stratified"),
        ("Inference", "seeded resampling"),
    ),
)
ui.kpi_band(
    [
        ("Masses", f"{len(bundle.x):,}", "one row per biopsied mass"),
        ("Features", str(features), "mean, standard error, worst"),
        ("Malignant", f"{malignant}", f"{malignant / len(bundle.x):.1%} of rows"),
        ("Held-out", f"{held_out}", "fixed at seed 42"),
        ("Permutations", "10,000", "for each precomputed contrast"),
    ]
)

ui.section(
    "01",
    "The data and the fixed split",
    "The target is the biopsy diagnosis. The same rows, split and random seed feed "
    "the classifiers and the inference layer, so the two analyses cannot silently "
    "disagree about the sample.",
)
left, right = st.columns([1, 1])
with left:
    ui.small_label("Class balance")
    balance = models.class_balance(bundle).copy()
    balance["share"] = balance["share"].map(lambda value: f"{value:.1%}")
    st.dataframe(balance, width="stretch")
with right:
    ui.small_label("Train and test rows")
    st.dataframe(models.split_table(bundle), width="stretch")
ui.callout(
    "Why accuracy is not the headline",
    "A model that calls every mass benign would score about 63% accuracy on this "
    "dataset. Malignant recall, precision and the false-negative count are the "
    "clinically relevant summaries; ROC AUC is a threshold-free discrimination check.",
)
with st.expander(f"Feature list ({features})"):
    family_columns = st.columns(3)
    for column, family_name in zip(
        family_columns,
        ("Mean", "Standard error", "Worst"),
    ):
        with column:
            ui.small_label(family_name)
            for feature in artifact["features"]:
                if feature["family"] == family_name:
                    st.markdown(f"- {feature['display_name']}")

ui.section(
    "02",
    "The assumption gate",
    "Shapiro–Wilk and Anderson–Darling test normality within each group. Levene and "
    "Brown–Forsythe test variance equality. The selected hypothesis test changes only "
    "through the stated rule, not through a search for a smaller p-value.",
)
st.caption(
    "These diagnostics describe the bundled feature below. Uploaded data gets its own "
    "live assumption gate in section 03."
)
gate_alpha = st.slider(
    "Significance level alpha",
    min_value=0.01,
    max_value=0.10,
    value=0.05,
    step=0.005,
    format="%.3f",
    key="alpha",
)
family = st.selectbox(
    "Assumption feature family",
    ["All features", "Mean", "Standard error", "Worst"],
    key="assumption_family",
)
assumption_candidates = [
    feature
    for feature in artifact["features"]
    if family == "All features" or feature["family"] == family
]
assumption_labels = {feature["display_name"]: feature for feature in assumption_candidates}
default_feature = "Mean radius" if "Mean radius" in assumption_labels else next(iter(assumption_labels))
chosen_name = st.selectbox(
    "Assumption feature",
    list(assumption_labels),
    index=list(assumption_labels).index(default_feature),
    key="assumption_feature",
)
direction = st.radio(
    "Assumption contrast direction",
    ["Malignant minus benign", "Benign minus malignant"],
    horizontal=True,
    key="assumption_direction",
)
chosen_feature = assumption_labels[chosen_name]["feature"]
malignant_values = bundle.x.loc[bundle.y == "malignant", chosen_feature].to_numpy()
benign_values = bundle.x.loc[bundle.y == "benign", chosen_feature].to_numpy()
if direction.startswith("Benign"):
    assumption_a, assumption_b = benign_values, malignant_values
    assumption_labels_pair = ("Benign", "Malignant")
else:
    assumption_a, assumption_b = malignant_values, benign_values
    assumption_labels_pair = ("Malignant", "Benign")
gate = inf.assumption_gate(
    assumption_a,
    assumption_b,
    alpha=gate_alpha,
)
shapiro_a = gate["group_a"]["shapiro"]
shapiro_b = gate["group_b"]["shapiro"]
anderson_a = gate["group_a"]["anderson_darling"]
anderson_b = gate["group_b"]["anderson_darling"]
levene = gate["levene"]
brown = gate["brown_forsythe"]
card_columns = st.columns(4)
with card_columns[0]:
    ui.evidence_card(
        f"{assumption_labels_pair[0]} normality",
        f"Shapiro–Wilk W = {number(shapiro_a['statistic'], 3)}; "
        f"Anderson–Darling p = {p_text(anderson_a['p'])}.",
        value=f"p {p_text(shapiro_a['p'])}",
        badge_text="reject" if shapiro_a["p"] < gate_alpha else "retain",
        tone="cyan" if shapiro_a["p"] < gate_alpha else "emerald",
    )
with card_columns[1]:
    ui.evidence_card(
        f"{assumption_labels_pair[1]} normality",
        f"Shapiro–Wilk W = {number(shapiro_b['statistic'], 3)}; "
        f"Anderson–Darling p = {p_text(anderson_b['p'])}.",
        value=f"p {p_text(shapiro_b['p'])}",
        badge_text="reject" if shapiro_b["p"] < gate_alpha else "retain",
        tone="cyan" if shapiro_b["p"] < gate_alpha else "emerald",
    )
with card_columns[2]:
    ui.evidence_card(
        "Variance equality",
        f"Levene p = {p_text(levene['p'])}; Brown–Forsythe p = {p_text(brown['p'])}. "
        "Welch is not pooled even when equality is retained.",
        value=f"Levene {p_text(levene['p'])}",
        badge_text="unequal" if gate["variance_flag"] else "comparable",
        tone="cyan" if gate["variance_flag"] else "emerald",
    )
with card_columns[3]:
    ui.evidence_card(
        "Selected by the gate",
        gate["rationale"],
        value=gate["selected_test"],
        badge_text="pre-specified rule",
        tone="emerald",
    )
qq_a, qq_b = charts.qq_chart(
    gate,
    label_a=assumption_labels_pair[0],
    label_b=assumption_labels_pair[1],
)
qq_columns = st.columns(2)
with qq_columns[0]:
    st.altair_chart(qq_a, width="stretch")
with qq_columns[1]:
    st.altair_chart(qq_b, width="stretch")
diagnostics = pd.DataFrame(
    [
        {
            "Diagnostic": "Shapiro–Wilk p",
            assumption_labels_pair[0]: p_text(shapiro_a["p"]),
            assumption_labels_pair[1]: p_text(shapiro_b["p"]),
        },
        {
            "Diagnostic": "Anderson–Darling p",
            assumption_labels_pair[0]: p_text(anderson_a["p"]),
            assumption_labels_pair[1]: p_text(anderson_b["p"]),
        },
        {
            "Diagnostic": "Levene p",
            assumption_labels_pair[0]: p_text(levene["p"]),
            assumption_labels_pair[1]: "not applicable",
        },
        {
            "Diagnostic": "Brown–Forsythe p",
            assumption_labels_pair[0]: p_text(brown["p"]),
            assumption_labels_pair[1]: "not applicable",
        },
    ]
)
st.dataframe(diagnostics, hide_index=True, width="stretch")
st.caption(
    "At n above 100, normality tests can reject small departures that the Q-Q plot "
    "shows to be harmless. The gate is a conservative fallback, not proof that a "
    "rank test is the only valid analysis."
)

ui.section(
    "03",
    "Three answers to the same contrast",
    "Welch tests the mean difference without pooling variance. Mann–Whitney tests "
    "stochastic ordering. The permutation test asks how often a relabelling produces "
    "a difference at least this large. The interval is BCa, not a normal approximation.",
)
source = st.radio(
    "Input source",
    ["Bundled feature", "Summary statistics", "Upload CSV"],
    horizontal=True,
    key="source_mode",
)
if source == "Bundled feature":
    st.caption(
        f"Using {chosen_name} from the assumption gate, with the contrast "
        f"{direction.lower()}. Change the feature, direction, or alpha in section 02."
    )
    group_a, group_b = assumption_a, assumption_b
    group_labels = assumption_labels_pair
    feature_name = chosen_feature
    evidence = inf.analyze_groups(
        group_a,
        group_b,
        alpha=gate_alpha,
        n_permutations=10_000,
        n_bootstrap=10_000,
        seed=inf.DEFAULT_SEED,
    )
    evidence["source"] = "bundled"
    evidence["feature"] = feature_name
elif source == "Summary statistics":
    st.caption(
        "Summary mode uses Welch inference from reported n, mean and SD. It cannot "
        "run Shapiro–Wilk, permutation, or BCa diagnostics without rows."
    )
    summary_columns = st.columns(4)
    with summary_columns[0]:
        n_a = st.number_input("Group A n", min_value=3, max_value=100_000, value=100, step=1)
    with summary_columns[1]:
        mean_a = st.number_input("Group A mean", value=0.0, step=0.1, format="%.3f")
    with summary_columns[2]:
        sd_a = st.number_input("Group A SD", min_value=0.0, value=1.0, step=0.1, format="%.3f")
    with summary_columns[3]:
        n_b = st.number_input("Group B n", min_value=3, max_value=100_000, value=100, step=1)
    summary_columns_b = st.columns(2)
    with summary_columns_b[0]:
        mean_b = st.number_input("Group B mean", value=0.5, step=0.1, format="%.3f")
    with summary_columns_b[1]:
        sd_b = st.number_input("Group B SD", min_value=0.0, value=1.0, step=0.1, format="%.3f")
    summary = inf.summary_test(
        int(n_a),
        float(mean_a),
        float(sd_a),
        int(n_b),
        float(mean_b),
        float(sd_b),
        alpha=gate_alpha,
    )
    evidence = {
        "source": "summary",
        "feature": "summary statistics",
        "group_a": summary["group_a"],
        "group_b": summary["group_b"],
        "tests": {"welch": summary["welch"]},
        "effect_sizes": summary["effect_sizes"],
        "difference": {"mean": summary["welch"]["difference"], "bca": None},
        "assumptions": None,
        "alpha": gate_alpha,
    }
    group_labels = ("Group A", "Group B")
else:
    uploaded = st.file_uploader(
        "CSV with a group column and a numeric value column",
        type=["csv"],
        key="uploaded_groups",
    )
    st.caption(
        "Group A is the first label in the file; Group B is the second. The "
        "contrast is A minus B. Exactly two labels are accepted."
    )
    parsed = load_uploaded_groups(uploaded)
    if parsed is None:
        st.info("The bundled feature remains selected until a valid two-group CSV is loaded.")
        labels = {feature["display_name"]: feature for feature in artifact["features"]}
        feature_name = labels["Mean radius"]["feature"]
        group_a = bundle.x.loc[bundle.y == "malignant", feature_name].to_numpy()
        group_b = bundle.x.loc[bundle.y == "benign", feature_name].to_numpy()
        group_labels = ("Malignant", "Benign")
        evidence = inf.analyze_groups(
            group_a,
            group_b,
            alpha=gate_alpha,
            n_permutations=10_000,
            n_bootstrap=10_000,
            seed=inf.DEFAULT_SEED,
        )
        evidence["source"] = "bundled"
        evidence["feature"] = feature_name
    else:
        group_a, group_b, group_labels = parsed
        evidence = inf.analyze_groups(
            group_a,
            group_b,
            alpha=gate_alpha,
            n_permutations=10_000,
            n_bootstrap=10_000,
            seed=inf.DEFAULT_SEED,
        )
        evidence["source"] = "upload"
        evidence["feature"] = "uploaded groups"

welch = evidence["tests"]["welch"]
mann = evidence["tests"].get("mann_whitney")
kruskal = evidence["tests"].get("kruskal_wallis")
permutation = evidence["tests"].get("permutation")
bca = evidence["difference"].get("bca")
effects = evidence["effect_sizes"]
suite_rows = [
    {
        "Test": "Welch t",
        "Statistic": statistic_text(welch["t"]),
        "p": welch["p"],
        "Difference": f"{welch['difference']:+.3f}",
    }
]
if mann:
    suite_rows.append(
        {
            "Test": "Mann–Whitney U",
            "Statistic": statistic_text(mann["u"]),
            "p": mann["p"],
            "Difference": "",
        }
    )
if kruskal:
    suite_rows.append(
        {
            "Test": "Kruskal–Wallis H",
            "Statistic": statistic_text(kruskal["h"]),
            "p": kruskal["p"],
            "Difference": "",
        }
    )
if permutation:
    suite_rows.append(
        {
            "Test": "Permutation",
            "Statistic": statistic_text(permutation["statistic"]),
            "p": permutation["p"],
            "Difference": f"{permutation['statistic']:+.3f}",
        }
    )
suite = pd.DataFrame(suite_rows)
left, right = st.columns([1.2, 0.8])
with left:
    ui.small_label("Hypothesis suite")
    st.dataframe(
        suite,
        hide_index=True,
        width="stretch",
        column_config={
            "p": st.column_config.NumberColumn(format="%.3g"),
        },
    )
with right:
    ui.small_label("Magnitude")
    ui.metric_line("Hedges g", signed(effects.get("hedges_g"), 3), "cyan")
    ui.metric_line("Cohen d", signed(effects.get("cohens_d"), 3))
    ui.metric_line("Cliff delta", signed(effects.get("cliffs_delta"), 3))
    ui.metric_line("Rank-biserial r", signed(effects.get("rank_biserial"), 3))
    ui.metric_line("Eta squared", number(effects.get("eta_squared"), 3))
if bca:
    interval_copy = (
        f"The BCa 95% interval for {group_labels[0]} minus {group_labels[1]} is "
        f"[{number(bca['low'], 3)}, {number(bca['high'], 3)}]. It quantifies "
        "precision; a p-value only ranks compatibility with the null."
    )
else:
    interval_copy = (
        "The BCa interval is unavailable in summary mode because it needs raw rows "
        "for resampling. The p-value still ranks compatibility with the null."
    )
ui.callout("The interval is the estimate", interval_copy)
if welch.get("degenerate"):
    ui.callout(
        "Zero variance in both groups",
        "The Welch standard error is zero. The p-value shown is the limiting "
        "result: zero when the constant means differ, one when they are identical. "
        "The standardised effect is not estimable; the raw difference is a point "
        "estimate with no sampling spread.",
    )
if evidence["source"] == "bundled":
    selected_record = next(
        feature for feature in artifact["features"] if feature["feature"] == evidence["feature"]
    )
    adjusted = selected_record["adjusted"]
    ui.metric_line("Holm-adjusted Welch p", p_text(adjusted["welch"]["holm"]))
    ui.metric_line("BH-adjusted Welch p", p_text(adjusted["welch"]["bh"]))
    st.caption(
        "Adjusted values use the full 30-feature family. A rank-test p-value is "
        "shown raw in the suite and adjusted in section 04."
    )
selected_test = evidence["assumptions"]["selected_test"] if evidence["assumptions"] else "Welch t-test"
selected_p = (
    mann["p"]
    if selected_test == "Mann–Whitney U" and mann
    else welch["p"]
)
decision = "reject" if selected_p < gate_alpha else "do not reject"
ui.callout(
    f"Decision at alpha {gate_alpha:.3f}",
    f"The gate selects {selected_test}; its p-value is {p_text(selected_p)}. "
    f"At the stated alpha the test would {decision} the null of no difference. "
    "This is a feature-level association, not a diagnostic rule and not a causal claim.",
)
if evidence["source"] == "upload" and evidence["assumptions"] is not None:
    gate = evidence["assumptions"]
    ui.small_label("Live input assumption gate")
    ui.metric_line(
        "Shapiro–Wilk p (A / B)",
        f"{p_text(gate['group_a']['shapiro']['p'])} / {p_text(gate['group_b']['shapiro']['p'])}",
    )
    ui.metric_line(
        "Anderson–Darling p (A / B)",
        f"{p_text(gate['group_a']['anderson_darling']['p'])} / {p_text(gate['group_b']['anderson_darling']['p'])}",
    )
    ui.metric_line(
        "Levene / Brown–Forsythe p",
        f"{p_text(gate['levene']['p'])} / {p_text(gate['brown_forsythe']['p'])}",
    )
    ui.metric_line("Live gate selection", gate["selected_test"], "cyan")
    st.caption(gate["rationale"])
if evidence["assumptions"] is not None:
    if welch.get("degenerate"):
        st.caption(
            "The rejection-region plot is undefined because both groups are constant "
            "and the Welch statistic is infinite. The decision above is the limiting result."
        )
    else:
        rejection = charts.rejection_chart(
            evidence,
            gate_alpha,
            label_a=group_labels[0],
            label_b=group_labels[1],
        )
        st.altair_chart(rejection, width="stretch")
else:
    st.caption("The rejection-region plot requires raw rows; summary mode cannot draw it.")

ui.section(
    "04",
    "Multiplicity across 30 features",
    "Thirty features means thirty chances to call a difference. Holm controls the "
    "family-wise error rate; Benjamini–Hochberg controls the false discovery rate. "
    "The precomputed permutation and BCa columns use the same seed and all 10,000 "
    "resamples for every feature.",
)
table_columns = st.columns(2)
with table_columns[0]:
    table_family = st.selectbox(
        "Table family",
        ["All features", "Mean", "Standard error", "Worst"],
        key="table_family",
    )
with table_columns[1]:
    test_family = st.selectbox(
        "Test family",
        ["Welch", "Mann–Whitney", "Kruskal–Wallis", "Permutation"],
        key="table_test",
    )
test_columns = {
    "Welch": {"p": "Welch p", "holm": "Welch Holm", "bh": "Welch BH"},
    "Mann–Whitney": {"p": "Mann-Whitney p", "holm": "Mann-Whitney Holm", "bh": "Mann-Whitney BH"},
    "Kruskal–Wallis": {"p": "Kruskal-Wallis p", "holm": "Kruskal-Wallis Holm", "bh": "Kruskal-Wallis BH"},
    "Permutation": {"p": "Permutation p", "holm": "Permutation Holm", "bh": "Permutation BH"},
}
selected_test_columns = test_columns[test_family]
sort_key = st.selectbox(
    "Sort table by",
    ["Hedges g magnitude", "Raw p", "Holm p", "BH p"],
    key="table_sort",
)
all_rows = feature_rows(artifact)
table = all_rows
if table_family != "All features":
    table = table.loc[table["Family"] == table_family]
if sort_key == "Hedges g magnitude":
    table = table.assign(order=table["Hedges g"].abs()).sort_values("order", ascending=False)
elif sort_key == "Raw p":
    table = table.sort_values(selected_test_columns["p"])
elif sort_key == "Holm p":
    table = table.sort_values(selected_test_columns["holm"])
else:
    table = table.sort_values(selected_test_columns["bh"])
table = table.drop(columns=["order"], errors="ignore")
family_size = len(all_rows)
raw_count = int((all_rows[selected_test_columns["p"]] < gate_alpha).sum())
holm_count = int((all_rows[selected_test_columns["holm"]] < gate_alpha).sum())
bh_count = int((all_rows[selected_test_columns["bh"]] < gate_alpha).sum())
ui.metric_line(f"Significant raw {test_family}", f"{raw_count} / {family_size}")
ui.metric_line("Significant after Holm", f"{holm_count} / {family_size}")
ui.metric_line("Significant after BH", f"{bh_count} / {family_size}")
st.caption(
    f"Counts use alpha {gate_alpha:.3f}; adjusted p-values are precomputed from the "
    "full 30-feature family."
)
table_columns_spec = [
    {"label": "Feature", "short": "Feature", "class": "col-feature"},
    {"label": "Family", "short": "Family", "class": "col-family"},
    {"label": "Difference", "short": "Diff", "class": "col-difference", "numeric": "1"},
    {"label": "Hedges g", "short": "g", "class": "col-g", "numeric": "1"},
    {"label": "Cohen d", "short": "d", "class": "col-d", "numeric": "1"},
    {"label": "Cliff δ", "short": "Cliff", "class": "col-cliff", "numeric": "1"},
    {"label": "Rank r", "short": "r", "class": "col-rank", "numeric": "1"},
    {"label": "Eta squared", "short": "η²", "class": "col-eta", "numeric": "1"},
    {"label": "BCa 95%", "short": "BCa", "class": "col-bca", "numeric": "1"},
    {"label": "raw p", "short": "raw", "class": "col-p", "numeric": "1"},
    {"label": "Holm p", "short": "Holm", "class": "col-holm", "numeric": "1"},
    {"label": "BH p", "short": "BH", "class": "col-bh", "numeric": "1"},
]

def table_number(value: float) -> str:
    """Compact tabular formatting for the artifact table."""
    return f"{value:.3g}" if np.isfinite(value) else "not estimable"


table_rows = []
for _, row in table.iterrows():
    table_rows.append(
        [
            str(row["Feature"]),
            str(row["Family"]),
            f"{row['Difference']:+.3f}",
            f"{row['Hedges g']:+.3f}",
            f"{row['Cohen d']:+.3f}",
            f"{row['Cliff δ']:+.3f}",
            f"{row['Rank r']:+.3f}",
            f"{row['Eta squared']:.3f}",
            str(row["BCa 95%"]),
            table_number(float(row[selected_test_columns["p"]])),
            table_number(float(row[selected_test_columns["holm"]])),
            table_number(float(row[selected_test_columns["bh"]])),
        ]
    )
ui.report_table(table_columns_spec, table_rows)
if table_family == "All features":
    table_scope = f"All {family_size} features are listed below."
else:
    table_scope = (
        f"Showing {len(table)} {table_family.lower()} features; counts use all "
        f"{family_size}."
    )
st.caption(
    f"{table_scope} Wider screens add the difference, Cohen d, Cliff δ, rank-biserial "
    "r, eta squared, and BCa interval columns. Below 760px the table keeps feature, "
    "Hedges g, raw p, Holm p, and BH p."
)
st.download_button(
    "Download the inference artifact",
    data=json.dumps(artifact, indent=2, ensure_ascii=False),
    file_name="inference_results.json",
    mime="application/json",
)
st.caption(
    "The permutation p-value is a Monte Carlo estimate with plus-one correction; "
    "it cannot fall below 1/10,001 with 10,000 draws. The BCa interval is seeded and "
    "reproducible, not a Bayesian credible interval."
)

ui.section(
    "05",
    "Power and minimum detectable effect",
    "Power is a property of the design, not a compliment for a completed test. The "
    "calculator reports prospective power if the observed effect were the true effect, "
    "the required n at the chosen alpha and target power, and the smallest effect the "
    "current sample could detect.",
)
power_columns = st.columns(3)
with power_columns[0]:
    effect_source = st.radio(
        "Effect input",
        ["Observed Hedges g", "Custom Cohen d"],
        key="power_effect_source",
    )
with power_columns[1]:
    target_power = st.slider(
        "Target power",
        min_value=0.70,
        max_value=0.95,
        value=0.80,
        step=0.01,
        format="%.2f",
        key="target_power",
    )
with power_columns[2]:
    alternative = st.selectbox(
        "Alternative",
        ["two-sided", "greater", "less"],
        key="power_alternative",
    )
raw_observed_g = effects.get("hedges_g", 0.0)
observed_g = (
    abs(float(raw_observed_g))
    if raw_observed_g is not None and np.isfinite(float(raw_observed_g))
    else float("nan")
)
if effect_source == "Observed Hedges g":
    design_effect = observed_g
else:
    design_effect = st.number_input(
        "Cohen d to detect",
        min_value=0.05,
        max_value=3.0,
        value=0.50,
        step=0.05,
        format="%.2f",
        key="custom_d",
    )
sample_basis = st.radio(
    "Sample-size basis",
    ["Observed allocation", "Equal groups"],
    horizontal=True,
    key="sample_basis",
)
observed_n = int(evidence["group_a"]["n"])
observed_ratio = float(evidence["group_b"]["n"] / max(evidence["group_a"]["n"], 1))
if sample_basis == "Observed allocation":
    design_n = observed_n
    design_ratio = observed_ratio
else:
    design_n = st.number_input(
        "n per group",
        min_value=3,
        max_value=100_000,
        value=max(observed_n, 20),
        step=1,
        key="custom_n",
    )
    design_ratio = 1.0
design = inf.power_design(
    design_effect,
    design_n,
    alpha=gate_alpha,
    target_power=target_power,
    ratio=design_ratio,
    alternative=alternative,
)
power_cards = st.columns(4)
with power_cards[0]:
    ui.evidence_card(
        "Required n",
        "Per group at the chosen target power. The total is reported below.",
        value=f"{design['required_n1']:,}" if design["required_n1"] else "not estimable",
        tone="cyan",
    )
with power_cards[1]:
    ui.evidence_card(
        "Total required",
        "Both groups, using the current allocation ratio.",
        value=f"{design['required_total']:,}" if design["required_total"] else "not estimable",
    )
with power_cards[2]:
    ui.evidence_card(
        "Achieved power",
        "At the current n and the selected standardised effect.",
        value=percent(design["achieved_power"], 1),
    )
with power_cards[3]:
    ui.evidence_card(
        "MDE at target",
        "The smallest standardised effect detectable with the current n and power.",
        value=number(design["mde"], 3),
        tone="emerald",
    )
ui.metric_line("Effect input", f"{number(design_effect, 3)} (standardised)")
ui.metric_line("Alpha", f"{gate_alpha:.3f}")
ui.metric_line("Allocation", f"{design_n:,} to {int(np.ceil(design_n * design_ratio)):,}")
if np.isfinite(design_effect):
    curve_max = min(max(int(design["required_n1"] * 2), design_n * 2, 30), 20_000)
    power_curve = inf.power_curve(
        design_effect,
        curve_max,
        alpha=gate_alpha,
        ratio=design_ratio,
        alternative=alternative,
    )
    st.altair_chart(charts.power_chart(power_curve, design), width="stretch")
    saturation_n = next(
        (n for n, value in zip(power_curve["n"], power_curve["power"]) if value >= 0.999),
        None,
    )
    if saturation_n:
        st.caption(
            f"At g = {design_effect:.3f}, the {alternative} curve reaches 1.0 by n = {saturation_n:,} per "
            f"group; the {design['required_n1']:,}-per-group requirement is the inverse "
            "calculation at the selected target power. Power is computed with statsmodels "
            "TTestIndPower for a two-sample t design. It is a design calculation, not "
            "observed power, and it is not a guarantee for the rank test selected by the "
            "assumption gate."
        )
    else:
        st.caption(
            "Power is computed with statsmodels TTestIndPower for a two-sample t design. "
            "It is a design calculation, not observed power, and it is not a guarantee for "
            "the rank test selected by the assumption gate."
        )
else:
    st.info(
        "The observed Hedges g is undefined for zero-variance groups. Switch Effect input "
        "to Custom Cohen d to run the design calculation."
    )

ui.section(
    "06",
    "The original classifiers, intact",
    "The three original classifiers still train at page load on the same training rows "
    "and are scored once on the same held-out rows. The added inference layer does not "
    "change their hyperparameters or their split.",
)
model_map = get_models()
comparison = models.comparison_table(model_map, bundle)
st.dataframe(
    comparison,
    width="stretch",
    column_config={
        "test accuracy": st.column_config.NumberColumn(format="%.3f"),
        "malignant recall": st.column_config.NumberColumn(format="%.3f"),
        "malignant precision": st.column_config.NumberColumn(format="%.3f"),
        "ROC AUC": st.column_config.NumberColumn(format="%.3f"),
        "train-test gap": st.column_config.NumberColumn(format="%+.3f"),
    },
)
st.caption(
    "Malignant recall is the share of true cancers the model catches. The train-test "
    "gap is a diagnostic, not a verdict; a small gap can still hide an unstable model."
)
model_tabs = st.tabs(list(models.MODEL_NAMES))
for tab, name in zip(model_tabs, models.MODEL_NAMES):
    with tab:
        model = model_map[name]
        metrics = models.metric_row(model, bundle)
        metric_columns = st.columns(4)
        with metric_columns[0]:
            ui.evidence_card("Test accuracy", "Held-out rows only.", value=percent(metrics["test_accuracy"]))
        with metric_columns[1]:
            ui.evidence_card(
                "Malignant recall",
                "Sensitivity at the default threshold.",
                value=percent(metrics["malignant_recall"]),
                tone="cyan",
            )
        with metric_columns[2]:
            ui.evidence_card(
                "Malignant precision",
                "Of the predicted cancers, the share that are cancers.",
                value=percent(metrics["malignant_precision"]),
            )
        with metric_columns[3]:
            ui.evidence_card(
                "ROC AUC",
                "Threshold-free discrimination on the holdout.",
                value=number(metrics["roc_auc"], 3),
                tone="emerald",
            )
        ui.body(models.MODEL_NOTES[name])
        if abs(metrics["train_test_gap"]) > 0.05:
            ui.callout(
                "Train-test gap",
                f"The gap is {metrics['train_test_gap']:+.1%}. Check the split, "
                "the model complexity, and the precision of the estimate before "
                "treating the holdout number as stable.",
            )
        if name in ("Logistic regression", "Random forest"):
            importance = models.feature_importance(model, bundle.x.columns, limit=10)
            if not importance.empty:
                importance_value = "relative importance" if "relative importance" in importance.columns else "absolute coefficient"
                st.altair_chart(
                    charts.importance_chart(importance, name, importance_value),
                    width="stretch",
                )
                st.caption(
                    "Random-forest importance is impurity-based and biased toward "
                    "continuous or high-cardinality features. Logistic coefficients "
                    "are absolute values on the raw feature scale, so magnitude is "
                    "not comparable across differently scaled columns."
                )
        report_columns = st.columns([1, 1.2])
        with report_columns[0]:
            ui.small_label("Confusion matrix")
            st.dataframe(models.confusion_table(model, bundle), width="stretch")
        with report_columns[1]:
            ui.small_label("Held-out classification report")
            st.dataframe(models.report_table(model, bundle).round(3), width="stretch")
        roc_columns = st.columns([1.2, 0.8])
        with roc_columns[0]:
            false_positive, true_positive, auc_value = models.roc_data(model, bundle)
            st.altair_chart(
                charts.roc_chart(false_positive, true_positive, auc_value, name),
                width="stretch",
            )
        with roc_columns[1]:
            ui.callout(
                "What the curve does not say",
                "ROC AUC is invariant to the decision threshold and to class prevalence "
                "in ways that can flatter a screening claim. Read it beside recall, "
                "precision and the confusion matrix."
            )

ui.section(
    "07",
    "What was computed",
    "The report separates description, assumption diagnosis, hypothesis testing, "
    "effect magnitude, multiplicity control, and design sensitivity. Each layer has "
    "one job.",
)
software = artifact.get("software", {})
ui.method_note(
    "<strong>Data:</strong> UCI Machine Learning Repository, Breast Cancer Wisconsin "
    "(Diagnostic), 569 rows and 30 features, loaded from the bundled scikit-learn copy. "
    "<strong>Split:</strong> stratified 70/30 at seed 42, shared by all classifiers. "
    "<strong>Assumption gate:</strong> Shapiro–Wilk and Anderson–Darling per group; "
    "Levene with mean centering and Brown–Forsythe with median centering; Q-Q "
    "diagnostics. <strong>Tests:</strong> Welch t, Mann–Whitney U, Kruskal–Wallis H, "
    "10,000-resample two-sided permutation; one-way ANOVA supplies eta squared. "
    "<strong>Effect sizes:</strong> Hedges g, "
    "Cohen d, Cliff delta, rank-biserial r, eta squared. <strong>Intervals:</strong> "
    "BCa 95% with 10,000 bootstrap resamples. <strong>Multiplicity:</strong> Holm "
    "family-wise and Benjamini–Hochberg FDR across all 30 features. "
    "<strong>Power:</strong> statsmodels TTestIndPower for a two-sample design. "
    f"<strong>Runtime:</strong> Python {software.get('python', '3.12')}, "
    f"Streamlit 1.68, scikit-learn {software.get('scikit_learn', '1.7.2')}, "
    f"SciPy {software.get('scipy', '1.16.2')}, "
    f"statsmodels {software.get('statsmodels', '0.14.6')}. "
    f"<strong>Artifact:</strong> generated {artifact.get('generated_at', 'unknown')}."
)
ui.callout(
    "Limits that travel with the result",
    "The rows are observational and the split is fixed, so the p-values describe "
    "separation in this cohort rather than a deployable diagnostic rule. The permutation "
    "test is Monte Carlo, not exhaustive enumeration. The classifiers are evaluated "
    "on 171 held-out masses; that is enough to compare them, not enough to certify a "
    "clinical workflow. No result here diagnoses anyone.",
)
ui.footer(
    "<strong>MOAZ_</strong> Statistical evidence report. "
    f"{len(bundle.x):,} masses, {features} features, one fixed holdout. "
    "Original classifiers preserved; inference added."
)

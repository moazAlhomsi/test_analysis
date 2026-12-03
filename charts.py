"""Responsive Altair diagnostics for the evidence report."""
from __future__ import annotations

import altair as alt
import numpy as np
import pandas as pd
from scipy import stats

BACKGROUND = "#07090D"
HAIRLINE = "#1E2938"
INK = "#E8EEF6"
MUTED = "#A7B7CA"
CYAN = "#22D3EE"
EMERALD = "#10B981"
AMBER = "#F59E0B"


def _theme(chart: alt.Chart) -> alt.Chart:
    """Apply one chart grammar to every diagnostic surface."""
    return (
        chart.configure(background=BACKGROUND)
        .configure_axis(
            gridColor=HAIRLINE,
            domainColor=HAIRLINE,
            tickColor=HAIRLINE,
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=12,
            titleFontSize=12,
            gridOpacity=0.55,
        )
        .configure_title(color=INK, fontSize=14, anchor="start", offset=10)
        .configure_legend(
            labelColor=MUTED,
            titleColor=MUTED,
            labelFontSize=12,
            titleFontSize=12,
            orient="bottom",
        )
        .configure_view(stroke=None)
    )


def qq_chart(
    assumptions: dict[str, object],
    label_a: str,
    label_b: str,
) -> tuple[alt.Chart, alt.Chart]:
    """Build two responsive Q-Q charts with normal-reference lines."""
    charts = []
    for key, label, color in (
        ("group_a", label_a, CYAN),
        ("group_b", label_b, EMERALD),
    ):
        diagnostic = assumptions[key]["qq"]
        points = pd.DataFrame(diagnostic["points"], columns=["theoretical", "observed"])
        if points.empty:
            charts.append(
                alt.Chart(pd.DataFrame({"text": ["Too few finite rows"]}))
                .mark_text(color=MUTED, fontSize=12)
                .encode(text="text:N")
                .properties(title=f"{label} Q-Q", height=230)
            )
            continue
        slope = float(diagnostic["slope"])
        intercept = float(diagnostic["intercept"])
        line_x = np.linspace(points["theoretical"].min(), points["theoretical"].max(), 100)
        reference = pd.DataFrame(
            {"theoretical": line_x, "reference": intercept + slope * line_x}
        )
        scatter = (
            alt.Chart(points)
            .mark_circle(size=28, color=color, opacity=0.8)
            .encode(
                x=alt.X("theoretical:Q", title="Theoretical normal quantile"),
                y=alt.Y("observed:Q", title="Observed"),
                tooltip=[
                    alt.Tooltip("theoretical:Q", title="Theoretical", format=".3f"),
                    alt.Tooltip("observed:Q", title="Observed", format=".3f"),
                ],
            )
        )
        reference_line = (
            alt.Chart(reference)
            .mark_line(color=MUTED, strokeDash=[5, 4], strokeWidth=1)
            .encode(x="theoretical:Q", y="reference:Q")
        )
        chart = (
            (scatter + reference_line)
            .properties(title=f"{label} Q-Q", height=230, width="container")
            .interactive()
        )
        charts.append(_theme(chart))
    return charts[0], charts[1]


def rejection_chart(
    result: dict[str, object],
    alpha: float,
    label_a: str,
    label_b: str,
) -> alt.Chart:
    """Build the null t density, shaded tails, and observed statistic."""
    welch = result["tests"]["welch"]
    degrees_freedom = max(float(welch["df"]), 1.0)
    observed = float(welch["t"])
    critical = float(stats.t.ppf(1.0 - alpha / 2.0, degrees_freedom))
    limit = max(5.5, abs(observed) + 1.0, critical + 0.8)
    x_values = np.linspace(-limit, limit, 500)
    frame = pd.DataFrame(
        {
            "t": x_values,
            "density": stats.t.pdf(x_values, degrees_freedom),
            "reject": np.abs(x_values) >= critical,
        }
    )
    base = alt.Chart(frame).encode(
        x=alt.X("t:Q", title="t statistic"),
        y=alt.Y("density:Q", title="Density"),
    )
    area = base.mark_area(opacity=0.28).encode(
        color=alt.condition(
            alt.datum.reject,
            alt.value(CYAN),
            alt.value("rgba(0,0,0,0)"),
        ),
        tooltip=[
            alt.Tooltip("t:Q", title="t", format=".2f"),
            alt.Tooltip("density:Q", title="Density", format=".4f"),
        ],
    )
    density = base.mark_line(color=INK, strokeWidth=1.5)
    critical_frame = pd.DataFrame({"x": [-critical, critical]})
    critical_rules = (
        alt.Chart(critical_frame)
        .mark_rule(color=MUTED, strokeDash=[4, 4], strokeWidth=1)
        .encode(x="x:Q")
    )
    observed_rule = (
        alt.Chart(pd.DataFrame({"x": [observed]}))
        .mark_rule(color=EMERALD, strokeWidth=2)
        .encode(
            x="x:Q",
            tooltip=[alt.Tooltip("x:Q", title="Observed t", format=".2f")],
        )
    )
    chart = (
        (area + density + critical_rules + observed_rule)
        .properties(
            title=f"{label_a} minus {label_b}, alpha {alpha:.3f}, df {degrees_freedom:.1f}",
            height=250,
            width="container",
        )
        .interactive()
    )
    return _theme(chart)


def power_chart(
    curve: dict[str, object],
    design: dict[str, object],
) -> alt.Chart:
    """Build the responsive power curve and its design markers."""
    frame = pd.DataFrame({"n": curve["n"], "power": curve["power"]})
    line = (
        alt.Chart(frame)
        .mark_line(color=CYAN, strokeWidth=2)
        .encode(
            x=alt.X("n:Q", title="n per group"),
            y=alt.Y(
                "power:Q",
                title="Power",
                scale=alt.Scale(domain=[0.0, 1.02]),
            ),
            tooltip=[
                alt.Tooltip("n:Q", title="n per group", format=",d"),
                alt.Tooltip("power:Q", title="Power", format=".2%"),
            ],
        )
    )
    target = (
        alt.Chart(pd.DataFrame({"power": [float(design["target_power"])]}))
        .mark_rule(color=EMERALD, strokeDash=[5, 4], strokeWidth=1.2)
        .encode(y="power:Q")
    )
    required = (
        alt.Chart(pd.DataFrame({"n": [int(design["required_n1"])]}))
        .mark_rule(color=AMBER, strokeDash=[2, 3], strokeWidth=1.2)
        .encode(x="n:Q")
    )
    chart = (
        (line + target + required)
        .properties(
            title=f"Two-sample t design power, {design.get('alternative', 'two-sided')}",
            height=240,
            width="container",
        )
        .interactive()
    )
    return _theme(chart)


def roc_chart(
    false_positive: np.ndarray,
    true_positive: np.ndarray,
    auc_value: float,
    name: str,
) -> alt.Chart:
    """Build one interactive ROC curve with a chance diagonal."""
    frame = pd.DataFrame({"fpr": false_positive, "tpr": true_positive})
    curve = (
        alt.Chart(frame)
        .mark_line(color=CYAN, strokeWidth=2)
        .encode(
            x=alt.X("fpr:Q", title="False positive rate", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("tpr:Q", title="True positive rate", scale=alt.Scale(domain=[0, 1])),
            tooltip=[
                alt.Tooltip("fpr:Q", title="False positive rate", format=".3f"),
                alt.Tooltip("tpr:Q", title="True positive rate", format=".3f"),
            ],
        )
    )
    chance = (
        alt.Chart(pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]}))
        .mark_line(color="#64748B", strokeDash=[5, 4])
        .encode(x="x:Q", y="y:Q")
    )
    chart = (
        (curve + chance)
        .properties(
            title=f"{name}, ROC AUC {auc_value:.3f}",
            height=300,
            width="container",
        )
        .interactive()
    )
    return _theme(chart)


def importance_chart(frame: pd.DataFrame, name: str, value_column: str) -> alt.Chart:
    """Build a responsive horizontal importance chart."""
    chart = (
        alt.Chart(frame)
        .mark_bar(color=CYAN, size=17)
        .encode(
            y=alt.Y("feature:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
            x=alt.X(f"{value_column}:Q", title=value_column),
            tooltip=[
                alt.Tooltip("feature:N", title="Feature"),
                alt.Tooltip(f"{value_column}:Q", title=value_column, format=".3f"),
            ],
        )
        .properties(title=f"{name}: top drivers", height=270, width="container")
        .interactive()
    )
    return _theme(chart)

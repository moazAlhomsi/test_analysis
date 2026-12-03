"""Editorial presentation layer for the breast-cancer inference report.

This module is deliberately free of statistical calculations. Every number
displayed by these helpers is produced by models.py or inference.py.
"""
from __future__ import annotations

import html
from typing import Iterable, Sequence

import streamlit as st

CSS = """
<style>
:root {
  --obsidian: #07090D;
  --surface: #0D1219;
  --raised: #131B26;
  --hairline: #1E2938;
  --hairline-bright: #304155;
  --ink: #E8EEF6;
  --muted: #A7B7CA;
  --quiet: #7F91A6;
  --cyan: #22D3EE;
  --cyan-soft: #A5F3FC;
  --emerald: #10B981;
  --emerald-soft: #6EE7B7;
  --amber: #F59E0B;
}
html, body, .stApp {
  background: var(--obsidian);
  color: var(--ink);
}
.stApp {
  font-family: "Helvetica Neue", "Segoe UI", Arial, sans-serif;
  font-feature-settings: "kern" 1, "liga" 1;
}
.block-container {
  max-width: 1180px;
  padding-top: 1.4rem;
  padding-bottom: 5rem;
}
#MainMenu, footer, header[data-testid="stHeader"], [data-testid="stToolbar"] {
  visibility: hidden;
  height: 0;
}
a { color: var(--cyan) !important; }
p, li, label, .stMarkdown, .stCaption { color: var(--muted); }
h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.035em; }

.topbar {
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 20px;
  padding: 0 0 16px 0;
  border-bottom: 1px solid var(--hairline);
  margin-bottom: 34px;
}
.wordmark {
  color: var(--ink);
  font-size: 18px;
  font-weight: 760;
  letter-spacing: -0.04em;
}
.wordmark span { color: var(--cyan); }
.topbar-note {
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}
.hero {
  max-width: 1020px;
  padding: 30px 0 34px 0;
  border-bottom: 1px solid var(--hairline);
}
.eyebrow {
  color: var(--cyan);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 650;
  letter-spacing: 0.13em;
  text-transform: uppercase;
  margin: 0 0 22px 0;
}
.stApp .hero h1 {
  margin: 0;
  max-width: 17ch;
  color: var(--ink);
  font-size: clamp(48px, 7.2vw, 86px);
  font-weight: 690;
  line-height: 0.94;
  letter-spacing: -0.065em;
}
.hero .lede {
  max-width: 70ch;
  margin: 25px 0 0 0;
  color: var(--muted);
  font-size: 18px;
  line-height: 1.62;
}
.hero-meta {
  display: flex;
  flex-wrap: wrap;
  gap: 10px 28px;
  margin-top: 27px;
  color: var(--muted);
  font-size: 13px;
}
.hero-meta strong { color: var(--ink); font-weight: 620; }

.kpi {
  display: grid;
  grid-template-columns: repeat(5, minmax(0, 1fr));
  border-top: 1px solid var(--hairline);
  border-bottom: 1px solid var(--hairline);
  margin: 0 0 20px 0;
}
.kpi-cell {
  min-height: 116px;
  padding: 22px 18px 20px 0;
  border-right: 1px solid var(--hairline);
}
.kpi-cell:last-child { border-right: 0; padding-right: 0; }
.kpi-label {
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.kpi-value {
  color: var(--ink);
  font-size: 31px;
  line-height: 1;
  letter-spacing: -0.045em;
  font-variant-numeric: tabular-nums;
  margin-top: 14px;
}
.kpi-value.cyan { color: var(--cyan); }
.kpi-note {
  color: var(--quiet);
  font-size: 13px;
  line-height: 1.4;
  margin-top: 7px;
}

.section {
  display: grid;
  grid-template-columns: 48px minmax(0, 1fr);
  gap: 16px;
  align-items: start;
  margin: 66px 0 24px 0;
  padding-top: 16px;
  border-top: 1px solid var(--hairline);
}
.section-index {
  color: var(--cyan);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 13px;
  letter-spacing: 0.04em;
  line-height: 1.5;
}
.stApp .section-title {
  margin: 0;
  color: var(--ink);
  font-size: 25px;
  font-weight: 640;
  line-height: 1.12;
  letter-spacing: -0.045em;
}
.section-note {
  max-width: 72ch;
  color: var(--muted);
  font-size: 15px;
  line-height: 1.65;
  margin-top: 10px;
}
.section-note strong { color: var(--ink); font-weight: 600; }

.small-label {
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}
.body-copy {
  max-width: 74ch;
  color: var(--muted);
  font-size: 15px;
  line-height: 1.7;
}
.body-copy strong { color: var(--ink); font-weight: 620; }

.badge {
  display: inline-flex;
  align-items: center;
  min-height: 28px;
  padding: 5px 10px;
  border: 1px solid var(--hairline-bright);
  border-radius: 4px;
  color: var(--ink);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  letter-spacing: 0.03em;
  white-space: nowrap;
}
.badge.cyan { color: var(--cyan); border-color: #155E75; }
.badge.emerald { color: var(--emerald-soft); border-color: #065F46; }

.card-grid {
  display: grid;
  grid-template-columns: repeat(3, minmax(0, 1fr));
  gap: 12px;
  margin: 12px 0 20px 0;
}
.evidence-card {
  min-height: 166px;
  padding: 18px;
  border: 1px solid var(--hairline);
  border-radius: 6px;
  background: var(--surface);
}
.evidence-card .card-top {
  display: flex;
  flex-direction: column;
  align-items: flex-start;
  justify-content: flex-start;
  gap: 8px;
}
.evidence-card h3 {
  margin: 0;
  color: var(--ink) !important;
  font-size: 16px;
  font-weight: 620;
  letter-spacing: -0.025em;
}
.evidence-card .card-body {
  margin: 14px 0 0 0;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.62;
}
.evidence-card .card-value {
  margin-top: 15px;
  color: var(--ink);
  font-size: 25px;
  line-height: 1;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.04em;
}
.evidence-card .card-value.cyan { color: var(--cyan); }
.evidence-card .card-value.emerald { color: var(--emerald-soft); }

.metric-line {
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 10px 20px;
  padding: 14px 0;
  border-bottom: 1px solid var(--hairline);
}
.metric-line:first-child { border-top: 1px solid var(--hairline); }
.metric-line .metric-name {
  color: var(--muted);
  font-size: 13px;
}
.metric-line .metric-number {
  color: var(--ink);
  font-size: 18px;
  font-variant-numeric: tabular-nums;
  letter-spacing: -0.02em;
}
.metric-line .metric-number.cyan { color: var(--cyan); }
.metric-line .metric-number.emerald { color: var(--emerald-soft); }

.table-wrap {
  overflow-x: auto;
  border: 1px solid var(--hairline);
  border-radius: 5px;
  background: var(--obsidian);
}
.report-table {
  width: 100%;
  border-collapse: collapse;
  color: var(--muted);
  font-size: 13px;
  line-height: 1.45;
  font-variant-numeric: tabular-nums;
}
.report-table th {
  position: sticky;
  top: 0;
  z-index: 1;
  padding: 10px 7px;
  border-bottom: 1px solid var(--hairline-bright);
  background: var(--surface);
  color: var(--muted);
  font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
  font-size: 12px;
  font-weight: 600;
  letter-spacing: 0.02em;
  text-align: left;
  white-space: nowrap;
}
.report-table td {
  padding: 10px 7px;
  border-bottom: 1px solid var(--hairline);
  white-space: nowrap;
}
.report-table tr:last-child td { border-bottom: 0; }
.report-table tbody tr:hover td { background: rgba(34, 211, 238, 0.045); }
.report-table .num { text-align: right; color: var(--ink); }
.report-table .feature { color: var(--ink); font-weight: 560; }
.report-table .narrow-only { display: none; }
.report-table th:first-child,
.report-table td:first-child {
  position: sticky;
  left: 0;
  background: var(--obsidian);
  z-index: 2;
  box-shadow: 1px 0 0 var(--hairline);
}
.report-table th:first-child { z-index: 3; background: var(--surface); }
.report-table tbody tr:hover td:first-child { background: #0b1118; }

.callout {
  border-top: 1px solid var(--hairline-bright);
  padding: 18px 0 4px 0;
  margin: 18px 0 22px 0;
}
.callout h3 {
  margin: 0 0 7px 0;
  color: var(--ink) !important;
  font-size: 15px;
  font-weight: 620;
}
.callout p {
  max-width: 78ch;
  margin: 0;
  color: var(--muted);
  font-size: 14px;
  line-height: 1.65;
}

.method-note {
  max-width: 82ch;
  border-top: 1px solid var(--hairline);
  padding-top: 16px;
  margin-top: 28px;
  color: var(--quiet);
  font-size: 14px;
  line-height: 1.7;
}
.method-note strong { color: var(--muted); font-weight: 620; }

.footer {
  border-top: 1px solid var(--hairline);
  margin-top: 72px;
  padding-top: 18px;
  color: var(--quiet);
  font-size: 12px;
  line-height: 1.6;
}
.footer strong { color: var(--muted); font-weight: 600; }

/* Streamlit controls */
div[data-baseweb="select"] > div,
div[data-baseweb="input"] > div,
div[data-baseweb="base-input"] {
  background: var(--surface) !important;
  border-color: var(--hairline-bright) !important;
  color: var(--ink) !important;
}
div[data-baseweb="select"] span, div[data-baseweb="input"] input {
  color: var(--ink) !important;
}
.stSlider [data-baseweb="slider"] div[role="slider"] {
  background: var(--cyan); border-color: var(--cyan);
}
.stSlider [data-baseweb="slider"] > div > div { background: var(--hairline-bright); }
.stButton > button, .stDownloadButton > button {
  border-radius: 4px;
  border: 1px solid var(--hairline-bright);
  background: transparent;
  color: var(--ink);
  font-size: 13px;
  font-weight: 620;
  min-height: 38px;
}
.stButton > button:hover, .stDownloadButton > button:hover {
  border-color: var(--cyan);
  color: var(--cyan);
  background: var(--surface);
}
.stButton > button[kind="primary"] {
  background: var(--cyan);
  color: #041014;
  border-color: var(--cyan);
}
.stButton > button[kind="primary"]:hover { background: var(--cyan-soft); color: #041014; }
.stTabs [data-baseweb="tab-list"] {
  gap: 0;
  border-bottom: 1px solid var(--hairline);
}
.stTabs [data-baseweb="tab"] {
  background: transparent;
  color: var(--muted);
  border-radius: 0;
  padding: 10px 16px;
  font-size: 13px;
}
.stTabs [aria-selected="true"] {
  color: var(--ink);
  background: var(--surface);
  box-shadow: inset 0 -2px 0 var(--cyan);
}
[data-testid="stExpander"] {
  border: 1px solid var(--hairline);
  border-radius: 5px;
  background: var(--surface);
}
[data-testid="stExpander"] summary { color: var(--ink); font-size: 13px; }
[data-testid="stDataFrame"] {
  border: 1px solid var(--hairline);
  border-radius: 5px;
  overflow: hidden;
}
[data-testid="stDataFrame"] * { font-variant-numeric: tabular-nums; }
[data-testid="stDataFrame"] [role="columnheader"] {
  color: var(--muted) !important;
  font-size: 12px !important;
  letter-spacing: 0.02em;
}
.stCaption, [data-testid="stCaptionContainer"] {
  color: var(--quiet) !important;
  font-size: 12px;
  line-height: 1.55;
}
div[data-testid="stAlert"] {
  background: var(--surface);
  border: 1px solid var(--hairline);
  color: var(--muted);
  border-radius: 5px;
}
div[data-testid="stFileUploader"] {
  border: 1px dashed var(--hairline-bright);
  border-radius: 5px;
  background: var(--surface);
  padding: 8px;
}
footer { visibility: hidden; }

@keyframes enter {
  from { opacity: 0; transform: translateY(6px); }
  to { opacity: 1; transform: translateY(0); }
}
.hero, .kpi, .section { animation: enter 0.45s cubic-bezier(.22, 1, .36, 1) both; }
.section:nth-of-type(2) { animation-delay: 0.05s; }
.section:nth-of-type(3) { animation-delay: 0.1s; }
@media (prefers-reduced-motion: reduce) {
  .hero, .kpi, .section { animation: none !important; }
  * { transition: none !important; }
}
@media (max-width: 900px) {
  .kpi { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .kpi-cell:nth-child(2n) { border-right: 0; }
  .kpi-cell { min-height: 104px; }
  .card-grid { grid-template-columns: 1fr; }
  .hero h1 { max-width: 13ch; font-size: clamp(44px, 12vw, 68px); }
}
@media (max-width: 760px) {
  .report-table .col-family,
  .report-table .col-difference,
  .report-table .col-d,
  .report-table .col-cliff,
  .report-table .col-rank,
  .report-table .col-eta,
  .report-table .col-bca { display: none; }
  .report-table { font-size: 12px; }
  .report-table th, .report-table td { padding: 9px 6px; }
  .report-table .wide-only { display: none; }
  .report-table .narrow-only { display: inline; }
}
@media (max-width: 560px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; }
  .topbar-note { display: none; }
  .hero { padding-top: 16px; }
  .hero .lede { font-size: 16px; }
  .section { grid-template-columns: 32px minmax(0, 1fr); gap: 8px; margin-top: 46px; }
  .section-title { font-size: 22px; }
  .kpi-cell { padding-right: 10px; }
  .kpi-value { font-size: 26px; }
}
</style>
"""


def _escape(value: object) -> str:
    return html.escape(str(value), quote=True)


def inject_theme() -> None:
    """Install the single stylesheet used by every section."""
    st.markdown(CSS, unsafe_allow_html=True)


def topbar(mark: str = "MOAZ_", note: str = "STATISTICAL EVIDENCE / 2026") -> None:
    """Render the quiet report masthead."""
    st.markdown(
        f'<div class="topbar"><span class="wordmark">{_escape(mark)}</span>'
        f'<span class="topbar-note">{_escape(note)}</span></div>',
        unsafe_allow_html=True,
    )


def hero(title: str, lede: str, eyebrow: str, meta: Sequence[tuple[str, str]] = ()) -> None:
    """Render the editorial opening with no decorative status dot."""
    meta_html = "".join(
        f'<span><strong>{_escape(label)}</strong> {_escape(value)}</span>'
        for label, value in meta
    )
    st.markdown(
        f'<header class="hero"><p class="eyebrow">{_escape(eyebrow)}</p>'
        f"<h1>{_escape(title)}</h1><p class=\"lede\">{_escape(lede)}</p>"
        f'<div class="hero-meta">{meta_html}</div></header>',
        unsafe_allow_html=True,
    )


def section(number: str, title: str, note: str = "") -> None:
    """Render one numbered section heading with an optional explanatory note."""
    note_html = f'<p class="section-note">{_escape(note)}</p>' if note else ""
    st.markdown(
        f'<div class="section"><div class="section-index">{_escape(number)}</div>'
        f'<div><h2 class="section-title">{_escape(title)}</h2>{note_html}</div></div>',
        unsafe_allow_html=True,
    )


def small_label(text: str) -> None:
    st.markdown(f'<div class="small-label">{_escape(text)}</div>', unsafe_allow_html=True)


def body(text: str) -> None:
    st.markdown(f'<p class="body-copy">{_escape(text)}</p>', unsafe_allow_html=True)


def badge(text: str, tone: str = "") -> str:
    """Return a plain bordered badge; no indicator dot is added."""
    class_name = "badge" if not tone else f"badge {tone}"
    return f'<span class="{class_name}">{_escape(text)}</span>'


def kpi_band(items: Iterable[tuple[str, str, str]]) -> None:
    """Render the top evidence ledger with tabular figures."""
    cells = []
    for label, value, note in items:
        cells.append(
            f'<div class="kpi-cell"><div class="kpi-label">{_escape(label)}</div>'
            f'<div class="kpi-value">{_escape(value)}</div>'
            f'<div class="kpi-note">{_escape(note)}</div></div>'
        )
    st.markdown(f'<div class="kpi">{"".join(cells)}</div>', unsafe_allow_html=True)


def evidence_card(
    title: str,
    body_text: str,
    value: str = "",
    tone: str = "",
    badge_text: str = "",
) -> None:
    """Render one bordered evidence card without a colored status marker."""
    value_class = "card-value" if not tone else f"card-value {tone}"
    value_html = f'<div class="{value_class}">{_escape(value)}</div>' if value else ""
    badge_html = badge(badge_text, tone) if badge_text else ""
    st.markdown(
        f'<article class="evidence-card"><div class="card-top"><h3>{_escape(title)}</h3>'
        f'{badge_html}</div><p class="card-body">{_escape(body_text)}</p>'
        f"{value_html}</article>",
        unsafe_allow_html=True,
    )


def metric_line(name: str, value: str, tone: str = "") -> None:
    """Render a single tabular evidence row."""
    value_class = "metric-number" if not tone else f"metric-number {tone}"
    st.markdown(
        f'<div class="metric-line"><span class="metric-name">{_escape(name)}</span>'
        f'<span class="{value_class}">{_escape(value)}</span></div>',
        unsafe_allow_html=True,
    )


def report_table(columns: Sequence[dict[str, str]], rows: Sequence[Sequence[str]]) -> None:
    """Render a responsive evidence table with desktop and compact labels."""
    head = "".join(
        f'<th scope="col" class="{_escape(column.get("class", ""))}">'
        f'<span class="wide-only">{_escape(column["label"])}</span>'
        f'<span class="narrow-only">{_escape(column.get("short", column["label"]))}</span>'
        "</th>"
        for column in columns
    )
    body_parts = []
    for row in rows:
        cells = []
        for column, value in zip(columns, row):
            classes = [column.get("class", "")]
            if column.get("numeric") == "1":
                classes.append("num")
            if column.get("class") == "col-feature":
                classes.append("feature")
            cells.append(
                f'<td class="{" ".join(filter(None, classes))}">{_escape(value)}</td>'
            )
        body_parts.append(f"<tr>{''.join(cells)}</tr>")
    st.markdown(
        '<div class="table-wrap" role="region" aria-label="Feature inference table" '
        'tabindex="0"><table class="report-table"><thead><tr>'
        f"{head}</tr></thead><tbody>{''.join(body_parts)}</tbody></table></div>",
        unsafe_allow_html=True,
    )


def callout(title: str, text: str) -> None:
    """Render a quiet methodological or interpretive note."""
    st.markdown(
        f'<div class="callout"><h3>{_escape(title)}</h3><p>{_escape(text)}</p></div>',
        unsafe_allow_html=True,
    )


def method_note(text: str) -> None:
    st.markdown(f'<div class="method-note">{text}</div>', unsafe_allow_html=True)


def footer(text: str) -> None:
    st.markdown(f'<div class="footer">{text}</div>', unsafe_allow_html=True)

"""Shared visual layer for the breast cancer models app."""
import streamlit as st

CSS = """
<style>
:root {
  --obsidian: #07090D;
  --obsidian-2: #0D1219;
  --obsidian-3: #131B26;
  --hairline: #1E2938;
  --ink: #E8EEF6;
  --muted: #94A6BB;
  --cyan: #22D3EE;
  --emerald: #10B981;
}
.stApp { background: var(--obsidian); color: var(--ink); }
.block-container { max-width: 1080px; padding-top: 3rem; padding-bottom: 4rem; }
h1, h2, h3, h4 { color: var(--ink) !important; letter-spacing: -0.02em; }
p, label, .stMarkdown, .stCaption { color: var(--muted); }
[data-testid="stMetric"] {
  background: var(--obsidian-2);
  border: 1px solid var(--hairline);
  border-radius: 14px;
  padding: 16px 18px;
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--cyan); font-variant-numeric: tabular-nums; }
.stTabs [data-baseweb="tab-list"] { gap: 4px; border-bottom: 1px solid var(--hairline); }
.stTabs [data-baseweb="tab"] {
  background: transparent; color: var(--muted); border-radius: 8px 8px 0 0;
  padding: 8px 14px; font-size: 13px;
}
.stTabs [aria-selected="true"] { background: var(--obsidian-3); color: var(--ink); }
[data-testid="stExpander"] { border: 1px solid var(--hairline); border-radius: 12px; background: var(--obsidian-2); }
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 12px; }
.eyebrow {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 11px; letter-spacing: .16em; text-transform: uppercase;
  color: var(--emerald); margin-bottom: 10px;
}
.lede { color: var(--muted); font-size: 15px; line-height: 1.75; max-width: 680px; }
.hero {
  background: linear-gradient(135deg, rgba(34,211,238,.10), rgba(16,185,129,.05) 55%, transparent);
  border: 1px solid var(--hairline); border-radius: 18px; padding: 28px 30px; margin-bottom: 22px;
}
.hero h1 { margin: 0 0 10px 0; font-size: 34px; }
.note {
  border-left: 2px solid var(--cyan); padding: 2px 0 2px 14px;
  color: var(--muted); font-size: 13px; line-height: 1.7;
}
.ok { color: var(--emerald); }
.warn { color: #F59E0B; }
hr { border-color: var(--hairline); }
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, lede: str, eyebrow: str = "Breast cancer · UCI diagnostic dataset") -> None:
    st.markdown(
        f'<div class="hero"><p class="eyebrow">{eyebrow}</p>'
        f"<h1>{title}</h1><p class=\"lede\">{lede}</p></div>",
        unsafe_allow_html=True,
    )

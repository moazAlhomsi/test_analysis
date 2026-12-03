"""Shared visual layer for the breast cancer models app.

Every helper here is presentation only. No number is produced in this module:
the values arrive from app1.py, which trains the models at runtime.
"""
from __future__ import annotations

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
  --amber: #F59E0B;
}
html, body, .stApp { background: var(--obsidian); }
.stApp { color: var(--ink); }
.block-container { max-width: 1100px; padding-top: 2.6rem; padding-bottom: 4rem; }

h1, h2, h3, h4 {
  color: var(--ink) !important;
  letter-spacing: -0.03em;
  font-weight: 650;
  line-height: 1.12;
}
p, label, .stMarkdown, .stCaption { color: var(--muted); }
a { color: var(--cyan) !important; }

/* hero ------------------------------------------------------------------ */
.hero { padding: 0 0 26px 0; border-bottom: 1px solid var(--hairline); margin-bottom: 26px; }
.hero .tag {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px; letter-spacing: .18em; text-transform: uppercase;
  color: var(--emerald); margin: 0 0 16px 0;
}
.hero h1 { margin: 0; font-size: clamp(30px, 4.2vw, 46px); max-width: 22ch; }
.hero .lede {
  color: var(--muted); font-size: 15px; line-height: 1.72;
  max-width: 62ch; margin: 16px 0 0 0;
}

/* numbered section heads ------------------------------------------------- */
.sec { display: flex; align-items: baseline; gap: 12px; margin: 30px 0 10px 0; }
.sec .n {
  font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  font-size: 10.5px; letter-spacing: .14em; color: var(--cyan);
}
.sec .t { font-size: 13px; letter-spacing: .14em; text-transform: uppercase; color: var(--ink); }
.sec .line { flex: 1; height: 1px; background: var(--hairline); }

/* KPI band --------------------------------------------------------------- */
.kpi { display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr)); gap: 1px;
       background: var(--hairline); border: 1px solid var(--hairline); border-radius: 14px;
       overflow: hidden; margin: 4px 0 22px 0; }
.kpi > div { background: var(--obsidian-2); padding: 16px 18px; }
.kpi .l { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 9.5px;
          letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.kpi .v { font-size: 26px; font-weight: 680; letter-spacing: -0.03em; color: var(--ink);
          font-variant-numeric: tabular-nums; margin-top: 6px; }
.kpi .v.accent { color: var(--cyan); }
.kpi .n { font-size: 11.5px; color: var(--muted); margin-top: 3px; }

/* body furniture --------------------------------------------------------- */
.note { border-left: 2px solid var(--cyan); padding: 2px 0 2px 14px;
        color: var(--muted); font-size: 13px; line-height: 1.7; }
.method { border: 1px solid var(--hairline); border-radius: 14px; background: var(--obsidian-2);
          padding: 18px 20px; margin-top: 26px; }
.method h4 { margin: 0 0 8px 0; font-size: 12px; letter-spacing: .14em;
             text-transform: uppercase; color: var(--ink); }
.method p { margin: 0; font-size: 12.5px; line-height: 1.7; }
.ok { color: var(--emerald); }
.warn { color: var(--amber); }

/* streamlit widgets ------------------------------------------------------ */
[data-testid="stMetric"] {
  background: var(--obsidian-2); border: 1px solid var(--hairline);
  border-radius: 14px; padding: 14px 16px;
}
[data-testid="stMetricLabel"] { color: var(--muted); }
[data-testid="stMetricValue"] { color: var(--cyan); font-variant-numeric: tabular-nums; }
.stTabs [data-baseweb="tab-list"] { gap: 2px; border-bottom: 1px solid var(--hairline); }
.stTabs [data-baseweb="tab"] {
  background: transparent; color: var(--muted); border-radius: 8px 8px 0 0;
  padding: 9px 14px; font-size: 13px; letter-spacing: -0.01em;
}
.stTabs [aria-selected="true"] { background: var(--obsidian-3); color: var(--ink); }
[data-testid="stExpander"] {
  border: 1px solid var(--hairline); border-radius: 12px; background: var(--obsidian-2);
}
[data-testid="stDataFrame"] { border: 1px solid var(--hairline); border-radius: 12px; }
div[data-testid="stProgress"] > div > div > div { background: var(--cyan); }
hr { border-color: var(--hairline); }

/* motion: entrance only, transform + opacity ----------------------------- */
@keyframes rise { from { opacity: 0; transform: translateY(8px); } to { opacity: 1; transform: none; } }
.hero, .kpi { animation: rise .55s cubic-bezier(.22, 1, .36, 1) both; }
.kpi > div:nth-child(2) { animation: rise .55s cubic-bezier(.22, 1, .36, 1) .05s both; }
.kpi > div:nth-child(3) { animation: rise .55s cubic-bezier(.22, 1, .36, 1) .1s both; }
.kpi > div:nth-child(4) { animation: rise .55s cubic-bezier(.22, 1, .36, 1) .15s both; }
.kpi > div:nth-child(5) { animation: rise .55s cubic-bezier(.22, 1, .36, 1) .2s both; }
@media (prefers-reduced-motion: reduce) {
  .hero, .kpi, .kpi > div { animation: none !important; }
  * { transition: none !important; }
}
</style>
"""


def inject_theme() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def hero(title: str, lede: str, eyebrow: str = "// breast cancer · uci diagnostic dataset") -> None:
    st.markdown(
        f'<div class="hero"><p class="tag">{eyebrow}</p>'
        f'<h1>{title}</h1><p class="lede">{lede}</p></div>',
        unsafe_allow_html=True,
    )


def section(number: str, title: str) -> None:
    st.markdown(
        f'<div class="sec"><span class="n">{number}</span>'
        f'<span class="t">{title}</span><span class="line"></span></div>',
        unsafe_allow_html=True,
    )


def kpi_band(items: list[tuple[str, str, str]]) -> None:
    """items: (label, value, note). Values are passed in, never computed here."""
    cells = "".join(
        f'<div><div class="l">{label}</div><div class="v">{value}</div>'
        f'<div class="n">{note}</div></div>'
        for label, value, note in items
    )
    st.markdown(f'<div class="kpi">{cells}</div>', unsafe_allow_html=True)


def method_note(title: str, body: str) -> None:
    st.markdown(
        f'<div class="method"><h4>// {title}</h4><p>{body}</p></div>',
        unsafe_allow_html=True,
    )

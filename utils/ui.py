"""Shared look and feel: CSS, urgency badges, status panel."""

import html

import streamlit as st

URGENCY_STYLE = {
    "High": ("#B91C1C", "#FEE2E2", "🔴"),
    "Medium": ("#B45309", "#FEF3C7", "🟠"),
    "Low": ("#15803D", "#DCFCE7", "🟢"),
}

CSS = """
<style>
/* layout */
.block-container {padding-top: 2.2rem; padding-bottom: 4rem; max-width: 1180px;}
h1 {font-weight: 700; letter-spacing: -0.02em;}
/* badges and chips */
.ot-badge {display:inline-block; padding:2px 10px; border-radius:999px; font-weight:600;
           font-size:0.85rem; line-height:1.5; border:1px solid transparent; white-space:nowrap;}
.ot-chip {display:inline-block; padding:1px 9px; margin:2px 4px 2px 0; border-radius:999px;
          font-size:0.78rem; background:#F1F5F9; color:#334155; border:1px solid #E2E8F0;}
.ot-chip-warn {background:#FEF2F2; color:#991B1B; border-color:#FECACA;}
.ot-muted {color:#64748B; font-size:0.86rem;}
.ot-head {display:flex; flex-wrap:wrap; gap:8px; align-items:center; margin-bottom:4px;}
.ot-head b {font-size:1.02rem;}
/* hero */
.ot-hero {padding:26px 28px; border-radius:16px; color:#F8FAFC;
          background:linear-gradient(135deg,#0F3D3A 0%,#0F766E 55%,#14B8A6 100%);}
.ot-hero h1 {color:#FFFFFF; margin:0 0 6px 0; font-size:2.1rem;}
.ot-hero p {margin:0; color:#E2F3F1; font-size:1.05rem; max-width:760px;}
.ot-step {border:1px solid #E2E8F0; border-radius:12px; padding:14px 16px; height:100%; background:#FFFFFF;}
.ot-step .n {display:inline-block; width:26px; height:26px; border-radius:50%; background:#CCFBF1;
             color:#0F766E; text-align:center; font-weight:700; line-height:26px; margin-bottom:6px;}
.ot-step h4 {margin:2px 0 4px 0; font-size:1rem;}
.ot-step p {margin:0; color:#475569; font-size:0.9rem;}
/* patient cards: coloured left edge by urgency (containers keyed card-<level>-<id>) */
div[class*="st-key-card-High"] {border-left:5px solid #DC2626 !important;}
div[class*="st-key-card-Medium"] {border-left:5px solid #F59E0B !important;}
div[class*="st-key-card-Low"] {border-left:5px solid #16A34A !important;}
div[class*="st-key-card-"] {border:1px solid #E2E8F0; border-radius:12px; padding:12px 16px 8px 16px;
                           background:#FFFFFF;}
/* source quotes */
.ot-src {border-left:3px solid #99F6E4; padding:4px 10px; margin:6px 0; background:#F8FAFC;
         font-size:0.88rem; color:#334155;}
.ot-src b {color:#0F766E;}
[data-testid="stChatMessage"] {padding-top:0.6rem; padding-bottom:0.6rem;}
[data-testid="stMetricValue"] {font-size:1.7rem;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(text) -> str:
    return html.escape(str(text if text is not None else ""))


def badge(level: str, label: str | None = None) -> str:
    fg, bg, dot = URGENCY_STYLE.get(level, ("#334155", "#F1F5F9", "⚪"))
    text = label or f"{level} urgency"
    return (f'<span class="ot-badge" style="color:{fg};background:{bg};border-color:{fg}33">'
            f"{dot} {esc(text)}</span>")


def chips(items, warn: bool = False) -> str:
    cls = "ot-chip ot-chip-warn" if warn else "ot-chip"
    return "".join(f'<span class="{cls}">{esc(i)}</span>' for i in items if i)


def html_block(content: str):
    st.markdown(content, unsafe_allow_html=True)


def source_quote(n, label, text, max_chars: int = 600) -> str:
    body = text if len(text) <= max_chars else text[:max_chars].rsplit(" ", 1)[0] + " …"
    prefix = f"[{n}] " if n is not None else ""
    return f'<div class="ot-src"><b>{esc(prefix)}{esc(label)}</b><br>{esc(body)}</div>'

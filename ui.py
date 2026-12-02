"""Look & feel + small HTML helpers shared by every page."""
from __future__ import annotations

import html
import math

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

UP, DOWN, VIOLET, INDIGO, MUTE = "#6fcfa6", "#e88a97", "#a78bfa", "#a78bfa", "#8f8b99"
CHAMPAGNE = "#d9c9a3"

CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Literata:ital,opsz,wght@0,7..72,200..600;1,7..72,300&display=swap');
:root{--bg:#09090b;--ink:#ecebf0;--mute:#8f8b99;--line:rgba(196,181,253,.12);--line2:rgba(196,181,253,.24);--accent:#a99ee6;--up:#6fcfa6;--down:#e88a97}
html,body,.stApp,[data-testid="stMarkdownContainer"],button,input,textarea,select{font-family:'Literata',Georgia,serif;font-weight:300}
.stApp{background:radial-gradient(1000px 500px at 50% -12%,rgba(139,92,246,.30),transparent 64%),radial-gradient(700px 480px at 105% 30%,rgba(168,85,247,.08),transparent 60%),radial-gradient(700px 520px at -5% 75%,rgba(109,40,217,.09),transparent 60%),#08070b}
.stApp::before{content:"";position:fixed;inset:0;pointer-events:none;z-index:0;
 background-image:linear-gradient(rgba(167,139,250,.045) 1px,transparent 1px),linear-gradient(90deg,rgba(167,139,250,.045) 1px,transparent 1px);
 background-size:80px 80px;-webkit-mask-image:radial-gradient(ellipse 65% 45% at 50% 0%,#000 0%,transparent 80%);mask-image:radial-gradient(ellipse 65% 45% at 50% 0%,#000 0%,transparent 80%)}
header[data-testid="stHeader"]{background:transparent}
.block-container{padding-top:2.2rem;max-width:1320px}
h1,h2,h3,h4{font-family:'Literata',Georgia,serif!important;font-weight:300!important;letter-spacing:-.01em}

/* glass card - neutral graphite */
.glass{position:relative;border-radius:18px;border:1px solid var(--line);
 background:linear-gradient(170deg,rgba(139,92,246,.10) 0%,rgba(255,255,255,.025) 45%,rgba(255,255,255,.012) 100%);
 box-shadow:inset 0 1px 0 rgba(255,255,255,.06),0 24px 50px -30px rgba(91,33,182,.45);
 backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);overflow:hidden}
.glass::before{content:"";position:absolute;left:18%;right:18%;top:0;height:1px;
 background:linear-gradient(90deg,transparent,rgba(216,204,255,.55),transparent)}

/* hero */
.hero{position:relative;text-align:center;padding:30px 12px 34px}
.hero .beam{position:absolute;left:50%;top:-80px;width:min(520px,90%);height:240px;transform:translateX(-50%);
 background:radial-gradient(ellipse at 50% 0%,rgba(192,132,252,.38),rgba(139,92,246,.12) 48%,transparent 74%);filter:blur(12px);pointer-events:none}
.chip{display:inline-flex;align-items:center;gap:8px;padding:6px 14px;border-radius:999px;font-size:13px;color:#cfccd6;
 border:1px solid var(--line2);background:rgba(139,92,246,.07);backdrop-filter:blur(10px)}
.dot{width:7px;height:7px;border-radius:50%;background:#55525e;display:inline-block}
.dot.on{background:var(--up);box-shadow:0 0 8px rgba(111,207,166,.7);animation:pulse 2.4s infinite}
@keyframes pulse{50%{opacity:.35}}
@media (prefers-reduced-motion:reduce){.dot.on{animation:none}}
.hero h1{position:relative;font-family:'Literata',Georgia,serif;font-weight:300;font-size:clamp(34px,5vw,58px);line-height:1.18;margin:18px 0 8px;padding:0 0 .14em;overflow:visible;
 background:linear-gradient(180deg,#ffffff 35%,#c9bdf5 100%);-webkit-background-clip:text;background-clip:text;color:transparent}
.hero h1 [data-testid="stHeaderActionElements"],.hero h1>span:last-child:empty,.hero h1 a{display:none!important}
.hero p{position:relative;color:var(--mute);font-size:16.5px;max-width:620px;margin:0 auto}
.chips{display:flex;gap:10px;justify-content:center;flex-wrap:wrap;position:relative}

/* index cards */
.idx-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:6px 0 28px}
@media (max-width:900px){.idx-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.idx{padding:16px 18px 10px}
.idx-top{display:flex;justify-content:space-between;align-items:center;gap:8px}
.idx-name{color:var(--mute);font-size:13.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.idx-val{font-family:'Literata',Georgia,serif;font-size:clamp(20px,2.2vw,27px);font-weight:300;color:var(--ink);margin:6px 0 2px;white-space:nowrap}
.idx svg{display:block;width:100%;height:44px}
.pill{font-size:12.5px;font-weight:400;padding:2px 9px;border-radius:999px;white-space:nowrap}
.pill.up{color:var(--up);background:rgba(111,207,166,.08);border:1px solid rgba(111,207,166,.22)}
.pill.down{color:var(--down);background:rgba(232,138,151,.08);border:1px solid rgba(232,138,151,.22)}
.pill.flat{color:var(--mute);background:rgba(255,255,255,.04);border:1px solid var(--line)}

/* kpis */
.kpi-grid{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:14px;margin:4px 0 18px}
@media (max-width:900px){.kpi-grid{grid-template-columns:repeat(2,minmax(0,1fr))}}
.kpi{padding:16px 18px}
.kpi .l{color:var(--mute);font-size:13px}
.kpi .v{font-family:'Literata',Georgia,serif;font-size:clamp(22px,2.4vw,30px);font-weight:300;color:var(--ink);margin-top:4px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.kpi .s{color:#b7a9ee;font-size:12.5px;margin-top:2px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}

.sec{font-family:'Literata',Georgia,serif;font-size:24px;font-weight:300;color:var(--ink);margin:26px 0 10px}
.sub{color:var(--mute);font-size:13.5px;margin:-4px 0 12px}

/* news */
.news{display:flex;flex-direction:column;gap:10px}
.nitem{padding:14px 16px;border-radius:14px}
.nitem a{color:var(--ink)!important;text-decoration:none;font-weight:400;font-size:15.5px;line-height:1.45}
.nitem a:hover{color:#ffffff!important;text-decoration:underline;text-decoration-color:rgba(255,255,255,.3);text-underline-offset:3px}
.nmeta{display:flex;gap:8px;align-items:center;margin-top:7px;color:var(--mute);font-size:12.5px;flex-wrap:wrap}
.tag{font-size:11.5px;font-weight:400;color:#ddd3ff;padding:1px 8px;border-radius:999px;background:rgba(139,92,246,.14);border:1px solid var(--line2)}

/* stat list in detail panel */
.stats{padding:18px 20px}
.stats h3{margin:0 0 2px;font-size:22px;font-weight:300!important;color:var(--ink);padding:0}
.stats .meta{color:var(--mute);font-size:13px;margin-bottom:12px}
.stats .price{font-family:'Literata',Georgia,serif;font-size:32px;font-weight:300;color:var(--ink)}
.row{display:flex;justify-content:space-between;gap:10px;padding:9px 0;border-top:1px solid rgba(255,255,255,.06);font-size:14.5px}
.row span:first-child{color:var(--mute)}
.row span:last-child{color:var(--ink);font-weight:400;white-space:nowrap}

/* streamlit widgets */
[data-testid="stSidebar"]{background:linear-gradient(180deg,#120e1c,#0a090d);border-right:1px solid var(--line)}
.stTabs [role="tablist"]{gap:4px;padding:5px;border-radius:999px;border:1px solid var(--line)!important;background:rgba(255,255,255,.03);width:fit-content;max-width:100%;overflow-x:auto;box-shadow:none}
.stTabs [role="tablist"]::after,.stTabs [role="tablist"]::before{display:none}
.stTabs [role="tab"]{height:38px;padding:0 20px;border-radius:999px!important;background:transparent!important;color:var(--mute);display:flex;align-items:center;border:0!important}
.stTabs [role="tab"] p{font-size:15px;font-weight:400;margin:0}
.stTabs [role="tab"]:hover{color:#fff}
.stTabs [role="tab"][aria-selected="true"]{background:linear-gradient(135deg,#6d28d9,#a855f7)!important;color:#fff!important;box-shadow:0 6px 20px -6px rgba(168,85,247,.6)}
.stTabs [role="tab"][aria-selected="true"] p{color:#fff}
.stTabs .react-aria-SelectionIndicator,.stTabs [data-baseweb="tab-highlight"],.stTabs [data-baseweb="tab-border"]{display:none!important}
.stButton>button,.stDownloadButton>button{border-radius:999px;border:1px solid rgba(216,204,255,.35);color:#fff;font-weight:400;
 background:linear-gradient(135deg,#5b21b6,#9333ea);box-shadow:0 10px 26px -14px rgba(168,85,247,.8);min-height:44px}
.stButton>button:hover,.stDownloadButton>button:hover{filter:brightness(1.15);color:#fff;border-color:#e9d5ff}
[data-baseweb="tag"]{background:rgba(255,255,255,.07)!important;border:1px solid var(--line2);color:var(--ink)!important}
[data-baseweb="tag"] span{color:var(--ink)!important}
[data-testid="stMultiSelectTagsContainer"] [aria-label="Selected values"]>span{background:rgba(255,255,255,.07)!important;border:1px solid var(--line2)!important;color:var(--ink)!important}
[data-testid="stMultiSelectTagsContainer"] [aria-label="Selected values"]>span *{color:var(--ink)!important}
[data-baseweb="select"]>div,[data-baseweb="input"]>div{background:rgba(255,255,255,.03)!important;border-color:var(--line)!important;border-radius:12px!important}
[data-testid="stExpander"] details{border:1px solid var(--line);border-radius:14px;background:rgba(255,255,255,.02)}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:16px;overflow:hidden}
[data-testid="stPlotlyChart"]{border:1px solid var(--line);border-radius:18px;padding:8px;background:linear-gradient(170deg,rgba(139,92,246,.08),rgba(255,255,255,.01) 50%)}
.foot{color:#5f5c68;font-size:12.5px;text-align:center;margin:36px 0 10px}

/* ---------- v3 additions ---------- */
.heat{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:8px}
.tile{border-radius:12px;padding:14px 10px;text-align:center;border:1px solid rgba(255,255,255,.06)}
.tile .n{font-size:13.5px;color:rgba(255,255,255,.86)}
.tile .v{font-size:24px;color:#fff;margin-top:2px;font-weight:400}
.tile .x{font-size:11.5px;color:rgba(255,255,255,.6);margin-top:2px}
.score-wrap{display:grid;grid-template-columns:150px minmax(0,1fr);gap:22px;align-items:center;padding:20px}
@media (max-width:640px){.score-wrap{grid-template-columns:1fr}}
.ring{position:relative;width:150px;height:150px;margin:auto}
.ring svg{width:150px;height:150px;transform:rotate(-90deg)}
.ring .c{position:absolute;inset:0;display:flex;flex-direction:column;align-items:center;justify-content:center}
.ring .c b{font-size:40px;font-weight:300;color:var(--ink)}.ring .c span{font-size:12px;color:var(--mute)}
.bar{margin:7px 0}.bar .t{display:flex;justify-content:space-between;font-size:13.5px;color:var(--mute)}
.bar .t span:last-child{color:var(--ink)}
.bar .tr{height:6px;border-radius:9px;background:rgba(255,255,255,.07);margin-top:5px;overflow:hidden}
.bar .fl{height:100%;border-radius:9px;background:linear-gradient(90deg,#6d28d9,#c084fc)}
.grid-stats{display:grid;grid-template-columns:repeat(auto-fill,minmax(170px,1fr));gap:10px}
.sbox{padding:12px 14px;border-radius:14px}
.sbox .l{font-size:12.5px;color:var(--mute)}.sbox .v{font-size:19px;color:var(--ink);margin-top:2px;white-space:nowrap}
.cat{font-size:13px;color:#b7a9ee;margin:18px 0 8px}
.links{display:flex;flex-wrap:wrap;gap:8px;margin:10px 0 4px}
.links a{font-size:13px;color:var(--ink)!important;text-decoration:none;padding:6px 12px;border-radius:999px;border:1px solid var(--line2);background:rgba(139,92,246,.07)}
.links a:hover{border-color:#c4b5fd}
table.cmp{width:100%;border-collapse:collapse;font-size:14.5px}
table.cmp th,table.cmp td{padding:10px 12px;border-bottom:1px solid rgba(255,255,255,.06);text-align:right;white-space:nowrap}
table.cmp th:first-child,table.cmp td:first-child{text-align:left;color:var(--mute)}
table.cmp th{color:var(--ink);font-weight:400;font-size:15px}
table.cmp td.best{color:#a7f3d0}
.cmp-wrap{overflow-x:auto;padding:6px 10px}
.note{font-size:13px;color:var(--mute);padding:12px 14px;border-radius:12px;border:1px dashed var(--line2);margin:8px 0}
.mv{display:flex;justify-content:space-between;gap:10px;padding:9px 0;border-top:1px solid rgba(255,255,255,.06);font-size:14.5px}
.mv:first-child{border-top:0}.mv .nm{color:var(--ink);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.mv .sm{color:var(--mute);font-size:12.5px}
.panel{padding:14px 18px}
.panel h4{margin:0 0 6px;font-size:16px!important;color:var(--ink)}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def esc(x) -> str:
    return html.escape(str(x), quote=True)


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def isnan(v) -> bool:
    try:
        return v is None or (isinstance(v, float) and math.isnan(v)) or pd.isna(v)
    except Exception:
        return False


def pill(v, invert=False) -> str:
    if isnan(v):
        return "<span class='pill flat'>—</span>"
    good = (v >= 0) != invert
    cls = "flat" if abs(v) < 0.005 else ("up" if good else "down")
    return f"<span class='pill {cls}'>{'+' if v >= 0 else ''}{v:.2f}%</span>"


def f(v, kind="num", cur=None) -> str:
    """Format numbers for display."""
    if isnan(v):
        return "—"
    if kind == "pct":
        return f"{v:,.1f}%"
    if kind == "x":
        return f"{v:,.2f}"
    if kind == "int":
        return f"{v:,.0f}"
    if kind == "x1":
        return f"{v:,.1f}x"
    if kind == "money":
        if cur == "INR":
            return f"₹{v / 1e7:,.0f} Cr"
        a = abs(v)
        return f"${v / 1e9:,.2f}B" if a >= 1e9 else f"${v / 1e6:,.1f}M"
    return f"{v:,.2f}"


def spark_svg(s: pd.Series, uid) -> str:
    y = s.dropna().values.astype(float)
    if len(y) < 2:
        return ""
    lo, hi = y.min(), y.max()
    rng = (hi - lo) or 1
    W, H = 200, 46
    pts = [(i * W / (len(y) - 1), H - 4 - (v - lo) / rng * (H - 10)) for i, v in enumerate(y)]
    line = " ".join(f"{x:.1f},{yy:.1f}" for x, yy in pts)
    area = f"0,{H} " + line + f" {W},{H}"
    return (f"<svg viewBox='0 0 {W} {H}' preserveAspectRatio='none'>"
            f"<defs><linearGradient id='f{uid}' x1='0' y1='0' x2='0' y2='1'>"
            f"<stop offset='0' stop-color='#a855f7' stop-opacity='.28'/><stop offset='1' stop-color='#a855f7' stop-opacity='0'/></linearGradient>"
            f"<linearGradient id='l{uid}' x1='0' y1='0' x2='1' y2='0'><stop offset='0' stop-color='#7c6cf0'/><stop offset='1' stop-color='#e19cf5'/></linearGradient>"
            f"<filter id='g{uid}' x='-10%' y='-50%' width='120%' height='200%'><feGaussianBlur stdDeviation='2.2'/></filter></defs>"
            f"<polygon points='{area}' fill='url(#f{uid})'/>"
            f"<polyline points='{line}' fill='none' stroke='url(#l{uid})' stroke-width='3' opacity='.4' filter='url(#g{uid})' vector-effect='non-scaling-stroke'/>"
            f"<polyline points='{line}' fill='none' stroke='url(#l{uid})' stroke-width='1.5' vector-effect='non-scaling-stroke'/></svg>")


def style_fig(fig: go.Figure, h: int) -> go.Figure:
    grid = "rgba(196,181,253,.08)"
    fig.update_layout(
        height=h, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Literata, Georgia, serif", color=MUTE, size=12),
        margin=dict(l=8, r=8, t=30, b=8), legend=dict(orientation="h", y=1.08, x=0, bgcolor="rgba(0,0,0,0)"),
        hoverlabel=dict(bgcolor="#141418", bordercolor="rgba(255,255,255,.25)", font=dict(color="#efeaff", family="Literata")),
        xaxis=dict(gridcolor=grid, zeroline=False, linecolor=grid),
        yaxis=dict(gridcolor=grid, zeroline=False, linecolor=grid),
    )
    return fig


def heat_color(v: float, scale: float = 2.5) -> str:
    if isnan(v):
        return "rgba(255,255,255,.04)"
    k = min(abs(v) / scale, 1.0)
    base = (46, 160, 112) if v >= 0 else (200, 70, 92)
    return f"rgba({base[0]},{base[1]},{base[2]},{0.16 + 0.62 * k:.2f})"


def ring(score) -> str:
    v = 0 if isnan(score) else max(0, min(100, score))
    r, c = 62, 2 * math.pi * 62
    return (f"<div class='ring'><svg viewBox='0 0 150 150'>"
            f"<defs><linearGradient id='rg' x1='0' y1='0' x2='1' y2='1'><stop offset='0' stop-color='#7c3aed'/><stop offset='1' stop-color='#e19cf5'/></linearGradient></defs>"
            f"<circle cx='75' cy='75' r='{r}' fill='none' stroke='rgba(255,255,255,.07)' stroke-width='10'/>"
            f"<circle cx='75' cy='75' r='{r}' fill='none' stroke='url(#rg)' stroke-width='10' stroke-linecap='round' "
            f"stroke-dasharray='{c * v / 100:.1f} {c:.1f}'/></svg>"
            f"<div class='c'><b>{'—' if isnan(score) else f'{score:.0f}'}</b><span>out of 100</span></div></div>")


def score_bars(parts: dict, helptext: dict) -> str:
    out = []
    for k, v in parts.items():
        w = 0 if isnan(v) else v
        out.append(f"<div class='bar' title='{esc(helptext.get(k, ''))}'><div class='t'><span>{esc(k)}</span>"
                   f"<span>{'n/a' if isnan(v) else f'{v:.0f}/100'}</span></div>"
                   f"<div class='tr'><div class='fl' style='width:{w:.0f}%'></div></div></div>")
    return "".join(out)


def ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    if mins < 60:
        return f"{max(int(mins), 1)}m ago"
    if mins < 1440:
        return f"{int(mins // 60)}h ago"
    return f"{int(mins // 1440)}d ago"


def news_html(items: list[dict], limit=20, show_ticker=True) -> str:
    if not items:
        return ("<div class='glass nitem'><span style='color:#8f8b99'>No news returned right now - "
                "Yahoo sometimes rate-limits. It will retry shortly.</span></div>")
    out = []
    for n in items[:limit]:
        tag = f"<span class='tag'>{esc(n['ticker'].replace('.NS', '').lstrip('^'))}</span>" \
            if show_ticker and n.get("ticker") else ""
        url = n.get("url") or ""
        title = f"<a href='{esc(url)}' target='_blank' rel='noopener'>{esc(n['title'])}</a>" \
            if url.startswith("https://") else f"<span style='color:#efeaff'>{esc(n['title'])}</span>"
        meta = " · ".join(esc(x) for x in [n["publisher"], ago(n["time"])] if x)
        out.append(f"<div class='glass nitem'>{title}<div class='nmeta'>{tag}<span>{meta}</span></div></div>")
    return "<div class='news'>" + "".join(out) + "</div>"


def links_html(items: list[tuple[str, str]]) -> str:
    return "<div class='links'>" + "".join(
        f"<a href='{esc(u)}' target='_blank' rel='noopener'>{esc(l)} ↗</a>" for l, u in items if u and u.startswith("http")) + "</div>"

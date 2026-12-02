"""
Stock Screener - India (NSE) + US
Live prices, fundamentals, growth filters and news from Yahoo Finance (via yfinance).

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time, timezone
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Pulse · India + US Stock Screener", page_icon="🟣", layout="wide")

# --------------------------------------------------------------------------------------
# Look & feel - futuristic dark: black ground, purple light beam, frosted-glass cards
# --------------------------------------------------------------------------------------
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
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)

# --------------------------------------------------------------------------------------
# Universes  (edit freely - Indian tickers end in .NS for NSE, .BO for BSE)
# --------------------------------------------------------------------------------------
NIFTY50 = """RELIANCE HDFCBANK ICICIBANK INFY TCS BHARTIARTL ITC LT SBIN AXISBANK KOTAKBANK
HINDUNILVR BAJFINANCE M&M SUNPHARMA HCLTECH MARUTI NTPC TITAN ULTRACEMCO POWERGRID ADANIENT
ADANIPORTS ASIANPAINT BAJAJFINSV BAJAJ-AUTO BEL CIPLA COALINDIA DRREDDY EICHERMOT ETERNAL GRASIM
HDFCLIFE HEROMOTOCO HINDALCO INDUSINDBK JSWSTEEL NESTLEIND ONGC SBILIFE SHRIRAMFIN TATACONSUM
TATASTEEL TECHM TRENT WIPRO APOLLOHOSP JIOFIN""".split()

INDIA_GROWTH = """DIXON PERSISTENT POLYCAB KPITTECH COFORGE HAL BSE CDSL MAZDOCK SUZLON PAYTM NYKAA
POLICYBZR KAYNES ANGELONE IRFC VBL DMART PIDILITIND TATAELXSI BHARATFORG ABB SIEMENS CGPOWER
WAAREEENER NAUKRI MOTHERSON VEDL TVSMOTOR CUMMINSIND ZYDUSLIFE LUPIN DIVISLAB MCX""".split()

US_LARGE = """AAPL MSFT NVDA AMZN GOOGL META TSLA AVGO BRK-B JPM V MA LLY UNH XOM WMT COST NFLX AMD ORCL
CRM ADBE KO PEP DIS BA NKE TSM ASML INTU NOW""".split()

US_GROWTH = """PLTR CRWD PANW SNOW SHOP UBER ABNB ANET MU SMCI APP HOOD COIN MELI NU DDOG NET ZS AXON
TTD ARM SOFI RKLB IONQ VRT CEG VST CELH DUOL RDDT""".split()

UNIVERSES = {
    "🇮🇳 Nifty 50": [t + ".NS" for t in NIFTY50],
    "🇮🇳 India growth / midcaps": [t + ".NS" for t in INDIA_GROWTH],
    "🇺🇸 US mega caps": US_LARGE,
    "🇺🇸 US high-growth": US_GROWTH,
}

INDICES = {
    "Nifty 50": "^NSEI",
    "Sensex": "^BSESN",
    "Nifty Bank": "^NSEBANK",
    "India VIX": "^INDIAVIX",
    "Dow Jones": "^DJI",
    "S&P 500": "^GSPC",
    "Nasdaq": "^IXIC",
    "USD / INR": "INR=X",
}

PRESETS = {
    "🚀 Hyper growth": dict(rev=25, eps=25, r1y=30, r6m=0, pe=0, roe=0, above200=True),
    "📈 Strong momentum": dict(rev=0, eps=0, r1y=40, r6m=15, pe=0, roe=0, above200=True),
    "💎 Quality growth": dict(rev=15, eps=15, r1y=0, r6m=0, pe=60, roe=15, above200=False),
    "🔎 Show everything": dict(rev=-100, eps=-100, r1y=-100, r6m=-100, pe=0, roe=-100, above200=False),
}

# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
INDEX_EVERY, STOCK_EVERY = 15, 60  # live refresh, seconds


@st.cache_data(ttl=STOCK_EVERY - 5, show_spinner=False)
def load_prices(tickers: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
    return _closes(tickers, period)


@st.cache_data(ttl=INDEX_EVERY - 3, show_spinner=False)
def load_index_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    return _closes(tickers, "1mo")


def _closes(tickers: tuple[str, ...], period: str) -> pd.DataFrame:
    """Daily closes, one column per ticker. Today's bar = the current live price."""
    raw = yf.download(list(tickers), period=period, interval="1d", auto_adjust=True,
                      progress=False, group_by="column", threads=True)
    if raw.empty:
        return pd.DataFrame()
    close = raw["Close"] if isinstance(raw.columns, pd.MultiIndex) else raw[["Close"]]
    if not isinstance(close, pd.DataFrame):
        close = close.to_frame()
    if close.shape[1] == 1 and len(tickers) == 1:
        close.columns = list(tickers)
    return close.dropna(how="all")


@st.cache_data(ttl=STOCK_EVERY - 5, show_spinner=False)
def load_history(t: str, period: str) -> pd.DataFrame:
    try:
        return yf.Ticker(t).history(period=period, auto_adjust=True)
    except Exception:
        return pd.DataFrame()


def _info(t: str) -> dict:
    try:
        return yf.Ticker(t).info or {}
    except Exception:
        return {}


@st.cache_data(ttl=3600, show_spinner=False)
def load_fundamentals(tickers: tuple[str, ...]) -> dict[str, dict]:
    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(zip(tickers, ex.map(_info, tickers)))


def _parse_news(items) -> list[dict]:
    out = []
    for n in items or []:
        c = n.get("content", n)  # newer yfinance nests everything under "content"
        title = c.get("title")
        if not title:
            continue
        url = (c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url") \
            or c.get("link") or n.get("link")
        pub = (c.get("provider") or {}).get("displayName") or c.get("publisher") or ""
        when = c.get("pubDate") or c.get("displayTime")
        if when is None and n.get("providerPublishTime"):
            when = datetime.fromtimestamp(n["providerPublishTime"], tz=timezone.utc).isoformat()
        try:
            when = pd.to_datetime(when, utc=True)
        except Exception:
            when = None
        out.append(dict(title=title, url=url, publisher=pub, time=when))
    return out


@st.cache_data(ttl=900, show_spinner=False)
def load_news(tickers: tuple[str, ...], per: int = 8) -> list[dict]:
    def one(t):
        try:
            rows = _parse_news(yf.Ticker(t).news)[:per]
            for r in rows:
                r["ticker"] = t
            return rows
        except Exception:
            return []
    with ThreadPoolExecutor(max_workers=6) as ex:
        allrows = [r for rows in ex.map(one, tickers) for r in rows]
    seen, uniq = set(), []
    for r in sorted(allrows, key=lambda r: r["time"] or pd.Timestamp(0, tz="UTC"), reverse=True):
        if r["title"] not in seen:
            seen.add(r["title"])
            uniq.append(r)
    return uniq


def pct(a, b):
    try:
        return (a / b - 1) * 100 if b and not math.isnan(a) and not math.isnan(b) else np.nan
    except Exception:
        return np.nan


def build_table(tickers: list[str]) -> pd.DataFrame:
    closes = load_prices(tuple(tickers))
    info = load_fundamentals(tuple(tickers))
    rows = []
    for t in tickers:
        if t not in closes.columns:
            continue
        s = closes[t].dropna()
        if len(s) < 30:
            continue
        last = s.iloc[-1]
        back = lambda d: s.iloc[-d - 1] if len(s) > d else s.iloc[0]
        i = info.get(t, {})
        g = lambda k: i.get(k) if isinstance(i.get(k), (int, float)) else np.nan
        dma200 = s.tail(200).mean()
        rows.append({
            "Ticker": t.replace(".NS", ""),
            "_yf": t,
            "Name": i.get("shortName") or i.get("longName") or t,
            "Market": "India" if t.endswith((".NS", ".BO")) else "US",
            "Sector": i.get("sector") or "-",
            "Price": last,
            "Cur": i.get("currency") or ("INR" if t.endswith(".NS") else "USD"),
            "1D %": pct(last, back(1)),
            "1M %": pct(last, back(21)),
            "6M %": pct(last, back(126)),
            "1Y %": pct(last, s.iloc[0]),
            "Rev growth %": g("revenueGrowth") * 100,
            "EPS growth %": g("earningsGrowth") * 100 if not np.isnan(g("earningsGrowth"))
                            else g("earningsQuarterlyGrowth") * 100,
            "P/E": g("trailingPE"),
            "ROE %": g("returnOnEquity") * 100,
            "Net margin %": g("profitMargins") * 100,
            "Mkt cap (bn)": g("marketCap") / 1e9,
            "From 52W high %": pct(last, s.max()),
            "Above 200DMA": last > dma200,
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    # Growth score 0-100: blend of percentile ranks (missing = middle of the pack)
    parts = {"Rev growth %": .3, "EPS growth %": .3, "1Y %": .2, "6M %": .2}
    score = sum(df[c].rank(pct=True).fillna(.5) * w for c, w in parts.items())
    df["Growth score"] = (score * 100).round(0)
    return df.sort_values("Growth score", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------------------
# UI helpers
# --------------------------------------------------------------------------------------
def esc(x) -> str:
    return html.escape(str(x), quote=True)


def html_block(s: str):
    st.markdown(s, unsafe_allow_html=True)


def pill(v, invert=False) -> str:
    if v is None or pd.isna(v):
        return "<span class='pill flat'>—</span>"
    good = (v >= 0) != invert
    cls = "flat" if abs(v) < 0.005 else ("up" if good else "down")
    return f"<span class='pill {cls}'>{'+' if v >= 0 else ''}{v:.2f}%</span>"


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
                "Yahoo sometimes rate-limits. Try Refresh in a minute.</span></div>")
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


def market_open(tz: str, start: time, end: time) -> bool:
    now = datetime.now(ZoneInfo(tz))
    return now.weekday() < 5 and start <= now.time() <= end


# --------------------------------------------------------------------------------------
# Sidebar - filters
# --------------------------------------------------------------------------------------
st.sidebar.markdown("## Filters")
chosen = st.sidebar.multiselect("Stock universe", list(UNIVERSES), default=list(UNIVERSES))
extra = st.sidebar.text_input("Add tickers (comma separated)", placeholder="e.g. IREDA.NS, ARM, SUZLON.NS")

preset_name = st.sidebar.radio("Preset", list(PRESETS), index=0)
p = PRESETS[preset_name]
with st.sidebar.expander("Fine-tune", expanded=True):
    min_rev = st.slider("Min revenue growth (YoY %)", -100, 200, p["rev"], 5)
    min_eps = st.slider("Min earnings growth (YoY %)", -100, 300, p["eps"], 5)
    min_1y = st.slider("Min 1-year return %", -100, 500, p["r1y"], 5)
    min_6m = st.slider("Min 6-month return %", -100, 300, p["r6m"], 5)
    max_pe = st.slider("Max P/E (0 = no limit)", 0, 300, p["pe"], 5)
    min_roe = st.slider("Min ROE %", -100, 100, p["roe"], 5)
    need200 = st.checkbox("Price above 200-day average (uptrend)", p["above200"])
    near_high = st.checkbox("Within 15% of 52-week high", False)
    keep_missing = st.checkbox("Keep stocks with missing fundamentals", True,
                               help="Some stocks (esp. banks) don't report revenue/EPS growth on Yahoo.")
markets = st.sidebar.multiselect("Market", ["India", "US"], default=["India", "US"])

live = st.sidebar.toggle("Live updates", True,
                         help=f"Indices refresh every {INDEX_EVERY} s and stock prices every {STOCK_EVERY} s, automatically.")
if st.sidebar.button("Refresh everything now", width="stretch"):
    st.cache_data.clear()
st.sidebar.caption(f"Data: Yahoo Finance via yfinance. Live mode refreshes indices every {INDEX_EVERY} s and stock "
                   f"prices every {STOCK_EVERY} s; fundamentals hourly. Exchange feeds can lag a few minutes "
                   "(NSE quotes up to ~15 min). Not investment advice.")

tickers = [t for u in chosen for t in UNIVERSES[u]]
tickers += [t.strip().upper() for t in extra.split(",") if t.strip()]
tickers = list(dict.fromkeys(tickers))

# --------------------------------------------------------------------------------------
# Hero + index cards
# --------------------------------------------------------------------------------------
def now_ist(fmt="%I:%M:%S %p"):
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime(fmt)


@st.fragment(run_every=INDEX_EVERY if live else None)
def hero_and_indices():
    nse_on = market_open("Asia/Kolkata", time(9, 15), time(15, 30))
    us_on = market_open("America/New_York", time(9, 30), time(16, 0))
    live_chip = (f"<span class='chip'><span class='dot on'></span>Live · updated {now_ist()} IST</span>" if live
                 else f"<span class='chip'><span class='dot'></span>Paused · {now_ist()} IST</span>")
    html_block(
        "<div class='hero'><div class='beam'></div>"
        "<div class='chips'>"
        f"<span class='chip'><span class='dot {'on' if nse_on else ''}'></span>NSE {'open' if nse_on else 'closed'}</span>"
        f"<span class='chip'><span class='dot {'on' if us_on else ''}'></span>NYSE · Nasdaq {'open' if us_on else 'closed'}</span>"
        f"{live_chip}</div>"
        "<h1>Find the stocks<br>that are taking off</h1>"
        "<p>Live India and US markets in one place. Screen by revenue growth, earnings growth and momentum, "
        "then read the news behind the move.</p></div>"
    )
    idx = load_index_prices(tuple(INDICES.values()))
    cards = []
    for k, (name, sym) in enumerate(INDICES.items()):
        if sym in idx.columns and idx[sym].dropna().size > 1:
            s = idx[sym].dropna()
            ch = pct(s.iloc[-1], s.iloc[-2])
            val = f"₹{s.iloc[-1]:,.2f}" if sym == "INR=X" else f"{s.iloc[-1]:,.2f}"
            cards.append(f"<div class='glass idx'><div class='idx-top'><span class='idx-name'>{esc(name)}</span>"
                         f"{pill(ch, invert=sym == '^INDIAVIX')}</div><div class='idx-val'>{val}</div>{spark_svg(s, k)}</div>")
        else:
            cards.append(f"<div class='glass idx'><div class='idx-top'><span class='idx-name'>{esc(name)}</span>"
                         f"{pill(None)}</div><div class='idx-val'>—</div></div>")
    html_block("<div class='idx-grid'>" + "".join(cards) + "</div>")


hero_and_indices()


def screen() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Full table + the rows that pass the sidebar filters (prices cached STOCK_EVERY s)."""
    df = build_table(tickers)
    if df.empty:
        return df, df

    def passes(col, lo):
        ok = df[col] >= lo
        return ok | df[col].isna() if keep_missing else ok

    m = df["Market"].isin(markets)
    m &= passes("Rev growth %", min_rev) & passes("EPS growth %", min_eps) & passes("ROE %", min_roe)
    m &= (df["1Y %"] >= min_1y) & (df["6M %"] >= min_6m)
    if max_pe:
        m &= (df["P/E"] <= max_pe) | (df["P/E"].isna() & keep_missing)
    if need200:
        m &= df["Above 200DMA"]
    if near_high:
        m &= df["From 52W high %"] >= -15
    return df, df[m]

tab_screen, tab_stock, tab_news = st.tabs(["Screener", "Stock detail", "Market news"])

# --------------------------------------------------------------------------------------
# Screener
# --------------------------------------------------------------------------------------
if not tickers:
    with tab_screen:
        st.warning("Pick at least one universe in the sidebar.")
    st.stop()
with tab_screen:
    with st.spinner(f"Loading {len(tickers)} stocks… (first load takes ~30-60 s, then it's cached)"):
        df, res = screen()
    if df.empty:
        st.error("Couldn't load data from Yahoo Finance. Check your internet connection and hit Refresh.")
        st.stop()


@st.fragment(run_every=STOCK_EVERY if live else None)
def screener_view():
    df, res = screen()
    if df.empty:
        st.warning("Yahoo Finance didn't answer this refresh - showing again on the next one.")
        return

    def med(c):
        return f"{res[c].median():.0f}%" if len(res) and res[c].notna().any() else "—"

    top = res.iloc[0] if len(res) else None
    kpis = [
        ("Stocks matching", f"{len(res)}", f"of {len(df)} screened · {esc(preset_name[2:])}"),
        ("Median 1-year return", med("1Y %"), "of matching stocks"),
        ("Median revenue growth", med("Rev growth %"), "year over year"),
        ("Top growth score", esc(top["Ticker"]) if top is not None else "—",
         f"{top['Growth score']:.0f} / 100 · {esc(top['Name'])}" if top is not None else ""),
    ]
    html_block("<div class='kpi-grid'>" + "".join(
        f"<div class='glass kpi'><div class='l'>{l}</div><div class='v'>{v}</div><div class='s'>{s}</div></div>"
        for l, v, s in kpis) + "</div>")
    st.caption(f"{'Live' if live else 'Paused'} · stock prices updated {now_ist()} IST"
               + (f" · next refresh in {STOCK_EVERY} s" if live else ""))

    show = res.drop(columns=["_yf"])
    st.dataframe(
        show, width="stretch", hide_index=True, height=min(600, 38 + 35 * max(len(show), 1)),
        column_config={
            "Growth score": st.column_config.ProgressColumn("Growth score", min_value=0, max_value=100, format="%d"),
            "Price": st.column_config.NumberColumn(format="%.2f"),
            **{c: st.column_config.NumberColumn(format="%.1f%%") for c in
               ["1D %", "1M %", "6M %", "1Y %", "Rev growth %", "EPS growth %", "ROE %", "Net margin %", "From 52W high %"]},
            "P/E": st.column_config.NumberColumn(format="%.1f"),
            "Mkt cap (bn)": st.column_config.NumberColumn("Mkt cap (bn, local)", format="%.1f"),
            "Above 200DMA": st.column_config.CheckboxColumn("Uptrend"),
        },
        column_order=["Growth score", "Ticker", "Name", "Market", "Sector", "Price", "Cur", "1D %", "1M %", "6M %",
                      "1Y %", "Rev growth %", "EPS growth %", "P/E", "ROE %", "Net margin %", "Mkt cap (bn)",
                      "From 52W high %", "Above 200DMA"],
    )
    c1, c2 = st.columns([1, 3])
    with c1:
        st.download_button("Download results (CSV)", show.to_csv(index=False).encode(), "screener_results.csv",
                           "text/csv", width="stretch")
    with c2:
        st.caption("Growth score = percentile blend of revenue growth (30%), earnings growth (30%), 1Y return (20%) "
                   "and 6M return (20%) within the loaded universe. Click a column header to sort.")

    if len(res):
        plot = res.dropna(subset=["Rev growth %"])
        if len(plot):
            html_block("<div class='sec'>Growth vs momentum</div>"
                       "<div class='sub'>Top-right = growing fast and rewarded by the market. Bigger dot = higher growth score.</div>")
            fig = go.Figure()
            for mk, col in [("India", CHAMPAGNE), ("US", VIOLET)]:
                q = plot[plot["Market"] == mk]
                fig.add_trace(go.Scatter(
                    x=q["Rev growth %"], y=q["1Y %"], mode="markers+text", name=mk, text=q["Ticker"],
                    textposition="top center", textfont=dict(size=10, color="#cfccd6"),
                    marker=dict(size=10 + q["Growth score"] / 6, color=col, opacity=.8,
                                line=dict(width=1, color="rgba(255,255,255,.4)")),
                    hovertemplate="<b>%{text}</b><br>Revenue growth %{x:.1f}%<br>1Y return %{y:.1f}%<extra></extra>"))
            fig.update_xaxes(title="Revenue growth, year over year (%)")
            fig.update_yaxes(title="1-year return (%)")
            st.plotly_chart(style_fig(fig, 470), width="stretch", config={"displayModeBar": False})


with tab_screen:
    screener_view()

# --------------------------------------------------------------------------------------
# Stock detail
# --------------------------------------------------------------------------------------
with tab_stock:
    opts = res["_yf"].tolist() if len(res) else df["_yf"].tolist()
    label = {r["_yf"]: f"{r['Ticker']} — {r['Name']}" for _, r in df.iterrows()}
    a, b = st.columns([2, 1])
    with a:
        pick = st.selectbox("Choose a stock (from your filtered list)", opts, format_func=lambda t: label.get(t, t))
    with b:
        period = st.radio("Range", ["1mo", "6mo", "1y", "2y", "5y"], index=2, horizontal=True)
    @st.fragment(run_every=STOCK_EVERY if live else None)
    def detail(pick, period):
        df, _ = screen()
        if df.empty or pick not in set(df["_yf"]):
            return
        h = load_history(pick, period)
        row = df[df["_yf"] == pick].iloc[0]
        left, right = st.columns([2.2, 1])
        with left:
            if not h.empty:
                fig = go.Figure(go.Candlestick(
                    x=h.index, open=h["Open"], high=h["High"], low=h["Low"], close=h["Close"], name="Price",
                    increasing=dict(line=dict(color=UP), fillcolor="rgba(111,207,166,.5)"),
                    decreasing=dict(line=dict(color=DOWN), fillcolor="rgba(232,138,151,.5)")))
                for w, colr in [(50, CHAMPAGNE), (200, VIOLET)]:
                    if len(h) > w:
                        fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(w).mean(), name=f"{w}-day avg",
                                                 line=dict(width=2, color=colr)))
                fig.update_layout(xaxis_rangeslider_visible=False)
                st.plotly_chart(style_fig(fig, 500), width="stretch", config={"displayModeBar": False})
            else:
                st.info("No price history returned for this range.")
        with right:
            def fmt(v, s="%"):
                return "—" if pd.isna(v) else f"{v:,.1f}{s}"
            rows = [("Growth score", f"{row['Growth score']:.0f} / 100"), ("Revenue growth", fmt(row["Rev growth %"])),
                    ("Earnings growth", fmt(row["EPS growth %"])), ("1-year return", fmt(row["1Y %"])),
                    ("6-month return", fmt(row["6M %"])), ("P/E", fmt(row["P/E"], "")), ("ROE", fmt(row["ROE %"])),
                    ("Net margin", fmt(row["Net margin %"])), ("From 52-week high", fmt(row["From 52W high %"])),
                    ("Trend", "Above 200-day avg" if row["Above 200DMA"] else "Below 200-day avg")]
            html_block(
                f"<div class='glass stats'><h3>{esc(row['Name'])}</h3>"
                f"<div class='meta'>{esc(row['Ticker'])} · {esc(row['Sector'])} · {esc(row['Market'])}</div>"
                f"<div style='display:flex;align-items:baseline;gap:10px;flex-wrap:wrap;margin-bottom:12px'>"
                f"<span class='price'>{row['Price']:,.2f}</span><span style='color:#8f8b99'>{esc(row['Cur'])}</span>"
                f"{pill(row['1D %'])}</div>"
                + "".join(f"<div class='row'><span>{k}</span><span>{esc(v)}</span></div>" for k, v in rows)
                + "</div>")
        html_block(f"<div class='sec'>Latest news · {esc(row['Ticker'])}</div>")
        html_block(news_html(load_news((pick,), per=15), limit=12, show_ticker=False))

    if pick:
        detail(pick, period)

# --------------------------------------------------------------------------------------
# Market news
# --------------------------------------------------------------------------------------
with tab_news:
    c1, c2 = st.columns(2)
    with c1:
        html_block("<div class='sec'>India</div><div class='sub'>Nifty, Sensex and the biggest names</div>")
        html_block(news_html(load_news(("^NSEI", "^BSESN", "RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS")), 15))
    with c2:
        html_block("<div class='sec'>United States</div><div class='sub'>Dow Jones, S&amp;P 500, Nasdaq and mega caps</div>")
        html_block(news_html(load_news(("^DJI", "^GSPC", "^IXIC", "NVDA", "AAPL", "MSFT")), 15))
    if len(res):
        html_block("<div class='sec'>Your top-10 screened stocks</div>")
        html_block(news_html(load_news(tuple(res["_yf"].head(10)), per=4), 24))

html_block("<div class='foot'>Data from Yahoo Finance · for research, not investment advice</div>")

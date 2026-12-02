"""
Pulse - India + US stock screener
Market dashboard, deep screener, stock analysis pages, comparison tool and news.
Data: Yahoo Finance via yfinance (free). Run:  streamlit run app.py
"""
from __future__ import annotations

import math
from datetime import datetime, time
from urllib.parse import quote
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as D
import metrics as M
from ui import (CHAMPAGNE, DOWN, MUTE, UP, VIOLET, esc, f, heat_color, html_block, inject_css, isnan, links_html,
                news_html, pill, ring, score_bars, spark_svg, style_fig)

st.set_page_config(page_title="Pulse · India + US Stock Screener", page_icon="🟣", layout="wide")
inject_css()
ss = st.session_state

# ======================================================================================
# Filter definitions
# ======================================================================================
FILTERS = {
    "Valuation": [("P/E", "P/E", 0, 150, 1.0), ("P/B", "Price to book", 0, 50, .5), ("PEG", "PEG", 0, 10, .1),
                  ("EV/EBITDA", "EV / EBITDA", 0, 100, 1.0), ("P/S", "Price to sales", 0, 50, .5)],
    "Profitability": [("ROE %", "ROE %", -50, 100, 1.0), ("ROCE %", "ROCE %", -50, 100, 1.0), ("ROA %", "ROA %", -20, 50, 1.0),
                      ("Op margin %", "Operating margin %", -50, 80, 1.0), ("Net margin %", "Net profit margin %", -50, 80, 1.0)],
    "Growth": [("Rev growth 1Y %", "Revenue growth 1Y %", -50, 200, 5.0), ("Rev CAGR 3Y %", "Revenue growth 3Y CAGR %", -30, 100, 1.0),
               ("Profit growth 1Y %", "Profit growth 1Y %", -100, 300, 5.0), ("Profit CAGR 3Y %", "Profit growth 3Y CAGR %", -50, 150, 1.0),
               ("EPS growth 1Y %", "EPS growth 1Y %", -100, 300, 5.0), ("EPS CAGR 3Y %", "EPS growth 3Y CAGR %", -50, 150, 1.0),
               ("3Y CAGR %", "Share price 3Y CAGR %", -50, 150, 1.0), ("5Y CAGR %", "Share price 5Y CAGR %", -50, 150, 1.0)],
    "Financial health": [("Debt/Equity", "Debt to equity", 0, 5, .05), ("Interest cover", "Interest coverage (x)", 0, 100, 1.0),
                         ("Current ratio", "Current ratio", 0, 10, .1)],
    "Cash flow": [("FCF yield %", "Free cash flow yield %", -20, 20, .5), ("FCF ($bn)", "Free cash flow ($bn)", -10, 200, 1.0),
                  ("OCF growth 1Y %", "Operating cash flow growth 1Y %", -100, 200, 5.0),
                  ("Cash conversion", "Cash conversion (cash flow / profit)", 0, 3, .05)],
    "Market data": [("Mkt cap ($bn)", "Market cap ($bn)", 0, 5000, 5.0), ("Avg volume (m)", "Avg daily volume (millions)", 0, 100, .5),
                    ("Volume vs avg", "Today's volume vs 50-day avg (x)", 0, 10, .1)],
    "Ownership": [("Insider/promoter %", "Promoter / insider holding %", 0, 100, 1.0),
                  ("Institutions %", "Institutional holding %", 0, 100, 1.0)],
    "Dividends": [("Div yield %", "Dividend yield %", 0, 15, .1), ("Payout %", "Payout ratio %", 0, 150, 1.0),
                  ("Div CAGR 3Y %", "Dividend growth 3Y CAGR %", -50, 100, 1.0)],
    "Technicals": [("RSI 14", "RSI (14 day)", 0, 100, 1.0), ("1Y %", "1-year return %", -100, 500, 5.0),
                   ("6M %", "6-month return %", -100, 300, 5.0), ("From 52W high %", "Distance from 52-week high %", -100, 0, 1.0),
                   ("From 52W low %", "Above 52-week low %", 0, 500, 5.0)],
    "Scores": [("Quality score", "Quality score", 0, 100, 1.0), ("Growth score", "Growth score", 0, 100, 1.0)],
}
SPEC = {c: (lo, hi, stp) for grp in FILTERS.values() for c, _, lo, hi, stp in grp}
PRICE_COLS = {"RSI 14", "1Y %", "6M %", "From 52W high %", "From 52W low %", "3Y CAGR %", "5Y CAGR %",
              "Avg volume (m)", "Volume vs avg", "Growth score"}

PRESETS = {
    "🚀 Hyper growth": {"Rev growth 1Y %": (25, None), "Profit growth 1Y %": (25, None), "1Y %": (30, None), "_above200": True},
    "💎 Quality compounders": {"ROCE %": (20, None), "Debt/Equity": (None, .5), "Rev CAGR 3Y %": (12, None),
                              "Quality score": (65, None), "_keep": False},
    "📈 Momentum": {"1Y %": (40, None), "6M %": (15, None), "RSI 14": (50, 75), "_macd": "Bullish", "_above200": True},
    "🏷️ Value": {"P/E": (None, 20), "P/B": (None, 3), "ROE %": (12, None), "Debt/Equity": (None, 1), "_keep": False},
    "💰 Dividend": {"Div yield %": (2, None), "Payout %": (None, 80), "_keep": False},
    "🔎 Show everything": {},
}


def k(col):
    return "flt::" + col


def apply_preset():
    p = PRESETS[ss.preset]
    for col, (lo, hi, _) in SPEC.items():
        a, b = p.get(col, (None, None))
        ss[k(col)] = (float(lo if a is None else a), float(hi if b is None else b))
    ss["f_above200"] = p.get("_above200", False)
    ss["f_above50"] = False
    ss["f_macd"] = p.get("_macd", "Any")
    ss["f_keep"] = p.get("_keep", True)
    ss["f_sectors"] = []


if "preset" not in ss:
    ss.preset = "🚀 Hyper growth"
    apply_preset()

# ======================================================================================
# Sidebar
# ======================================================================================
st.sidebar.markdown("## Pulse")
chosen = st.sidebar.multiselect("Stock universe", list(D.UNIVERSES), default=list(D.UNIVERSES))
extra = st.sidebar.text_input("Add tickers (comma separated)", placeholder="e.g. IREDA.NS, ARM, SUZLON.NS")
live = st.sidebar.toggle("Live updates", True,
                         help=f"Indices refresh every {D.INDEX_EVERY} s; prices on the other pages every {D.STOCK_EVERY} s.")
if st.sidebar.button("Refresh everything now", width="stretch"):
    st.cache_data.clear()
    D._INFO.clear()

tickers = [t for u in chosen for t in D.UNIVERSES[u]]
tickers += [t.strip().upper() for t in extra.split(",") if t.strip()]
tickers = tuple(dict.fromkeys(tickers))


def now_ist(fmt="%I:%M:%S %p"):
    return datetime.now(ZoneInfo("Asia/Kolkata")).strftime(fmt)


def market_open(tz: str, start: time, end: time) -> bool:
    now = datetime.now(ZoneInfo(tz))
    return now.weekday() < 5 and start <= now.time() <= end


# ======================================================================================
# Hero + live index cards
# ======================================================================================
@st.fragment(run_every=D.INDEX_EVERY if live else None)
def hero_and_indices():
    nse_on = market_open("Asia/Kolkata", time(9, 15), time(15, 30))
    us_on = market_open("America/New_York", time(9, 30), time(16, 0))
    live_chip = (f"<span class='chip'><span class='dot on'></span>Live · updated {now_ist()} IST</span>" if live
                 else f"<span class='chip'><span class='dot'></span>Paused · {now_ist()} IST</span>")
    html_block(
        "<div class='hero'><div class='beam'></div><div class='chips'>"
        f"<span class='chip'><span class='dot {'on' if nse_on else ''}'></span>NSE {'open' if nse_on else 'closed'}</span>"
        f"<span class='chip'><span class='dot {'on' if us_on else ''}'></span>NYSE · Nasdaq {'open' if us_on else 'closed'}</span>"
        f"{live_chip}</div><h1>Find the stocks<br>that are taking off</h1>"
        "<p>Live India and US markets in one place. Screen on 40+ measures, score company quality, "
        "compare side by side and read the news behind the move.</p></div>")
    idx = D.load_index_prices(tuple(D.INDICES.values()))
    cards = []
    for n, (name, sym) in enumerate(D.INDICES.items()):
        if sym in idx.columns and idx[sym].dropna().size > 1:
            s = idx[sym].dropna()
            ch = (s.iloc[-1] / s.iloc[-2] - 1) * 100
            val = f"₹{s.iloc[-1]:,.2f}" if sym == "INR=X" else f"{s.iloc[-1]:,.2f}"
            cards.append(f"<div class='glass idx'><div class='idx-top'><span class='idx-name'>{esc(name)}</span>"
                         f"{pill(ch, invert=sym == '^INDIAVIX')}</div><div class='idx-val'>{val}</div>{spark_svg(s, n)}</div>")
        else:
            cards.append(f"<div class='glass idx'><div class='idx-top'><span class='idx-name'>{esc(name)}</span>"
                         f"{pill(None)}</div><div class='idx-val'>—</div></div>")
    html_block("<div class='idx-grid'>" + "".join(cards) + "</div>")


hero_and_indices()

if not tickers:
    st.warning("Pick at least one stock universe in the sidebar.")
    st.stop()


def load_table(tk: tuple[str, ...]) -> pd.DataFrame:
    px = D.prices(tk)
    return M.build_table(tk, px, D.load_statements(tk), D.load_info(tk), D.usd_inr())


with st.spinner(f"Loading {len(tickers)} stocks with 5 years of prices and financials… "
                "(first load takes 1–2 minutes, then it's cached)"):
    DF = load_table(tickers)
if DF.empty:
    st.error("Couldn't load data from Yahoo Finance right now. Wait a minute and press Refresh.")
    st.stop()

# ---------- rest of sidebar: screener filters ----------
st.sidebar.markdown("### Screener filters")
st.sidebar.radio("Preset", list(PRESETS), key="preset", on_change=apply_preset)
st.sidebar.multiselect("Market", ["India", "US"], default=["India", "US"], key="f_market")
sectors = sorted(s for s in DF["Sector"].unique() if s and s != "—")
st.sidebar.multiselect("Sector", sectors, key="f_sectors", placeholder="All sectors")
for cat, items in FILTERS.items():
    with st.sidebar.expander(cat, expanded=False):
        for col, label, lo, hi, stp in items:
            st.slider(label, float(lo), float(hi), step=float(stp), key=k(col))
        if cat == "Technicals":
            st.selectbox("MACD signal", ["Any", "Bullish", "Bearish"], key="f_macd")
            st.checkbox("Above 50-day average", key="f_above50")
            st.checkbox("Above 200-day average (uptrend)", key="f_above200")
        if cat == "Ownership":
            st.caption("FII / DII split and promoter pledging aren't in free data feeds - see each stock's "
                       "Ownership tab for links.")
st.sidebar.checkbox("Keep stocks with missing data", key="f_keep",
                    help="Banks don't report some ratios (e.g. current ratio), and a few companies lack data. "
                         "On = they aren't excluded by a filter on that ratio.")
st.sidebar.caption(f"Data: Yahoo Finance via yfinance. Prices live (indices {D.INDEX_EVERY} s, stocks {D.STOCK_EVERY} s); "
                   "financials from the latest annual reports, refreshed twice a day. Not investment advice.")


def screen(df: pd.DataFrame) -> pd.DataFrame:
    m = df["Market"].isin(ss.get("f_market") or ["India", "US"])
    if ss.get("f_sectors"):
        m &= df["Sector"].isin(ss.f_sectors)
    keep = ss.get("f_keep", True)
    for col, (lo, hi, _) in SPEC.items():
        a, b = ss.get(k(col), (lo, hi))
        if a <= lo and b >= hi:
            continue
        c = pd.Series(True, index=df.index)
        if a > lo:
            c &= df[col] >= a
        if b < hi:
            c &= df[col] <= b
        if keep and col not in PRICE_COLS:
            c |= df[col].isna()
        m &= c
    if ss.get("f_macd", "Any") != "Any":
        m &= df["MACD"] == ss.f_macd
    if ss.get("f_above50"):
        m &= df["Above 50DMA"]
    if ss.get("f_above200"):
        m &= df["Above 200DMA"]
    return df[m]


PCT = ["1D %", "1M %", "6M %", "1Y %", "3Y CAGR %", "5Y CAGR %", "ROE %", "ROCE %", "ROA %", "Op margin %",
       "Net margin %", "Rev growth 1Y %", "Rev CAGR 3Y %", "Profit growth 1Y %", "Profit CAGR 3Y %", "EPS growth 1Y %",
       "EPS CAGR 3Y %", "FCF yield %", "OCF growth 1Y %", "Insider/promoter %", "Institutions %", "Payout %",
       "Div yield %", "Div CAGR 3Y %", "From 52W high %", "From 52W low %", "Share count chg 3Y %"]
SCORES = ["Quality score", "Growth score", "Q Financial strength", "Q Profitability", "Q Growth potential",
          "Q Valuation", "Q Cash flow quality", "Q Governance"]
COLCFG = {
    **{c: st.column_config.NumberColumn(format="%.1f%%") for c in PCT},
    **{c: st.column_config.ProgressColumn(c.replace("Q ", ""), min_value=0, max_value=100, format="%d") for c in SCORES},
    **{c: st.column_config.NumberColumn(format="%.2f") for c in ["Price", "P/E", "P/B", "PEG", "EV/EBITDA", "P/S",
                                                                  "Debt/Equity", "Current ratio", "Cash conversion",
                                                                  "Volume vs avg"]},
    **{c: st.column_config.NumberColumn(format="%.1f") for c in ["Mkt cap ($bn)", "FCF ($bn)", "Interest cover",
                                                                  "Avg volume (m)", "RSI 14"]},
    "Above 50DMA": st.column_config.CheckboxColumn("> 50 DMA"), "Above 200DMA": st.column_config.CheckboxColumn("> 200 DMA"),
}
VIEWS = {
    "Overview": ["Quality score", "Growth score", "Ticker", "Name", "Market", "Sector", "Price", "Cur", "Mkt cap ($bn)",
                 "1D %", "1Y %", "P/E", "ROCE %", "Rev growth 1Y %", "Debt/Equity", "RSI 14"],
    "Valuation": ["Ticker", "Name", "Price", "P/E", "P/B", "PEG", "EV/EBITDA", "P/S", "FCF yield %", "Q Valuation"],
    "Profitability": ["Ticker", "Name", "ROE %", "ROCE %", "ROA %", "Op margin %", "Net margin %", "Q Profitability"],
    "Growth": ["Ticker", "Name", "Rev growth 1Y %", "Rev CAGR 3Y %", "Profit growth 1Y %", "Profit CAGR 3Y %",
               "EPS growth 1Y %", "EPS CAGR 3Y %", "3Y CAGR %", "5Y CAGR %", "Q Growth potential"],
    "Health": ["Ticker", "Name", "Debt/Equity", "Interest cover", "Current ratio", "Share count chg 3Y %", "Q Financial strength"],
    "Cash flow": ["Ticker", "Name", "FCF ($bn)", "FCF yield %", "OCF growth 1Y %", "Cash conversion", "Q Cash flow quality"],
    "Ownership": ["Ticker", "Name", "Insider/promoter %", "Institutions %", "Q Governance"],
    "Dividends": ["Ticker", "Name", "Price", "Div yield %", "Payout %", "Div CAGR 3Y %"],
    "Technicals": ["Ticker", "Name", "Price", "1D %", "1M %", "6M %", "1Y %", "RSI 14", "MACD", "Above 50DMA",
                   "Above 200DMA", "From 52W high %", "From 52W low %", "Volume vs avg"],
    "Quality": ["Ticker", "Name", "Quality score"] + SCORES[2:],
}

tab_mkt, tab_scr, tab_an, tab_cmp, tab_news = st.tabs(["Market today", "Screener", "Stock analysis", "Compare", "News"])


# ======================================================================================
# 1. Market today
# ======================================================================================
def movers_html(title: str, rows: pd.DataFrame, valcol: str, fmt=lambda v: f"{v:+.2f}%", sub=None) -> str:
    body = "".join(
        f"<div class='mv'><div style='min-width:0'><div class='nm'>{esc(r['Ticker'])}</div>"
        f"<div class='sm'>{esc(str(r['Name'])[:28])}</div></div>"
        f"<div style='text-align:right'><div style='color:{UP if (r[valcol] or 0) >= 0 else DOWN}'>{fmt(r[valcol])}</div>"
        f"<div class='sm'>{esc(sub(r)) if sub else ''}</div></div></div>"
        for _, r in rows.iterrows()) or "<div class='sm' style='color:#8f8b99'>Nothing right now</div>"
    return f"<div class='glass panel'><h4>{esc(title)}</h4>{body}</div>"


@st.fragment(run_every=D.STOCK_EVERY if live else None)
def market_today():
    c1, c2 = st.columns([1, 2])
    with c1:
        mk = st.segmented_control("Market", ["India", "US"], default="India", key="mt_market") or "India"
    with c2:
        per = st.segmented_control("Period", ["1D", "1W", "1M", "3M", "YTD", "1Y"], default="1D", key="mt_period") or "1D"
    sec = D.SECTORS[mk]
    sp = D.load_sector_prices(tuple(sec.values()))
    days = {"1D": None, "1W": 7, "1M": 30, "3M": 91, "1Y": 365}
    tiles = []
    for name, sym in sec.items():
        v = float("nan")
        if sym in sp.columns:
            s = sp[sym].dropna()
            if len(s) > 1:
                if per == "1D":
                    v = (s.iloc[-1] / s.iloc[-2] - 1) * 100
                elif per == "YTD":
                    ytd = s[s.index.year == s.index[-1].year]
                    base = s[s.index.year < s.index[-1].year]
                    v = (s.iloc[-1] / (base.iloc[-1] if len(base) else ytd.iloc[0]) - 1) * 100
                else:
                    past = s[s.index <= s.index[-1] - pd.Timedelta(days=days[per])]
                    v = (s.iloc[-1] / past.iloc[-1] - 1) * 100 if len(past) else float("nan")
        scale = {"1D": 2.5, "1W": 5, "1M": 8, "3M": 15, "YTD": 25, "1Y": 30}[per]
        tiles.append(f"<div class='tile' style='background:{heat_color(v, scale)}'><div class='n'>{esc(name)}</div>"
                     f"<div class='v'>{'—' if isnan(v) else f'{v:+.1f}%'}</div><div class='x'>{esc(sym.lstrip('^'))}</div></div>")
    src = "NSE sector indices" if mk == "India" else "S&P 500 sector funds (SPDR ETFs)"
    html_block(f"<div class='sec'>Sector performance · {per}</div><div class='sub'>Live from {src}. "
               f"Updated {now_ist()} IST.</div><div class='heat'>{''.join(tiles)}</div>")

    df = DF[DF["Market"] == mk]
    if df.empty:
        st.info(f"No {mk} stocks in your universe - add one in the sidebar.")
        return
    up, dn = int((df["1D %"] > 0).sum()), int((df["1D %"] < 0).sum())
    hi52 = int((df["From 52W high %"] >= -2).sum())
    k1 = [("Advancing / declining", f"{up} / {dn}", f"of {len(df)} stocks you track"),
          ("Near 52-week high", f"{hi52}", "within 2% of the high"),
          ("Oversold · overbought", f"{int((df['RSI 14'] < 30).sum())} · {int((df['RSI 14'] > 70).sum())}", "RSI below 30 · above 70"),
          ("Avg quality score", f"{df['Quality score'].mean():.0f}", "of tracked stocks")]
    html_block("<div class='kpi-grid' style='margin-top:18px'>" + "".join(
        f"<div class='glass kpi'><div class='l'>{a}</div><div class='v'>{b}</div><div class='s'>{c}</div></div>"
        for a, b, c in k1) + "</div>")
    g = df.dropna(subset=["1D %"])
    a, b, c = st.columns(3)
    with a:
        html_block(movers_html("Top gainers today", g.nlargest(6, "1D %"), "1D %", sub=lambda r: f"{r['Price']:,.2f} {r['Cur']}"))
    with b:
        html_block(movers_html("Top losers today", g.nsmallest(6, "1D %"), "1D %", sub=lambda r: f"{r['Price']:,.2f} {r['Cur']}"))
    with c:
        vs = df.dropna(subset=["Volume vs avg"]).nlargest(6, "Volume vs avg")
        html_block(movers_html("Unusual volume", vs, "1D %", sub=lambda r: f"{r['Volume vs avg']:.1f}x usual volume"))
    a, b, c = st.columns(3)
    with a:
        html_block(movers_html("Breaking out (near 52-week high)", df[df["From 52W high %"] >= -2].nlargest(6, "1Y %"), "1Y %",
                               fmt=lambda v: f"{v:+.0f}% 1Y", sub=lambda r: f"{r['From 52W high %']:.1f}% from high"))
    with b:
        html_block(movers_html("Highest quality", df.dropna(subset=["Quality score"]).nlargest(6, "Quality score"), "1D %",
                               sub=lambda r: f"Quality {r['Quality score']:.0f}/100"))
    with c:
        html_block(movers_html("Oversold (RSI < 30)", df[df["RSI 14"] < 30].nsmallest(6, "RSI 14"), "1D %",
                               sub=lambda r: f"RSI {r['RSI 14']:.0f}"))


with tab_mkt:
    market_today()


# ======================================================================================
# 2. Screener
# ======================================================================================
@st.fragment(run_every=D.STOCK_EVERY if live else None)
def screener_view():
    df = load_table(tickers)
    if df.empty:
        st.warning("Yahoo Finance didn't answer this refresh - trying again shortly.")
        return
    res = screen(df)
    top = res.dropna(subset=["Quality score"]).iloc[0] if res["Quality score"].notna().any() else None
    med = lambda c: f"{res[c].median():.0f}%" if len(res) and res[c].notna().any() else "—"
    kp = [("Stocks matching", f"{len(res)}", f"of {len(df)} · {esc(ss.preset[2:].strip())}"),
          ("Median 1-year return", med("1Y %"), "of matching stocks"),
          ("Median revenue growth", med("Rev growth 1Y %"), "latest year"),
          ("Best quality score", esc(top["Ticker"]) if top is not None else "—",
           f"{top['Quality score']:.0f} / 100 · {esc(top['Name'])}" if top is not None else "")]
    html_block("<div class='kpi-grid'>" + "".join(
        f"<div class='glass kpi'><div class='l'>{a}</div><div class='v'>{b}</div><div class='s'>{c}</div></div>"
        for a, b, c in kp) + "</div>")
    view = st.segmented_control("Columns", list(VIEWS), default="Overview", key="scr_view") or "Overview"
    st.caption(f"{'Live' if live else 'Paused'} · prices updated {now_ist()} IST · click a row to open its full analysis")
    cols = VIEWS[view]
    show = res[cols + ["_yf"]].reset_index(drop=True)
    ev = st.dataframe(show.drop(columns=["_yf"]), width="stretch", hide_index=True,
                      height=min(640, 38 + 35 * max(len(show), 1)), column_config=COLCFG,
                      on_select="rerun", selection_mode="single-row", key="scr_table")
    rows = ev.selection.rows if ev and ev.selection else []
    if rows:
        t = show.iloc[rows[0]]["_yf"]
        if ss.get("an_pick") != t:
            ss["an_pick"] = t
            ss["an_custom"] = ""
            st.rerun()
        st.success(f"{show.iloc[rows[0]]['Ticker']} is loaded - open the **Stock analysis** tab above.")
    c1, c2 = st.columns([1, 3])
    with c1:
        st.download_button("Download results (CSV)", res.drop(columns=["_yf"]).to_csv(index=False).encode(),
                           "screener_results.csv", "text/csv", width="stretch")
    with c2:
        st.caption("Quality score = financial strength, profitability, growth, valuation, cash flow quality and "
                   "governance, each 0–100 (details on any stock's analysis page). Growth score ranks revenue and "
                   "profit growth plus 6- and 12-month momentum within your universe.")
    plot = res.dropna(subset=["Rev growth 1Y %", "1Y %"])
    if len(plot):
        html_block("<div class='sec'>Growth vs momentum</div><div class='sub'>Top-right = growing fast and rewarded "
                   "by the market. Bigger dot = higher quality score.</div>")
        fig = go.Figure()
        for mk, col in [("India", CHAMPAGNE), ("US", VIOLET)]:
            q = plot[plot["Market"] == mk]
            fig.add_trace(go.Scatter(
                x=q["Rev growth 1Y %"].clip(-50, 200), y=q["1Y %"].clip(-100, 400), mode="markers+text", name=mk,
                text=q["Ticker"], textposition="top center", textfont=dict(size=10, color="#cfccd6"),
                marker=dict(size=8 + q["Quality score"].fillna(40) / 7, color=col, opacity=.8,
                            line=dict(width=1, color="rgba(255,255,255,.4)")),
                hovertemplate="<b>%{text}</b><br>Revenue growth %{x:.1f}%<br>1Y return %{y:.1f}%<extra></extra>"))
        fig.update_xaxes(title="Revenue growth, latest year (%)")
        fig.update_yaxes(title="1-year share price return (%)")
        st.plotly_chart(style_fig(fig, 470), width="stretch", config={"displayModeBar": False})


with tab_scr:
    screener_view()


# ======================================================================================
# 3. Stock analysis
# ======================================================================================
KEEP_INC = ["Total Revenue", "Gross Profit", "Operating Income", "EBITDA", "EBIT", "Interest Expense", "Pretax Income",
            "Tax Provision", "Net Income Common Stockholders", "Diluted EPS"]
KEEP_BS = ["Total Assets", "Current Assets", "Cash Cash Equivalents And Short Term Investments", "Total Liabilities Net Minority Interest",
           "Current Liabilities", "Total Debt", "Stockholders Equity", "Ordinary Shares Number"]
KEEP_CF = ["Operating Cash Flow", "Capital Expenditure", "Free Cash Flow", "Cash Dividends Paid",
           "Repurchase Of Capital Stock", "Issuance Of Debt", "Repayment Of Debt"]
PER_SHARE = {"Diluted EPS", "Basic EPS"}
COUNT = {"Ordinary Shares Number", "Share Issued"}


def stmt_table(df: pd.DataFrame, keep: list[str], fx: float, cur: str, quarterly: bool) -> pd.DataFrame:
    if df is None or df.empty:
        return pd.DataFrame()
    rows = [r for r in keep if r in df.index]
    t = df.loc[rows].apply(pd.to_numeric, errors="coerce")
    out = {}
    for r in rows:
        v = t.loc[r]
        if r in PER_SHARE:
            out[r + (" (₹)" if cur == "INR" else " ($)")] = (v * fx).round(2)
        elif r in COUNT:
            out[r + " (crore)" if cur == "INR" else r + " (millions)"] = (v / (1e7 if cur == "INR" else 1e6)).round(1)
        else:
            out[r] = (v * fx / (1e7 if cur == "INR" else 1e6)).round(0)
    res = pd.DataFrame(out).T
    res.columns = [c.strftime("%b %Y") for c in res.columns]
    res = res.loc[:, res.notna().any()].astype(object)
    for r_ in res.index:
        dec = 2 if any(p_ in r_ for p_ in PER_SHARE) else (1 if any(c_ in r_ for c_ in COUNT) else 0)
        res.loc[r_] = [("—" if isnan(v) else f"{v:,.{dec}f}") for v in res.loc[r_]]
    return res


def links_for(t: str, info: dict) -> list[tuple[str, str]]:
    L = []
    if D.is_india(t):
        sym = t.rsplit(".", 1)[0]
        L += [("NSE quote & announcements", f"https://www.nseindia.com/get-quotes/equity?symbol={quote(sym)}"),
              ("Screener.in: annual reports, concalls, shareholding, segments", f"https://www.screener.in/company/{quote(sym)}/consolidated/"),
              ("BSE corporate announcements", "https://www.bseindia.com/corporates/ann.html")]
    else:
        L += [("SEC filings (10-K, 10-Q, 8-K)", f"https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={quote(t)}&type=&dateb=&owner=include&count=40"),
              ("Earnings call transcripts", f"https://seekingalpha.com/symbol/{quote(t)}/earnings/transcripts")]
    if info.get("irWebsite"):
        L.append(("Investor relations", info["irWebsite"]))
    if info.get("website"):
        L.append(("Company website", info["website"]))
    L.append(("Yahoo Finance", f"https://finance.yahoo.com/quote/{quote(t)}/"))
    return L


def stat_grid(items: list[tuple[str, str]]) -> str:
    return "<div class='grid-stats'>" + "".join(
        f"<div class='glass sbox'><div class='l'>{esc(a)}</div><div class='v'>{esc(b)}</div></div>" for a, b in items) + "</div>"


def analysis_page():
    opts = DF["_yf"].tolist()
    lab = {r["_yf"]: f"{r['Ticker']} — {r['Name']}" for _, r in DF.iterrows()}
    if ss.get("an_pick") not in opts:
        ss["an_pick"] = opts[0]
    c1, c2 = st.columns([3, 2])
    with c1:
        st.selectbox("Company", opts, key="an_pick", format_func=lambda t: lab.get(t, t))
    with c2:
        custom = st.text_input("…or any Yahoo ticker", key="an_custom", placeholder="e.g. TATAPOWER.NS, AMD")
    t = (custom or "").strip().upper() or ss["an_pick"]
    fx_usd = D.usd_inr()
    if t in opts:
        r = DF[DF["_yf"] == t].iloc[0]
    else:
        one = load_table((t,))
        if one.empty:
            st.error(f"Couldn't find data for {t}. Indian stocks need .NS (NSE) or .BO (BSE) at the end.")
            return
        r = one.iloc[0]
    info = D.load_info((t,)).get(t, {}) or {}
    stm = D.load_statements((t,)).get(t, {}) or {}
    det = D.load_detail(t)
    px = D.prices((t,))["close"]
    s = px[t].dropna() if t in px.columns else pd.Series(dtype=float)
    cur = r["Cur"]
    mtr = M.fundamentals(t, stm, info, r["Price"], fx_usd)
    fx = mtr["_fx"]
    q = {kk: r.get("Q " + kk, float("nan")) for kk in M.WEIGHTS}

    html_block(
        f"<div class='glass' style='padding:20px 22px;margin-top:8px'>"
        f"<div style='display:flex;justify-content:space-between;gap:16px;flex-wrap:wrap;align-items:flex-end'>"
        f"<div style='min-width:0'><div style='font-size:30px;color:#ecebf0;line-height:1.15'>{esc(r['Name'])}</div>"
        f"<div style='color:#8f8b99;font-size:14px;margin-top:4px'>{esc(r['Ticker'])} · {esc(r['Sector'])} · "
        f"{esc(r['Industry'])} · {esc(r['Market'])}</div></div>"
        f"<div style='text-align:right'><span style='font-size:34px;color:#ecebf0'>{r['Price']:,.2f}</span> "
        f"<span style='color:#8f8b99'>{esc(cur)}</span> {pill(r['1D %'])}"
        f"<div style='color:#8f8b99;font-size:13px'>Market cap {f(mtr['Mkt cap'], 'money', cur)}</div></div></div>"
        + links_html(links_for(t, info)) + "</div>")

    left, right = st.columns([1.7, 1])
    with left:
        per = st.segmented_control("Range", ["1mo", "6mo", "1y", "2y", "5y", "max"], default="1y", key="an_range") or "1y"
        h = D.load_chart(t, per)
        if not h.empty:
            fig = go.Figure(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"], close=h["Close"],
                                           name="Price", increasing=dict(line=dict(color=UP), fillcolor="rgba(111,207,166,.5)"),
                                           decreasing=dict(line=dict(color=DOWN), fillcolor="rgba(232,138,151,.5)")))
            for w, colr in [(50, CHAMPAGNE), (200, VIOLET)]:
                if len(h) > w:
                    fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(w).mean(), name=f"{w}-day avg",
                                             line=dict(width=1.6, color=colr)))
            fig.update_layout(xaxis_rangeslider_visible=False)
            st.plotly_chart(style_fig(fig, 430), width="stretch", config={"displayModeBar": False})
    with right:
        html_block(f"<div class='glass'><div class='score-wrap'>{ring(r['Quality score'])}"
                   f"<div><div style='font-size:18px;color:#ecebf0;margin-bottom:6px'>Quality score</div>"
                   f"{score_bars(q, M.SCORE_HELP)}</div></div></div>")
        st.caption("Hover a bar for what it measures. Scores use the latest annual results; n/a = not enough data "
                   "(governance is published for US stocks only; financial strength isn't scored for banks).")

    tabs = st.tabs(["Overview", "Financials", "Valuation", "Ownership", "Earnings & management",
                    "Corporate actions", "Peers", "Filings & transcripts", "News"])

    # ---- Overview
    with tabs[0]:
        groups = {
            "Valuation": [("P/E", f(r["P/E"], "x")), ("P/B", f(r["P/B"], "x")), ("PEG", f(r["PEG"], "x")),
                          ("EV / EBITDA", f(r["EV/EBITDA"], "x")), ("Price to sales", f(r["P/S"], "x")),
                          ("FCF yield", f(r["FCF yield %"], "pct"))],
            "Profitability": [("ROE", f(r["ROE %"], "pct")), ("ROCE", f(r["ROCE %"], "pct")), ("ROA", f(r["ROA %"], "pct")),
                              ("Operating margin", f(r["Op margin %"], "pct")), ("Net margin", f(r["Net margin %"], "pct"))],
            "Growth": [("Revenue 1Y", f(r["Rev growth 1Y %"], "pct")), ("Revenue 3Y CAGR", f(r["Rev CAGR 3Y %"], "pct")),
                       ("Profit 1Y", f(r["Profit growth 1Y %"], "pct")), ("Profit 3Y CAGR", f(r["Profit CAGR 3Y %"], "pct")),
                       ("EPS 1Y", f(r["EPS growth 1Y %"], "pct")), ("EPS 3Y CAGR", f(r["EPS CAGR 3Y %"], "pct"))],
            "Financial health & cash": [("Debt / equity", f(r["Debt/Equity"], "x")), ("Interest coverage", f(r["Interest cover"], "x1")),
                                        ("Current ratio", f(r["Current ratio"], "x")), ("Free cash flow", f(mtr["FCF"], "money", cur)),
                                        ("Operating cash flow", f(mtr["OCF"], "money", cur)), ("Cash conversion", f(r["Cash conversion"], "x"))],
            "Dividends & ownership": [("Dividend yield", f(r["Div yield %"], "pct")), ("Payout ratio", f(r["Payout %"], "pct")),
                                      ("Dividend growth 3Y", f(r["Div CAGR 3Y %"], "pct")), ("Promoter / insider", f(r["Insider/promoter %"], "pct")),
                                      ("Institutions", f(r["Institutions %"], "pct"))],
            "Technicals & returns": [("RSI (14)", f(r["RSI 14"])), ("MACD", r["MACD"]), ("vs 52-week high", f(r["From 52W high %"], "pct")),
                                     ("1-year return", f(r["1Y %"], "pct")), ("3-year CAGR", f(r["3Y CAGR %"], "pct")),
                                     ("5-year CAGR", f(r["5Y CAGR %"], "pct"))],
        }
        for g_, items in groups.items():
            html_block(f"<div class='cat'>{esc(g_)}</div>" + stat_grid(items))
        if info.get("longBusinessSummary"):
            with st.expander("About the business"):
                st.write(info["longBusinessSummary"])

    # ---- Financials
    with tabs[1]:
        mode = st.segmented_control("Period", ["Annual", "Quarterly"], default="Annual", key="fin_mode") or "Annual"
        src = stm if mode == "Annual" else det["q"]
        unit = "₹ crore" if cur == "INR" else "$ millions"
        inc = src.get("inc", pd.DataFrame())
        if not inc.empty:
            rv = (M.row(inc, "Total Revenue", "Operating Revenue")[::-1] * fx).dropna()
            ni = (M.row(inc, "Net Income Common Stockholders", "Net Income")[::-1] * fx).reindex(rv.index)
            div_ = 1e7 if cur == "INR" else 1e6
            lbl = [d.strftime("%b %Y") for d in rv.index]
            fig = go.Figure()
            fig.add_bar(x=lbl, y=rv / div_, name="Revenue", marker_color="rgba(167,139,250,.75)")
            fig.add_bar(x=lbl, y=ni / div_, name="Net profit", marker_color="rgba(217,201,163,.85)")
            fig.update_layout(barmode="group", yaxis_title=unit)
            st.plotly_chart(style_fig(fig, 330), width="stretch", config={"displayModeBar": False})
        for title, key_, keep in [("Income statement", "inc", KEEP_INC), ("Balance sheet", "bs", KEEP_BS), ("Cash flow", "cf", KEEP_CF)]:
            tb = stmt_table(src.get(key_), keep, fx, cur, mode == "Quarterly")
            html_block(f"<div class='cat'>{title} · {unit}</div>")
            if tb.empty:
                st.caption("Not available for this company.")
            else:
                st.dataframe(tb, width="stretch")
        html_block("<div class='note'>Free data covers the last 4–5 years of annual results and about 6 quarters. "
                   "For 10+ years of history and revenue split by business and geography, use the annual-report "
                   "links in <b>Filings & transcripts</b>.</div>")

    # ---- Valuation history
    with tabs[2]:
        inc_a, bs_a = stm.get("inc", pd.DataFrame()), stm.get("bs", pd.DataFrame())
        sh_ = M.row(bs_a, "Ordinary Shares Number", "Share Issued").dropna()
        eff = mtr["_eff_shares"]
        scale = (sh_ / sh_.iloc[0]) if len(sh_) else pd.Series(dtype=float)   # share count drift vs latest

        def per_share(total: pd.Series) -> pd.Series:
            total = total.dropna() * fx
            if isnan(eff) or total.empty:
                return pd.Series(dtype=float)
            sc = scale.reindex(total.index).fillna(1.0) if len(scale) else 1.0
            return total / (eff * sc)
        eps = per_share(M.row(inc_a, "Net Income Common Stockholders", "Net Income"))
        bvps = per_share(M.row(bs_a, "Stockholders Equity", "Common Stock Equity"))
        if len(s) > 50 and (len(eps) or len(bvps)):
            def stepped(per_share: pd.Series) -> pd.Series:
                ps = per_share.sort_index()
                ps.index = ps.index + pd.Timedelta(days=60)   # results are published ~2 months after year end
                return ps.reindex(s.index, method="ffill")
            figs = []
            if len(eps):
                pe_s = (s / stepped(eps)).where(lambda x: (x > 0) & (x < 150))
                figs.append(("P/E ratio over time", pe_s))
            if len(bvps):
                pb_s = (s / stepped(bvps)).where(lambda x: (x > 0) & (x < 200))
                figs.append(("Price to book over time", pb_s))
            cols_ = st.columns(len(figs))
            for (title, ser), col in zip(figs, cols_):
                ser = ser.dropna()
                with col:
                    html_block(f"<div class='cat'>{title}</div>")
                    if len(ser) > 20:
                        med_ = ser.median()
                        fig = go.Figure(go.Scatter(x=ser.index, y=ser, mode="lines", line=dict(color=VIOLET, width=1.8),
                                                   name=title.split(" over")[0]))
                        fig.add_hline(y=med_, line=dict(color=CHAMPAGNE, dash="dot"),
                                      annotation_text=f"median {med_:.1f}", annotation_font_color=CHAMPAGNE)
                        st.plotly_chart(style_fig(fig, 300), width="stretch", config={"displayModeBar": False})
                        now_ = ser.iloc[-1]
                        st.caption(f"Now {now_:.1f} vs 5-year median {med_:.1f} → "
                                   f"{'cheaper' if now_ < med_ else 'more expensive'} than usual by {abs(now_ / med_ - 1) * 100:.0f}%.")
                    else:
                        st.caption("Not enough history.")
            st.caption("Uses each year's reported profit and book value from about two months after the year ended "
                       "(when results are published). Loss-making years and P/E above 150 are left out.")
        else:
            st.info("Not enough data to draw valuation history for this company.")

    # ---- Ownership
    with tabs[3]:
        html_block(stat_grid([("Promoter / insider holding", f(r["Insider/promoter %"], "pct")),
                              ("Institutional holding", f(r["Institutions %"], "pct")),
                              ("Share count change, 3 years", f(r["Share count chg 3Y %"], "pct"))]))
        sh = M.row(stm.get("bs", pd.DataFrame()), "Ordinary Shares Number").dropna()[::-1]
        if len(sh) > 1:
            html_block("<div class='cat'>Shares outstanding (falling = buybacks, rising = dilution)</div>")
            fig = go.Figure(go.Bar(x=[d.strftime("%b %Y") for d in sh.index], y=sh / (1e7 if cur == "INR" else 1e6),
                                   marker_color="rgba(167,139,250,.75)"))
            fig.update_layout(yaxis_title="crore" if cur == "INR" else "millions")
            st.plotly_chart(style_fig(fig, 260), width="stretch", config={"displayModeBar": False})
        for title, key_ in [("Top institutional holders", "inst"), ("Top mutual fund holders", "mf"),
                            ("Insider transactions", "insider_tx")]:
            d_ = det.get(key_)
            if isinstance(d_, pd.DataFrame) and not d_.empty:
                d_ = d_.head(12).copy()
                for c_ in d_.columns:
                    if "date" in c_.lower() or c_ == "Start Date":
                        d_[c_] = pd.to_datetime(d_[c_], errors="coerce").dt.strftime("%d %b %Y")
                    elif c_ in ("pctHeld", "pctChange"):
                        d_[c_] = (pd.to_numeric(d_[c_], errors="coerce") * 100).map(lambda v: "—" if isnan(v) else f"{v:.2f}%")
                    elif c_ in ("Shares", "Value"):
                        d_[c_] = pd.to_numeric(d_[c_], errors="coerce").map(lambda v: "—" if isnan(v) else f"{v:,.0f}")
                d_ = d_.rename(columns={"pctHeld": "% held", "pctChange": "Change in holding"})
                d_ = d_[[c_ for c_ in d_.columns if c_ not in ("URL",) and d_[c_].notna().any()]]
                html_block(f"<div class='cat'>{title}</div>")
                st.dataframe(d_, width="stretch", hide_index=True)
        if D.is_india(t):
            sym = t.rsplit(".", 1)[0]
            html_block("<div class='note'>Promoter / FII / DII split, quarterly changes and promoter pledging aren't "
                       "available from free data feeds. They're published every quarter on the exchanges:</div>"
                       + links_html([("Shareholding pattern on Screener.in", f"https://www.screener.in/company/{quote(sym)}/consolidated/#shareholding"),
                                     ("NSE shareholding filings", f"https://www.nseindia.com/get-quotes/equity?symbol={quote(sym)}")]))

    # ---- Earnings & management
    with tabs[4]:
        ed = det.get("earn")
        if isinstance(ed, pd.DataFrame) and not ed.empty:
            e = ed.copy().sort_index()
            e.index = pd.to_datetime(e.index).tz_localize(None)
            past = e.dropna(subset=["Reported EPS"]).tail(12) if "Reported EPS" in e else pd.DataFrame()
            upcoming = e[e.index > pd.Timestamp.now()].head(1)
            if len(upcoming):
                st.markdown(f"**Next results:** {upcoming.index[0]:%d %b %Y}"
                            + (f" · analysts expect EPS {upcoming['EPS Estimate'].iloc[0]:.2f}"
                               if 'EPS Estimate' in upcoming and not isnan(upcoming['EPS Estimate'].iloc[0]) else ""))
            if len(past):
                fig = go.Figure()
                lbl = [d.strftime("%b %Y") for d in past.index]
                fig.add_bar(x=lbl, y=past["EPS Estimate"], name="Expected EPS", marker_color="rgba(255,255,255,.18)")
                fig.add_bar(x=lbl, y=past["Reported EPS"], name="Reported EPS", marker_color="rgba(167,139,250,.85)")
                fig.update_layout(barmode="group")
                html_block("<div class='cat'>Quarterly results vs expectations</div>")
                st.plotly_chart(style_fig(fig, 300), width="stretch", config={"displayModeBar": False})
                tb = past[::-1].copy()
                tb.index = [d.strftime("%d %b %Y") for d in tb.index]
                st.dataframe(tb, width="stretch")
        else:
            st.caption("No earnings calendar available for this company.")
        tgt = [("Analyst view", (info.get("recommendationKey") or "—").replace("_", " ").title()),
               ("Analysts covering", str(info.get("numberOfAnalystOpinions") or "—")),
               ("Mean price target", f(info.get("targetMeanPrice"))), ("Target range",
               f"{f(info.get('targetLowPrice'))} – {f(info.get('targetHighPrice'))}")]
        html_block("<div class='cat'>Analyst expectations</div>" + stat_grid(tgt))
        officers = info.get("companyOfficers") or []
        if officers:
            html_block("<div class='cat'>Management team</div>")
            mg = pd.DataFrame([{"Name": o.get("name"), "Role": o.get("title"), "Age": o.get("age")} for o in officers])
            if mg["Age"].isna().all():
                mg = mg.drop(columns=["Age"])
            st.dataframe(mg, width="stretch", hide_index=True)
        html_block("<div class='note'>Earnings-call transcripts and management commentary aren't in free data feeds. "
                   "Read them at the source:</div>" + links_html(links_for(t, info)[:3]))

    # ---- Corporate actions
    with tabs[5]:
        ac = det.get("actions")
        cal = det.get("calendar") or {}
        nxt = []
        for kk, lbl_ in [("Ex-Dividend Date", "Next ex-dividend date"), ("Dividend Date", "Dividend payment date"),
                         ("Earnings Date", "Next results")]:
            v = cal.get(kk)
            if isinstance(v, list) and v:
                v = v[0]
            if v:
                nxt.append((lbl_, pd.to_datetime(v).strftime("%d %b %Y")))
        if nxt:
            html_block(stat_grid(nxt))
        if isinstance(ac, pd.DataFrame) and not ac.empty:
            ac = ac.copy()
            ac.index = pd.to_datetime(ac.index).tz_localize(None)
            dv = ac["Dividends"][ac["Dividends"] > 0] if "Dividends" in ac else pd.Series(dtype=float)
            if len(dv):
                y_now = pd.Timestamp.now().year
                yr = dv.groupby(dv.index.year).sum().reindex(range(y_now - 11, y_now + 1), fill_value=0)
                html_block(f"<div class='cat'>Dividends per share by year, last 12 years ({esc(cur)})</div>")
                fig = go.Figure(go.Bar(x=[str(y) for y in yr.index], y=yr.values, marker_color="rgba(217,201,163,.85)"))
                fig.update_xaxes(type="category")
                st.plotly_chart(style_fig(fig, 260), width="stretch", config={"displayModeBar": False})
            spl = ac["Stock Splits"][ac["Stock Splits"] > 0] if "Stock Splits" in ac else pd.Series(dtype=float)
            if len(spl):
                html_block("<div class='cat'>Stock splits & bonus issues</div>")
                st.dataframe(pd.DataFrame({"Date": spl.index.strftime("%d %b %Y"),
                                           "Ratio": [f"{v:g} for 1" if v >= 1 else f"1 for {1 / v:g}" for v in spl.values]}),
                             width="stretch", hide_index=True)
        bb = M.row(stm.get("cf", pd.DataFrame()), "Repurchase Of Capital Stock").dropna()[::-1]
        if len(bb) and (bb != 0).any():
            html_block(f"<div class='cat'>Share buybacks · {'₹ crore' if cur == 'INR' else '$ millions'}</div>")
            fig = go.Figure(go.Bar(x=[d.strftime("%b %Y") for d in bb.index], y=-bb * fx / (1e7 if cur == "INR" else 1e6),
                                   marker_color="rgba(167,139,250,.75)"))
            st.plotly_chart(style_fig(fig, 240), width="stretch", config={"displayModeBar": False})
        else:
            st.caption("No share buybacks in the last few years.")

    # ---- Peers
    with tabs[6]:
        if r["Sector"] in ("—", None):
            st.caption("Sector unknown for this company, so peers can't be matched.")
        else:
            peers = DF[(DF["Sector"] == r["Sector"]) & (DF["Market"] == r["Market"])]
            if t not in peers["_yf"].values:
                peers = pd.concat([pd.DataFrame([r]), peers])
            peers = peers.sort_values("Mkt cap ($bn)", ascending=False).head(10)
            pc = ["Ticker", "Name", "Quality score", "Mkt cap ($bn)", "P/E", "P/B", "ROCE %", "ROE %", "Op margin %",
                  "Rev growth 1Y %", "Profit CAGR 3Y %", "Debt/Equity", "Div yield %", "1Y %"]
            st.caption(f"{r['Sector']} companies in your universe ({r['Market']}). Add more tickers in the sidebar to widen the peer set.")
            st.dataframe(peers[pc], width="stretch", hide_index=True, column_config=COLCFG)

    # ---- Filings
    with tabs[7]:
        html_block("<div class='note'>Annual reports, exchange announcements, earnings-call transcripts and revenue "
                   "split by segment and geography live in company filings. These links open them directly for "
                   f"{esc(r['Name'])}:</div>" + links_html(links_for(t, info)))

    # ---- News
    with tabs[8]:
        html_block(news_html(D.load_news((t,), per=20), limit=20, show_ticker=False))


with tab_an:
    analysis_page()


# ======================================================================================
# 4. Compare
# ======================================================================================
CMP_ROWS = [("Price", "Price", None, "num"), ("Market cap ($bn)", "Mkt cap ($bn)", None, "num"),
            ("P/E", "P/E", "low", "x"), ("P/B", "P/B", "low", "x"), ("PEG", "PEG", "low", "x"),
            ("EV / EBITDA", "EV/EBITDA", "low", "x"), ("ROE", "ROE %", "high", "pct"), ("ROCE", "ROCE %", "high", "pct"),
            ("Operating margin", "Op margin %", "high", "pct"), ("Net margin", "Net margin %", "high", "pct"),
            ("Sales growth 1Y", "Rev growth 1Y %", "high", "pct"), ("Sales growth 3Y CAGR", "Rev CAGR 3Y %", "high", "pct"),
            ("Profit growth 1Y", "Profit growth 1Y %", "high", "pct"), ("Profit growth 3Y CAGR", "Profit CAGR 3Y %", "high", "pct"),
            ("Debt / equity", "Debt/Equity", "low", "x"), ("Interest coverage", "Interest cover", "high", "x1"),
            ("FCF yield", "FCF yield %", "high", "pct"), ("Dividend yield", "Div yield %", "high", "pct"),
            ("1-year return", "1Y %", "high", "pct"), ("RSI (14)", "RSI 14", None, "int"),
            ("Quality score", "Quality score", "high", "int")] + \
           [(kk, "Q " + kk, "high", "int") for kk in M.WEIGHTS]


def compare_page():
    opts = DF["_yf"].tolist()
    lab = {r["_yf"]: f"{r['Ticker']} — {r['Name']}" for _, r in DF.iterrows()}
    default = ss.get("cmp_pick") or DF.dropna(subset=["Quality score"]).head(3)["_yf"].tolist()
    pick = st.multiselect("Choose 2 to 4 companies", opts, default=[p for p in default if p in opts][:4], max_selections=4,
                          format_func=lambda t: lab.get(t, t), key="cmp_pick")
    if len(pick) < 2:
        st.info("Pick at least two companies to compare.")
        return
    sub = DF.set_index("_yf").loc[pick]
    head = "".join(f"<th>{esc(sub.loc[t, 'Ticker'])}</th>" for t in pick)
    body = []
    for label, col, better, kind in CMP_ROWS:
        vals = sub[col]
        best = None
        if better and vals.notna().sum() >= 2:
            cand = vals[vals > 0] if col in ("P/E", "PEG", "EV/EBITDA", "P/B") else vals
            if len(cand.dropna()):
                best = cand.idxmin() if better == "low" else cand.idxmax()
        cells = "".join(f"<td class='{'best' if t == best else ''}'>{esc(f(vals[t], kind))}</td>" for t in pick)
        body.append(f"<tr><td>{esc(label)}</td>{cells}</tr>")
    html_block(f"<div class='glass cmp-wrap'><table class='cmp'><thead><tr><th></th>{head}</tr></thead>"
               f"<tbody>{''.join(body)}</tbody></table></div>")
    st.caption("Green = best in the row (lowest for valuation and debt, highest for returns, margins and growth).")
    a, b = st.columns(2)
    with a:
        html_block("<div class='sec'>Quality profile</div>")
        cats = list(M.WEIGHTS)
        fig = go.Figure()
        palette = [VIOLET, CHAMPAGNE, UP, "#7dd3fc"]
        for i, t in enumerate(pick):
            v = [0 if isnan(sub.loc[t, "Q " + c]) else sub.loc[t, "Q " + c] for c in cats]
            fig.add_trace(go.Scatterpolar(r=v + v[:1], theta=cats + cats[:1], name=sub.loc[t, "Ticker"],
                                          line=dict(color=palette[i], width=2), fill="toself", opacity=.55))
        fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(range=[0, 100], gridcolor="rgba(255,255,255,.08)",
                                                                              tickfont=dict(size=9)),
                                     angularaxis=dict(gridcolor="rgba(255,255,255,.08)")))
        st.plotly_chart(style_fig(fig, 400), width="stretch", config={"displayModeBar": False})
    with b:
        html_block("<div class='sec'>1-year performance</div>")
        px = D.prices(tuple(pick))["close"]
        fig = go.Figure()
        for i, t in enumerate(pick):
            if t in px.columns:
                s = px[t].dropna()
                s = s[s.index > s.index[-1] - pd.Timedelta(days=365)]
                if len(s):
                    fig.add_trace(go.Scatter(x=s.index, y=s / s.iloc[0] * 100, name=sub.loc[t, "Ticker"],
                                             line=dict(color=palette[i], width=1.8)))
        fig.update_yaxes(title="Growth of 100 invested")
        st.plotly_chart(style_fig(fig, 400), width="stretch", config={"displayModeBar": False})


with tab_cmp:
    compare_page()


# ======================================================================================
# 5. News
# ======================================================================================
with tab_news:
    c1, c2 = st.columns(2)
    with c1:
        html_block("<div class='sec'>India</div><div class='sub'>Nifty, Sensex and the biggest names</div>")
        html_block(news_html(D.load_news(("^NSEI", "^BSESN", "RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS")), 15))
    with c2:
        html_block("<div class='sec'>United States</div><div class='sub'>Dow Jones, S&amp;P 500, Nasdaq and mega caps</div>")
        html_block(news_html(D.load_news(("^DJI", "^GSPC", "^IXIC", "NVDA", "AAPL", "MSFT")), 15))
    top10 = DF.dropna(subset=["Quality score"]).head(10)
    if len(top10):
        html_block("<div class='sec'>Your top-quality stocks</div>")
        html_block(news_html(D.load_news(tuple(top10["_yf"]), per=4), 24))

html_block("<div class='foot'>Data from Yahoo Finance · for research, not investment advice</div>")

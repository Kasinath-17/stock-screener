"""
Stock Screener - India (NSE) + US
Live prices, fundamentals, growth filters and news from Yahoo Finance (via yfinance).

Run:  streamlit run app.py
"""
from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

st.set_page_config(page_title="Stock Screener · India + US", page_icon="📈", layout="wide")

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
    "USD/INR": "INR=X",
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
@st.cache_data(ttl=300, show_spinner=False)
def load_prices(tickers: tuple[str, ...], period: str = "1y") -> pd.DataFrame:
    """Daily closes, one column per ticker."""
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
        out.append(dict(title=title, url=url, publisher=pub, time=when,
                        summary=c.get("summary") or ""))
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
        dma50, dma200 = s.tail(50).mean(), s.tail(200).mean()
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
            "Above 50DMA": last > dma50,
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


def sparkline(series: pd.Series, up: bool) -> go.Figure:
    fig = go.Figure(go.Scatter(y=series.values, mode="lines",
                               line=dict(width=2, color="#16a34a" if up else "#dc2626"),
                               fill="tozeroy", fillcolor="rgba(22,163,74,.08)" if up else "rgba(220,38,38,.08)"))
    lo, hi = series.min(), series.max()
    fig.update_layout(height=60, margin=dict(l=0, r=0, t=0, b=0), xaxis_visible=False,
                      yaxis=dict(visible=False, range=[lo - (hi - lo) * .1, hi + (hi - lo) * .1]),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
    return fig


def ago(ts) -> str:
    if ts is None or pd.isna(ts):
        return ""
    mins = (pd.Timestamp.now(tz="UTC") - ts).total_seconds() / 60
    if mins < 60:
        return f"{int(mins)}m ago"
    if mins < 1440:
        return f"{int(mins // 60)}h ago"
    return f"{int(mins // 1440)}d ago"


def show_news(items: list[dict], limit: int = 20, show_ticker=True):
    if not items:
        st.info("No news returned right now. Yahoo sometimes rate-limits - try refresh in a minute.")
        return
    for n in items[:limit]:
        tag = f"`{n['ticker'].replace('.NS', '')}` · " if show_ticker and n.get("ticker") else ""
        meta = " · ".join(x for x in [n["publisher"], ago(n["time"])] if x)
        link = f"[{n['title']}]({n['url']})" if n["url"] else n["title"]
        st.markdown(f"{tag}**{link}**  \n<span style='opacity:.65;font-size:.85em'>{meta}</span>",
                    unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Sidebar - filters
# --------------------------------------------------------------------------------------
st.sidebar.title("📈 Screener filters")
chosen = st.sidebar.multiselect("Stock universe", list(UNIVERSES), default=list(UNIVERSES))
extra = st.sidebar.text_input("Add tickers (comma separated)", placeholder="e.g. ZOMATO.NS, IREDA.NS, ARM")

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

if st.sidebar.button("🔄 Refresh data", width="stretch"):
    st.cache_data.clear()
st.sidebar.caption("Data: Yahoo Finance via yfinance. Prices refresh every 5 min, fundamentals hourly. "
                   "Indian quotes can be delayed ~15 min. Not investment advice.")

tickers = [t for u in chosen for t in UNIVERSES[u]]
tickers += [t.strip().upper() for t in extra.split(",") if t.strip()]
tickers = list(dict.fromkeys(tickers))

# --------------------------------------------------------------------------------------
# Header - indices
# --------------------------------------------------------------------------------------
st.title("India + US Stock Screener")
idx = load_prices(tuple(INDICES.values()), period="1mo")
cols = st.columns(4)
for k, (name, sym) in enumerate(INDICES.items()):
    with cols[k % 4]:
        if sym in idx.columns and idx[sym].dropna().size > 1:
            s = idx[sym].dropna()
            ch = pct(s.iloc[-1], s.iloc[-2])
            st.metric(name, f"{s.iloc[-1]:,.2f}", f"{ch:+.2f}%",
                      delta_color="inverse" if sym == "^INDIAVIX" else "normal")
            st.plotly_chart(sparkline(s, s.iloc[-1] >= s.iloc[0]), width="stretch",
                            config={"displayModeBar": False}, key=f"spark_{sym}")
        else:
            st.metric(name, "—")

tab_screen, tab_stock, tab_news = st.tabs(["🔍 Screener", "📊 Stock detail", "📰 Market news"])

# --------------------------------------------------------------------------------------
# Screener
# --------------------------------------------------------------------------------------
with tab_screen:
    if not tickers:
        st.warning("Pick at least one universe in the sidebar.")
        st.stop()
    with st.spinner(f"Loading {len(tickers)} stocks… (first load takes ~30-60 s, then it's cached)"):
        df = build_table(tickers)
    if df.empty:
        st.error("Couldn't load data from Yahoo Finance. Check your internet connection and hit Refresh.")
        st.stop()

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
    res = df[m]

    a, b, c, d = st.columns(4)
    a.metric("Stocks matching", f"{len(res)} / {len(df)}")
    a2 = res["1Y %"].median() if len(res) else np.nan
    b.metric("Median 1Y return", f"{a2:.0f}%" if not np.isnan(a2) else "—")
    c.metric("Median revenue growth", f"{res['Rev growth %'].median():.0f}%" if res["Rev growth %"].notna().any() else "—")
    top = res.iloc[0] if len(res) else None
    d.metric("Top growth score", f"{top['Ticker']}" if top is not None else "—",
             f"{top['Growth score']:.0f}/100" if top is not None else None, delta_color="off")

    show = res.drop(columns=["_yf", "Above 50DMA"])
    st.dataframe(
        show, width="stretch", hide_index=True, height=560,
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
    st.download_button("⬇️ Download results (CSV)", show.to_csv(index=False).encode(), "screener_results.csv",
                       "text/csv")
    st.caption("Growth score = percentile blend of revenue growth (30%), earnings growth (30%), 1Y return (20%) "
               "and 6M return (20%) within the loaded universe. Click a column header to sort.")

    if len(res):
        st.subheader("Growth vs momentum")
        plot = res.dropna(subset=["Rev growth %"])
        if len(plot):
            fig = go.Figure()
            for mk, col in [("India", "#f97316"), ("US", "#2563eb")]:
                q = plot[plot["Market"] == mk]
                fig.add_trace(go.Scatter(x=q["Rev growth %"], y=q["1Y %"], mode="markers+text", name=mk,
                                         text=q["Ticker"], textposition="top center", textfont_size=10,
                                         marker=dict(size=10 + q["Growth score"] / 8, color=col, opacity=.75)))
            fig.update_layout(height=460, xaxis_title="Revenue growth YoY %", yaxis_title="1-year return %",
                              margin=dict(l=10, r=10, t=10, b=10), legend_orientation="h")
            st.plotly_chart(fig, width="stretch")

# --------------------------------------------------------------------------------------
# Stock detail
# --------------------------------------------------------------------------------------
with tab_stock:
    opts = res["_yf"].tolist() if len(res) else df["_yf"].tolist()
    label = {r["_yf"]: f"{r['Ticker']} — {r['Name']}" for _, r in df.iterrows()}
    pick = st.selectbox("Choose a stock (from your filtered list)", opts, format_func=lambda t: label.get(t, t))
    if pick:
        period = st.radio("Range", ["1mo", "6mo", "1y", "2y", "5y"], index=2, horizontal=True)
        h = yf.Ticker(pick).history(period=period, auto_adjust=True)
        row = df[df["_yf"] == pick].iloc[0]
        left, right = st.columns([2.2, 1])
        with left:
            if not h.empty:
                fig = go.Figure(go.Candlestick(x=h.index, open=h["Open"], high=h["High"], low=h["Low"],
                                               close=h["Close"], name="Price"))
                for w, colr in [(50, "#f59e0b"), (200, "#8b5cf6")]:
                    if len(h) > w:
                        fig.add_trace(go.Scatter(x=h.index, y=h["Close"].rolling(w).mean(), name=f"{w} DMA",
                                                 line=dict(width=1.5, color=colr)))
                fig.update_layout(height=480, xaxis_rangeslider_visible=False, margin=dict(l=10, r=10, t=10, b=10),
                                  legend_orientation="h")
                st.plotly_chart(fig, width="stretch")
        with right:
            st.markdown(f"### {row['Name']}")
            st.caption(f"{row['Sector']} · {row['Market']}")
            st.metric("Price", f"{row['Price']:,.2f} {row['Cur']}", f"{row['1D %']:+.2f}% today")
            fmt = lambda v, s="%": "—" if pd.isna(v) else f"{v:,.1f}{s}"
            st.table(pd.DataFrame({
                "Metric": ["Growth score", "Revenue growth", "Earnings growth", "1Y return", "6M return",
                           "P/E", "ROE", "Net margin", "From 52W high"],
                "Value": [f"{row['Growth score']:.0f}/100", fmt(row["Rev growth %"]), fmt(row["EPS growth %"]),
                          fmt(row["1Y %"]), fmt(row["6M %"]), fmt(row["P/E"], ""), fmt(row["ROE %"]),
                          fmt(row["Net margin %"]), fmt(row["From 52W high %"])],
            }).set_index("Metric"))
        st.subheader(f"Latest news · {row['Ticker']}")
        show_news(load_news((pick,), per=15), limit=15, show_ticker=False)

# --------------------------------------------------------------------------------------
# Market news
# --------------------------------------------------------------------------------------
with tab_news:
    c1, c2 = st.columns(2)
    with c1:
        st.subheader("🇮🇳 India — Nifty, Sensex & top stocks")
        show_news(load_news(("^NSEI", "^BSESN", "RELIANCE.NS", "HDFCBANK.NS", "INFY.NS", "TCS.NS")), 20)
    with c2:
        st.subheader("🇺🇸 US — Dow, S&P 500, Nasdaq")
        show_news(load_news(("^DJI", "^GSPC", "^IXIC", "NVDA", "AAPL", "MSFT")), 20)
    if len(res):
        st.subheader("News on your top-10 screened stocks")
        show_news(load_news(tuple(res["_yf"].head(10)), per=4), 30)

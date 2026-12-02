"""Data loading (Yahoo Finance via yfinance) - everything cached so the app stays fast."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf

INDEX_EVERY, STOCK_EVERY = 15, 60  # live refresh, seconds

# ------------------------------------------------------------------ universes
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
    "Nifty 50": "^NSEI", "Sensex": "^BSESN", "Nifty Bank": "^NSEBANK", "India VIX": "^INDIAVIX",
    "Dow Jones": "^DJI", "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "USD / INR": "INR=X",
}

SECTORS = {
    "India": {"IT": "^CNXIT", "Banking": "^NSEBANK", "PSU banks": "^CNXPSUBANK", "Pharma": "^CNXPHARMA",
              "Auto": "^CNXAUTO", "FMCG": "^CNXFMCG", "Energy": "^CNXENERGY", "Metals": "^CNXMETAL",
              "Realty": "^CNXREALTY", "Infra": "^CNXINFRA", "PSU companies": "^CNXPSE",
              "Consumption": "^CNXCONSUM", "MNCs": "^CNXMNC"},
    "US": {"Technology": "XLK", "Financials": "XLF", "Health care": "XLV", "Energy": "XLE",
           "Consumer discretionary": "XLY", "Consumer staples": "XLP", "Industrials": "XLI",
           "Materials": "XLB", "Utilities": "XLU", "Real estate": "XLRE", "Communication": "XLC"},
}


def is_india(t: str) -> bool:
    return t.endswith((".NS", ".BO"))


# ------------------------------------------------------------------ prices
def _download(tickers, period, actions=False) -> pd.DataFrame:
    try:
        return yf.download(list(tickers), period=period, interval="1d", auto_adjust=True, actions=actions,
                           progress=False, group_by="column", threads=True)
    except Exception:
        return pd.DataFrame()


def _field(raw: pd.DataFrame, field: str, tickers) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame()
    if isinstance(raw.columns, pd.MultiIndex):
        if field not in raw.columns.get_level_values(0):
            return pd.DataFrame()
        out = raw[field]
    else:
        if field not in raw.columns:
            return pd.DataFrame()
        out = raw[[field]]
        out.columns = list(tickers)[:1]
    out = out.copy()
    out.index = pd.to_datetime(out.index).tz_localize(None).normalize()
    return out


@st.cache_data(ttl=6 * 3600, show_spinner=False)
def load_history(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """5 years of daily closes, volumes and dividends."""
    raw = _download(tickers, "5y", actions=True)
    return {"close": _field(raw, "Close", tickers).dropna(how="all"),
            "volume": _field(raw, "Volume", tickers),
            "div": _field(raw, "Dividends", tickers),
            "split": _field(raw, "Stock Splits", tickers)}


@st.cache_data(ttl=STOCK_EVERY - 5, show_spinner=False)
def load_live(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    raw = _download(tickers, "5d")
    return {"close": _field(raw, "Close", tickers), "volume": _field(raw, "Volume", tickers)}


def prices(tickers: tuple[str, ...]) -> dict[str, pd.DataFrame]:
    """History with the live (last few days) bars laid on top."""
    h, lv = load_history(tickers), load_live(tickers)
    out = {}
    for k in ("close", "volume"):
        a, b = h.get(k, pd.DataFrame()), lv.get(k, pd.DataFrame())
        out[k] = b.combine_first(a).sort_index() if not b.empty else a
    out["div"] = h.get("div", pd.DataFrame())
    out["split"] = h.get("split", pd.DataFrame())
    return out


@st.cache_data(ttl=INDEX_EVERY - 3, show_spinner=False)
def load_index_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    return _field(_download(tickers, "1mo"), "Close", tickers).dropna(how="all")


@st.cache_data(ttl=STOCK_EVERY - 5, show_spinner=False)
def load_sector_prices(tickers: tuple[str, ...]) -> pd.DataFrame:
    return _field(_download(tickers, "1y"), "Close", tickers).dropna(how="all")


@st.cache_data(ttl=STOCK_EVERY - 5, show_spinner=False)
def load_chart(t: str, period: str) -> pd.DataFrame:
    try:
        h = yf.Ticker(t).history(period=period, auto_adjust=True)
        h.index = pd.to_datetime(h.index).tz_localize(None)
        return h
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=1800, show_spinner=False)
def usd_inr() -> float:
    s = _field(_download(("INR=X",), "5d"), "Close", ("INR=X",))
    try:
        return float(s.iloc[:, 0].dropna().iloc[-1])
    except Exception:
        return 88.0


@st.cache_data(ttl=3600, show_spinner=False)
def fx_rate(frm: str, to: str) -> float:
    """How many `to` per 1 `frm` (via USD crosses from Yahoo)."""
    if not frm or not to or frm == to:
        return 1.0

    def usd_to(c):
        if c == "USD":
            return 1.0
        s = _field(_download((f"{c}=X",), "5d"), "Close", (f"{c}=X",))
        try:
            return float(s.iloc[:, 0].dropna().iloc[-1])
        except Exception:
            return float("nan")
    return usd_to(to) / usd_to(frm)


# ------------------------------------------------------------------ fundamentals
def _info(t: str) -> dict:
    for _ in range(2):
        try:
            i = yf.Ticker(t).info or {}
            if len(i) > 5:
                return i
        except Exception:
            pass
    return {}


_INFO: dict[str, tuple[float, dict]] = {}   # process-wide: good answers kept 6 h, failures retried after 5 min


def load_info(tickers: tuple[str, ...]) -> dict[str, dict]:
    import time as _t
    now = _t.time()
    todo = [t for t in tickers if t not in _INFO or now - _INFO[t][0] > (6 * 3600 if _INFO[t][1] else 300)]
    if todo:
        with ThreadPoolExecutor(max_workers=6) as ex:
            for t, i in zip(todo, ex.map(_info, todo)):
                if i or t not in _INFO or not _INFO[t][1]:
                    _INFO[t] = (now, i)
    return {t: _INFO.get(t, (0, {}))[1] for t in tickers}


def _sorted(df) -> pd.DataFrame:
    if df is None or not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    df = df.copy()
    df.columns = pd.to_datetime(df.columns)
    return df.reindex(sorted(df.columns, reverse=True), axis=1)


def _statements(t: str, quarterly=False) -> dict[str, pd.DataFrame]:
    T = yf.Ticker(t)
    out = {}
    for k, attr in (("inc", "income_stmt"), ("bs", "balance_sheet"), ("cf", "cashflow")):
        try:
            out[k] = _sorted(getattr(T, ("quarterly_" if quarterly else "") + attr))
        except Exception:
            out[k] = pd.DataFrame()
    return out


@st.cache_data(ttl=12 * 3600, show_spinner=False)
def load_statements(tickers: tuple[str, ...]) -> dict[str, dict]:
    with ThreadPoolExecutor(max_workers=8) as ex:
        return dict(zip(tickers, ex.map(_statements, tickers)))


@st.cache_data(ttl=3600, show_spinner=False)
def load_detail(t: str) -> dict:
    """Everything extra the stock-analysis page needs (each piece optional)."""
    T = yf.Ticker(t)

    def safe(fn):
        try:
            v = fn()
            return v if v is not None else pd.DataFrame()
        except Exception:
            return pd.DataFrame()

    d = {"q": _statements(t, quarterly=True)}
    d["major"] = safe(lambda: T.major_holders)
    d["inst"] = safe(lambda: T.institutional_holders)
    d["mf"] = safe(lambda: T.mutualfund_holders)
    d["insider_tx"] = safe(lambda: T.insider_transactions)
    d["earn"] = safe(lambda: T.earnings_dates)
    d["actions"] = safe(lambda: T.actions)
    d["reco"] = safe(lambda: T.recommendations)
    try:
        d["calendar"] = T.calendar or {}
    except Exception:
        d["calendar"] = {}
    return d


# ------------------------------------------------------------------ news
def _parse_news(items) -> list[dict]:
    out = []
    for n in items or []:
        c = n.get("content", n)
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

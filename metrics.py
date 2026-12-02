"""Every ratio is computed here from statements + prices (currency-safe), plus the Pulse Quality Score."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

from data import fx_rate, is_india

NAN = float("nan")


# ------------------------------------------------------------------ small helpers
def num(x) -> float:
    try:
        x = float(x)
        return x if math.isfinite(x) else NAN
    except Exception:
        return NAN


def row(df: pd.DataFrame, *names) -> pd.Series:
    """First matching statement line, newest first."""
    if df is None or df.empty:
        return pd.Series(dtype=float)
    for n in names:
        if n in df.index:
            return pd.to_numeric(df.loc[n], errors="coerce")
    return pd.Series(dtype=float)


def first(s: pd.Series, k=0) -> float:
    s = s.dropna() if isinstance(s, pd.Series) else pd.Series(dtype=float)
    return num(s.iloc[k]) if len(s) > k else NAN


def growth(new, old) -> float:
    new, old = num(new), num(old)
    if math.isnan(new) or math.isnan(old) or old == 0:
        return NAN
    return (new - old) / abs(old) * 100


def cagr_series(s: pd.Series, max_years=3) -> float:
    """CAGR between the newest value and the oldest value within max_years (needs >=2y, both positive)."""
    s = s.dropna() if isinstance(s, pd.Series) else pd.Series(dtype=float)
    if len(s) < 3:
        return NAN
    d0, v0 = s.index[0], s.iloc[0]
    best = None
    for d, v in s.iloc[1:].items():
        yrs = (d0 - d).days / 365.25
        if yrs <= max_years + .3:
            best = (yrs, v)
    if not best or best[0] < 1.8 or v0 <= 0 or best[1] <= 0:
        return NAN
    return ((v0 / best[1]) ** (1 / best[0]) - 1) * 100


def lin(x, bad, good) -> float:
    x = num(x)
    if math.isnan(x):
        return NAN
    t = (x - bad) / (good - bad)
    return float(np.clip(t, 0, 1) * 100)


def mean_ok(vals, need=1) -> float:
    v = [x for x in vals if not math.isnan(x)]
    return float(np.mean(v)) if len(v) >= need else NAN


# ------------------------------------------------------------------ technicals
def rsi(s: pd.Series, n=14) -> float:
    s = s.dropna()
    if len(s) < n + 5:
        return NAN
    d = s.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up.iloc[-1] / dn.iloc[-1] if dn.iloc[-1] else np.inf
    return float(100 - 100 / (1 + rs))


def macd_state(s: pd.Series) -> str:
    s = s.dropna()
    if len(s) < 40:
        return "—"
    m = s.ewm(span=12, adjust=False).mean() - s.ewm(span=26, adjust=False).mean()
    sig = m.ewm(span=9, adjust=False).mean()
    return "Bullish" if m.iloc[-1] > sig.iloc[-1] else "Bearish"


def ret(s: pd.Series, days: int) -> float:
    s = s.dropna()
    if len(s) < 2:
        return NAN
    ref_date = s.index[-1] - pd.Timedelta(days=days)
    past = s[s.index <= ref_date]
    if past.empty:
        return NAN
    return (s.iloc[-1] / past.iloc[-1] - 1) * 100


def cagr_price(s: pd.Series, years: int) -> float:
    r = ret(s, int(years * 365.25))
    return NAN if math.isnan(r) else ((1 + r / 100) ** (1 / years) - 1) * 100


# ------------------------------------------------------------------ fundamentals
def fx_factor(t: str, info: dict, revenue: float, mcap_listing: float, usdinr: float) -> float:
    """Multiply statement values by this to get the listing currency (NaN = unknown, don't guess)."""
    cur, fcur = info.get("currency"), info.get("financialCurrency")
    if cur and fcur and cur != fcur:
        return usdinr if (fcur, cur) == ("USD", "INR") else fx_rate(fcur, cur)
    if cur and fcur:
        return 1.0
    ps = mcap_listing / revenue if (not math.isnan(revenue) and revenue > 0 and not math.isnan(mcap_listing)) else NAN
    if is_india(t) and ps > 150:   # Indian company reporting in USD (e.g. Infosys)
        return usdinr
    if not is_india(t) and ps > 200:  # foreign filer in an unknown currency - refuse to guess
        return NAN
    return 1.0


def fundamentals(t: str, st: dict, info: dict, price: float, usdinr: float) -> dict:
    inc, bs, cf = st.get("inc", pd.DataFrame()), st.get("bs", pd.DataFrame()), st.get("cf", pd.DataFrame())
    rev_s = row(inc, "Total Revenue", "Operating Revenue")
    ni_s = row(inc, "Net Income Common Stockholders", "Net Income", "Net Income From Continuing Operation Net Minority Interest")
    ebit_s = row(inc, "EBIT", "Operating Income")
    eps_s = row(inc, "Diluted EPS", "Basic EPS")
    shares_s = row(bs, "Ordinary Shares Number", "Share Issued")
    ocf_s = row(cf, "Operating Cash Flow")
    fcf_s = row(cf, "Free Cash Flow")

    shares = first(shares_s) if not math.isnan(first(shares_s)) else num(info.get("sharesOutstanding"))
    mcap = num(info.get("marketCap"))
    if math.isnan(mcap) or mcap <= 0:
        mcap = price * shares if not math.isnan(shares) else NAN
    rev, ni, ebit = first(rev_s), first(ni_s), first(ebit_s)
    fx = fx_factor(t, info, rev, mcap, usdinr)
    eff_shares = mcap / price if price and not math.isnan(mcap) else shares   # listing-share equivalents (handles ADRs)

    if eps_s.dropna().empty and not shares_s.dropna().empty:
        eps_s = (ni_s / shares_s).dropna()
    eps = first(eps_s)

    equity = first(row(bs, "Stockholders Equity", "Common Stock Equity"))
    assets = first(row(bs, "Total Assets"))
    cl = first(row(bs, "Current Liabilities"))
    ca = first(row(bs, "Current Assets"))
    debt = first(row(bs, "Total Debt"))
    debt = 0.0 if math.isnan(debt) and not math.isnan(equity) else debt
    cash = first(row(bs, "Cash Cash Equivalents And Short Term Investments", "Cash And Cash Equivalents"))
    ebitda = first(row(inc, "EBITDA", "Normalized EBITDA"))
    interest = abs(first(row(inc, "Interest Expense", "Interest Expense Non Operating")))
    ocf, fcf = first(ocf_s), first(fcf_s)
    divpaid_s = -row(cf, "Cash Dividends Paid", "Common Stock Dividend Paid")

    L = lambda v: v * fx  # statement -> listing currency
    ev = mcap + L(debt) - (L(cash) if not math.isnan(cash) else 0)

    def ratio(a, b):
        a, b = num(a), num(b)
        return a / b if not (math.isnan(a) or math.isnan(b) or b == 0) else NAN

    pe = ratio(mcap, L(ni)) if num(ni) > 0 else NAN
    eps_cagr = cagr_series(eps_s)
    out = {
        "Mkt cap": mcap,
        "P/E": pe,
        "P/B": ratio(mcap, L(equity)) if num(equity) > 0 else NAN,
        "P/S": ratio(mcap, L(rev)),
        "EV/EBITDA": ratio(ev, L(ebitda)) if num(ebitda) > 0 else NAN,
        "PEG": pe / eps_cagr if (not math.isnan(pe) and num(eps_cagr) > 0) else NAN,
        "ROE %": ratio(ni, equity) * 100 if num(equity) > 0 else NAN,
        "ROCE %": ratio(ebit, assets - cl) * 100 if num(assets - cl) > 0 else NAN,
        "ROA %": ratio(ni, assets) * 100,
        "Op margin %": ratio(ebit, rev) * 100,
        "Net margin %": ratio(ni, rev) * 100,
        "Rev growth 1Y %": growth(first(rev_s), first(rev_s, 1)),
        "Rev CAGR 3Y %": cagr_series(rev_s),
        "Profit growth 1Y %": growth(first(ni_s), first(ni_s, 1)),
        "Profit CAGR 3Y %": cagr_series(ni_s),
        "EPS growth 1Y %": growth(first(eps_s), first(eps_s, 1)),
        "EPS CAGR 3Y %": eps_cagr,
        "Debt/Equity": ratio(debt, equity) if num(equity) > 0 else NAN,
        "Interest cover": ratio(ebit, interest) if num(interest) > 0 else NAN,
        "Current ratio": ratio(ca, cl),
        "FCF": L(fcf), "OCF": L(ocf),
        "FCF yield %": ratio(L(fcf), mcap) * 100,
        "FCF margin %": ratio(fcf, rev) * 100,
        "OCF growth 1Y %": growth(first(ocf_s), first(ocf_s, 1)),
        "Cash conversion": ratio(ocf, ni) if num(ni) > 0 else NAN,
        "Share count chg 3Y %": growth(first(shares_s), first(shares_s, 3) if len(shares_s.dropna()) > 3 else first(shares_s, len(shares_s.dropna()) - 1)),
        "Insider/promoter %": num(info.get("heldPercentInsiders")) * 100,
        "Institutions %": num(info.get("heldPercentInstitutions")) * 100,
        "Payout %": (num(info.get("payoutRatio")) * 100) if not math.isnan(num(info.get("payoutRatio")))
                    else (ratio(first(divpaid_s), ni) * 100 if num(ni) > 0 else NAN),
        "Div CAGR 3Y %": cagr_series(divpaid_s),
        "Gov risk": num(info.get("overallRisk")),
        "EPS": ratio(L(ni), eff_shares), "Book/share": ratio(L(equity), eff_shares), "Revenue": L(rev), "Net profit": L(ni),
        "_fx": fx, "_eff_shares": eff_shares,
    }
    return out


# ------------------------------------------------------------------ quality score
WEIGHTS = {"Financial strength": .20, "Profitability": .20, "Growth potential": .20,
           "Valuation": .15, "Cash flow quality": .15, "Governance": .10}


def quality(m: dict, sector: str = "") -> dict:
    fin_sector = sector == "Financial Services"
    pe = m.get("P/E", NAN)
    s = {
        "Financial strength": NAN if fin_sector else mean_ok([
            lin(m.get("Debt/Equity"), 2.0, 0.0), lin(m.get("Current ratio"), 0.8, 2.0),
            lin(m.get("Interest cover"), 1.5, 12)], 1),
        "Profitability": mean_ok([lin(m.get("ROE %"), 0, 25), lin(m.get("ROCE %"), 0, 25),
                                  lin(m.get("Op margin %"), 0, 30), lin(m.get("Net margin %"), 0, 20)], 2),
        "Growth potential": mean_ok([lin(m.get("Rev growth 1Y %"), -10, 25), lin(m.get("Rev CAGR 3Y %"), -5, 20),
                                     lin(m.get("Profit CAGR 3Y %"), -10, 25), lin(m.get("EPS growth 1Y %"), -20, 30)], 2),
        "Valuation": mean_ok([5.0 if (math.isnan(pe) and not math.isnan(num(m.get("Net profit"))) and m.get("Net profit") < 0) else lin(pe, 60, 10),
                              lin(m.get("PEG"), 3, 0.8), lin(m.get("EV/EBITDA"), 40, 8),
                              lin(m.get("P/B"), 12, 1.5), lin(m.get("FCF yield %"), 0, 6)], 2),
        "Cash flow quality": mean_ok([lin(m.get("Cash conversion"), 0.3, 1.1), lin(m.get("FCF margin %"), -5, 15),
                                      lin(m.get("OCF growth 1Y %"), -20, 20)], 2),
        "Governance": NAN if math.isnan(num(m.get("Gov risk"))) else (10 - m["Gov risk"]) / 9 * 100,
    }
    ok = {k: v for k, v in s.items() if not math.isnan(v)}
    if len(ok) >= 3:
        w = sum(WEIGHTS[k] for k in ok)
        s["Quality score"] = sum(v * WEIGHTS[k] for k, v in ok.items()) / w
    else:
        s["Quality score"] = NAN
    return s


SCORE_HELP = {
    "Financial strength": "Low debt, enough short-term assets to pay bills, profits that cover interest. Not scored for banks/NBFCs.",
    "Profitability": "Return on equity and on capital employed, operating and net margins.",
    "Growth potential": "Revenue and profit growth: last year and 3-year compound rate.",
    "Valuation": "Cheaper scores higher: P/E, PEG, EV/EBITDA, P/B and free-cash-flow yield.",
    "Cash flow quality": "How much of reported profit turns into real cash; free-cash-flow margin.",
    "Governance": "ISS governance risk (board, audit, pay, shareholder rights). Published for US stocks only.",
}


# ------------------------------------------------------------------ one big table
def build_table(tickers, px: dict, stm: dict, info: dict, usdinr: float) -> pd.DataFrame:
    close, vol, div = px.get("close", pd.DataFrame()), px.get("volume", pd.DataFrame()), px.get("div", pd.DataFrame())
    rows = []
    for t in tickers:
        if t not in close.columns:
            continue
        s = close[t].dropna()
        if len(s) < 30:
            continue
        i = info.get(t, {}) or {}
        last = float(s.iloc[-1])
        y1 = s[s.index > s.index[-1] - pd.Timedelta(days=365)]
        m = fundamentals(t, stm.get(t, {}) or {}, i, last, usdinr)
        sector = i.get("sector") or "—"
        q = quality(m, sector)
        v = vol[t].dropna() if t in vol.columns else pd.Series(dtype=float)
        dv = div[t].fillna(0) if t in div.columns else pd.Series(dtype=float)
        end = s.index[-1]
        ttm = dv[dv.index > end - pd.Timedelta(days=365)].sum() if len(dv) else 0.0
        mc_usd = m["Mkt cap"] / (usdinr if is_india(t) else 1) / 1e9 if not math.isnan(m["Mkt cap"]) else NAN
        rows.append({
            "Ticker": t.replace(".NS", "").replace(".BO", ""), "_yf": t,
            "Name": i.get("shortName") or i.get("longName") or t,
            "Market": "India" if is_india(t) else "US",
            "Sector": sector, "Industry": i.get("industry") or "—",
            "Price": last, "Cur": "INR" if is_india(t) else (i.get("currency") or "USD"),
            "Mkt cap ($bn)": mc_usd,
            "1D %": ret(s, 1) if len(s) > 1 and (s.index[-1] - s.index[-2]).days <= 5 else NAN,
            "1M %": ret(s, 30), "6M %": ret(s, 182), "1Y %": ret(s, 365),
            "3Y CAGR %": cagr_price(s, 3), "5Y CAGR %": cagr_price(s, 5),
            **{k: m[k] for k in ["P/E", "P/B", "PEG", "EV/EBITDA", "P/S", "ROE %", "ROCE %", "ROA %", "Op margin %",
                                 "Net margin %", "Rev growth 1Y %", "Rev CAGR 3Y %", "Profit growth 1Y %",
                                 "Profit CAGR 3Y %", "EPS growth 1Y %", "EPS CAGR 3Y %", "Debt/Equity",
                                 "Interest cover", "Current ratio", "FCF yield %", "OCF growth 1Y %",
                                 "Cash conversion", "Insider/promoter %", "Institutions %", "Payout %",
                                 "Share count chg 3Y %"]},
            "FCF ($bn)": m["FCF"] / (usdinr if is_india(t) else 1) / 1e9,
            "Avg volume (m)": v.tail(50).mean() / 1e6 if len(v) else NAN,
            "Volume vs avg": (v.iloc[-1] / v.tail(50).mean()) if len(v) > 10 and v.tail(50).mean() else NAN,
            "Div yield %": ttm / last * 100 if last else NAN,
            "Div CAGR 3Y %": m["Div CAGR 3Y %"],
            "RSI 14": rsi(s), "MACD": macd_state(s),
            "Above 50DMA": bool(last > s.tail(50).mean()), "Above 200DMA": bool(last > s.tail(200).mean()),
            "From 52W high %": (last / y1.max() - 1) * 100, "From 52W low %": (last / y1.min() - 1) * 100,
            **{("Q " + k if k != "Quality score" else k): v for k, v in q.items()},
        })
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    parts = {"Rev growth 1Y %": .3, "Profit growth 1Y %": .3, "1Y %": .2, "6M %": .2}
    df["Growth score"] = (sum(df[c].rank(pct=True).fillna(.5) * w for c, w in parts.items()) * 100).round(0)
    df["Quality score"] = df["Quality score"].round(0)
    return df.sort_values(["Quality score", "Growth score"], ascending=False, na_position="last").reset_index(drop=True)

"""
Options Stock Screener — Streamlit + Polygon.io
================================================
Deploy free at streamlit.io/cloud or run locally:

    pip install streamlit requests pandas numpy plotly
    streamlit run streamlit_screener.py
"""

import math
import time
import requests
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from datetime import datetime, timedelta

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Options Screener",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700&display=swap');

html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
code, .mono { font-family: 'DM Mono', monospace !important; }

.stApp { background: #0a0b0e; color: #e8eaf0; }

/* Sidebar */
[data-testid="stSidebar"] { background: #111318 !important; border-right: 1px solid rgba(255,255,255,0.07); }
[data-testid="stSidebar"] * { color: #e8eaf0 !important; }
[data-testid="stSidebar"] input { background: #181b22 !important; border: 1px solid rgba(255,255,255,0.1) !important; }

/* Metric cards */
[data-testid="metric-container"] {
    background: #111318;
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 10px;
    padding: 16px !important;
}
[data-testid="metric-container"] label { color: #8a8fa8 !important; font-size: 11px !important; letter-spacing: .1em; text-transform: uppercase; }
[data-testid="metric-container"] [data-testid="stMetricValue"] { color: #e8eaf0 !important; font-family: 'DM Mono', monospace !important; font-size: 24px !important; }

/* Dataframe */
[data-testid="stDataFrame"] { border: 1px solid rgba(255,255,255,0.07) !important; border-radius: 10px !important; }
.stDataFrame thead th { background: #111318 !important; color: #8a8fa8 !important; font-size: 11px !important; letter-spacing: .07em; text-transform: uppercase; }

/* Buttons */
.stButton > button {
    background: #1D9E75 !important;
    color: #000 !important;
    border: none !important;
    font-family: 'Syne', sans-serif !important;
    font-weight: 600 !important;
    font-size: 14px !important;
    padding: 10px 28px !important;
    border-radius: 8px !important;
    width: 100%;
}
.stButton > button:hover { background: #0F6E56 !important; color: #fff !important; }

/* Progress */
.stProgress > div > div { background: #1D9E75 !important; }

/* Select / number inputs */
.stSelectbox > div, .stNumberInput > div { background: #111318 !important; }
</style>
""", unsafe_allow_html=True)


# ── Indicators ────────────────────────────────────────────────────────────────

def calc_rsi(closes: list, period: int) -> float:
    if len(closes) < period + 1:
        return float("nan")
    ag, al = 0.0, 0.0
    for i in range(1, period + 1):
        d = closes[i] - closes[i - 1]
        if d >= 0:
            ag += d
        else:
            al -= d
    ag /= period
    al /= period
    for i in range(period + 1, len(closes)):
        d = closes[i] - closes[i - 1]
        g = d if d >= 0 else 0
        l = -d if d < 0 else 0
        ag = (ag * (period - 1) + g) / period
        al = (al * (period - 1) + l) / period
    if al == 0:
        return 100.0
    return round(100 - 100 / (1 + ag / al), 2)


def calc_hv(closes: list, period: int) -> float:
    if len(closes) < period + 1:
        return float("nan")
    recent = closes[-(period + 1):]
    log_rets = [math.log(recent[i] / recent[i - 1]) for i in range(1, len(recent))]
    mean = sum(log_rets) / len(log_rets)
    var = sum((r - mean) ** 2 for r in log_rets) / (len(log_rets) - 1)
    return round(math.sqrt(var) * math.sqrt(252) * 100, 2)


def calc_adm(bars: list, period: int) -> float:
    recent = bars[-period:]
    if len(recent) < period:
        return float("nan")
    ranges = [(b["h"] - b["l"]) / b["o"] * 100 for b in recent]
    return round(sum(ranges) / len(ranges), 2)


def calc_cc(closes: list, period: int) -> float:
    if len(closes) < period + 1:
        return float("nan")
    recent = closes[-(period + 1):]
    moves = [abs((recent[i] - recent[i - 1]) / recent[i - 1] * 100) for i in range(1, len(recent))]
    return round(sum(moves) / len(moves), 2)


def composite_score(hv, adm, rsi):
    rsi_score = abs(rsi - 50)
    return hv * 0.40 + adm * 40 + rsi_score * 0.20


def normalise_scores(df: pd.DataFrame) -> pd.DataFrame:
    lo, hi = df["raw_score"].min(), df["raw_score"].max()
    if hi > lo:
        df["score"] = ((df["raw_score"] - lo) / (hi - lo) * 100).round(1)
    else:
        df["score"] = 50.0
    return df


# ── Polygon fetch ─────────────────────────────────────────────────────────────

def fetch_bars(ticker: str, api_key: str, from_date: str, to_date: str):
    url = (
        f"https://api.polygon.io/v2/aggs/ticker/{ticker}/range/1/day"
        f"/{from_date}/{to_date}?adjusted=true&sort=asc&limit=50000"
    )
    try:
        r = requests.get(url, headers={"Authorization": f"Bearer {api_key}"}, timeout=10)
        r.raise_for_status()
        data = r.json()
        results = data.get("results", [])
        if not results:
            return None
        return [{"o": b["o"], "h": b["h"], "l": b["l"], "c": b["c"]} for b in results]
    except Exception as e:
        return None


# ── Sidebar ───────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("## ⬡ Options Screener")
    st.markdown("---")

    api_key = st.text_input(
        "Polygon API Key",
        type="password",
        placeholder="pk_live_…",
        help="Free key at polygon.io",
    )

    st.markdown("**Tickers**")
    tickers_raw = st.text_area(
        "",
        value="TSLA NVDA AAPL MSFT AMZN META GOOGL AMD COIN MSTR PLTR SNAP HOOD RBLX SOFI UBER SPY QQQ IWM GLD SLV TLT XLE XLF",
        height=120,
        label_visibility="collapsed",
    )

    st.markdown("---")
    st.markdown("**Parameters**")

    col1, col2 = st.columns(2)
    with col1:
        rsi_period = st.selectbox("RSI period", [9, 14, 21], index=1)
        hv_period = st.selectbox("HV window", [10, 20, 30], index=1, format_func=lambda x: f"{x}d")
    with col2:
        lookback = st.selectbox("History", [60, 90, 180], index=1, format_func=lambda x: f"{x}d")
        top_n = st.selectbox("Show top", [10, 20, 50, 0], index=1, format_func=lambda x: str(x) if x else "All")

    st.markdown("---")
    run = st.button("▶ Run Screen", use_container_width=True)

    st.markdown("""
<div style='font-size:11px;color:#555a70;margin-top:16px;line-height:1.7'>
<b style='color:#8a8fa8'>Score formula</b><br>
HV × 0.4 + ADM × 40 + |RSI−50| × 0.2<br><br>
<b style='color:#8a8fa8'>RSI</b> &gt;65 = overbought · &lt;35 = oversold<br>
<b style='color:#8a8fa8'>HV</b> = annualised 20d vol %<br>
<b style='color:#8a8fa8'>ADM</b> = avg intraday range %
</div>
""", unsafe_allow_html=True)


# ── Main ──────────────────────────────────────────────────────────────────────

st.markdown("# Options Stock Screener")
st.markdown(
    "<p style='color:#8a8fa8;margin-top:-10px'>RSI · Historical Volatility · Avg Daily Move — ranked for options trading</p>",
    unsafe_allow_html=True,
)

if not run:
    st.markdown("""
<div style='background:#111318;border:1px solid rgba(255,255,255,0.07);border-radius:12px;padding:2.5rem;text-align:center;margin-top:2rem'>
    <div style='font-size:36px;margin-bottom:12px;opacity:.3'>◎</div>
    <p style='color:#555a70;font-size:15px'>Enter your Polygon API key and click <b style='color:#8a8fa8'>Run Screen</b> to fetch live data</p>
</div>
""", unsafe_allow_html=True)
    st.stop()

if not api_key:
    st.error("Please enter your Polygon API key in the sidebar.")
    st.stop()

tickers = [t.strip().upper() for t in tickers_raw.replace(",", " ").split() if t.strip()]
if not tickers:
    st.error("Please enter at least one ticker.")
    st.stop()

to_date = datetime.today().strftime("%Y-%m-%d")
from_date = (datetime.today() - timedelta(days=lookback)).strftime("%Y-%m-%d")
min_bars = max(rsi_period, hv_period) + 5

# ── Fetch progress ────────────────────────────────────────────────────────────

progress_bar = st.progress(0, text="Starting…")
status_area = st.empty()
log_lines = []

results = []

for i, ticker in enumerate(tickers):
    progress_bar.progress((i + 1) / len(tickers), text=f"Fetching {ticker}… ({i+1}/{len(tickers)})")

    bars = fetch_bars(ticker, api_key, from_date, to_date)

    if not bars or len(bars) < min_bars:
        log_lines.append(f"⚠️ {ticker} — skipped (no data)")
    else:
        closes = [b["c"] for b in bars]
        rsi = calc_rsi(closes, rsi_period)
        hv = calc_hv(closes, hv_period)
        adm = calc_adm(bars, hv_period)
        cc = calc_cc(closes, hv_period)
        last_close = round(closes[-1], 2)

        if not any(math.isnan(v) for v in [rsi, hv, adm]):
            raw = composite_score(hv, adm, rsi)
            results.append({
                "ticker": ticker,
                "close": last_close,
                "rsi": rsi,
                "hv": hv,
                "adm": adm,
                "cc": cc,
                "raw_score": raw,
            })
            log_lines.append(f"✅ {ticker} — RSI {rsi:.1f} · HV {hv:.1f}% · ADM {adm:.2f}%")
        else:
            log_lines.append(f"⚠️ {ticker} — insufficient history")

    status_area.markdown(
        "<div style='font-family:monospace;font-size:11px;color:#555a70;max-height:80px;overflow:auto'>"
        + "<br>".join(log_lines[-6:])
        + "</div>",
        unsafe_allow_html=True,
    )

    if i < len(tickers) - 1:
        time.sleep(0.22)

progress_bar.progress(1.0, text=f"Done — {len(results)} stocks with valid data")

if not results:
    st.error("No valid data returned. Check your API key and try again.")
    st.stop()

# ── Process results ───────────────────────────────────────────────────────────

df = pd.DataFrame(results)
df = normalise_scores(df)
df = df.sort_values("score", ascending=False).reset_index(drop=True)
df.index += 1

if top_n:
    df = df.head(top_n)

# ── Metric cards ──────────────────────────────────────────────────────────────

st.markdown("---")
c1, c2, c3, c4 = st.columns(4)
c1.metric("Stocks screened", len(df))
c2.metric("Avg HV", f"{df['hv'].mean():.1f}%")
c3.metric("Avg ADM", f"{df['adm'].mean():.2f}%")
ob = (df["rsi"] > 65).sum()
os_ = (df["rsi"] < 35).sum()
c4.metric("Overbought / Oversold", f"{ob} / {os_}")

# ── Filters ───────────────────────────────────────────────────────────────────

st.markdown("---")
fc1, fc2, fc3 = st.columns([2, 2, 6])
with fc1:
    rsi_filter = st.selectbox("RSI filter", ["All", "Overbought (>65)", "Oversold (<35)", "Neutral"])
with fc2:
    hv_filter = st.selectbox("Min HV", ["Any", "30%+", "50%+", "75%+"])

display_df = df.copy()
if rsi_filter == "Overbought (>65)":
    display_df = display_df[display_df["rsi"] > 65]
elif rsi_filter == "Oversold (<35)":
    display_df = display_df[display_df["rsi"] < 35]
elif rsi_filter == "Neutral":
    display_df = display_df[(display_df["rsi"] >= 35) & (display_df["rsi"] <= 65)]

hv_map = {"Any": 0, "30%+": 30, "50%+": 50, "75%+": 75}
display_df = display_df[display_df["hv"] >= hv_map[hv_filter]]

# ── Table ─────────────────────────────────────────────────────────────────────

def rsi_tag(v):
    if v > 65: return f"🔴 {v:.1f}"
    if v < 35: return f"🟢 {v:.1f}"
    return f"⚪ {v:.1f}"

table = display_df[["ticker", "close", "rsi", "hv", "adm", "cc", "score"]].copy()
table["rsi"] = table["rsi"].apply(rsi_tag)
table.columns = ["Ticker", "Last Close", "RSI(14)", "HV 20d %", "ADM %", "C-C %", "Score"]
table["Last Close"] = table["Last Close"].apply(lambda x: f"${x:,.2f}")
table["HV 20d %"] = table["HV 20d %"].apply(lambda x: f"{x:.1f}%")
table["ADM %"] = table["ADM %"].apply(lambda x: f"{x:.2f}%")
table["C-C %"] = table["C-C %"].apply(lambda x: f"{x:.2f}%")

st.dataframe(
    table,
    use_container_width=True,
    height=min(600, 40 + len(table) * 38),
)

# ── Charts ────────────────────────────────────────────────────────────────────

st.markdown("---")
ch1, ch2 = st.columns(2)

with ch1:
    st.markdown("**HV vs Avg Daily Move**")
    fig = px.scatter(
        df,
        x="hv", y="adm",
        size="score",
        text="ticker",
        color="score",
        color_continuous_scale=["#1D9E75", "#BA7517", "#A32D2D"],
        labels={"hv": "HV %", "adm": "ADM %", "score": "Score"},
        size_max=30,
    )
    fig.update_traces(textposition="top center", textfont_size=10)
    fig.update_layout(
        paper_bgcolor="#0a0b0e",
        plot_bgcolor="#111318",
        font_color="#8a8fa8",
        coloraxis_showscale=False,
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
    )
    fig.update_xaxes(gridcolor="rgba(255,255,255,0.05)")
    fig.update_yaxes(gridcolor="rgba(255,255,255,0.05)")
    st.plotly_chart(fig, use_container_width=True)

with ch2:
    st.markdown("**RSI Distribution**")
    bins = [0, 20, 30, 40, 50, 60, 70, 80, 100]
    labels = ["<20", "20-30", "30-40", "40-50", "50-60", "60-70", "70-80", "80+"]
    counts = [((df["rsi"] >= bins[i]) & (df["rsi"] < bins[i+1])).sum() for i in range(len(labels))]
    colors = ["#3B6D11" if i <= 1 else "#A32D2D" if i >= 6 else "#378ADD" for i in range(len(labels))]

    fig2 = go.Figure(go.Bar(
        x=labels, y=counts,
        marker_color=colors,
        marker_line_width=0,
    ))
    fig2.update_layout(
        paper_bgcolor="#0a0b0e",
        plot_bgcolor="#111318",
        font_color="#8a8fa8",
        margin=dict(l=10, r=10, t=10, b=10),
        height=300,
        showlegend=False,
    )
    fig2.update_xaxes(gridcolor="rgba(0,0,0,0)")
    fig2.update_yaxes(gridcolor="rgba(255,255,255,0.05)", dtick=1)
    st.plotly_chart(fig2, use_container_width=True)

# ── CSV Export ────────────────────────────────────────────────────────────────

st.markdown("---")
csv = df[["ticker", "close", "rsi", "hv", "adm", "cc", "score"]].to_csv(index_label="rank")
st.download_button(
    label="⬇ Download CSV",
    data=csv,
    file_name=f"screener_{datetime.today().strftime('%Y-%m-%d')}.csv",
    mime="text/csv",
)

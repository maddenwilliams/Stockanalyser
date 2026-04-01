import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ASX Stock Analyser",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Styling ────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #1e1e2e;
        border-radius: 10px;
        padding: 16px;
        border: 1px solid #313244;
    }
    .signal-buy  { color: #a6e3a1; font-weight: 700; }
    .signal-sell { color: #f38ba8; font-weight: 700; }
    .signal-hold { color: #fab387; font-weight: 700; }
</style>
""", unsafe_allow_html=True)

# ── ASX popular tickers ────────────────────────────────────────────────────────
ASX_STOCKS = {
    "BHP Group":          "BHP.AX",
    "Commonwealth Bank":  "CBA.AX",
    "CSL Limited":        "CSL.AX",
    "NAB":                "NAB.AX",
    "Westpac":            "WBC.AX",
    "ANZ Banking":        "ANZ.AX",
    "Macquarie Group":    "MQG.AX",
    "Wesfarmers":         "WES.AX",
    "Woolworths":         "WOW.AX",
    "Rio Tinto":          "RIO.AX",
    "Telstra":            "TLS.AX",
    "Fortescue":          "FMG.AX",
    "Woodside Energy":    "WDS.AX",
    "Transurban":         "TCL.AX",
    "Goodman Group":      "GMG.AX",
    "Afterpay / Block":   "SQ2.AX",
    "Xero":               "XRO.AX",
    "ResMed":             "RMD.AX",
    "Origin Energy":      "ORG.AX",
    "Santos":             "STO.AX",
}

# ── Technical indicator helpers ────────────────────────────────────────────────
def calc_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain  = delta.clip(lower=0)
    loss  = -delta.clip(upper=0)
    avg_g = gain.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    avg_l = loss.ewm(alpha=1/period, min_periods=period, adjust=False).mean()
    rs    = avg_g / avg_l.where(avg_l != 0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_macd(series: pd.Series, fast=12, slow=26, signal=9):
    ema_fast   = series.ewm(span=fast, adjust=False).mean()
    ema_slow   = series.ewm(span=slow, adjust=False).mean()
    macd_line  = ema_fast - ema_slow
    signal_line = macd_line.ewm(span=signal, adjust=False).mean()
    histogram   = macd_line - signal_line
    return macd_line, signal_line, histogram


def calc_bollinger(series: pd.Series, window=20, num_std=2):
    sma   = series.rolling(window).mean()
    std   = series.rolling(window).std()
    upper = sma + num_std * std
    lower = sma - num_std * std
    return upper, sma, lower


def calc_volatility(series: pd.Series, window=20) -> pd.Series:
    return series.pct_change().rolling(window).std() * np.sqrt(252) * 100


def signal_label(rsi_val, macd_val, hist_val):
    if rsi_val < 30 and hist_val > 0:
        return "BUY", "signal-buy"
    elif rsi_val > 70 and hist_val < 0:
        return "SELL", "signal-sell"
    else:
        return "HOLD", "signal-hold"


# ── Data loader ────────────────────────────────────────────────────────────────
@st.cache_data(ttl=3600, show_spinner=False)
def load_data(ticker: str, start: str, end: str) -> pd.DataFrame:
    df = yf.download(ticker, start=start, end=end, progress=False, auto_adjust=True)
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)
    return df


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("📈 Stock Analyser")
    st.caption("Live ASX & Global data via Yahoo Finance")
    st.divider()

    mode = st.radio("Ticker mode", ["ASX preset", "Custom ticker"], horizontal=True)

    if mode == "ASX preset":
        name   = st.selectbox("Stock", list(ASX_STOCKS.keys()))
        ticker = ASX_STOCKS[name]
    else:
        ticker = st.text_input("Ticker symbol", value="AAPL",
                               help="e.g. TSLA, NVDA, BHP.AX, CBA.AX").upper().strip()

    st.divider()

    period_map = {
        "1 Month":  30,
        "3 Months": 90,
        "6 Months": 180,
        "1 Year":   365,
        "2 Years":  730,
        "5 Years":  1825,
    }
    period_label = st.selectbox("Period", list(period_map.keys()), index=3)
    days         = period_map[period_label]

    end_date   = datetime.today()
    start_date = end_date - timedelta(days=days)

    st.divider()
    st.subheader("Indicators")
    show_sma20   = st.checkbox("SMA 20",         value=True)
    show_sma50   = st.checkbox("SMA 50",         value=True)
    show_ema20   = st.checkbox("EMA 20",         value=False)
    show_bb      = st.checkbox("Bollinger Bands", value=True)
    show_rsi     = st.checkbox("RSI (14)",        value=True)
    show_macd    = st.checkbox("MACD",            value=True)
    show_vol     = st.checkbox("Volatility",      value=True)

    st.divider()
    if st.button("🔄 Refresh data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    st.caption(f"Last refresh: {datetime.now().strftime('%d %b %Y %H:%M')}")


# ── Load & validate ────────────────────────────────────────────────────────────
with st.spinner(f"Fetching {ticker} …"):
    df = load_data(ticker, start_date.strftime("%Y-%m-%d"), end_date.strftime("%Y-%m-%d"))

if df is None or df.empty:
    st.error(f"No data found for **{ticker}**. Check the ticker symbol and try again.")
    st.stop()

close  = df["Close"].squeeze()
volume = df["Volume"].squeeze()

# Build indicators
df["SMA20"]  = close.rolling(20).mean()
df["SMA50"]  = close.rolling(50).mean()
df["EMA20"]  = close.ewm(span=20, adjust=False).mean()
df["RSI"]    = calc_rsi(close)
df["MACD"], df["MACD_signal"], df["MACD_hist"] = calc_macd(close)
df["BB_upper"], df["BB_mid"], df["BB_lower"]   = calc_bollinger(close)
df["Volatility"] = calc_volatility(close)

latest       = df.iloc[-1]
prev         = df.iloc[-2]
price_change = float(latest["Close"]) - float(prev["Close"])
pct_change   = price_change / float(prev["Close"]) * 100

rsi_now  = float(latest["RSI"])  if not np.isnan(latest["RSI"])       else 50.0
hist_now = float(latest["MACD_hist"]) if not np.isnan(latest["MACD_hist"]) else 0.0
macd_now = float(latest["MACD"]) if not np.isnan(latest["MACD"])       else 0.0

sig_label, sig_class = signal_label(rsi_now, macd_now, hist_now)

# ── Header ─────────────────────────────────────────────────────────────────────
st.title(f"{ticker}  —  Stock Analysis Dashboard")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Last Price",    f"${float(latest['Close']):.2f}",
            f"{price_change:+.2f}  ({pct_change:+.2f}%)")
col2.metric("RSI (14)",      f"{rsi_now:.1f}",
            "Oversold" if rsi_now < 30 else ("Overbought" if rsi_now > 70 else "Neutral"))
col3.metric("Volatility",    f"{float(latest['Volatility']):.1f}%"
            if not np.isnan(latest["Volatility"]) else "—")
col4.metric("52-wk High",    f"${close.tail(252).max():.2f}")
col4.metric("52-wk Low",     f"${close.tail(252).min():.2f}")
col5.markdown(f"**Signal**<br><span class='{sig_class}'>{sig_label}</span>",
              unsafe_allow_html=True)

st.divider()

# ── Price + volume chart ───────────────────────────────────────────────────────
num_rows    = 1 + int(show_rsi) + int(show_macd) + int(show_vol)
row_heights = [0.5] + [0.5 / max(num_rows - 1, 1)] * (num_rows - 1)
subplot_titles = ["Price & Volume"]
if show_rsi:  subplot_titles.append("RSI (14)")
if show_macd: subplot_titles.append("MACD")
if show_vol:  subplot_titles.append("Annualised Volatility (%)")

fig = make_subplots(
    rows=num_rows, cols=1,
    shared_xaxes=True,
    row_heights=row_heights,
    vertical_spacing=0.04,
    subplot_titles=subplot_titles,
)

# ── Candlestick ────────────────────────────────────────────────────────────────
fig.add_trace(go.Candlestick(
    x=df.index, open=df["Open"], high=df["High"],
    low=df["Low"], close=df["Close"],
    name="Price",
    increasing_line_color="#a6e3a1",
    decreasing_line_color="#f38ba8",
    showlegend=False,
), row=1, col=1)

# ── Volume bars ────────────────────────────────────────────────────────────────
vol_colors = ["#a6e3a1" if c >= o else "#f38ba8"
              for c, o in zip(df["Close"], df["Open"])]
fig.add_trace(go.Bar(
    x=df.index, y=df["Volume"],
    name="Volume", marker_color=vol_colors,
    opacity=0.4, showlegend=False,
    yaxis="y2",
), row=1, col=1)

# ── Moving averages ────────────────────────────────────────────────────────────
if show_sma20:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA20"],
        name="SMA 20", line=dict(color="#89b4fa", width=1.5)), row=1, col=1)
if show_sma50:
    fig.add_trace(go.Scatter(x=df.index, y=df["SMA50"],
        name="SMA 50", line=dict(color="#cba6f7", width=1.5)), row=1, col=1)
if show_ema20:
    fig.add_trace(go.Scatter(x=df.index, y=df["EMA20"],
        name="EMA 20", line=dict(color="#fab387", width=1.5, dash="dash")), row=1, col=1)

# ── Bollinger Bands ────────────────────────────────────────────────────────────
if show_bb:
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_upper"],
        name="BB Upper", line=dict(color="#74c7ec", width=1, dash="dot"), showlegend=True), row=1, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["BB_lower"],
        name="BB Lower", line=dict(color="#74c7ec", width=1, dash="dot"),
        fill="tonexty", fillcolor="rgba(116,199,236,0.07)", showlegend=True), row=1, col=1)

# ── Sub-charts ─────────────────────────────────────────────────────────────────
current_row = 2

if show_rsi:
    fig.add_trace(go.Scatter(x=df.index, y=df["RSI"],
        name="RSI", line=dict(color="#fab387", width=1.5)), row=current_row, col=1)
    fig.add_hline(y=70, line_dash="dot", line_color="#f38ba8",
                  annotation_text="70", row=current_row, col=1)
    fig.add_hline(y=30, line_dash="dot", line_color="#a6e3a1",
                  annotation_text="30", row=current_row, col=1)
    current_row += 1

if show_macd:
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD"],
        name="MACD", line=dict(color="#89b4fa", width=1.5)), row=current_row, col=1)
    fig.add_trace(go.Scatter(x=df.index, y=df["MACD_signal"],
        name="Signal", line=dict(color="#f38ba8", width=1.5)), row=current_row, col=1)
    hist_colors = ["#a6e3a1" if v >= 0 else "#f38ba8" for v in df["MACD_hist"].fillna(0)]
    fig.add_trace(go.Bar(x=df.index, y=df["MACD_hist"],
        name="Histogram", marker_color=hist_colors, opacity=0.7), row=current_row, col=1)
    current_row += 1

if show_vol:
    fig.add_trace(go.Scatter(x=df.index, y=df["Volatility"],
        name="Volatility", line=dict(color="#cba6f7", width=1.5),
        fill="tozeroy", fillcolor="rgba(203,166,247,0.15)"), row=current_row, col=1)

# ── Layout ─────────────────────────────────────────────────────────────────────
fig.update_layout(
    height=200 + 300 * num_rows,
    template="plotly_dark",
    paper_bgcolor="#1e1e2e",
    plot_bgcolor="#1e1e2e",
    font=dict(color="#cdd6f4"),
    legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0),
    margin=dict(l=40, r=40, t=60, b=40),
    xaxis_rangeslider_visible=False,
    yaxis2=dict(overlaying="y", side="right", showgrid=False,
                showticklabels=False, range=[0, volume.max() * 5]),
)
fig.update_xaxes(gridcolor="#313244", showspikes=True, spikecolor="#585b70")
fig.update_yaxes(gridcolor="#313244", showspikes=True, spikecolor="#585b70")

st.plotly_chart(fig, use_container_width=True)

# ── Stats table ────────────────────────────────────────────────────────────────
st.subheader("Key Statistics")

info_cols = st.columns(4)

def stat_block(col, title, value):
    col.metric(title, value)

try:
    info = yf.Ticker(ticker).info
    pe   = info.get("trailingPE",    "—")
    mktc = info.get("marketCap",     None)
    div  = info.get("dividendYield", None)
    beta = info.get("beta",          "—")
    mktc_str = f"${mktc/1e9:.2f}B" if mktc else "—"
    div_str  = f"{div*100:.2f}%" if div else "—"
    stat_block(info_cols[0], "Market Cap",      mktc_str)
    stat_block(info_cols[1], "P/E Ratio",       f"{pe:.1f}" if isinstance(pe, float) else pe)
    stat_block(info_cols[2], "Dividend Yield",  div_str)
    stat_block(info_cols[3], "Beta",            f"{beta:.2f}" if isinstance(beta, float) else beta)
except Exception:
    st.caption("Extended info unavailable for this ticker.")

st.divider()

# ── Raw data expander ──────────────────────────────────────────────────────────
with st.expander("View raw OHLCV data"):
    display_df = df[["Open","High","Low","Close","Volume","SMA20","SMA50","RSI","Volatility"]].copy()
    display_df = display_df.round(3).sort_index(ascending=False)
    st.dataframe(display_df, use_container_width=True)

# ── Performance ───────────────────────────────────────────────────────────────
st.subheader("Performance")

cum_returns  = (close / close.iloc[0] - 1) * 100
rolling_max  = close.cummax()
drawdown     = (close / rolling_max - 1) * 100
daily_ret    = close.pct_change().dropna()

total_return = float(cum_returns.iloc[-1])
n_years      = len(close) / 252
cagr         = ((close.iloc[-1] / close.iloc[0]) ** (1 / max(n_years, 1e-6)) - 1) * 100
sharpe       = float((daily_ret.mean() / daily_ret.std()) * np.sqrt(252)) if daily_ret.std() > 0 else 0.0
max_dd       = float(drawdown.min())

p1, p2, p3, p4 = st.columns(4)
p1.metric("Total Return",       f"{total_return:+.2f}%")
p2.metric("Ann. Return (CAGR)", f"{cagr:+.2f}%")
p3.metric("Sharpe Ratio",       f"{sharpe:.2f}")
p4.metric("Max Drawdown",       f"{max_dd:.2f}%")

pos_color      = "#a6e3a1" if total_return >= 0 else "#f38ba8"
pos_fill_color = "rgba(166,227,161,0.12)" if total_return >= 0 else "rgba(243,139,168,0.12)"

fig_perf = make_subplots(
    rows=2, cols=1,
    shared_xaxes=True,
    row_heights=[0.6, 0.4],
    vertical_spacing=0.06,
    subplot_titles=["Cumulative Return (%)", "Drawdown (%)"],
)

fig_perf.add_trace(go.Scatter(
    x=df.index, y=cum_returns,
    name="Return", line=dict(color=pos_color, width=2),
    fill="tozeroy", fillcolor=pos_fill_color, showlegend=False,
), row=1, col=1)

fig_perf.add_trace(go.Scatter(
    x=df.index, y=drawdown,
    name="Drawdown", line=dict(color="#f38ba8", width=1.5),
    fill="tozeroy", fillcolor="rgba(243,139,168,0.12)", showlegend=False,
), row=2, col=1)

fig_perf.update_layout(
    height=420,
    template="plotly_dark",
    paper_bgcolor="#1e1e2e",
    plot_bgcolor="#1e1e2e",
    font=dict(color="#cdd6f4"),
    margin=dict(l=40, r=40, t=40, b=40),
)
fig_perf.update_xaxes(gridcolor="#313244", showspikes=True, spikecolor="#585b70")
fig_perf.update_yaxes(gridcolor="#313244")

st.plotly_chart(fig_perf, use_container_width=True)

st.divider()

# ── Footer ─────────────────────────────────────────────────────────────────────
st.caption("Data sourced from Yahoo Finance via yfinance. Not financial advice.")

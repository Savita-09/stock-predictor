import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from datetime import datetime, timedelta

st.set_page_config(
    page_title="Stock Predictor Dashboard",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("📈 Stock Predictor Dashboard")
st.markdown("Fetch real-time & historical stock data from Yahoo Finance using `yfinance`.")

# Sidebar controls 
st.sidebar.header("⚙️ Controls")

# Predefined popular tickers + custom input
POPULAR_TICKERS = [
    "AAPL", "MSFT", "GOOGL", "AMZN", "TSLA", "META", "NVDA",
    "JPM", "V", "WMT", "JNJ", "MA", "PG", "UNH", "HD",
    "BAC", "DIS", "NFLX", "ADBE", "CRM", "INTC", "AMD",
    "PYPL", "CSCO", "PEP", "COST", "AVGO", "TXN", "QCOM",
]

selected = st.sidebar.multiselect(
    "Select Tickers",
    options=POPULAR_TICKERS,
    default=["AAPL", "MSFT", "GOOGL", "TSLA"],
    help="Choose one or more stock tickers to analyze.",
)

custom_ticker = st.sidebar.text_input(
    "Or enter a custom ticker", "",
    help="e.g. ^GSPC for S&P 500, BTC-USD for Bitcoin",
)

tickers = selected.copy()
if custom_ticker.strip():
    tickers.append(custom_ticker.strip().upper())

# Date range
col1, col2 = st.sidebar.columns(2)
with col1:
    start_date = st.date_input("Start", value=datetime.now() - timedelta(days=365))
with col2:
    end_date = st.date_input("End", value=datetime.now())

period_override = st.sidebar.selectbox(
    "Or use present period",
    ["custom", "1mo", "3mo", "6mo", "1y", "2y", "5y", "max"],
    index=3,
)

interval = st.sidebar.selectbox("Interval", ["1d", "1wk", "1mo"], index=0)

# ── Fetch & cache data ──────────────────────────────────────────────────────
@st.cache_data(ttl=300, show_spinner=False)
def fetch_data(ticker, start, end, period, interval):
    """Fetch yfinance data and return a DataFrame with technical indicators."""
    if period == "custom":
        df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)
    else:
        df = yf.download(ticker, period=period, interval=interval, progress=False)

    if df.empty or "Close" not in df.columns:
        return None

    # Flatten MultiIndex columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Technical indicators (pure pandas - no external ta dependency)
    close = df["Close"]
    if len(close) >= 20:
        # Simple Moving Averages
        df["SMA_20"] = close.rolling(window=20).mean()
        df["SMA_50"] = close.rolling(window=50).mean()

        # RSI
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = -delta.clip(upper=0)
        avg_gain = gain.rolling(window=14).mean()
        avg_loss = loss.rolling(window=14).mean()
        rs = avg_gain / avg_loss
        df["RSI"] = 100 - (100 / (1 + rs))

        # MACD
        ema12 = close.ewm(span=12, adjust=False).mean()
        ema26 = close.ewm(span=26, adjust=False).mean()
        df["MACD"] = ema12 - ema26
        df["MACD_Signal"] = df["MACD"].ewm(span=9, adjust=False).mean()

        # Bollinger Bands
        sma20 = close.rolling(window=20).mean()
        std20 = close.rolling(window=20).std()
        df["BB_Upper"] = sma20 + (std20 * 2)
        df["BB_Lower"] = sma20 - (std20 * 2)

    df["Daily_Return"] = close.pct_change() * 100
    df["Volume_MA"] = df["Volume"].rolling(20).mean()

    return df

@st.cache_data(ttl=600, show_spinner=False)
def fetch_info(ticker):
    """Fetch company info."""
    try:
        t = yf.Ticker(ticker)
        return t.info
    except Exception:
        return {}

if not tickers:
    st.warning("👈 Please select at least one ticker from the sidebar.")
    st.stop()

tabs = st.tabs(["📊 Charts", "📋 Data Table", "ℹ️ Company Info", "📈 Comparison"])

with tabs[0]:
    for ticker in tickers:
        with st.spinner(f"Loading {ticker}..."):
            df = fetch_data(ticker, start_date, end_date, period_override, interval)

        if df is None:
            st.error(f"❌ No data found for **{ticker}**. Check the ticker symbol.")
            continue

        st.subheader(f"🔹 {ticker}")

        # Price chart with SMAs, Bollinger Bands, and volume
        fig = make_subplots(
            rows=3, cols=1,
            shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.5, 0.25, 0.25],
            subplot_titles=("Price & Indicators", "Volume", "RSI"),
        )

        # Candlestick
        fig.add_trace(
            go.Candlestick(
                x=df.index,
                open=df["Open"],
                high=df["High"],
                low=df["Low"],
                close=df["Close"],
                name="Price",
            ),
            row=1, col=1,
        )

        # SMAs
        if "SMA_20" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_20"], name="SMA 20",
                                     line=dict(color="orange", width=1)), row=1, col=1)
        if "SMA_50" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["SMA_50"], name="SMA 50",
                                     line=dict(color="blue", width=1)), row=1, col=1)

        # Bollinger Bands
        if "BB_Upper" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Upper"], name="BB Upper",
                                     line=dict(color="gray", width=0.7, dash="dot"),
                                     showlegend=False), row=1, col=1)
        if "BB_Lower" in df.columns:
            fig.add_trace(go.Scatter(x=df.index, y=df["BB_Lower"], name="BB Lower",
                                     line=dict(color="gray", width=0.7, dash="dot"),
                                     fill="tonexty", fillcolor="rgba(128,128,128,0.1)",
                                     showlegend=False), row=1, col=1)

        # Volume bars
        colors = ["green" if df["Close"].iloc[i] >= df["Open"].iloc[i] else "red"
                  for i in range(len(df))]
        fig.add_trace(
            go.Bar(x=df.index, y=df["Volume"], name="Volume",
                   marker_color=colors, showlegend=False),
            row=2, col=1,
        )

        # RSI
        if "RSI" in df.columns:
            fig.add_trace(
                go.Scatter(x=df.index, y=df["RSI"], name="RSI",
                           line=dict(color="purple", width=1.5)),
                row=3, col=1,
            )
            fig.add_hline(y=70, line_dash="dash", line_color="red",
                          opacity=0.5, row=3, col=1)
            fig.add_hline(y=30, line_dash="dash", line_color="green",
                          opacity=0.5, row=3, col=1)

        fig.update_layout(
            xaxis_rangeslider_visible=False,
            height=700,
            template="plotly_dark",
            hovermode="x unified",
            showlegend=True,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig.update_yaxes(title_text="Price ($)", row=1, col=1)
        fig.update_yaxes(title_text="Volume", row=2, col=1)
        fig.update_yaxes(title_text="RSI", row=3, col=1)

        st.plotly_chart(fig, use_container_width=True)

        # Key metrics row
        if len(df) >= 2:
            last_close = df["Close"].iloc[-1]
            prev_close = df["Close"].iloc[-2]
            change = last_close - prev_close
            change_pct = (change / prev_close) * 100

            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Last Close", f"${last_close:.2f}", f"{change:+.2f} ({change_pct:+.2f}%)")
            m2.metric("Volume", f"{df['Volume'].iloc[-1]:,.0f}")
            m3.metric("High (52wk)", f"${df['High'].max():.2f}")
            m4.metric("Low (52wk)", f"${df['Low'].min():.2f}")
            if "RSI" in df.columns:
                rsi_val = df["RSI"].iloc[-1]
                m5.metric("RSI", f"{rsi_val:.1f}",
                          "Overbought" if rsi_val > 70 else ("Oversold" if rsi_val < 30 else "Neutral"))

        st.divider()


with tabs[1]:
    ticker_tabs = st.tabs(tickers)
    for i, ticker in enumerate(tickers):
        with ticker_tabs[i]:
            df = fetch_data(ticker, start_date, end_date, period_override, interval)
            if df is not None:
                st.dataframe(
                    df.sort_index(ascending=False).style
                    .format({
                        "Open": "${:.2f}", "High": "${:.2f}", "Low": "${:.2f}",
                        "Close": "${:.2f}", "Adj Close": "${:.2f}",
                        "Daily_Return": "{:.2f}%",
                    })
                    .background_gradient(subset=["Daily_Return"], cmap="RdYlGn"),
                    use_container_width=True,
                    height=500,
                )

                csv = df.to_csv().encode("utf-8")
                st.download_button(
                    f"📥 Download {ticker} CSV",
                    csv,
                    f"{ticker}_{start_date}_{end_date}.csv",
                    "text/csv",
                )

with tabs[2]:
    for ticker in tickers:
        with st.spinner(f"Fetching {ticker} info..."):
            info = fetch_info(ticker)

        if not info:
            st.warning(f"No company info available for {ticker}")
            continue

        st.subheader(f"🏢 {info.get('longName', ticker)}")

        c1, c2, c3 = st.columns(3)
        with c1:
            st.metric("Sector", info.get("sector", "N/A"))
            st.metric("Industry", info.get("industry", "N/A"))
            st.metric("Country", info.get("country", "N/A"))
        with c2:
            st.metric("Market Cap", f"${info.get('marketCap', 0):,.0f}" if info.get("marketCap") else "N/A")
            st.metric("PE Ratio", f"{info.get('trailingPE', 'N/A')}")
            st.metric("EPS", f"{info.get('trailingEps', 'N/A')}")
        with c3:
            st.metric("52W High", f"${info.get('fiftyTwoWeekHigh', 'N/A')}")
            st.metric("52W Low", f"${info.get('fiftyTwoWeekLow', 'N/A')}")
            st.metric("Dividend Yield", f"{info.get('dividendYield', 'N/A')}")

        with st.expander("📝 Business Summary"):
            st.write(info.get("longBusinessSummary", "No summary available."))

        st.divider()


with tabs[3]:
    st.subheader("📊 Multi-Ticker Performance Comparison")

    norm = st.radio("Normalize by", ["Percentage Change", "Raw Price"],
                    horizontal=True)

    fig_comp = go.Figure()

    for ticker in tickers:
        df = fetch_data(ticker, start_date, end_date, period_override, interval)
        if df is None:
            continue
        close = df["Close"]
        if norm == "Percentage Change":
            y_vals = (close / close.iloc[0] - 1) * 100
            y_label = "Change (%)"
        else:
            y_vals = close
            y_label = "Price ($)"

        fig_comp.add_trace(go.Scatter(
            x=df.index, y=y_vals, name=ticker, mode="lines",
        ))

    fig_comp.update_layout(
        template="plotly_dark",
        height=500,
        hovermode="x unified",
        yaxis_title=y_label,
        title="Normalized Stock Performance" if norm == "Percentage Change" else "Stock Price Comparison",
    )
    st.plotly_chart(fig_comp, use_container_width=True)

    # Correlation heatmap
    st.subheader("🔗 Correlation Matrix")
    closes = {}
    for ticker in tickers:
        df = fetch_data(ticker, start_date, end_date, period_override, interval)
        if df is not None:
            closes[ticker] = df["Close"]

    if len(closes) >= 2:
        corr_df = pd.DataFrame(closes).pct_change().corr()
        fig_corr = go.Figure(data=go.Heatmap(
            z=corr_df.values,
            x=corr_df.columns,
            y=corr_df.index,
            colorscale="RdBu",
            zmin=-1, zmax=1,
            text=[[f"{v:.2f}" for v in row] for row in corr_df.values],
            texttemplate="%{text}",
        ))
        fig_corr.update_layout(template="plotly_dark", height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

# pip install streamlit streamlit-autorefresh yfinance plotly pandas numpy
# Run with: streamlit run live_ema_chart.py
import io, wave
import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from streamlit_autorefresh import st_autorefresh

st.set_page_config(page_title="Live EMA Crossover", layout="wide")
st_autorefresh(interval=1000000, key="refresh_1s")

# ---------- Sidebar inputs ----------
st.sidebar.header("Settings")
raw_ticker = st.sidebar.text_input("Ticker (Yahoo Finance symbol)", value="M&M.NS")
auto_ns = st.sidebar.checkbox("Auto-add .NS for Indian stocks", value=True,
                              help="Typing TCS becomes TCS.NS. Ignored for symbols with a dot or ^")
start_date = st.sidebar.date_input("Start date", value=pd.Timestamp("2024-06-01"))
fast = st.sidebar.number_input("Fast EMA", min_value=2, max_value=100, value=7)
slow = st.sidebar.number_input("Slow EMA", min_value=3, max_value=300, value=21)
sound_on = st.sidebar.checkbox("Enable sound alerts", value=True)
st.sidebar.caption("Click anywhere on the page once after loading, "
                   "because browsers block audio until you interact.")

ticker = raw_ticker.strip().upper()
if auto_ns and ticker and "." not in ticker and not ticker.startswith("^"):
    ticker += ".NS"

if not ticker:
    st.warning("Enter a ticker in the sidebar.")
    st.stop()
if fast >= slow:
    st.error("Fast EMA must be smaller than Slow EMA.")
    st.stop()

# ---------- Sound generator ----------
def make_beep(freqs, dur=0.25, sr=44100):
    audio = []
    for f in freqs:
        t = np.linspace(0, dur, int(sr * dur), False)
        tone = 0.5 * np.sin(2 * np.pi * f * t)
        fade = np.minimum(1, np.minimum(t, dur - t) / 0.02)
        audio.append(tone * fade)
    data = (np.concatenate(audio) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(data.tobytes())
    return buf.getvalue()

BULL_SOUND = make_beep([660, 880, 1100])
BEAR_SOUND = make_beep([880, 660, 440])

if st.sidebar.button("Test sounds"):
    st.sidebar.audio(BULL_SOUND, format="audio/wav", autoplay=True)

# ---------- Data ----------
@st.cache_data(ttl=15)
def load_data(tkr, start):
    df = yf.download(tkr, start=str(start), interval="1d",
                     auto_adjust=False, progress=False)
    if df.empty:
        return df
    df.columns = df.columns.get_level_values(0)
    return df.dropna()

df = load_data(ticker, start_date).copy()

if df.empty or len(df) < slow + 2:
    st.error(f"No (or too little) data for '{ticker}'. Check the symbol "
             f"(Indian stocks need .NS or .BO) or use an earlier start date.")
    st.stop()

df["EMA_F"] = df["Close"].ewm(span=int(fast), adjust=False).mean()
df["EMA_S"] = df["Close"].ewm(span=int(slow), adjust=False).mean()

pos = np.sign(df["EMA_F"] - df["EMA_S"])
cross = pos.ne(pos.shift()) & pos.shift().notna()
bull = df[cross & (pos > 0)]
bear = df[cross & (pos < 0)]

# ---------- Alert logic (separate memory per ticker + EMA settings) ----------
alert_id = f"last_alert_{ticker}_{fast}_{slow}"
latest_cross_date = df.index[cross][-1] if cross.any() else None
latest_cross_dir = ("Bullish" if pos[cross].iloc[-1] > 0 else "Bearish") if cross.any() else None
alert_key = (str(latest_cross_date), latest_cross_dir)

if alert_id not in st.session_state:
    st.session_state[alert_id] = alert_key          # no alert on first load
elif alert_key != st.session_state[alert_id]:
    st.session_state[alert_id] = alert_key
    msg = f"{ticker}: {latest_cross_dir} crossover on {latest_cross_date:%d-%b-%Y}"
    st.toast(("🟢 " if latest_cross_dir == "Bullish" else "🔴 ") + msg)
    if sound_on:
        snd = BULL_SOUND if latest_cross_dir == "Bullish" else BEAR_SOUND
        st.audio(snd, format="audio/wav", autoplay=True)

# ---------- Chart ----------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.75, 0.25], vertical_spacing=0.03)
fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
              low=df["Low"], close=df["Close"], name=ticker,
              increasing_line_color="#26a69a",
              decreasing_line_color="#ef5350"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_F"], name=f"EMA {fast}",
              line=dict(color="royalblue", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA_S"], name=f"EMA {slow}",
              line=dict(color="crimson", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=bull.index, y=bull["EMA_F"], mode="markers",
              name="Bullish cross",
              marker=dict(symbol="triangle-up", size=11, color="green")), row=1, col=1)
fig.add_trace(go.Scatter(x=bear.index, y=bear["EMA_F"], mode="markers",
              name="Bearish cross",
              marker=dict(symbol="triangle-down", size=11, color="red")), row=1, col=1)
vol_colors = np.where(df["Close"] >= df["Open"], "#26a69a", "#ef5350")
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
              name="Volume"), row=2, col=1)

missing = pd.date_range(df.index.min(), df.index.max(), freq="D").difference(df.index)
fig.update_xaxes(rangebreaks=[dict(values=missing.strftime("%Y-%m-%d").tolist())])
fig.update_layout(title=f"{ticker} - Daily with EMA {fast} / EMA {slow}",
                  template="plotly_white", height=700,
                  xaxis_rangeslider_visible=False,
                  uirevision=f"{ticker}_{fast}_{slow}",   # resets zoom only when inputs change
                  legend=dict(orientation="h", y=1.04))

last = df.iloc[-1]
state = "Bullish" if last["EMA_F"] > last["EMA_S"] else "Bearish"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{last['Close']:.2f}")
c2.metric(f"EMA {fast}", f"{last['EMA_F']:.2f}")
c3.metric(f"EMA {slow}", f"{last['EMA_S']:.2f}")
c4.metric("Trend", state)

st.plotly_chart(fig, use_container_width=True)

tbl = df.loc[cross, ["Close", "EMA_F", "EMA_S"]].copy()
tbl.columns = ["Close", f"EMA{fast}", f"EMA{slow}"]
tbl["Direction"] = np.where(pos[cross] > 0, "Bullish", "Bearish")
st.subheader("Crossover dates")
st.dataframe(tbl.sort_index(ascending=False).round(2), use_container_width=True)
st.caption(f"Last refreshed: {pd.Timestamp.now(tz='Asia/Kolkata'):%d-%b-%Y %H:%M:%S} IST")

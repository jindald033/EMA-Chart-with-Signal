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

st.set_page_config(page_title="M&M Live EMA Crossover", layout="wide")
st_autorefresh(interval=1000, key="refresh_1s")

TICKER = "M&M.NS"

# ---------- Sound generator ----------
def make_beep(freqs, dur=0.25, sr=44100):
    """Return WAV bytes: one tone per frequency, played back to back."""
    audio = []
    for f in freqs:
        t = np.linspace(0, dur, int(sr * dur), False)
        tone = 0.5 * np.sin(2 * np.pi * f * t)
        fade = np.minimum(1, np.minimum(t, dur - t) / 0.02)   # avoid clicks
        audio.append(tone * fade)
    data = (np.concatenate(audio) * 32767).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
        w.writeframes(data.tobytes())
    return buf.getvalue()

BULL_SOUND = make_beep([660, 880, 1100])   # rising  = bullish
BEAR_SOUND = make_beep([880, 660, 440])    # falling = bearish

# ---------- Data ----------
@st.cache_data(ttl=15)
def load_data():
    df = yf.download(TICKER, start="2024-06-01", interval="1d",
                     auto_adjust=False, progress=False)
    df.columns = df.columns.get_level_values(0)
    return df.dropna()

df = load_data().copy()
df["EMA7"] = df["Close"].ewm(span=7, adjust=False).mean()
df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()

pos = np.sign(df["EMA7"] - df["EMA21"])
cross = pos.ne(pos.shift()) & pos.shift().notna()
bull = df[cross & (pos > 0)]
bear = df[cross & (pos < 0)]

# ---------- Sidebar ----------
sound_on = st.sidebar.checkbox("Enable sound alerts", value=True)
st.sidebar.caption("Click anywhere on the page once after loading, "
                   "because browsers block audio until you interact.")
if st.sidebar.button("Test sounds"):
    st.sidebar.audio(BULL_SOUND, format="audio/wav", autoplay=True)

# ---------- Alert logic ----------
latest_cross_date = df.index[cross][-1] if cross.any() else None
latest_cross_dir = ("Bullish" if pos[cross].iloc[-1] > 0 else "Bearish") if cross.any() else None
alert_key = (str(latest_cross_date), latest_cross_dir)

if "last_alert" not in st.session_state:
    st.session_state["last_alert"] = alert_key      # no alert on first load
elif alert_key != st.session_state["last_alert"]:
    st.session_state["last_alert"] = alert_key
    msg = f"{latest_cross_dir} crossover on {latest_cross_date:%d-%b-%Y}"
    if latest_cross_dir == "Bullish":
        st.toast(f"🟢 {msg}")
    else:
        st.toast(f"🔴 {msg}")
    if sound_on:
        snd = BULL_SOUND if latest_cross_dir == "Bullish" else BEAR_SOUND
        st.audio(snd, format="audio/wav", autoplay=True)

# ---------- Chart ----------
fig = make_subplots(rows=2, cols=1, shared_xaxes=True,
                    row_heights=[0.75, 0.25], vertical_spacing=0.03)
fig.add_trace(go.Candlestick(x=df.index, open=df["Open"], high=df["High"],
              low=df["Low"], close=df["Close"], name="M&M",
              increasing_line_color="#26a69a",
              decreasing_line_color="#ef5350"), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA7"], name="EMA 7",
              line=dict(color="royalblue", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=df.index, y=df["EMA21"], name="EMA 21",
              line=dict(color="crimson", width=1.5)), row=1, col=1)
fig.add_trace(go.Scatter(x=bull.index, y=bull["EMA7"], mode="markers",
              name="Bullish cross",
              marker=dict(symbol="triangle-up", size=11, color="green")), row=1, col=1)
fig.add_trace(go.Scatter(x=bear.index, y=bear["EMA7"], mode="markers",
              name="Bearish cross",
              marker=dict(symbol="triangle-down", size=11, color="red")), row=1, col=1)
vol_colors = np.where(df["Close"] >= df["Open"], "#26a69a", "#ef5350")
fig.add_trace(go.Bar(x=df.index, y=df["Volume"], marker_color=vol_colors,
              name="Volume"), row=2, col=1)

missing = pd.date_range(df.index.min(), df.index.max(), freq="D").difference(df.index)
fig.update_xaxes(rangebreaks=[dict(values=missing.strftime("%Y-%m-%d").tolist())])
fig.update_layout(template="plotly_white", height=700,
                  xaxis_rangeslider_visible=False, uirevision="keep",
                  legend=dict(orientation="h", y=1.04))

last = df.iloc[-1]
state = "Bullish" if last["EMA7"] > last["EMA21"] else "Bearish"
c1, c2, c3, c4 = st.columns(4)
c1.metric("Last close", f"{last['Close']:.2f}")
c2.metric("EMA 7", f"{last['EMA7']:.2f}")
c3.metric("EMA 21", f"{last['EMA21']:.2f}")
c4.metric("Trend", state)

st.plotly_chart(fig, use_container_width=True)

tbl = df.loc[cross, ["Close", "EMA7", "EMA21"]].copy()
tbl["Direction"] = np.where(pos[cross] > 0, "Bullish", "Bearish")
st.subheader("Crossover dates")
st.dataframe(tbl.sort_index(ascending=False).round(2), use_container_width=True)
st.caption(f"Last refreshed: {pd.Timestamp.now(tz='Asia/Kolkata'):%d-%b-%Y %H:%M:%S} IST")

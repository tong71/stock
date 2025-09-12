# app.py
import re
import time
from datetime import timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objs as go

# =========================
# Streamlit 基本設定
# =========================
st.set_page_config(page_title="台股 籌碼分布 + VWAP + 支撐/壓力", layout="wide")

st.title("台股｜籌碼分布 + VWAP + 支撐/壓力 協助判斷進出場")
st.caption("資料來源：Yahoo Finance（免費來源僅供教學/參考）｜時區：Asia/Taipei")

TPE_TZ = timezone(timedelta(hours=8))

# -------------------------
# 小工具
# -------------------------
def resolve_ticker(user_input: str):
    s = user_input.strip().upper()
    if s.endswith(".TW") or s.endswith(".TWO"):
        return s

    if re.fullmatch(r"\d{4}", s):
        cand = [f"{s}.TW", f"{s}.TWO"]
        best = None
        best_len = -1
        for c in cand:
            try:
                df = yf.download(c, period="1y", interval="1d", progress=False)
                if isinstance(df, pd.DataFrame) and len(df) > best_len:  # FIX: 明確用 len 判斷
                    best_len = len(df)
                    best = c
            except Exception:
                pass
        return best
    return s

def ensure_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """確保含有 OHLCV 欄位，並移除缺值列"""
    need = ["Open", "High", "Low", "Close", "Volume"]
    if not isinstance(df, pd.DataFrame) or df.empty:
        return pd.DataFrame()
    missing = [c for c in need if c not in df.columns]
    if missing:
        # yfinance 一般都會有這些欄位，若沒有就回傳空避免後續錯
        return pd.DataFrame()
    df = df.copy()
    return df.dropna(subset=need)

def calc_vwap(df: pd.DataFrame, window=None):
    out = df.copy()
    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    vol = out["Volume"].replace(0, np.nan)
    # 全期 VWAP
    out["VWAP_all"] = (tp * vol).cumsum() / vol.cumsum()
    # 滾動 VWAP
    if window is not None and window > 0:
        num = (tp * vol).rolling(window).sum()
        den = vol.rolling(window).sum()
        out[f"VWAP_{window}"] = num / den
    return out

def volume_profile(df: pd.DataFrame, bins=40):
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    if lo >= hi:  # FIX: 避免相等或反序
        lo *= 0.99
        hi *= 1.01
    edges = np.linspace(lo, hi, bins + 1)
    vp = np.zeros(bins)

    lows = df["Low"].to_numpy()
    highs = df["High"].to_numpy()
    vols = df["Volume"].to_numpy()

    for _low, _high, _vol in zip(lows, highs, vols):
        if np.isnan(_low) or np.isnan(_high) or np.isnan(_vol):
            continue
        if _high <= _low:
            idx = np.searchsorted(edges, _low, side="right") - 1
            if 0 <= idx < bins:
                vp[idx] += _vol
            continue
        start = np.searchsorted(edges, _low, side="right") - 1
        end = np.searchsorted(edges, _high, side="right") - 1
        start = max(0, start)
        end = min(bins - 1, end)
        if end < start:
            continue
        span = end - start + 1
        vp[start : end + 1] += _vol / span

    centers = (edges[:-1] + edges[1:]) / 2.0
    return pd.DataFrame({"price": centers, "volume": vp})

def infer_sr_levels(vp_df: pd.DataFrame, last_price: float, top_k=3):
    # 這裡用布林篩選，不會進 if 判斷，避免 ambiguous
    below = vp_df.loc[vp_df["price"] <= last_price].sort_values("volume", ascending=False).head(top_k)
    above = vp_df.loc[vp_df["price"] >= last_price].sort_values("volume", ascending=False).head(top_k)

    support_levels = [float(x) for x in below["price"].round(2).tolist()]
    resistance_levels = [float(x) for x in above["price"].round(2).tolist()]
    # 排序
    support_levels = sorted(support_levels, reverse=True)
    resistance_levels = sorted(resistance_levels)
    return support_levels, resistance_levels

def plot_candle_with_vwap(df: pd.DataFrame, support_levels, resistance_levels, title=""):
    fig = go.Figure()

    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="K"
    ))

    if "VWAP_all" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP_all"], mode="lines",
                                 name="VWAP (All)", line=dict(width=1.6)))

    if "VWAP_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP_20"], mode="lines",
                                 name="VWAP (20)", line=dict(width=1.2, dash="dot")))

    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker=dict(opacity=0.4), yaxis="y2"))

    # FIX: add_hline 正確用法（不要傳 line=dict(...)）
    for lv in support_levels:
        fig.add_hline(y=lv, line_dash="dot", line_width=1,
                      annotation_text=f"支撐 {lv:.2f}", annotation_position="right")
    for lv in resistance_levels:
        fig.add_hline(y=lv, line_dash="dash", line_width=1,
                      annotation_text=f"壓力 {lv:.2f}", annotation_position="right")

    fig.update_layout(
        title=title,
        xaxis_rangeslider_visible=False,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        margin=dict(l=10, r=10, t=40, b=10),
        yaxis=dict(title="Price"),
        yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False)
    )
    return fig

def plot_volume_profile(vp_df: pd.DataFrame, last_price: float):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=vp_df["volume"], y=vp_df["price"],
        orientation="h", name="Volume by Price", opacity=0.6
    ))
    fig.add_hline(y=last_price, line_width=1.5, line_color="red",
                  annotation_text=f"現價 {last_price:.2f}", annotation_position="right")
    fig.update_layout(
        title="籌碼分布（Volume Profile）",
        xaxis=dict(title="Volume"),
        yaxis=dict(title="Price"),
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
        height=500
    )
    return fig

# -------------------------
# 側欄
# -------------------------
with st.sidebar:
    st.header("查詢設定")
    user_input = st.text_input("輸入台股代號（例：2330 或 2330.TW / 6488.TWO）", value="3313")
    period = st.selectbox("歷史區間", ["6mo", "1y", "2y"], index=1)
    bins = st.slider("籌碼分布（價位分箱數）", min_value=20, max_value=80, value=40, step=5)
    use_intraday = st.checkbox("加載近5日 30分K（較即時）", value=True)
    refresh = st.button("手動更新")

if refresh:
    st.toast("重新抓取資料中…", icon="⏳")
    time.sleep(0.2)

ticker = resolve_ticker(user_input)
if not ticker:
    st.error("無法解析此代號，請改用 4 碼台股代號（如 2330）或補上 .TW/.TWO")
    st.stop()

col1, col2 = st.columns([3, 1], gap="large")

try:
    # 日資料
    df_day = yf.download(ticker, period=period, interval="1d", progress=False)
    df_day = ensure_ohlcv(df_day)  # FIX: 欄位/缺值安全檢查
    if df_day.empty:
        st.error("抓不到此代號的日資料（或缺 OHLCV 欄位）。請確認代號或市場 (.TW / .TWO)。")
        st.stop()

    # 近5日 30分K（可選）
    df_30m = None
    if bool(use_intraday):  # FIX: 明確轉為 bool
        tmp = yf.download(ticker, period="5d", interval="30m", progress=False)
        tmp = ensure_ohlcv(tmp)
        if isinstance(tmp, pd.DataFrame) and not tmp.empty:  # FIX: 不用直接 if tmp
            df_30m = tmp
            # 可能沒時區，補轉換時需判斷
            idx = df_30m.index
            if getattr(idx, "tz", None) is not None:
                last_bar = idx.tz_convert(TPE_TZ)[-1]
                st.caption(f"近5日 30分K 最新時間：{last_bar.strftime('%Y-%m-%d %H:%M %Z')}")

    # VWAP 與籌碼
    df_day = calc_vwap(df_day, window=20)
    last_price = float(df_day["Close"].iloc[-1])

    vp = volume_profile(df_day, bins=bins)
    support_lv, resist_lv = infer_sr_levels(vp, last_price, top_k=3)

    with col1:
        st.subheader(f"{ticker} 走勢圖（{period}）")
        fig_candle = plot_candle_with_vwap(
            df_day, support_lv, resist_lv,
            title=f"{ticker}｜K線 + VWAP + 支撐/壓力"
        )
        st.plotly_chart(fig_candle, use_container_width=True)

        if isinstance(df_30m, pd.DataFrame) and not df_30m.empty:  # FIX: 明確判斷
            st.subheader(f"{ticker} 近5日 30分K（觀察短線變化）")
            df_30m2 = calc_vwap(df_30m, window=20)
            fig_i = plot_candle_with_vwap(df_30m2, [], [], title=f"{ticker}｜30分K + VWAP")
            st.plotly_chart(fig_i, use_container_width=True)

    with col2:
        st.subheader("籌碼與價位參考")
        st.markdown(f"**現價**：`{last_price:.2f}`")
        sup_txt = ", ".join(f"{x:.2f}" for x in support_lv) if len(support_lv) > 0 else "—"  # FIX
        res_txt = ", ".join(f"{x:.2f}" for x in resist_lv) if len(resist_lv) > 0 else "—"    # FIX
        st.markdown(f"- **主要支撐（籌碼大、在現價下）**：{sup_txt}\n- **主要壓力（籌碼大、在現價上）**：{res_txt}")

        fig_vp = plot_volume_profile(vp, last_price)
        st.plotly_chart(fig_vp, use_container_width=True)  # FIX: 不傳 height 參數

    st.info(
        "說明：\n"
        "- **VWAP (All)** 反映整段期間的主力平均成本；**VWAP (20)** 近似短期成本。\n"
        "- **籌碼分布**量能大的價位，若在現價之上常成為**壓力區**；在現價之下常成為**支撐區**。\n"
        "- 免費資料延遲、日線近似度有限；若需更精準的即時/分K籌碼，請串接即時行情 API。"
    )

except Exception as e:
    st.error(f"讀取或繪圖發生錯誤：{e}")

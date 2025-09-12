# app.py
import re
import time
from datetime import datetime, timedelta, timezone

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

# =========================
# 工具函式
# =========================
TPE_TZ = timezone(timedelta(hours=8))

def resolve_ticker(user_input: str):
    """
    嘗試將使用者輸入解析為 yfinance 可用的台股代號：
    - 若為 4 碼數字，嘗試 .TW 與 .TWO，回傳資料較完整者
    - 若使用者已輸入 .TW/.TWO 直接使用
    - 其他情況：原樣丟給 yfinance（可能失敗）
    """
    s = user_input.strip().upper()
    # 直接包含 .TW/.TWO 就照用
    if s.endswith(".TW") or s.endswith(".TWO"):
        return s

    # 4 碼數字 → 推測市場
    if re.fullmatch(r"\d{4}", s):
        cand = [f"{s}.TW", f"{s}.TWO"]
        best = None
        best_len = -1
        for c in cand:
            try:
                df = yf.download(c, period="1y", interval="1d", progress=False)
                if len(df) > best_len:
                    best_len = len(df)
                    best = c
            except Exception:
                pass
        return best

    # 其他：原樣嘗試（例如 0050.TW、或國際代碼）
    return s


def calc_vwap(df: pd.DataFrame, window=None):
    """
    計算 VWAP：
    - 典型價 TP = (High + Low + Close)/3
    - 全期間 VWAP：cum(TP*Volume)/cum(Volume)
    - 滾動 VWAP（window 天）：rolling_sum(TP*V)/rolling_sum(V)
    """
    out = df.copy()
    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    vol = out["Volume"].replace(0, np.nan)  # 避免除以零
    out["VWAP_all"] = (tp * vol).cumsum() / vol.cumsum()

    if window is not None:
        num = (tp * vol).rolling(window).sum()
        den = vol.rolling(window).sum()
        out[f"VWAP_{window}"] = num / den
    return out


def volume_profile(df: pd.DataFrame, bins=40):
    """
    以日 K 近似 Volume Profile（籌碼分布）：
    - 將每日成交量在 [Low, High] 區間內均勻分配到直方圖
    - 回傳：bin 中心價位與該價位累計量
    """
    lo = df["Low"].min()
    hi = df["High"].max()
    if lo == hi:
        lo *= 0.99
        hi *= 1.01
    edges = np.linspace(lo, hi, bins + 1)
    vp = np.zeros(bins)

    for _low, _high, _vol in zip(df["Low"].values, df["High"].values, df["Volume"].values):
        if pd.isna(_low) or pd.isna(_high) or pd.isna(_vol):
            continue
        if _high <= _low:
            idx = np.searchsorted(edges, _low, side="right") - 1
            if 0 <= idx < bins:
                vp[idx] += _vol
            continue
        # 找到覆蓋的 bin 範圍
        start = np.searchsorted(edges, _low, side="right") - 1
        end = np.searchsorted(edges, _high, side="right") - 1
        start = max(0, start)
        end = min(bins - 1, end)
        if end < start:
            continue
        span = end - start + 1
        # 均分該日成交量到覆蓋的 bins（簡化）
        vp[start : end + 1] += _vol / span

    centers = (edges[:-1] + edges[1:]) / 2.0
    return pd.DataFrame({"price": centers, "volume": vp})


def infer_sr_levels(vp_df: pd.DataFrame, last_price: float, top_k=3):
    """
    依籌碼分布估算支撐/壓力：
    - 取「量能較大的價位」分別在現價上下各挑 top_k 個作為支撐/壓力參考
    """
    below = vp_df[vp_df["price"] <= last_price].copy()
    above = vp_df[vp_df["price"] >= last_price].copy()

    below = below.sort_values("volume", ascending=False).head(top_k)
    above = above.sort_values("volume", ascending=False).head(top_k)

    support_levels = sorted(below["price"].round(2).tolist(), reverse=True)
    resistance_levels = sorted(above["price"].round(2).tolist())
    return support_levels, resistance_levels


def plot_candle_with_vwap(df: pd.DataFrame, support_levels, resistance_levels, title=""):
    """
    繪製 K 線 + 成交量 + VWAP + 支撐/壓力
    """
    fig = go.Figure()

    # K 線
    fig.add_trace(go.Candlestick(
        x=df.index,
        open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"],
        name="K", showlegend=True
    ))

    # VWAP 全期
    if "VWAP_all" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["VWAP_all"], mode="lines", name="VWAP (All)", line=dict(width=1.6)
        ))

    # VWAP 20
    if "VWAP_20" in df.columns:
        fig.add_trace(go.Scatter(
            x=df.index, y=df["VWAP_20"], mode="lines", name="VWAP (20)", line=dict(width=1.2, dash="dot")
        ))

    # 成交量（副圖用 bar 疊在下方 axis2）
    fig.add_trace(go.Bar(
        x=df.index, y=df["Volume"], name="Volume", marker=dict(opacity=0.4), yaxis="y2"
    ))

    # 支撐/壓力線
    for lv in support_levels:
        fig.add_hline(y=lv, line=dict(dash="dot", width=1), annotation_text=f"支撐 {lv}", annotation_position="right")
    for lv in resistance_levels:
        fig.add_hline(y=lv, line=dict(dash="dash", width=1), annotation_text=f"壓力 {lv}", annotation_position="right")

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
    """
    繪製籌碼分布（價量直方圖，橫向；搭配現價垂線）
    """
    # 垂直 bar chart（價在 y 軸）
    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=vp_df["volume"],
        y=vp_df["price"],
        orientation="h",
        name="Volume by Price",
        opacity=0.6
    ))

    fig.add_hline(y=last_price, line=dict(color="red", width=1.5), annotation_text=f"現價 {last_price:.2f}", annotation_position="right")

    fig.update_layout(
        title="籌碼分布（Volume Profile）",
        xaxis=dict(title="Volume"),
        yaxis=dict(title="Price"),
        margin=dict(l=10, r=10, t=40, b=10),
        showlegend=False,
        height=500
    )
    return fig


# =========================
# 側邊欄輸入
# =========================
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
    # 主要：日資料
    df_day = yf.download(ticker, period=period, interval="1d", progress=False)
    if df_day.empty:
        st.error("抓不到此代號的歷史資料，請確認代號或市場 (.TW / .TWO)。")
        st.stop()

    # 近5日 30 分K（可選）
    df_30m = None
    if use_intraday:
        df_30m = yf.download(ticker, period="5d", interval="30m", progress=False)
        if df_30m is not None and not df_30m.empty:
            last_bar = df_30m.index.tz_convert(TPE_TZ)[-1]
            st.caption(f"近5日 30分K 最新時間：{last_bar.strftime('%Y-%m-%d %H:%M %Z')}")

    # 計算 VWAP
    df_day = calc_vwap(df_day, window=20)
    last_price = float(df_day["Close"].iloc[-1])

    # 籌碼分布
    vp = volume_profile(df_day, bins=bins)
    support_lv, resist_lv = infer_sr_levels(vp, last_price, top_k=3)

    # 顯示基本資訊
    with col1:
        st.subheader(f"{ticker} 走勢圖（{period}）")
        fig_candle = plot_candle_with_vwap(
            df_day, support_lv, resist_lv,
            title=f"{ticker}｜K線 + VWAP + 支撐/壓力"
        )
        st.plotly_chart(fig_candle, use_container_width=True)

        if df_30m is not None and not df_30m.empty:
            st.subheader(f"{ticker} 近5日 30分K（觀察短線變化）")
            df_30m2 = calc_vwap(df_30m, window=20)
            fig_i = plot_candle_with_vwap(df_30m2, [], [], title=f"{ticker}｜30分K + VWAP")
            st.plotly_chart(fig_i, use_container_width=True)

    with col2:
        st.subheader("籌碼與價位參考")
        st.markdown(f"**現價**：`{last_price:.2f}`")
        st.markdown(
            f"- **主要支撐（籌碼大、在現價下）**：{', '.join(map(lambda x: f'{x:.2f}', support_lv)) if support_lv else '—'}\n"
            f"- **主要壓力（籌碼大、在現價上）**：{', '.join(map(lambda x: f'{x:.2f}', resist_lv)) if resist_lv else '—'}"
        )

        fig_vp = plot_volume_profile(vp, last_price)
        st.plotly_chart(fig_vp, use_container_width=True, height=500)

    st.info(
        "說明：\n"
        "- **VWAP (All)** 反映整段期間的主力平均成本；**VWAP (20)** 近似短期成本。\n"
        "- **籌碼分布**量能大的價位，若在現價之上常成為**壓力區**；在現價之下常成為**支撐區**。\n"
        "- 免費資料延遲、日線近似度有限；若需更精準的即時/分K籌碼，請串接即時行情 API。"
    )

except Exception as e:
    st.error(f"讀取或繪圖發生錯誤：{e}")

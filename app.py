# app.py
import re
import time
from datetime import date, timedelta, timezone

import numpy as np
import pandas as pd
import streamlit as st
import yfinance as yf
import plotly.graph_objs as go

st.set_page_config(page_title="台股｜籌碼分布 + VWAP + 支撐/壓力", layout="wide")
st.title("台股｜籌碼分布 + VWAP + 支撐/壓力 協助判斷進出場")
st.caption("資料來源：Yahoo Finance（免費來源僅供教學/參考）｜時區：Asia/Taipei")

TPE_TZ = timezone(timedelta(hours=8))
NEEDED = ["Open", "High", "Low", "Close", "Volume"]

# ---------- 欄位正規化（關鍵補丁） ----------
def _normalize_ohlcv_columns(df: pd.DataFrame) -> pd.DataFrame:
    """把各種 yfinance 回傳形態整理成單層標準 OHLCV。"""
    if df is None or df.empty:
        return pd.DataFrame()

    # 若是 MultiIndex 欄位，嘗試展開 / 擷取子層
    if isinstance(df.columns, pd.MultiIndex):
        # 嘗試把第一層當欄位名
        try:
            df1 = df.copy()
            df1.columns = [c[0] for c in df1.columns]
            if set(NEEDED).issubset(df1.columns):
                df = df1
        except Exception:
            pass

        # 若還不行，嘗試把第二層當欄位名
        if isinstance(df.columns, pd.MultiIndex):
            try:
                df2 = df.copy()
                df2.columns = [c[-1] for c in df2.columns]
                if set(NEEDED).issubset(df2.columns):
                    df = df2
            except Exception:
                pass

        # 若仍是 MultiIndex，逐層切片尋找包含 OHLCV 的子表
        if isinstance(df.columns, pd.MultiIndex):
            for lvl in range(df.columns.nlevels):
                keys = list({c[lvl] for c in df.columns})
                for key in keys:
                    try:
                        sub = df.xs(key, axis=1, level=lvl)
                        if isinstance(sub, pd.DataFrame):
                            sub_norm = _normalize_ohlcv_columns(sub)
                            if not sub_norm.empty and set(NEEDED).issubset(sub_norm.columns):
                                return sub_norm[NEEDED].dropna()
                    except Exception:
                        pass

    # 至此應為單層欄位：統一大小寫，並允許 Adj Close 代打 Close
    out = df.copy()
    current_cols = {str(c): str(c) for c in out.columns}
    lower_map = {str(c).lower(): str(c) for c in out.columns}
    rename_map = {}
    for std in NEEDED:
        low = std.lower()
        if std in out.columns:
            rename_map[std] = std
        elif low in lower_map:
            rename_map[lower_map[low]] = std
        elif std == "Close" and "Adj Close" in out.columns:
            rename_map["Adj Close"] = "Close"

    if rename_map:
        out = out.rename(columns=rename_map)

    if not set(NEEDED).issubset(out.columns):
        return pd.DataFrame()

    return out[NEEDED].dropna()

def load_ohlcv(ticker: str, period: str, interval: str) -> pd.DataFrame:
    raw = yf.download(ticker, period=period, interval=interval, progress=False)
    return _normalize_ohlcv_columns(raw)

# ---------- 代號解析 ----------
def resolve_ticker(user_input: str):
    """輸入 4 碼→自動嘗試 .TW/.TWO；已含市場後綴則直接用。"""
    s = user_input.strip().upper()
    if s.endswith(".TW") or s.endswith(".TWO"):
        return s
    if re.fullmatch(r"\d{4}", s):
        candidates = [f"{s}.TW", f"{s}.TWO"]
        best, best_len = None, -1
        for c in candidates:
            try:
                df = load_ohlcv(c, period="1y", interval="1d")
                if isinstance(df, pd.DataFrame) and len(df) > best_len:
                    best, best_len = c, len(df)
            except Exception:
                pass
        return best
    return s  # 例如 0050.TW

# ---------- 指標計算 ----------
def calc_vwap(df: pd.DataFrame, window=None):
    out = df.copy()
    tp = (out["High"] + out["Low"] + out["Close"]) / 3.0
    vol = out["Volume"].replace(0, np.nan)
    out["VWAP_all"] = (tp * vol).cumsum() / vol.cumsum()
    if window is not None and window > 0:
        num = (tp * vol).rolling(window).sum()
        den = vol.rolling(window).sum()
        out[f"VWAP_{window}"] = num / den
    return out

def volume_profile(df: pd.DataFrame, bins=40):
    """以日K近似 Volume Profile：把每日成交量均分到 [Low, High] 覆蓋的 bins。"""
    lo = float(df["Low"].min())
    hi = float(df["High"].max())
    if lo >= hi:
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
        vp[start:end + 1] += _vol / span

    centers = (edges[:-1] + edges[1:]) / 2.0
    return pd.DataFrame({"price": centers, "volume": vp})

def infer_sr_levels(vp_df: pd.DataFrame, last_price: float, top_k=3):
    below = vp_df.loc[vp_df["price"] <= last_price].sort_values("volume", ascending=False).head(top_k)
    above = vp_df.loc[vp_df["price"] >= last_price].sort_values("volume", ascending=False).head(top_k)
    support_levels = sorted([float(x) for x in below["price"].round(2).tolist()], reverse=True)
    resistance_levels = sorted([float(x) for x in above["price"].round(2).tolist()])
    return support_levels, resistance_levels

# ---------- 繪圖 ----------
def plot_candle_with_vwap(df: pd.DataFrame, support_levels, resistance_levels, title=""):
    fig = go.Figure()
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["Open"], high=df["High"], low=df["Low"], close=df["Close"], name="K"
    ))
    if "VWAP_all" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP_all"], mode="lines",
                                 name="VWAP (All)", line=dict(width=1.6)))
    if "VWAP_20" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["VWAP_20"], mode="lines",
                                 name="VWAP (20)", line=dict(width=1.2, dash="dot")))
    fig.add_trace(go.Bar(x=df.index, y=df["Volume"], name="Volume",
                         marker=dict(opacity=0.4), yaxis="y2"))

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
        margin=dict(l=10, r=10, t=90, b=10),
        yaxis=dict(title="Price"),
        yaxis2=dict(title="Volume", overlaying="y", side="right", showgrid=False)
    )
    return fig

def plot_volume_profile(vp_df: pd.DataFrame, last_price: float):
    fig = go.Figure()
    fig.add_trace(go.Bar(
        x=vp_df["volume"], y=vp_df["price"], orientation="h",
        name="Volume by Price", opacity=0.6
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

# ---------- UI ----------
with st.sidebar:
    st.header("查詢設定")
    user_input = st.text_input("輸入台股代號（例：2330 或 2330.TW / 6488.TWO）", value="3313")

    mode = st.radio("歷史資料來源", ["預設區間", "自訂日期"], horizontal=True, index=0)
    if mode == "預設區間":
        period = st.selectbox("預設區間", ["6mo", "1y", "2y"], index=1)
        start_date, end_date = None, None
    else:
        today = date.today()
        default_start = today - timedelta(days=365)
        start_date = st.date_input("開始日期", value=default_start)
        end_date   = st.date_input("結束日期",  value=today)
        period = None  # 不用 period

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
    if mode == "預設區間":
        df_day = load_ohlcv(ticker, period=period, interval="1d")
    else:
        # yfinance: end 是「不含此日」的右開區間，+1 天避免少一天
        end_plus = (pd.to_datetime(end_date) + pd.Timedelta(days=1)).date()
        raw = yf.download(ticker, start=start_date, end=end_plus, interval="1d", progress=False)
        df_day = _normalize_ohlcv_columns(raw)
    if df_day.empty:
        st.error("抓不到標準 OHLCV 日資料（可能來源為多層欄或欄名不一致）。請確認代號或稍後再試。")
        st.stop()

    # 近5日 30分K（可選）
    df_30m = None
    if bool(use_intraday):
        tmp = load_ohlcv(ticker, period="5d", interval="30m")
        if isinstance(tmp, pd.DataFrame) and not tmp.empty:
            df_30m = tmp
            idx = df_30m.index
            if getattr(idx, "tz", None) is not None:
                last_bar = idx.tz_convert(TPE_TZ)[-1]
                st.caption(f"近5日 30分K 最新時間：{last_bar.strftime('%Y-%m-%d %H:%M %Z')}")

    # 指標
    df_day = calc_vwap(df_day, window=20)
    last_price = float(df_day["Close"].iloc[-1])

    vp = volume_profile(df_day, bins=bins)
    support_lv, resist_lv = infer_sr_levels(vp, last_price, top_k=3)

    # 圖表
    with col1:
        st.subheader(f"{ticker} 走勢圖（{period}）")
        fig_candle = plot_candle_with_vwap(df_day, support_lv, resist_lv,
                                           title=f"{ticker}｜K線 + VWAP + 支撐/壓力")
        st.plotly_chart(fig_candle, use_container_width=True)

        if isinstance(df_30m, pd.DataFrame) and not df_30m.empty:
            st.subheader(f"{ticker} 近5日 30分K（觀察短線變化）")
            df_30m2 = calc_vwap(df_30m, window=20)
            fig_i = plot_candle_with_vwap(df_30m2, [], [], title=f"{ticker}｜30分K + VWAP")
            st.plotly_chart(fig_i, use_container_width=True)

    with col2:
        st.subheader("籌碼與價位參考")
        st.markdown(f"**現價**：`{last_price:.2f}`")
        sup_txt = ", ".join(f"{x:.2f}" for x in support_lv) if len(support_lv) > 0 else "—"
        res_txt = ", ".join(f"{x:.2f}" for x in resist_lv) if len(resist_lv) > 0 else "—"
        st.markdown(f"- **主要支撐（籌碼大、在現價下）**：{sup_txt}\n- **主要壓力（籌碼大、在現價上）**：{res_txt}")

        fig_vp = plot_volume_profile(vp, last_price)
        st.plotly_chart(fig_vp, use_container_width=True)

    st.info(
    "說明：\n"
    "- **VWAP (All)**：整段期間的成交量加權平均價，代表長期市場大部分人的平均成本。  \n"
    "- **VWAP (20)**：最近 20 日的成交量加權平均價，代表短期市場的平均成本。  \n"
    "       股價高於 VWAP → 多數人獲利，市場情緒偏多。  \n"
    "       股價低於 VWAP → 多數人套牢，市場情緒偏空。  \n"
    "- **Volume 成交量**：用來驗證趨勢是否有力。  \n"
    "       價漲量增 → 漲勢可信。  \n"
    "       價漲量縮 → 可能是假突破。  \n"
    "       價跌量增 → 賣壓沉重。  \n"
    "       價跌量縮 → 可能接近止跌。  \n"
    "- **籌碼分布**：不同價位的成交量累積，量能大的價位常形成關鍵壓力/支撐。  \n"
    "       在現價之上 → 解套賣壓，形成壓力區。  \n"
    "       在現價之下 → 投資人護盤，形成支撐區。  \n"
    "- **價位分箱數 (Bins)**：將股價區間切成多個區間，統計各區間的成交量。  \n"
    "       分箱數少（例如 20） → 每格較寬，圖表粗略，適合看大方向。  \n"
    "       分箱數多（例如 80） → 每格較窄，圖表細緻，適合觀察精細籌碼集中區。  \n"
)




except Exception as e:
    st.error(f"讀取或繪圖發生錯誤：{e}")

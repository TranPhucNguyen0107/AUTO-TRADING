"""
Chuẩn hóa toán học 1:1 với TradingView Pine Script v6 (Strategy.txt):
- Wilder's RMA (ATR, ADX, RSI)
- Supertrend (khóa dải băng chuẩn Pine ta.supertrend)
- HTF 1H Non-Repainting (shift(1) + merge_asof backward)
- Pivot High / Low (xác nhận tại nến i cho đỉnh/đáy tại i - swingLen)
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def wilder_rma(values: np.ndarray, length: int) -> np.ndarray:
    """Wilder's RMA giống hệt ta.rma() của TradingView (mồi bằng SMA của length phần tử đầu)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out

    # Tìm vị trí đầu tiên có đủ `length` giá trị không phải NaN liên tiếp
    alpha = 1.0 / length
    first_valid = -1
    count = 0
    for i in range(n):
        if np.isnan(values[i]):
            count = 0
        else:
            count += 1
            if count == length:
                first_valid = i
                break

    if first_valid == -1:
        return out

    out[first_valid] = np.mean(values[first_valid - length + 1 : first_valid + 1])
    for i in range(first_valid + 1, n):
        v = values[i]
        if np.isnan(v):
            out[i] = out[i - 1]
        else:
            out[i] = alpha * v + (1.0 - alpha) * out[i - 1]
    return out


def tv_ema(values: np.ndarray, length: int) -> np.ndarray:
    """EMA chuẩn TradingView (alpha = 2 / (length + 1), mồi bằng SMA)."""
    n = len(values)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out

    alpha = 2.0 / (length + 1.0)
    first_valid = -1
    count = 0
    for i in range(n):
        if np.isnan(values[i]):
            count = 0
        else:
            count += 1
            if count == length:
                first_valid = i
                break
    if first_valid == -1:
        return out

    out[first_valid] = np.mean(values[first_valid - length + 1 : first_valid + 1])
    for i in range(first_valid + 1, n):
        v = values[i]
        out[i] = out[i - 1] if np.isnan(v) else (alpha * v + (1.0 - alpha) * out[i - 1])
    return out


def compute_true_range(high: np.ndarray, low: np.ndarray, close: np.ndarray) -> np.ndarray:
    n = len(close)
    tr = np.empty(n, dtype=np.float64)
    tr[0] = high[0] - low[0]
    prev_close = close[:-1]
    tr[1:] = np.maximum(
        high[1:] - low[1:],
        np.maximum(np.abs(high[1:] - prev_close), np.abs(low[1:] - prev_close)),
    )
    return tr


def compute_atr(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int) -> np.ndarray:
    tr = compute_true_range(high, low, close)
    return wilder_rma(tr, length)


def compute_adx(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """Tính ADX khớp ta.dmi(adxLen, adxLen) của TradingView."""
    n = len(close)
    tr = compute_true_range(high, low, close)
    up = np.zeros(n, dtype=np.float64)
    down = np.zeros(n, dtype=np.float64)
    up[1:] = high[1:] - high[:-1]
    down[1:] = low[:-1] - low[1:]

    plus_dm = np.where((up > down) & (up > 0.0), up, 0.0)
    minus_dm = np.where((down > up) & (down > 0.0), down, 0.0)

    trur = wilder_rma(tr, length)
    plus_rma = wilder_rma(plus_dm, length)
    minus_rma = wilder_rma(minus_dm, length)

    with np.errstate(divide="ignore", invalid="ignore"):
        plus_di = np.where(trur > 0, 100.0 * plus_rma / trur, 0.0)
        minus_di = np.where(trur > 0, 100.0 * minus_rma / trur, 0.0)
        di_sum = plus_di + minus_di
        dx = np.where(di_sum > 0, 100.0 * np.abs(plus_di - minus_di) / di_sum, 0.0)

    dx[: length - 1] = np.nan
    return wilder_rma(dx, length)


def compute_rsi(close: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(close)
    diff = np.zeros(n, dtype=np.float64)
    diff[1:] = close[1:] - close[:-1]
    gain = np.where(diff > 0.0, diff, 0.0)
    loss = np.where(diff < 0.0, -diff, 0.0)
    gain[0] = np.nan
    loss[0] = np.nan
    avg_gain = wilder_rma(gain, length)
    avg_loss = wilder_rma(loss, length)
    with np.errstate(divide="ignore", invalid="ignore"):
        rs = np.where(avg_loss == 0.0, np.inf, avg_gain / avg_loss)
        rsi = np.where(np.isinf(rs), 100.0, 100.0 - (100.0 / (1.0 + rs)))
    return rsi


def compute_supertrend(
    high: np.ndarray,
    low: np.ndarray,
    close: np.ndarray,
    atr_len: int = 10,
    factor: float = 3.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Khớp 1:1 ta.supertrend(factor, atr_len) của TradingView:
    st_dir = -1 (Xanh / Bull), st_dir = +1 (Đỏ / Bear).
    Trả về (st_val, st_dir, atr).
    """
    n = len(close)
    atr = compute_atr(high, low, close, atr_len)
    hl2 = (high + low) * 0.5
    raw_upper = hl2 + factor * atr
    raw_lower = hl2 - factor * atr

    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    st_val = np.full(n, np.nan, dtype=np.float64)
    st_dir = np.ones(n, dtype=np.int8)  # mặc định +1 (bear)

    for i in range(n):
        if np.isnan(atr[i]):
            continue
        if i == 0 or np.isnan(upper[i - 1]):
            upper[i] = raw_upper[i]
            lower[i] = raw_lower[i]
            st_dir[i] = 1
            st_val[i] = upper[i]
            continue

        prev_lower = lower[i - 1]
        prev_upper = upper[i - 1]
        prev_close = close[i - 1]
        prev_st = st_val[i - 1]

        lo = raw_lower[i]
        up = raw_upper[i]

        lower[i] = lo if (lo > prev_lower or prev_close < prev_lower) else prev_lower
        upper[i] = up if (up < prev_upper or prev_close > prev_upper) else prev_upper

        if prev_st == prev_upper:
            st_dir[i] = -1 if close[i] > upper[i] else 1
        else:
            st_dir[i] = 1 if close[i] < lower[i] else -1

        st_val[i] = lower[i] if st_dir[i] == -1 else upper[i]

    return st_val, st_dir, atr


def compute_pivots(high: np.ndarray, low: np.ndarray, swing_len: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """
    Xác nhận Pivot High / Low tại nến `i` cho đỉnh/đáy tại `p = i - swing_len`.
    high[p] >= swing_len nến trái và > swing_len nến phải (khớp Pine ta.pivothigh).
    """
    n = len(high)
    ph = np.full(n, np.nan, dtype=np.float64)
    pl = np.full(n, np.nan, dtype=np.float64)
    L = swing_len
    if n < 2 * L + 1:
        return ph, pl

    for i in range(2 * L, n):
        p = i - L
        hp = high[p]
        if hp >= np.max(high[p - L : p]) and hp > np.max(high[p + 1 : i + 1]):
            ph[i] = hp
        lp = low[p]
        if lp <= np.min(low[p - L : p]) and lp < np.min(low[p + 1 : i + 1]):
            pl[i] = lp

    return ph, pl


def compute_htf_features(
    df_15m: pd.DataFrame,
    htf_minutes: int = 60,
    st_atr_len: int = 10,
    st_factor: float = 3.0,
    htf_ema_len: int = 200,
) -> pd.DataFrame:
    """
    Resample M15 -> HTF (mặc định 1H), tính EMA(200) & Supertrend,
    sau đó shift(1) toàn bộ cột HTF trước khi merge_asof(..., direction='backward').
    Đảm bảo 100% Non-Repainting (0% lookahead).
    """
    tmp = df_15m[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    tmp["dt"] = pd.to_datetime(tmp["timestamp"], unit="ms", utc=True)
    tmp = tmp.set_index("dt")

    rule = f"{htf_minutes}min"
    htf = tmp.resample(rule, label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()

    h_close = htf["close"].to_numpy(dtype=np.float64)
    h_high = htf["high"].to_numpy(dtype=np.float64)
    h_low = htf["low"].to_numpy(dtype=np.float64)

    htf["htf_ema"] = tv_ema(h_close, htf_ema_len)
    _, htf_st_dir, htf_atr = compute_supertrend(h_high, h_low, h_close, st_atr_len, st_factor)
    htf["htf_st_dir"] = htf_st_dir.astype(np.float64)
    htf["htf_atr"] = htf_atr
    htf["htf_close"] = h_close

    # Độ dốc EMA 1H qua 3 nến 1H (chuẩn hóa theo ATR 1H)
    ema_s = pd.Series(htf["htf_ema"].values)
    htf["htf_ema_slope"] = ((ema_s - ema_s.shift(3)) / np.where(htf_atr > 0, htf_atr, np.nan)).values

    # BẮT BUỘC shift(1): Mọi nến M15 trong khung 14:00..14:45 chỉ đọc nến 1H 13:00 đã đóng
    shifted = htf[["htf_close", "htf_ema", "htf_st_dir", "htf_ema_slope"]].shift(1).reset_index()
    shifted["timestamp"] = (shifted["dt"].astype("int64") // 10**6).astype("int64")
    shifted = shifted.drop(columns=["dt"]).sort_values("timestamp")

    left = df_15m[["timestamp"]].sort_values("timestamp")
    merged = pd.merge_asof(left, shifted, on="timestamp", direction="backward")
    return merged


def enrich_indicators(df: pd.DataFrame, params: dict) -> pd.DataFrame:
    """Tính toàn bộ chỉ báo cốt lõi + phụ trợ ML cho 1 coin (0% lookahead)."""
    out = df.copy()
    high = out["high"].to_numpy(dtype=np.float64)
    low = out["low"].to_numpy(dtype=np.float64)
    close = out["close"].to_numpy(dtype=np.float64)
    vol = out["volume"].to_numpy(dtype=np.float64)

    st_atr_len = int(params["stAtrLen"])
    st_factor = float(params["stFactor"])
    adx_len = int(params["adxLen"])
    swing_len = int(params["swingLen"])
    htf_minutes = int(params.get("htfTf", "60"))
    htf_ema_len = int(params.get("htfEmaLen", 200))

    st_val, st_dir, atr = compute_supertrend(high, low, close, st_atr_len, st_factor)
    adx = compute_adx(high, low, close, adx_len)
    rsi = compute_rsi(close, 14)
    ph, pl = compute_pivots(high, low, swing_len)

    out["st_val"] = st_val
    out["st_dir"] = st_dir
    out["atr"] = atr
    out["adx"] = adx
    out["rsi"] = rsi
    out["ph"] = ph
    out["pl"] = pl

    # Volume rolling stats (0% lookahead)
    vol_s = pd.Series(vol)
    vol_ma20 = vol_s.rolling(20, min_periods=5).mean()
    vol_ma50 = vol_s.rolling(50, min_periods=10).mean()
    vol_std50 = vol_s.rolling(50, min_periods=10).std()
    out["vol_ratio_20"] = (vol_s / vol_ma20.replace(0, np.nan)).fillna(1.0).values
    out["vol_zscore_50"] = ((vol_s - vol_ma50) / vol_std50.replace(0, np.nan)).fillna(0.0).values
    out["prev_3bar_vol_ratio"] = (
        vol_s.shift(1).rolling(3, min_periods=1).mean() / vol_ma20.replace(0, np.nan)
    ).fillna(1.0).values

    # ADX slope 3 bars
    adx_s = pd.Series(adx)
    out["adx_slope_3"] = (adx_s - adx_s.shift(3)).fillna(0.0).values

    # HTF Non-Repainting
    htf_df = compute_htf_features(
        out,
        htf_minutes=htf_minutes,
        st_atr_len=st_atr_len,
        st_factor=st_factor,
        htf_ema_len=htf_ema_len,
    )
    for col in ("htf_close", "htf_ema", "htf_st_dir", "htf_ema_slope"):
        out[col] = htf_df[col].values

    return out

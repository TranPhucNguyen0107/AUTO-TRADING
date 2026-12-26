"""
PHA 1 — LM v3 Feature & Episodic Memory Extractor (80 Coins, 2018-2026, Zero-Lookahead)
Khớp 100% chiến lược Pine Script v6 K6-E5 (Khóa Kép 2H + Time-Decay 4h, TẮT T1 & T5).
Bổ sung đầy đủ:
  - Nhóm A: 40 features gốc (whipsaw, wall, extension, candle)
  - Nhóm B: Micro-structure & Liquidity (EMA dist ATR, BB squeeze, fake breakout count, wick reject, vol trend)
  - Nhóm C: BTC Leader Context (ST/EMA1H/4H alignment, BTC returns, relative strength vs BTC)
  - Nhóm D: Market Breadth 80 Coins (% ST aligned, % EMA200 aligned, median ret, median chop, vol regime)
  - Nhóm E: Derivatives 80 Coins (Funding z-score, OI delta 1h/4h/24h, TopTrader vs Retail L/S divergence, Taker ratio)
  - Nhóm F: Macro Calendar (FOMC/CPI 2018-2026 window)
  - Nhóm G: Online Failure Memory & Signal Clustering (strictly exit_ts <= entry_ts)
  - Nhóm H: Causal 8-Year Episodic k-NN SL Memory (Top-35 nearest historical trades with exit_ts < entry_ts)
  - Multi-Task Failure Mode Labels (whipsaw, wall_exhaust, btc_headwind, crowd_squeeze)
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
BOT_DIR = DATA_DIR / "bitget_demo_bot"
DERIV_DIR = DATA_DIR / "derivatives" / "merged_15m"
MACRO_PATH = DATA_DIR / "derivatives" / "macro_events_2018_2026.parquet"
OUT_DIR = DATA_DIR / "sl_filter_ai"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def _resample_ohlcv(df_15m: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df_15m.copy()
    d["dt"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    d = d.set_index("dt")
    agg = d.resample(rule, label="left", closed="left").agg({
        "timestamp": "first",
        "open": "first",
        "high": "max",
        "low": "min",
        "close": "last",
        "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    agg["timestamp"] = agg["timestamp"].astype(np.int64)
    return agg.reset_index(drop=True)


def _calc_chop(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(cl)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return out
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = cl[0]
    prev_c[1:] = cl[:-1]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    tr_sum = pd.Series(tr).rolling(length).sum().to_numpy(dtype=np.float64)
    hi_max = pd.Series(hi).rolling(length).max().to_numpy(dtype=np.float64)
    lo_min = pd.Series(lo).rolling(length).min().to_numpy(dtype=np.float64)
    rng = hi_max - lo_min
    valid = (rng > 1e-12) & (tr_sum > 1e-12)
    out[valid] = 100.0 * np.log10(tr_sum[valid] / rng[valid]) / np.log10(float(length))
    return out


def _calc_adx(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, length: int = 14) -> np.ndarray:
    n = len(cl)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= length * 2:
        return out
    up = np.diff(hi, prepend=hi[0])
    dn = -np.diff(lo, prepend=lo[0])
    plus_dm = np.where((up > dn) & (up > 0), up, 0.0)
    minus_dm = np.where((dn > up) & (dn > 0), dn, 0.0)
    prev_c = np.empty(n, dtype=np.float64)
    prev_c[0] = cl[0]
    prev_c[1:] = cl[:-1]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    alpha = 1.0 / length
    tr_s = pd.Series(tr).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    p_s = pd.Series(plus_dm).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    m_s = pd.Series(minus_dm).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    p_di = np.where(tr_s > 1e-12, 100.0 * p_s / tr_s, 0.0)
    m_di = np.where(tr_s > 1e-12, 100.0 * m_s / tr_s, 0.0)
    denom = p_di + m_di
    dx = np.where(denom > 1e-12, 100.0 * np.abs(p_di - m_di) / denom, 0.0)
    adx = pd.Series(dx).ewm(alpha=alpha, adjust=False).mean().to_numpy()
    out[length * 2:] = adx[length * 2:]
    return out


def _coin_breadth_slice(parquet_path: str) -> pd.DataFrame:
    """Compute lightweight causal 15m breadth metrics for one coin."""
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_ema, pine_atr, pine_supertrend

    df = pd.read_parquet(parquet_path, columns=["timestamp", "high", "low", "close"])
    if len(df) < 300:
        return pd.DataFrame()
    df = df.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    ts = df["timestamp"].to_numpy(dtype=np.int64)

    _, st_dir, _ = pine_supertrend(hi, lo, cl, 3.0, 21)
    ema200 = pine_ema(cl, 200)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    chop = _calc_chop(hi, lo, cl, 14)

    ret_1h = np.zeros(len(cl), dtype=np.float32)
    ret_1h[4:] = (cl[4:] / np.maximum(cl[:-4], 1e-12) - 1.0).astype(np.float32)
    ret_4h = np.zeros(len(cl), dtype=np.float32)
    ret_4h[16:] = (cl[16:] / np.maximum(cl[:-16], 1e-12) - 1.0).astype(np.float32)

    out = pd.DataFrame({
        "timestamp": ts,
        "st_bull": (st_dir < 0).astype(np.float32),
        "above_e200": (cl > ema200).astype(np.float32),
        "ret_1h": np.clip(ret_1h, -0.5, 0.5),
        "ret_4h": np.clip(ret_4h, -0.8, 0.8),
        "chop_15m": np.nan_to_num(chop, nan=50.0).astype(np.float32),
        "vol_reg": np.clip(np.where(atr50 > 1e-12, atr14 / atr50, 1.0), 0.2, 4.0).astype(np.float32),
    })
    return out.iloc[210:]


def build_market_context(files: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build BTC context table and 80-coin Market Breadth table indexed by 15m timestamp."""
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_ema, pine_atr, pine_supertrend

    # 1. BTC Context
    btc_path = str(DATA_DIR / "BTC_USDT_15m.parquet")
    bdf = pd.read_parquet(btc_path).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    b1h = _resample_ohlcv(bdf, "1h")
    b4h = _resample_ohlcv(bdf, "4h")

    b_hi = bdf["high"].to_numpy(dtype=np.float64)
    b_lo = bdf["low"].to_numpy(dtype=np.float64)
    b_cl = bdf["close"].to_numpy(dtype=np.float64)
    b_ts = bdf["timestamp"].to_numpy(dtype=np.int64)
    b_ts_c = b_ts + 900_000

    _, b_st_dir, _ = pine_supertrend(b_hi, b_lo, b_cl, 3.0, 21)
    b_atr14 = pine_atr(b_hi, b_lo, b_cl, 14)
    b_atr50 = pine_atr(b_hi, b_lo, b_cl, 50)
    b_chop15 = _calc_chop(b_hi, b_lo, b_cl, 14)
    b_hi24 = pd.Series(b_hi).rolling(96).max().to_numpy()
    b_lo24 = pd.Series(b_lo).rolling(96).min().to_numpy()
    b_pos24 = (b_cl - b_lo24) / np.maximum(b_hi24 - b_lo24, 1e-9)

    b_cl1 = b1h["close"].to_numpy(dtype=np.float64)
    b_ema1 = pine_ema(b_cl1, 200)
    b_adx1 = _calc_adx(b1h["high"].to_numpy(dtype=np.float64), b1h["low"].to_numpy(dtype=np.float64), b_cl1, 14)
    b_ts1_c = b1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000

    b_cl4 = b4h["close"].to_numpy(dtype=np.float64)
    b_ema4 = pine_ema(b_cl4, 200)
    b_ts4_c = b4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000

    i1 = np.clip(np.searchsorted(b_ts1_c, b_ts_c, side="right") - 1, 0, len(b_cl1) - 1)
    i4 = np.clip(np.searchsorted(b_ts4_c, b_ts_c, side="right") - 1, 0, len(b_cl4) - 1)

    b_ret1h = np.zeros(len(b_cl), dtype=np.float64)
    b_ret1h[4:] = b_cl[4:] / np.maximum(b_cl[:-4], 1e-12) - 1.0
    b_ret4h = np.zeros(len(b_cl), dtype=np.float64)
    b_ret4h[16:] = b_cl[16:] / np.maximum(b_cl[:-16], 1e-12) - 1.0
    b_ret12h = np.zeros(len(b_cl), dtype=np.float64)
    b_ret12h[48:] = b_cl[48:] / np.maximum(b_cl[:-48], 1e-12) - 1.0

    btc_ctx = pd.DataFrame({
        "timestamp": b_ts,
        "btc_st_bull": np.where(b_st_dir < 0, 1.0, -1.0),
        "btc_1h_bull": np.where(b_cl1[i1] > b_ema1[i1], 1.0, -1.0),
        "btc_4h_bull": np.where(b_cl4[i4] > b_ema4[i4], 1.0, -1.0),
        "btc_ret_1h": b_ret1h,
        "btc_ret_4h": b_ret4h,
        "btc_ret_12h": b_ret12h,
        "btc_chop_15m": np.nan_to_num(b_chop15, nan=50.0),
        "btc_adx_1h": np.nan_to_num(b_adx1[i1], nan=20.0),
        "btc_pos_24h": np.nan_to_num(b_pos24, nan=0.5),
        "btc_vol_ratio": np.nan_to_num(np.where(b_atr50 > 1e-12, b_atr14 / b_atr50, 1.0), nan=1.0),
    })

    # 2. 80-coin Market Breadth
    t0 = time.time()
    parts = []
    with ProcessPoolExecutor(max_workers=12) as ex:
        for res in ex.map(_coin_breadth_slice, files):
            if len(res) > 0:
                parts.append(res)
    all_b = pd.concat(parts, ignore_index=True)
    breadth = all_b.groupby("timestamp", sort=True).agg(
        mkt_pct_st_bull=("st_bull", "mean"),
        mkt_pct_above_e200=("above_e200", "mean"),
        mkt_med_ret_1h=("ret_1h", "median"),
        mkt_med_ret_4h=("ret_4h", "median"),
        mkt_med_chop_15m=("chop_15m", "median"),
        mkt_med_vol_reg=("vol_reg", "median"),
    ).reset_index()
    print(f"  [CONTEXT] Built BTC + 80-coin Breadth ({len(breadth):,} bars) in {time.time()-t0:.1f}s", flush=True)
    return btc_ctx, breadth


def _load_deriv_arrays(coin: str, ts_m15_close: np.ndarray) -> dict[str, np.ndarray]:
    """Causal backward merge_asof of derivatives onto 15m bar close timestamps."""
    n = len(ts_m15_close)
    nan_arr = np.full(n, np.nan, dtype=np.float64)
    out = {
        "has_deriv": np.zeros(n, dtype=np.float64),
        "funding_rate": nan_arr.copy(),
        "funding_z30d": nan_arr.copy(),
        "oi_chg_1h": nan_arr.copy(),
        "oi_chg_4h": nan_arr.copy(),
        "oi_chg_24h": nan_arr.copy(),
        "log_ls_global": nan_arr.copy(),
        "log_ls_top": nan_arr.copy(),
        "smart_div": nan_arr.copy(),
        "log_taker": nan_arr.copy(),
        "log_taker_4h": nan_arr.copy(),
    }
    p = DERIV_DIR / f"{coin}_derivatives_15m.parquet"
    if not p.exists():
        return out
    ddf = pd.read_parquet(p).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    if len(ddf) < 20:
        return out

    # Pre-compute causal rolling derivatives indicators on the 15m derivatives grid
    if "funding_rate" in ddf.columns:
        fr = ddf["funding_rate"].astype(np.float64)
        mu = fr.rolling(2880, min_periods=96).mean()
        sd = fr.rolling(2880, min_periods=96).std().replace(0, np.nan)
        ddf["funding_z30d"] = ((fr - mu) / sd).clip(-6.0, 6.0)
    else:
        ddf["funding_rate"] = np.nan
        ddf["funding_z30d"] = np.nan

    if "sum_open_interest_value" in ddf.columns:
        oi = ddf["sum_open_interest_value"].astype(np.float64).replace(0, np.nan)
        ddf["oi_chg_1h"] = oi.pct_change(4).clip(-0.5, 0.5)
        ddf["oi_chg_4h"] = oi.pct_change(16).clip(-0.8, 0.8)
        ddf["oi_chg_24h"] = oi.pct_change(96).clip(-1.0, 2.0)
    else:
        ddf["oi_chg_1h"] = np.nan
        ddf["oi_chg_4h"] = np.nan
        ddf["oi_chg_24h"] = np.nan

    if "count_long_short_ratio" in ddf.columns:
        ddf["log_ls_global"] = np.log(ddf["count_long_short_ratio"].astype(np.float64).clip(0.05, 20.0))
    else:
        ddf["log_ls_global"] = np.nan

    if "sum_toptrader_long_short_ratio" in ddf.columns:
        ddf["log_ls_top"] = np.log(ddf["sum_toptrader_long_short_ratio"].astype(np.float64).clip(0.05, 20.0))
    else:
        ddf["log_ls_top"] = np.nan

    ddf["smart_div"] = ddf["log_ls_top"] - ddf["log_ls_global"]

    if "sum_taker_long_short_vol_ratio" in ddf.columns:
        lt = np.log(ddf["sum_taker_long_short_vol_ratio"].astype(np.float64).clip(0.05, 20.0))
        ddf["log_taker"] = lt
        ddf["log_taker_4h"] = lt.rolling(16, min_periods=4).mean()
    else:
        ddf["log_taker"] = np.nan
        ddf["log_taker_4h"] = np.nan

    left = pd.DataFrame({"ts": ts_m15_close})
    cols = [
        "ts", "funding_rate", "funding_z30d",
        "oi_chg_1h", "oi_chg_4h", "oi_chg_24h",
        "log_ls_global", "log_ls_top", "smart_div",
        "log_taker", "log_taker_4h",
    ]
    merged = pd.merge_asof(left, ddf[cols], on="ts", direction="backward", tolerance=3_600_000 * 4)
    has_d = (~merged["oi_chg_1h"].isna() | ~merged["log_ls_global"].isna()).astype(np.float64).to_numpy()
    out["has_deriv"] = has_d
    for c in cols[1:]:
        out[c] = merged[c].to_numpy(dtype=np.float64)
    return out


def process_one_coin_v3(args: tuple[str, pd.DataFrame, pd.DataFrame, np.ndarray]) -> list[dict]:
    parquet_path, btc_ctx, breadth_df, macro_ts = args
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False

    from config import StrategyConfig
    from strategy_k6e5 import (
        pine_ema, pine_sma, pine_atr, pine_rsi,
        pine_supertrend, pine_bos_series, TrailContext, update_position_sl,
    )

    coin = os.path.basename(parquet_path).replace("_USDT_15m.parquet", "")
    sym = f"{coin}/USDT"
    cfg = StrategyConfig()  # Exact Pine v6 K6-E5 (T1=False, T5=False, SL Long/Short 2.2%, Counter 4H 1.5%)

    df_15m = pd.read_parquet(parquet_path)
    if len(df_15m) < 1000:
        return []
    df_15m = df_15m.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)

    df_1h = _resample_ohlcv(df_15m, "1h")
    df_2h = _resample_ohlcv(df_15m, "2h")
    df_4h = _resample_ohlcv(df_15m, "4h")

    op = df_15m["open"].to_numpy(dtype=np.float64)
    hi = df_15m["high"].to_numpy(dtype=np.float64)
    lo = df_15m["low"].to_numpy(dtype=np.float64)
    cl = df_15m["close"].to_numpy(dtype=np.float64)
    vol = df_15m["volume"].to_numpy(dtype=np.float64)
    ts = df_15m["timestamp"].to_numpy(dtype=np.int64)
    ts_m15_close = ts + 900_000
    n = len(cl)

    dt_utc = pd.to_datetime(ts, unit="ms", utc=True)
    dow = dt_utc.dayofweek.to_numpy()
    hr = dt_utc.hour.to_numpy()

    # Core indicators
    st_val, st_dir, atr_core = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)
    ema50 = pine_ema(cl, 50)
    vol_ma = pine_sma(vol, cfg.vol_ma_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)
    bull_bos, bear_bos, _, _ = pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)

    # Whipsaw / sideway
    st_flip = np.zeros(n, dtype=np.float64)
    st_flip[1:] = (st_dir[1:] != st_dir[:-1]).astype(np.float64)
    st_flips_6h = pd.Series(st_flip).rolling(24).sum().to_numpy()
    st_flips_12h = pd.Series(st_flip).rolling(48).sum().to_numpy()
    st_flips_24h = pd.Series(st_flip).rolling(96).sum().to_numpy()

    bars_since_flip = np.zeros(n, dtype=np.float64)
    cnt = 0
    for k in range(1, n):
        cnt = 0 if st_flip[k] > 0 else cnt + 1
        bars_since_flip[k] = cnt

    above_e200 = (cl > ema200).astype(np.int8)
    e200_x = np.zeros(n, dtype=np.float64)
    e200_x[1:] = (above_e200[1:] != above_e200[:-1]).astype(np.float64)
    ema200_x_12h = pd.Series(e200_x).rolling(48).sum().to_numpy()
    ema200_x_24h = pd.Series(e200_x).rolling(96).sum().to_numpy()

    above_e50 = (cl > ema50).astype(np.int8)
    e50_x = np.zeros(n, dtype=np.float64)
    e50_x[1:] = (above_e50[1:] != above_e50[:-1]).astype(np.float64)
    ema50_x_12h = pd.Series(e50_x).rolling(48).sum().to_numpy()

    chop_15m = _calc_chop(hi, lo, cl, 14)
    adx_15m = _calc_adx(hi, lo, cl, 14)

    hi_12h = pd.Series(hi).rolling(48).max().to_numpy()
    lo_12h = pd.Series(lo).rolling(48).min().to_numpy()
    hi_24h = pd.Series(hi).rolling(96).max().to_numpy()
    lo_24h = pd.Series(lo).rolling(96).min().to_numpy()
    hi_48h = pd.Series(hi).rolling(192).max().to_numpy()
    lo_48h = pd.Series(lo).rolling(192).min().to_numpy()

    bar_rng = np.maximum(hi - lo, 1e-9)
    body_arr = np.abs(cl - op) / bar_rng
    avg_body_2h = pd.Series(body_arr).rolling(8).mean().to_numpy()

    path_12h = pd.Series(np.abs(np.diff(cl, prepend=cl[0]))).rolling(48).sum().to_numpy()
    disp_12h = np.abs(cl - np.roll(cl, 48))
    er_12h = np.where(path_12h > 1e-12, disp_12h / path_12h, 0.0)
    path_6h = pd.Series(np.abs(np.diff(cl, prepend=cl[0]))).rolling(24).sum().to_numpy()
    disp_6h = np.abs(cl - np.roll(cl, 24))
    er_6h = np.where(path_6h > 1e-12, disp_6h / path_6h, 0.0)

    # Nhóm B: Micro-structure, Liquidity & Squeeze (100% causal)
    ema_dist_atr = np.where(atr14 > 1e-12, np.abs(cl - ema200) / atr14, 0.0)
    cl_s = pd.Series(cl)
    bb_ma = cl_s.rolling(20).mean().to_numpy()
    bb_sd = cl_s.rolling(20).std().to_numpy()
    bb_width = np.where(bb_ma > 1e-12, (4.0 * bb_sd) / bb_ma, 0.0)
    bb_width_ma50 = pd.Series(bb_width).rolling(50).mean().to_numpy()
    bb_squeeze_ratio = np.where(bb_width_ma50 > 1e-12, bb_width / bb_width_ma50, 1.0)

    up_wick = (hi - np.maximum(op, cl)) / bar_rng
    dn_wick = (np.minimum(op, cl) - lo) / bar_rng
    up_wick_6b = pd.Series(up_wick).rolling(6).mean().to_numpy()
    dn_wick_6b = pd.Series(dn_wick).rolling(6).mean().to_numpy()

    # Fake breakout (sweep wick beyond prev 12h high/low then close back inside)
    prev_hi12 = pd.Series(hi_12h).shift(1).to_numpy()
    prev_lo12 = pd.Series(lo_12h).shift(1).to_numpy()
    fake_up = ((hi > prev_hi12) & (cl < prev_hi12)).astype(np.float64)
    fake_dn = ((lo < prev_lo12) & (cl > prev_lo12)).astype(np.float64)
    fake_up_24h = pd.Series(fake_up).rolling(96).sum().to_numpy()
    fake_dn_24h = pd.Series(fake_dn).rolling(96).sum().to_numpy()

    vol_6b = pd.Series(vol).rolling(6).mean().to_numpy()
    vol_24b = pd.Series(vol).rolling(24).mean().to_numpy()
    vol_trend_6b = np.where(vol_24b > 1e-12, vol_6b / vol_24b, 1.0)

    green_bar = (cl > op).astype(np.int8)
    red_bar = (cl < op).astype(np.int8)
    consec_green = np.zeros(n, dtype=np.float64)
    consec_red = np.zeros(n, dtype=np.float64)
    cg = cr = 0
    for k in range(n):
        cg = cg + 1 if green_bar[k] else 0
        cr = cr + 1 if red_bar[k] else 0
        consec_green[k] = cg
        consec_red[k] = cr

    ret_coin_4h = np.zeros(n, dtype=np.float64)
    ret_coin_4h[16:] = cl[16:] / np.maximum(cl[:-16], 1e-12) - 1.0
    ret_coin_12h = np.zeros(n, dtype=np.float64)
    ret_coin_12h[48:] = cl[48:] / np.maximum(cl[:-48], 1e-12) - 1.0

    # Align BTC context & Market Breadth by exact timestamp (causal: same bar close)
    ts_df = pd.DataFrame({"timestamp": ts})
    b_al = pd.merge_asof(ts_df, btc_ctx, on="timestamp", direction="backward", tolerance=900_000)
    m_al = pd.merge_asof(ts_df, breadth_df, on="timestamp", direction="backward", tolerance=900_000)

    # Align Derivatives (causal: <= bar close)
    deriv = _load_deriv_arrays(coin, ts_m15_close)

    # Align Macro Calendar (nearest event in [-1h, +72h])
    if len(macro_ts) > 0:
        idx_m = np.searchsorted(macro_ts, ts_m15_close, side="left")
        idx_next = np.clip(idx_m, 0, len(macro_ts) - 1)
        idx_prev = np.clip(idx_m - 1, 0, len(macro_ts) - 1)
        dt_next_h = (macro_ts[idx_next] - ts_m15_close) / 3_600_000.0
        dt_prev_h = (ts_m15_close - macro_ts[idx_prev]) / 3_600_000.0
        dt_next_h = np.where(dt_next_h >= 0, dt_next_h, 999.0)
        dt_prev_h = np.where(dt_prev_h >= 0, dt_prev_h, 999.0)
        hours_to_macro = np.minimum(np.minimum(dt_next_h, dt_prev_h), 72.0)
        is_macro_win_2h = ((dt_next_h <= 2.0) | (dt_prev_h <= 1.5)).astype(np.float64)
    else:
        hours_to_macro = np.full(n, 72.0)
        is_macro_win_2h = np.zeros(n)

    # HTF 1H / 2H / 4H
    hi_1h = df_1h["high"].to_numpy(dtype=np.float64)
    lo_1h = df_1h["low"].to_numpy(dtype=np.float64)
    cl_1h = df_1h["close"].to_numpy(dtype=np.float64)
    ema_1h = pine_ema(cl_1h, cfg.htf_ema_len)
    chop_1h = _calc_chop(hi_1h, lo_1h, cl_1h, 14)
    adx_1h = _calc_adx(hi_1h, lo_1h, cl_1h, 14)
    wall_hi_1h = pd.Series(hi_1h).rolling(24).max().to_numpy()
    wall_lo_1h = pd.Series(lo_1h).rolling(24).min().to_numpy()
    ts_1h_c = df_1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000

    hi_4h = df_4h["high"].to_numpy(dtype=np.float64)
    lo_4h = df_4h["low"].to_numpy(dtype=np.float64)
    cl_4h = df_4h["close"].to_numpy(dtype=np.float64)
    ema_4h = pine_ema(cl_4h, cfg.htf_ema_len)
    wall_hi_4h = pd.Series(hi_4h).rolling(20).max().to_numpy()
    wall_lo_4h = pd.Series(lo_4h).rolling(20).min().to_numpy()
    ts_4h_c = df_4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000

    hi_2h = df_2h["high"].to_numpy(dtype=np.float64)
    lo_2h = df_2h["low"].to_numpy(dtype=np.float64)
    cl_2h = df_2h["close"].to_numpy(dtype=np.float64)
    ts_2h_c = df_2h["timestamp"].to_numpy(dtype=np.int64) + 7_200_000
    st2h_val, st2h_dir, st2h_atr = pine_supertrend(hi_2h, lo_2h, cl_2h, cfg.trail_st_factor, cfg.trail_st_atr_len)
    dc_lo_2h = pd.Series(lo_2h).rolling(cfg.donchian_len).min().to_numpy(dtype=np.float64)
    dc_hi_2h = pd.Series(hi_2h).rolling(cfg.donchian_len).max().to_numpy(dtype=np.float64)

    idx_1h = np.searchsorted(ts_1h_c, ts_m15_close, side="right") - 1
    idx_2h = np.searchsorted(ts_2h_c, ts_m15_close, side="right") - 1
    idx_4h = np.searchsorted(ts_4h_c, ts_m15_close, side="right") - 1

    # Extract numpy views for BTC & Breadth
    b_st_bull_a = b_al["btc_st_bull"].fillna(0.0).to_numpy()
    b_1h_bull_a = b_al["btc_1h_bull"].fillna(0.0).to_numpy()
    b_4h_bull_a = b_al["btc_4h_bull"].fillna(0.0).to_numpy()
    b_ret1h_a = b_al["btc_ret_1h"].fillna(0.0).to_numpy()
    b_ret4h_a = b_al["btc_ret_4h"].fillna(0.0).to_numpy()
    b_ret12h_a = b_al["btc_ret_12h"].fillna(0.0).to_numpy()
    b_chop_a = b_al["btc_chop_15m"].fillna(50.0).to_numpy()
    b_adx1h_a = b_al["btc_adx_1h"].fillna(20.0).to_numpy()
    b_pos24_a = b_al["btc_pos_24h"].fillna(0.5).to_numpy()
    b_volr_a = b_al["btc_vol_ratio"].fillna(1.0).to_numpy()

    m_st_a = m_al["mkt_pct_st_bull"].fillna(0.5).to_numpy()
    m_e200_a = m_al["mkt_pct_above_e200"].fillna(0.5).to_numpy()
    m_r1h_a = m_al["mkt_med_ret_1h"].fillna(0.0).to_numpy()
    m_r4h_a = m_al["mkt_med_ret_4h"].fillna(0.0).to_numpy()
    m_chop_a = m_al["mkt_med_chop_15m"].fillna(50.0).to_numpy()
    m_vol_a = m_al["mkt_med_vol_reg"].fillna(1.0).to_numpy()

    fee_side = float(cfg.taker_fee_rate)
    pos = None
    trades = []

    for i in range(250, n - 1):
        i1, i2, i4 = int(idx_1h[i]), int(idx_2h[i]), int(idx_4h[i])
        if i1 < cfg.htf_ema_len + 12 or i4 < cfg.htf_ema_len + 5 or i2 < cfg.donchian_len:
            continue

        if pos is not None:
            hit = (lo[i] <= pos["active_sl"]) if pos["side"] == "long" else (hi[i] >= pos["active_sl"])
            if hit:
                ep, ex_px, ru = pos["entry_price"], pos["active_sl"], pos["risk_unit"]
                gr = (ex_px - ep) / ru if pos["side"] == "long" else (ep - ex_px) / ru
                fee_r = ((ep + ex_px) * fee_side) / ru
                net_r = gr - fee_r
                if not pos["trail_on"] and not pos["td_triggered"]:
                    exit_type = "sl"
                elif gr >= 0.5:
                    exit_type = "trail"
                else:
                    exit_type = "be"
                rec = pos["features"]
                rec["exit_ts"] = int(ts[i] + 900_000)
                rec["gross_r"] = float(gr)
                rec["fee_r"] = float(fee_r)
                rec["net_r"] = float(net_r)
                rec["max_r"] = float(pos["max_r"])
                rec["bars_held"] = int(pos["bars_held"])
                rec["exit_type"] = exit_type
                trades.append(rec)
                pos = None
                continue
            update_position_sl(
                pos, float(hi[i]), float(lo[i]), float(cl[i]),
                TrailContext(float(st2h_val[i2]), float(st2h_dir[i2]), float(st2h_atr[i2]), float(dc_lo_2h[i2]), float(dc_hi_2h[i2])),
                cfg,
            )
            continue

        if cfg.use_r3_wknd and dow[i] in (5, 6) and hr[i] >= 18:
            continue
        if not (bull_bos[i] or bear_bos[i]):
            continue
        if np.isnan(st_val[i]) or np.isnan(atr_core[i]) or np.isnan(ema200[i]) or np.isnan(ema_4h[i4]) or np.isnan(ema_1h[i1]):
            continue

        ok4_b, ok4_s = cl_4h[i4] > ema_4h[i4], cl_4h[i4] < ema_4h[i4]
        ok1_b, ok1_s = cl_1h[i1] > ema_1h[i1], cl_1h[i1] < ema_1h[i1]
        htf_b = (not cfg.use_htf_4h) or ((ok4_b or ok1_b) if cfg.use_htf_1h_or else ok4_b)
        htf_s = (not cfg.use_htf_4h) or ((ok4_s or ok1_s) if cfg.use_htf_1h_or else ok4_s)

        vr = (vol[i] / vol_ma[i]) if (not np.isnan(vol_ma[i]) and vol_ma[i] > 0) else 1.0
        m15vr = (atr14[i] / atr50[i]) if (not np.isnan(atr50[i]) and atr50[i] > 0) else np.nan
        br = max(hi[i] - lo[i], 1e-9)
        body_r = abs(cl[i] - op[i]) / br
        if cfg.use_vol_confirm and vr < cfg.min_vol_ratio:
            continue
        if cfg.use_body_filter and body_r < cfg.min_body_ratio:
            continue
        if cfg.use_squeeze_cap and (np.isnan(m15vr) or m15vr > cfg.max_m15_vol_ratio):
            continue

        side, sl, sl_dist = None, 0.0, 0.0
        opp_wick = 0.0
        ok4_flag, ok1_flag = 0, 0
        if bull_bos[i] and st_dir[i] < 0 and (not cfg.use_ema200_m15 or cl[i] > ema200[i]) and htf_b:
            opp_wick = (hi[i] - cl[i]) / br
            if cfg.use_opp_wick_flt and opp_wick > cfg.max_opp_wick_ratio:
                continue
            if cfg.use_rsi_filter and not np.isnan(rsi14[i]) and rsi14[i] > cfg.rsi_long_max:
                continue
            sl = float(st_val[i] - atr_core[i] * cfg.sl_buffer_atr)
            sl_dist = float(cl[i] - sl)
            sl_pct = sl_dist / cl[i] * 100.0
            cap = min(cfg.max_sl_long_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_b) else cfg.max_sl_long_pct
            if sl_dist < 2e-6 or (cfg.use_max_sl_pct and sl_pct > cap) or (cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct):
                continue
            side, ok4_flag, ok1_flag = "long", int(ok4_b), int(ok1_b)
        elif bear_bos[i] and st_dir[i] > 0 and (not cfg.use_ema200_m15 or cl[i] < ema200[i]) and htf_s:
            opp_wick = (cl[i] - lo[i]) / br
            if cfg.use_opp_wick_flt and opp_wick > cfg.max_opp_wick_ratio:
                continue
            if cfg.use_rsi_filter and not np.isnan(rsi14[i]) and rsi14[i] < cfg.rsi_short_min:
                continue
            sl = float(st_val[i] + atr_core[i] * cfg.sl_buffer_atr)
            sl_dist = float(sl - cl[i])
            sl_pct = sl_dist / cl[i] * 100.0
            cap = min(cfg.max_sl_short_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_s) else cfg.max_sl_short_pct
            if sl_dist < 2e-6 or (cfg.use_max_sl_pct and sl_pct > cap) or (cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct):
                continue
            side, ok4_flag, ok1_flag = "short", int(ok4_s), int(ok1_s)

        if side:
            next_op = float(op[i + 1])
            if (side == "long" and next_op <= sl) or (side == "short" and next_op >= sl):
                continue
            sgn = 1.0 if side == "long" else -1.0
            px = float(cl[i])
            ru = sl_dist

            r12 = max(hi_12h[i] - lo_12h[i], 1e-9)
            r24 = max(hi_24h[i] - lo_24h[i], 1e-9)
            r48 = max(hi_48h[i] - lo_48h[i], 1e-9)
            pos_12h = (px - lo_12h[i]) / r12 if side == "long" else (hi_12h[i] - px) / r12
            pos_24h = (px - lo_24h[i]) / r24 if side == "long" else (hi_24h[i] - px) / r24
            pos_48h = (px - lo_48h[i]) / r48 if side == "long" else (hi_48h[i] - px) / r48

            room_1h = ((wall_hi_1h[i1] - px) / ru) if side == "long" else ((px - wall_lo_1h[i1]) / ru)
            room_4h = ((wall_hi_4h[i4] - px) / ru) if side == "long" else ((px - wall_lo_4h[i4]) / ru)

            e200_slope_15m = sgn * (ema200[i] - ema200[i - 12]) / max(atr14[i], 1e-9)
            e200_slope_1h = sgn * (ema_1h[i1] - ema_1h[i1 - 10]) / max(ema_1h[i1] * 0.01, 1e-9)
            dist_e200_15m_r = sgn * (px - ema200[i]) / ru
            dist_e200_1h_r = sgn * (px - ema_1h[i1]) / ru
            dist_e200_4h_r = sgn * (px - ema_4h[i4]) / ru

            ret_3h_r = sgn * (px - cl[i - 12]) / ru
            ret_6h_r = sgn * (px - cl[i - 24]) / ru
            ret_12h_r = sgn * (px - cl[i - 48]) / ru
            rng_24h_atr = r24 / max(atr14[i], 1e-9)
            rng_24h_r = r24 / ru

            # Derivatives directional
            fr_raw = deriv["funding_rate"][i]
            fz_raw = deriv["funding_z30d"][i]
            ls_g = deriv["log_ls_global"][i]
            ls_t = deriv["log_ls_top"][i]
            sdiv = deriv["smart_div"][i]
            tk = deriv["log_taker"][i]
            tk4 = deriv["log_taker_4h"][i]

            feats = {
                "symbol": sym,
                "side": side,
                "is_long": int(side == "long"),
                "entry_ts": int(ts[i + 1]),
                "year": int(dt_utc[i].year),
                "hour_utc": int(hr[i]),
                "dow_utc": int(dow[i]),
                # Nhóm A (40 original features)
                "st_flips_6h": float(st_flips_6h[i]),
                "st_flips_12h": float(st_flips_12h[i]),
                "st_flips_24h": float(st_flips_24h[i]),
                "bars_since_flip": float(bars_since_flip[i]),
                "ema200_x_12h": float(ema200_x_12h[i]),
                "ema200_x_24h": float(ema200_x_24h[i]),
                "ema50_x_12h": float(ema50_x_12h[i]),
                "chop_15m": float(chop_15m[i]) if not np.isnan(chop_15m[i]) else 50.0,
                "chop_1h": float(chop_1h[i1]) if not np.isnan(chop_1h[i1]) else 50.0,
                "adx_15m": float(adx_15m[i]) if not np.isnan(adx_15m[i]) else 20.0,
                "adx_1h": float(adx_1h[i1]) if not np.isnan(adx_1h[i1]) else 20.0,
                "er_6h": float(er_6h[i]),
                "er_12h": float(er_12h[i]),
                "avg_body_2h": float(avg_body_2h[i]),
                "pos_12h": float(pos_12h),
                "pos_24h": float(pos_24h),
                "pos_48h": float(pos_48h),
                "room_1h_r": float(room_1h),
                "room_4h_r": float(room_4h),
                "rng_24h_atr": float(rng_24h_atr),
                "rng_24h_r": float(rng_24h_r),
                "dist_e200_15m_r": float(dist_e200_15m_r),
                "dist_e200_1h_r": float(dist_e200_1h_r),
                "dist_e200_4h_r": float(dist_e200_4h_r),
                "e200_slope_15m": float(e200_slope_15m),
                "e200_slope_1h": float(e200_slope_1h),
                "ret_3h_r": float(ret_3h_r),
                "ret_6h_r": float(ret_6h_r),
                "ret_12h_r": float(ret_12h_r),
                "ok_4h": ok4_flag,
                "ok_1h": ok1_flag,
                "sl_pct": float(sl_pct),
                "vol_ratio": float(vr),
                "body_ratio": float(body_r),
                "opp_wick_ratio": float(opp_wick),
                "rsi_aligned": float(rsi14[i] if side == "long" else (100.0 - rsi14[i])),
                "m15_vol_ratio": float(m15vr),
                # Nhóm B: Micro-structure & Liquidity
                "ema_dist_atr": float(ema_dist_atr[i]),
                "bb_width_20": float(bb_width[i]),
                "bb_squeeze_ratio": float(bb_squeeze_ratio[i]),
                "wick_reject_6b": float(up_wick_6b[i] if side == "long" else dn_wick_6b[i]),
                "fake_bo_24h": float(fake_up_24h[i] if side == "long" else fake_dn_24h[i]),
                "vol_trend_6b": float(vol_trend_6b[i]),
                "consec_same_bars": float(consec_green[i] if side == "long" else consec_red[i]),
                # Nhóm C: BTC Leader Context
                "btc_aligned_st": float(b_st_bull_a[i] * sgn),
                "btc_aligned_1h": float(b_1h_bull_a[i] * sgn),
                "btc_aligned_4h": float(b_4h_bull_a[i] * sgn),
                "btc_ret_1h_dir": float(b_ret1h_a[i] * sgn),
                "btc_ret_4h_dir": float(b_ret4h_a[i] * sgn),
                "btc_ret_12h_dir": float(b_ret12h_a[i] * sgn),
                "btc_chop_15m": float(b_chop_a[i]),
                "btc_adx_1h": float(b_adx1h_a[i]),
                "btc_pos_24h_dir": float(b_pos24_a[i] if side == "long" else (1.0 - b_pos24_a[i])),
                "btc_vol_ratio": float(b_volr_a[i]),
                "rel_str_btc_4h": float((ret_coin_4h[i] - b_ret4h_a[i]) * sgn),
                "rel_str_btc_12h": float((ret_coin_12h[i] - b_ret12h_a[i]) * sgn),
                # Nhóm D: Market Breadth 80 Coins
                "mkt_pct_st_aligned": float(m_st_a[i] if side == "long" else (1.0 - m_st_a[i])),
                "mkt_pct_e200_aligned": float(m_e200_a[i] if side == "long" else (1.0 - m_e200_a[i])),
                "mkt_med_ret_1h_dir": float(m_r1h_a[i] * sgn),
                "mkt_med_ret_4h_dir": float(m_r4h_a[i] * sgn),
                "mkt_med_chop_15m": float(m_chop_a[i]),
                "mkt_med_vol_reg": float(m_vol_a[i]),
                # Nhóm E: Derivatives (NaN preserved natively for GBDT when unavailable)
                "has_deriv": float(deriv["has_deriv"][i]),
                "funding_bps_dir": float(fr_raw * sgn * 10000.0) if not np.isnan(fr_raw) else np.nan,
                "funding_z30d_dir": float(fz_raw * sgn) if not np.isnan(fz_raw) else np.nan,
                "oi_chg_1h": float(deriv["oi_chg_1h"][i]),
                "oi_chg_4h": float(deriv["oi_chg_4h"][i]),
                "oi_chg_24h": float(deriv["oi_chg_24h"][i]),
                "ls_global_dir": float(ls_g * sgn) if not np.isnan(ls_g) else np.nan,
                "ls_top_dir": float(ls_t * sgn) if not np.isnan(ls_t) else np.nan,
                "smart_money_div_dir": float(sdiv * sgn) if not np.isnan(sdiv) else np.nan,
                "taker_ratio_dir": float(tk * sgn) if not np.isnan(tk) else np.nan,
                "taker_ratio_4h_dir": float(tk4 * sgn) if not np.isnan(tk4) else np.nan,
                # Nhóm F: Macro Calendar
                "hours_to_macro": float(hours_to_macro[i]),
                "is_macro_win_2h": float(is_macro_win_2h[i]),
            }

            pos = {
                "side": side, "entry_ts": int(ts[i + 1]), "entry_price": next_op,
                "init_sl": sl, "active_sl": sl, "risk_unit": sl_dist,
                "trail_on": False, "td_triggered": False, "max_r": 0.0, "bars_held": 0,
                "features": feats,
            }

    return trades


def add_online_failure_memory(df: pd.DataFrame) -> pd.DataFrame:
    """
    Nhóm G: Online Failure Memory & Signal Clustering (100% Causal: only closed trades exit_ts <= entry_ts).
    """
    t0 = time.time()
    n = len(df)
    entry_ts = df["entry_ts"].to_numpy(dtype=np.int64)
    exit_ts = df["exit_ts"].to_numpy(dtype=np.int64)
    syms = df["symbol"].to_numpy()
    sides = df["is_long"].to_numpy(dtype=np.int8)
    is_sl_nham = df["is_sl_nham"].to_numpy(dtype=np.int8)
    net_r = df["net_r"].to_numpy(dtype=np.float64)

    # Global closed-trade timeline sorted by exit_ts
    order_ex = np.argsort(exit_ts)
    ex_ts_sorted = exit_ts[order_ex]
    ex_sl_sorted = is_sl_nham[order_ex].astype(np.float64)
    ex_r_sorted = np.clip(net_r[order_ex], -1.5, 5.0)
    pref_sl = np.concatenate(([0.0], np.cumsum(ex_sl_sorted)))
    pref_r = np.concatenate(([0.0], np.cumsum(ex_r_sorted)))

    # Vectorized global market SL rate in last 6h and 24h (only trades closed <= entry_ts)
    hi_idx = np.searchsorted(ex_ts_sorted, entry_ts, side="right")
    lo_6h = np.searchsorted(ex_ts_sorted, entry_ts - 6 * 3_600_000, side="left")
    lo_24h = np.searchsorted(ex_ts_sorted, entry_ts - 24 * 3_600_000, side="left")

    cnt_6h = np.maximum(hi_idx - lo_6h, 0)
    cnt_24h = np.maximum(hi_idx - lo_24h, 0)
    mkt_sl_rate_6h = np.where(cnt_6h >= 3, (pref_sl[hi_idx] - pref_sl[lo_6h]) / np.maximum(cnt_6h, 1), 0.35)
    mkt_sl_rate_24h = np.where(cnt_24h >= 5, (pref_sl[hi_idx] - pref_sl[lo_24h]) / np.maximum(cnt_24h, 1), 0.35)
    mkt_net_r_6h = np.where(cnt_6h >= 3, (pref_r[hi_idx] - pref_r[lo_6h]) / np.maximum(cnt_6h, 1), 0.0)

    # Simultaneous signal clustering in [entry_ts - 30m, entry_ts]
    simul_same = np.zeros(n, dtype=np.float64)
    simul_all = np.zeros(n, dtype=np.float64)
    for idx in range(n):
        t_cur = entry_ts[idx]
        t_min = t_cur - 1_800_000
        j = idx - 1
        c_same = 0
        c_all = 0
        while j >= 0 and entry_ts[j] >= t_min:
            c_all += 1
            if sides[j] == sides[idx]:
                c_same += 1
            j -= 1
        simul_same[idx] = c_same
        simul_all[idx] = c_all

    # Per-coin causal SL streak & recent history
    coin_sl_streak = np.zeros(n, dtype=np.float64)
    coin_sl_24h = np.zeros(n, dtype=np.float64)
    coin_sl_72h = np.zeros(n, dtype=np.float64)
    coin_last_r = np.zeros(n, dtype=np.float64)
    coin_hrs_last_sl = np.full(n, 168.0, dtype=np.float64)

    for sym, grp in df.groupby("symbol", sort=False):
        idxs = grp.index.to_numpy()
        # Within a single coin (pyramiding=0), trades are strictly sequential (prev exit_ts <= next entry_ts)
        streak = 0
        last_sl_ts = -1
        sl_times: list[int] = []
        last_r_val = 0.0
        for pos_k, row_i in enumerate(idxs):
            cur_t = entry_ts[row_i]
            coin_sl_streak[row_i] = streak
            coin_last_r[row_i] = last_r_val
            if last_sl_ts > 0:
                coin_hrs_last_sl[row_i] = min((cur_t - last_sl_ts) / 3_600_000.0, 168.0)
            # Prune old sl_times > 72h
            t72 = cur_t - 72 * 3_600_000
            t24 = cur_t - 24 * 3_600_000
            sl_times = [t for t in sl_times if t >= t72]
            coin_sl_72h[row_i] = len(sl_times)
            coin_sl_24h[row_i] = sum(1 for t in sl_times if t >= t24)

            # Update state AFTER recording features for row_i
            if is_sl_nham[row_i] == 1:
                streak += 1
                last_sl_ts = exit_ts[row_i]
                sl_times.append(exit_ts[row_i])
            elif net_r[row_i] > 0:
                streak = 0
            last_r_val = float(np.clip(net_r[row_i], -1.5, 5.0))

    df["coin_sl_streak"] = coin_sl_streak
    df["coin_sl_cnt_24h"] = coin_sl_24h
    df["coin_sl_cnt_72h"] = coin_sl_72h
    df["coin_last_r"] = coin_last_r
    df["coin_hrs_last_sl"] = coin_hrs_last_sl
    df["mkt_sl_rate_6h"] = mkt_sl_rate_6h
    df["mkt_sl_rate_24h"] = mkt_sl_rate_24h
    df["mkt_net_r_6h"] = mkt_net_r_6h
    df["simul_signals_same_dir"] = simul_same
    df["simul_signals_all"] = simul_all
    print(f"  [ONLINE MEMORY] Computed causal online failure memory in {time.time()-t0:.1f}s", flush=True)
    return df


MEMORY_STATE_COLS = [
    "is_long", "ok_4h", "ok_1h",
    "st_flips_12h", "st_flips_24h", "ema200_x_12h",
    "chop_15m", "chop_1h", "adx_15m", "adx_1h", "er_12h",
    "pos_24h", "room_1h_r", "room_4h_r", "ema_dist_atr",
    "sl_pct", "vol_ratio", "body_ratio", "opp_wick_ratio", "rsi_aligned", "m15_vol_ratio",
    "btc_aligned_st", "btc_aligned_1h", "btc_ret_4h_dir", "mkt_pct_st_aligned",
    "coin_sl_streak", "mkt_sl_rate_24h",
]


def add_causal_knn_memory(df: pd.DataFrame, k: int = 35) -> tuple[pd.DataFrame, dict]:
    """
    Nhóm H: Causal 8-Year Episodic k-NN SL Memory.
    For every trade i, searches ONLY past trades j with exit_ts[j] < entry_ts[i] (0% leakage!).
    Uses L2-normalized state vectors (Cosine Similarity) fitted ONLY on <= 2022 median/IQR.
    """
    t0 = time.time()
    n = len(df)
    X_raw = df[MEMORY_STATE_COLS].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)

    # Fit scaler strictly on <= 2022 so zero leak into 2023 val or 2024-2026 OOS
    fit_mask = (df["year"].to_numpy() <= 2022)
    med = np.nanmedian(X_raw[fit_mask], axis=0)
    q75 = np.nanpercentile(X_raw[fit_mask], 75, axis=0)
    q25 = np.nanpercentile(X_raw[fit_mask], 25, axis=0)
    iqr = np.where((q75 - q25) > 1e-6, q75 - q25, 1.0)

    X_imp = np.where(np.isnan(X_raw), med, X_raw)
    X_z = np.clip((X_imp - med) / iqr, -4.0, 4.0)
    norms = np.linalg.norm(X_z, axis=1, keepdims=True)
    X_unit = (X_z / np.maximum(norms, 1e-9)).astype(np.float32)

    entry_ts = df["entry_ts"].to_numpy(dtype=np.int64)
    exit_ts = df["exit_ts"].to_numpy(dtype=np.int64)
    is_sl_nham = df["is_sl_nham"].to_numpy(dtype=np.float32)
    is_full_sl = df["is_full_sl"].to_numpy(dtype=np.float32)
    is_super = df["is_super_win"].to_numpy(dtype=np.float32)
    net_r_clip = np.clip(df["net_r"].to_numpy(dtype=np.float32), -1.5, 6.0)
    max_r_clip = np.clip(df["max_r"].to_numpy(dtype=np.float32), 0.0, 10.0)

    # Sort historical bank by exit_ts so causal prefix is contiguous [:valid_end]
    ex_order = np.argsort(exit_ts)
    bank_ex_ts = exit_ts[ex_order]
    bank_vec = X_unit[ex_order]
    bank_sl = is_sl_nham[ex_order]
    bank_fsl = is_full_sl[ex_order]
    bank_sup = is_super[ex_order]
    bank_r = net_r_clip[ex_order]
    bank_mr = max_r_clip[ex_order]

    valid_ends = np.searchsorted(bank_ex_ts, entry_ts, side="left")

    mem_sl_rate = np.full(n, 0.38, dtype=np.float32)
    mem_fsl_rate = np.full(n, 0.52, dtype=np.float32)
    mem_mean_r = np.zeros(n, dtype=np.float32)
    mem_sup_rate = np.full(n, 0.08, dtype=np.float32)
    mem_med_maxr = np.full(n, 1.0, dtype=np.float32)
    mem_avg_sim = np.zeros(n, dtype=np.float32)

    # Batched exact matrix multiply for speed (< 3s for 32,000 trades!)
    batch_size = 512
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        max_ve = int(valid_ends[end - 1])
        if max_ve < k:
            continue
        Q = X_unit[start:end]  # (B, D)
        sims = Q @ bank_vec[:max_ve].T  # (B, max_ve)
        for bi in range(end - start):
            gi = start + bi
            ve = int(valid_ends[gi])
            if ve < k:
                continue
            row_s = sims[bi, :ve]
            top_idx = np.argpartition(row_s, -k)[-k:]
            top_sims = row_s[top_idx]
            # Softmax-like positive weights emphasizing closer matches
            w = np.maximum(top_sims, 0.05) ** 2
            w_sum = float(w.sum())
            if w_sum <= 1e-9:
                continue
            w /= w_sum
            mem_sl_rate[gi] = float(np.dot(w, bank_sl[top_idx]))
            mem_fsl_rate[gi] = float(np.dot(w, bank_fsl[top_idx]))
            mem_mean_r[gi] = float(np.dot(w, bank_r[top_idx]))
            mem_sup_rate[gi] = float(np.dot(w, bank_sup[top_idx]))
            mem_med_maxr[gi] = float(np.median(bank_mr[top_idx]))
            mem_avg_sim[gi] = float(np.mean(top_sims))

    df["mem_sl_nham_rate_k35"] = mem_sl_rate
    df["mem_full_sl_rate_k35"] = mem_fsl_rate
    df["mem_mean_r_k35"] = mem_mean_r
    df["mem_super_win_rate_k35"] = mem_sup_rate
    df["mem_med_maxr_k35"] = mem_med_maxr
    df["mem_avg_sim_k35"] = mem_avg_sim

    scaler_meta = {
        "cols": MEMORY_STATE_COLS,
        "med": med.tolist(),
        "iqr": iqr.tolist(),
        "k": k,
    }
    print(f"  [EPISODIC k-NN MEMORY] Computed Top-{k} causal 8-year SL memory in {time.time()-t0:.1f}s", flush=True)
    return df, scaler_meta


def add_failure_mode_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Multi-task failure taxonomy labels for Phase 2 & Phase 3 CoT reasoning."""
    sl = df["is_sl_nham"] == 1
    df["fm_whipsaw"] = (sl & ((df["st_flips_12h"] >= 2) | (df["chop_1h"] > 55) | (df["er_12h"] < 0.16))).astype(int)
    df["fm_wall_exhaust"] = (sl & ((df["room_1h_r"] < 0.7) | (df["pos_24h"] > 0.88) | (df["ema_dist_atr"] > 4.5))).astype(int)
    df["fm_btc_headwind"] = (sl & ((df["btc_aligned_1h"] < 0) | (df["btc_ret_4h_dir"] < -0.015) | (df["mkt_pct_st_aligned"] < 0.35))).astype(int)
    df["fm_crowd_squeeze"] = (
        sl & (
            (df["funding_z30d_dir"].fillna(0.0) > 1.2)
            | (df["smart_money_div_dir"].fillna(0.0) < -0.15)
            | (df["oi_chg_4h"].fillna(0.0) < -0.02)
            | (df["fake_bo_24h"] >= 2)
        )
    ).astype(int)
    return df


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(DATA_DIR / "*_USDT_15m.parquet")))
    print(f"=== PHA 1: TRÍCH XUẤT DATASET LM v3 ({len(files)} COIN, 2018-2026) ===", flush=True)

    btc_ctx, breadth_df = build_market_context(files)
    macro_ts = pd.read_parquet(MACRO_PATH)["ts"].to_numpy(dtype=np.int64) if MACRO_PATH.exists() else np.array([], dtype=np.int64)

    all_trades = []
    done = 0
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = {ex.submit(process_one_coin_v3, (f, btc_ctx, breadth_df, macro_ts)): os.path.basename(f) for f in files}
        for fut in as_completed(futs):
            done += 1
            all_trades.extend(fut.result())
            if done % 20 == 0 or done == len(files):
                print(f"  Hoàn tất {done}/{len(files)} coin | Tổng lệnh: {len(all_trades):,} ({time.time()-t0:.1f}s)", flush=True)

    df = pd.DataFrame(all_trades).sort_values("entry_ts").reset_index(drop=True)
    df["is_full_sl"] = (df["exit_type"] == "sl").astype(int)
    df["is_sl_nham"] = ((df["exit_type"] == "sl") & (df["max_r"] < 0.75)).astype(int)
    df["is_super_win"] = (df["net_r"] >= 3.0).astype(int)

    df = add_online_failure_memory(df)
    df, scaler_meta = add_causal_knn_memory(df, k=35)
    df = add_failure_mode_labels(df)

    out_path = OUT_DIR / "trades_80coins_v3.parquet"
    df.to_parquet(out_path, index=False)

    # Save scaler meta for live bot k-NN memory retrieval
    import json
    (OUT_DIR / "knn_memory_meta.json").write_text(json.dumps(scaler_meta, indent=2), encoding="utf-8")

    deriv_cov_oos = df[df["year"] >= 2024]["has_deriv"].mean() * 100.0
    print(f"\n[DONE PHA 1] Lưu {len(df):,} lệnh ({df.shape[1]} cột) -> {out_path} ({time.time()-t0:.1f}s)")
    print(f"  Net R: {df['net_r'].sum():+,.1f}R | Full SL: {df['is_full_sl'].mean()*100:.1f}% | SL nhảm: {df['is_sl_nham'].mean()*100:.1f}% | Siêu sóng: {df['is_super_win'].sum():,}")
    print(f"  Derivatives coverage OOS (2024-2026): {deriv_cov_oos:.1f}% | Train (<=2023): {(df['year']<=2023).sum():,} | OOS (2024-2026): {(df['year']>=2024).sum():,}")
    print(f"  Failure Modes: Whipsaw={df['fm_whipsaw'].sum():,} | WallExhaust={df['fm_wall_exhaust'].sum():,} | BTCHeadwind={df['fm_btc_headwind'].sum():,} | CrowdSqueeze={df['fm_crowd_squeeze'].sum():,}")


if __name__ == "__main__":
    main()

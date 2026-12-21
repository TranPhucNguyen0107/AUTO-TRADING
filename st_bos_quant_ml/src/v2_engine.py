"""
V2 Engine: Hỗ trợ đa khung thời gian (15m / 30m / 1H), biểu phí thực tế Bitget Futures
(Maker 0.02% cho Limit Entry & TP Limit; Taker 0.05% + 2 bps slippage cho Market/SL),
bộ lọc lõi nâng cấp (BTC HTF, RSI Cap, Opp Wick, ADX modes), Partial TP 50% @ 1.5R + BE + Trailing ST,
và nhóm đặc trưng BTC Regime (Choppiness Index 1H/4H, EMA50/200 4H, ATR expansion, coin_losses_24h).
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.indicators import (
    compute_adx,
    compute_atr,
    compute_htf_features,
    compute_pivots,
    compute_rsi,
    compute_supertrend,
    compute_true_range,
    tv_ema,
)

MAKER_FEE = 0.0002   # 0.02% Bitget Futures Maker (Limit Entry & Limit TP)
TAKER_FEE = 0.0005   # 0.05% Bitget Futures Taker (Market Entry & Stop-Market SL)
SLIPPAGE_BPS = 2.0   # 2 bps trượt giá cho Market & SL


def resample_ohlcv(df_15m: pd.DataFrame, tf_minutes: int) -> pd.DataFrame:
    if tf_minutes == 15:
        return df_15m[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    tmp = df_15m[["timestamp", "open", "high", "low", "close", "volume"]].copy()
    tmp["dt"] = pd.to_datetime(tmp["timestamp"], unit="ms", utc=True)
    tmp = tmp.set_index("dt")
    res = tmp.resample(f"{tf_minutes}min", label="left", closed="left").agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    ).dropna()
    res = res.reset_index()
    res["timestamp"] = (res["dt"].astype("int64") // 10**6).astype("int64")
    return res[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def compute_choppiness_index(high: np.ndarray, low: np.ndarray, close: np.ndarray, length: int = 14) -> np.ndarray:
    """Choppiness Index (14) chuẩn TradingView: > 61.8 là đi ngang gắt, < 38.2 là trend mạnh."""
    n = len(close)
    tr = compute_true_range(high, low, close)
    tr_s = pd.Series(tr)
    hi_s = pd.Series(high)
    lo_s = pd.Series(low)

    sum_tr = tr_s.rolling(length, min_periods=length).sum()
    max_hi = hi_s.rolling(length, min_periods=length).max()
    min_lo = lo_s.rolling(length, min_periods=length).min()
    rng = (max_hi - min_lo).replace(0, np.nan)

    with np.errstate(divide="ignore", invalid="ignore"):
        chop = 100.0 * np.log10(sum_tr / rng) / np.log10(length)
    return chop.clip(0.0, 100.0).to_numpy(dtype=np.float64)


def build_btc_regime_context(df_btc_15m: pd.DataFrame, base_tf_min: int, htf_minutes: int) -> pd.DataFrame:
    """
    Tính bối cảnh BTC đa khung (100% Non-Repainting bằng shift(1)):
    - btc_htf_bull: BTC HTF close[1] > EMA200[1] (+1 / -1)
    - btc_ret_1h, btc_ret_4h: động lượng BTC trên khung cơ sở
    - btc_chop_1h, btc_chop_4h: Choppiness Index (14) khung 1H & 4H
    - btc_ema50_200_dist_4h: khoảng cách % giữa EMA50 & EMA200 khung 4H
    - btc_atr_ratio_4h: ATR(14)/ATR(50) khung 4H (giãn nở biến động)
    """
    df_base = resample_ohlcv(df_btc_15m, base_tf_min)
    cl_b = df_base["close"].astype(float)
    bars_1h = max(1, 60 // base_tf_min)
    bars_4h = max(1, 240 // base_tf_min)
    df_base["btc_ret_1h"] = cl_b.pct_change(bars_1h).fillna(0.0) * 100.0
    df_base["btc_ret_4h"] = cl_b.pct_change(bars_4h).fillna(0.0) * 100.0

    # BTC HTF chính (khớp với htf_minutes của chiến thuật)
    htf_btc = compute_htf_features(df_base, htf_minutes=htf_minutes, st_atr_len=10, st_factor=3.0, htf_ema_len=200)
    df_base["btc_htf_bull"] = np.where(
        htf_btc["htf_close"] > htf_btc["htf_ema"], 1.0,
        np.where(htf_btc["htf_close"] < htf_btc["htf_ema"], -1.0, 0.0),
    )

    # BTC 1H Choppiness (non-repainting shift(1))
    df_1h = resample_ohlcv(df_btc_15m, 60)
    df_1h["btc_chop_1h"] = compute_choppiness_index(
        df_1h["high"].to_numpy(dtype=np.float64),
        df_1h["low"].to_numpy(dtype=np.float64),
        df_1h["close"].to_numpy(dtype=np.float64),
        14,
    )
    s1h = df_1h[["timestamp", "btc_chop_1h"]].copy()
    s1h["btc_chop_1h"] = s1h["btc_chop_1h"].shift(1)

    # BTC 4H Regime (Choppiness 14, EMA50 vs EMA200 dist %, ATR14 / ATR50) — non-repainting shift(1)
    df_4h = resample_ohlcv(df_btc_15m, 240)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    ema50 = tv_ema(c4, 50)
    ema200 = tv_ema(c4, 200)
    atr14 = compute_atr(h4, l4, c4, 14)
    atr50 = compute_atr(h4, l4, c4, 50)

    df_4h["btc_chop_4h"] = compute_choppiness_index(h4, l4, c4, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        df_4h["btc_ema50_200_dist_4h"] = np.where(ema200 > 0, (ema50 - ema200) / ema200 * 100.0, 0.0)
        df_4h["btc_atr_ratio_4h"] = np.where(atr50 > 0, atr14 / atr50, 1.0)

    s4h = df_4h[["timestamp", "btc_chop_4h", "btc_ema50_200_dist_4h", "btc_atr_ratio_4h"]].copy()
    for col in ("btc_chop_4h", "btc_ema50_200_dist_4h", "btc_atr_ratio_4h"):
        s4h[col] = s4h[col].shift(1)

    out = df_base[["timestamp", "btc_ret_1h", "btc_ret_4h", "btc_htf_bull"]].sort_values("timestamp")
    out = pd.merge_asof(out, s1h.sort_values("timestamp"), on="timestamp", direction="backward")
    out = pd.merge_asof(out, s4h.sort_values("timestamp"), on="timestamp", direction="backward")
    return out


def enrich_indicators_v2(df: pd.DataFrame, htf_minutes: int = 60, swing_len: int = 5) -> pd.DataFrame:
    out = df.copy()
    hi = out["high"].to_numpy(dtype=np.float64)
    lo = out["low"].to_numpy(dtype=np.float64)
    cl = out["close"].to_numpy(dtype=np.float64)
    vol = out["volume"].to_numpy(dtype=np.float64)

    st_val, st_dir, atr = compute_supertrend(hi, lo, cl, 10, 3.0)
    adx = compute_adx(hi, lo, cl, 14)
    rsi = compute_rsi(cl, 14)
    ph, pl = compute_pivots(hi, lo, swing_len)

    out["st_val"] = st_val
    out["st_dir"] = st_dir
    out["atr"] = atr
    out["adx"] = adx
    out["rsi"] = rsi
    out["ph"] = ph
    out["pl"] = pl

    vol_s = pd.Series(vol)
    vol_ma20 = vol_s.rolling(20, min_periods=5).mean()
    vol_ma50 = vol_s.rolling(50, min_periods=10).mean()
    vol_std50 = vol_s.rolling(50, min_periods=10).std()
    out["vol_ratio_20"] = (vol_s / vol_ma20.replace(0, np.nan)).fillna(1.0).values
    out["vol_zscore_50"] = ((vol_s - vol_ma50) / vol_std50.replace(0, np.nan)).fillna(0.0).values
    out["prev_3bar_vol_ratio"] = (
        vol_s.shift(1).rolling(3, min_periods=1).mean() / vol_ma20.replace(0, np.nan)
    ).fillna(1.0).values

    adx_s = pd.Series(adx)
    out["adx_slope_3"] = (adx_s - adx_s.shift(3)).fillna(0.0).values

    htf_df = compute_htf_features(out, htf_minutes=htf_minutes, st_atr_len=10, st_factor=3.0, htf_ema_len=200)
    for col in ("htf_close", "htf_ema", "htf_st_dir", "htf_ema_slope"):
        out[col] = htf_df[col].values
    return out


def _slip_taker(price: float, side: int, is_entry: bool) -> float:
    slip = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + slip if buy_act else max(price - slip, 1e-12)


def run_backtest_v2(
    df_ind: pd.DataFrame,
    params: dict,
    symbol: str,
    coin_group: str,
    btc_ctx: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Backtest V2 chuẩn Bitget Maker/Taker fees:
    - Limit Entry: 0.02%, không slippage | Market Entry: 0.05% + 2 bps slippage
    - TP Limit: 0.02%, không slippage    | SL Stop-Market: 0.05% + 2 bps slippage
    Hỗ trợ Partial TP 50% @ 1.5R + dời BE + Trailing 50% theo Supertrend.
    """
    if btc_ctx is not None and not btc_ctx.empty:
        mb = pd.merge_asof(df_ind[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
        btc_ret_1h = mb["btc_ret_1h"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_ret_4h = mb["btc_ret_4h"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_htf_bull = mb["btc_htf_bull"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_chop_1h = mb["btc_chop_1h"].fillna(50.0).to_numpy(dtype=np.float64)
        btc_chop_4h = mb["btc_chop_4h"].fillna(50.0).to_numpy(dtype=np.float64)
        btc_ema_dist_4h = mb["btc_ema50_200_dist_4h"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_atr_ratio_4h = mb["btc_atr_ratio_4h"].fillna(1.0).to_numpy(dtype=np.float64)
    else:
        n0 = len(df_ind)
        btc_ret_1h = np.zeros(n0)
        btc_ret_4h = np.zeros(n0)
        btc_htf_bull = np.zeros(n0)
        btc_chop_1h = np.full(n0, 50.0)
        btc_chop_4h = np.full(n0, 50.0)
        btc_ema_dist_4h = np.zeros(n0)
        btc_atr_ratio_4h = np.ones(n0)

    ts = df_ind["timestamp"].to_numpy(dtype=np.int64)
    op = df_ind["open"].to_numpy(dtype=np.float64)
    hi = df_ind["high"].to_numpy(dtype=np.float64)
    lo = df_ind["low"].to_numpy(dtype=np.float64)
    cl = df_ind["close"].to_numpy(dtype=np.float64)
    st_val = df_ind["st_val"].to_numpy(dtype=np.float64)
    st_dir = df_ind["st_dir"].to_numpy(dtype=np.int8)
    atr = df_ind["atr"].to_numpy(dtype=np.float64)
    adx = df_ind["adx"].to_numpy(dtype=np.float64)
    adx_slope_3 = df_ind["adx_slope_3"].to_numpy(dtype=np.float64)
    rsi = df_ind["rsi"].to_numpy(dtype=np.float64)
    ph = df_ind["ph"].to_numpy(dtype=np.float64)
    pl = df_ind["pl"].to_numpy(dtype=np.float64)
    htf_close = df_ind["htf_close"].to_numpy(dtype=np.float64)
    htf_ema = df_ind["htf_ema"].to_numpy(dtype=np.float64)
    htf_ema_slope = df_ind["htf_ema_slope"].to_numpy(dtype=np.float64)
    vol_ratio_20 = df_ind["vol_ratio_20"].to_numpy(dtype=np.float64)
    vol_zscore_50 = df_ind["vol_zscore_50"].to_numpy(dtype=np.float64)
    prev_3bar_vol_ratio = df_ind["prev_3bar_vol_ratio"].to_numpy(dtype=np.float64)
    hours_utc = ((ts // 3600000) % 24).astype(np.float64)

    # Tham số V2
    swing_len = int(params.get("swingLen", 5))
    use_body_break = bool(params.get("useBodyBreak", True))
    max_bos = int(params.get("maxBosPerTrend", 1))
    entry_mode = str(params.get("entryMode", "Pullback Retest"))
    retest_ratio = float(params.get("retestRatio", 0.0))
    pullback_max_bars = int(params.get("pullbackMaxBars", 8))

    use_htf = bool(params.get("useHtfFilter", True))
    use_btc_htf = bool(params.get("useBtcHtfFilter", False))
    use_rsi_cap = bool(params.get("useRsiCap", False))
    rsi_long_max = float(params.get("rsiLongMax", 68.0))
    rsi_short_min = float(params.get("rsiShortMin", 32.0))
    use_opp_wick = bool(params.get("useOppWickFilter", False))
    max_opp_wick = float(params.get("maxOppWickRatio", 0.45))

    # adxMode: "off" | "min20" | "max28" | "rising"
    adx_mode = str(params.get("adxMode", "min20"))
    use_sl_cap = bool(params.get("useSlCap", True))
    min_sl_atr = float(params.get("minSlAtr", 0.4))
    max_sl_atr = float(params.get("maxSlAtr", 3.5))

    initial_capital = float(params.get("initial_capital", 10000.0))
    equity = initial_capital
    risk_pct = float(params.get("riskPct", 1.0))
    max_lev = float(params.get("maxLeverage", 10.0))
    sl_buffer_atr = float(params.get("slBufferAtr", 0.1))

    # exitMode: "fixed_2.0" | "fixed_2.5" | "partial_tp"
    exit_mode = str(params.get("exitMode", "fixed_2.0"))
    rr_ratio = 2.5 if exit_mode == "fixed_2.5" else float(params.get("rrRatio", 2.0))
    partial_tp_rr = float(params.get("partialTpRR", 1.5))

    last_sh = np.nan
    last_sh_bar = -1
    sh_broken = False
    last_sl = np.nan
    last_sl_bar = -1
    sl_broken = False

    bos_cnt = 0
    last_flip_bar = 0

    pending_type = 0  # 0=None, 1=Market, 2=Limit
    pending_side = 0
    pending_bar = -1
    pending_entry = 0.0
    pending_sl = 0.0
    pending_tp = 0.0
    pending_risk = 0.0
    pending_qty = 0.0
    pending_meta: dict[str, Any] = {}

    pos_side = 0
    pos_entry = 0.0
    pos_entry_bar = -1
    pos_entry_time = 0
    pos_entry_fee_rate = MAKER_FEE
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk = 0.0
    pos_qty_init = 0.0
    pos_qty_rem = 0.0
    pos_partial_done = False
    pos_realized_pnl = 0.0
    pos_realized_fees = 0.0
    pos_mae_r = 0.0
    pos_mfe_r = 0.0
    pos_meta: dict[str, Any] = {}

    # Theo dõi các mốc thời gian dính SL của chính coin này để tính coin_losses_24h (0% lookahead)
    recent_sl_times: list[int] = []
    trades: list[dict[str, Any]] = []
    n = len(df_ind)

    def _close_remaining(exit_bar: int, exit_price: float, exit_fee_rate: float, exit_reason: str) -> None:
        nonlocal equity, pos_side
        gross_rem = (exit_price - pos_entry) * pos_qty_rem if pos_side == 1 else (pos_entry - exit_price) * pos_qty_rem
        fee_close = exit_price * pos_qty_rem * exit_fee_rate
        fee_open = pos_entry * pos_qty_init * pos_entry_fee_rate
        total_net = pos_realized_pnl + gross_rem - fee_open - pos_realized_fees - fee_close
        risk_money = pos_risk * pos_qty_init
        r_mult = total_net / risk_money if risk_money > 0 else 0.0
        equity += total_net

        if total_net <= 0.0:
            recent_sl_times.append(int(ts[exit_bar]))

        trades.append({
            "symbol": symbol,
            "coin_group": coin_group,
            "side": pos_side,
            "confirm_bar_idx": pos_meta["confirm_bar_idx"],
            "confirm_time": pos_meta["confirm_time"],
            "entry_bar_idx": pos_entry_bar,
            "entry_time": pos_entry_time,
            "exit_bar_idx": exit_bar,
            "exit_time": int(ts[exit_bar]),
            "bars_held": int(exit_bar - pos_entry_bar),
            "entry_price": pos_entry,
            "sl_price": pos_meta["init_sl"],
            "tp_price": pos_tp,
            "exit_price": exit_price,
            "qty": pos_qty_init,
            "pnl": total_net,
            "r_mult": r_mult,
            "y": 1 if total_net > 0.0 else 0,
            "exit_reason": exit_reason,
            "mae_r": pos_mae_r,
            "mfe_r": pos_mfe_r,
            **pos_meta["features"],
        })
        pos_side = 0

    for i in range(1, n):
        # 1. Khớp lệnh chờ
        filled_this_bar = False
        if pos_side == 0 and pending_type != 0:
            if pending_type == 1:  # Market Entry (Taker 0.05% + 2 bps)
                fill_p = _slip_taker(op[i], pending_side, is_entry=True)
                fee_in = TAKER_FEE
                filled_this_bar = True
            elif pending_type == 2:  # Limit Entry (Maker 0.02%, 0 slippage)
                if pending_side == 1 and lo[i] <= pending_entry:
                    fill_p = min(op[i], pending_entry)
                    fee_in = MAKER_FEE
                    filled_this_bar = True
                elif pending_side == -1 and hi[i] >= pending_entry:
                    fill_p = max(op[i], pending_entry)
                    fee_in = MAKER_FEE
                    filled_this_bar = True

            if filled_this_bar:
                pos_side = pending_side
                pos_entry = fill_p
                pos_entry_bar = i
                pos_entry_time = int(ts[i])
                pos_entry_fee_rate = fee_in
                pos_sl = pending_sl
                pos_tp = pending_tp
                pos_risk = pending_risk
                pos_qty_init = pending_qty
                pos_qty_rem = pending_qty
                pos_partial_done = False
                pos_realized_pnl = 0.0
                pos_realized_fees = 0.0
                pos_mae_r = 0.0
                pos_mfe_r = 0.0
                pos_meta = pending_meta
                pending_type = 0
                pending_side = 0

        # 2. Kiểm tra SL / Partial TP / Full TP trong nến i (quy tắc bảo thủ SL trước TP)
        if pos_side != 0:
            if pos_risk > 0:
                adv = max(0.0, (pos_entry - lo[i]) / pos_risk) if pos_side == 1 else max(0.0, (hi[i] - pos_entry) / pos_risk)
                fav = max(0.0, (hi[i] - pos_entry) / pos_risk) if pos_side == 1 else max(0.0, (pos_entry - lo[i]) / pos_risk)
                if adv > pos_mae_r:
                    pos_mae_r = adv
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

            if pos_side == 1:
                if lo[i] <= pos_sl:
                    ex_p = _slip_taker(min(op[i], pos_sl) if not filled_this_bar else pos_sl, 1, is_entry=False)
                    _close_remaining(i, ex_p, TAKER_FEE, "Trail/BE" if pos_partial_done else "SL")
                elif exit_mode == "partial_tp" and not pos_partial_done:
                    ptp = pos_entry + pos_risk * partial_tp_rr
                    if hi[i] >= ptp:
                        half_q = pos_qty_init * 0.5
                        pos_realized_pnl += (ptp - pos_entry) * half_q
                        pos_realized_fees += ptp * half_q * MAKER_FEE
                        pos_qty_rem = pos_qty_init - half_q
                        pos_sl = max(pos_sl, pos_entry)  # Dời SL về hòa vốn
                        pos_partial_done = True
                elif exit_mode != "partial_tp" and hi[i] >= pos_tp:
                    ex_p = max(op[i], pos_tp) if not filled_this_bar else pos_tp
                    _close_remaining(i, ex_p, MAKER_FEE, "TP")
            else:
                if hi[i] >= pos_sl:
                    ex_p = _slip_taker(max(op[i], pos_sl) if not filled_this_bar else pos_sl, -1, is_entry=False)
                    _close_remaining(i, ex_p, TAKER_FEE, "Trail/BE" if pos_partial_done else "SL")
                elif exit_mode == "partial_tp" and not pos_partial_done:
                    ptp = pos_entry - pos_risk * partial_tp_rr
                    if lo[i] <= ptp:
                        half_q = pos_qty_init * 0.5
                        pos_realized_pnl += (pos_entry - ptp) * half_q
                        pos_realized_fees += ptp * half_q * MAKER_FEE
                        pos_qty_rem = pos_qty_init - half_q
                        pos_sl = min(pos_sl, pos_entry)  # Dời SL về hòa vốn
                        pos_partial_done = True
                elif exit_mode != "partial_tp" and lo[i] <= pos_tp:
                    ex_p = min(op[i], pos_tp) if not filled_this_bar else pos_tp
                    _close_remaining(i, ex_p, MAKER_FEE, "TP")

        # 3. Cuối nến i: Market Structure & Trailing ST (nếu đã Partial TP)
        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        if (st_bull and st_dir[i - 1] > 0) or (st_bear and st_dir[i - 1] < 0):
            bos_cnt = 0
            last_flip_bar = i

        if not np.isnan(ph[i]):
            last_sh = ph[i]
            last_sh_bar = i - swing_len
            sh_broken = False
        if not np.isnan(pl[i]):
            last_sl = pl[i]
            last_sl_bar = i - swing_len
            sl_broken = False

        bull_brk = (cl[i] > last_sh) if use_body_break else (hi[i] > last_sh)
        bear_brk = (cl[i] < last_sl) if use_body_break else (lo[i] < last_sl)
        bull_bos = (not np.isnan(last_sh)) and (not sh_broken) and bull_brk
        bear_bos = (not np.isnan(last_sl)) and (not sl_broken) and bear_brk

        if bull_bos:
            sh_broken = True
        if bear_bos:
            sl_broken = True
        if bull_bos and st_bull:
            bos_cnt += 1
        if bear_bos and st_bear:
            bos_cnt += 1

        # Hủy Limit quá hạn / đảo màu ST / chạy tới TP
        if pending_type == 2 and pos_side == 0:
            if pending_side == 1 and ((i - pending_bar >= pullback_max_bars) or st_bear or (hi[i] >= pending_tp)):
                pending_type = 0
                pending_side = 0
            elif pending_side == -1 and ((i - pending_bar >= pullback_max_bars) or st_bull or (lo[i] <= pending_tp)):
                pending_type = 0
                pending_side = 0

        # Trailing 50% còn lại theo Supertrend sau khi đã chốt 50% ở 1.5R
        if pos_side != 0 and exit_mode == "partial_tp" and pos_partial_done and not np.isnan(st_val[i]) and not np.isnan(atr[i]):
            if pos_side == 1 and st_bull:
                pos_sl = max(pos_sl, st_val[i] - atr[i] * sl_buffer_atr)
            elif pos_side == -1 and st_bear:
                pos_sl = min(pos_sl, st_val[i] + atr[i] * sl_buffer_atr)

        # 4. Xét tín hiệu vào lệnh mới
        if pos_side == 0 and pending_type == 0 and (not np.isnan(atr[i])) and atr[i] > 0 and (not np.isnan(st_val[i])):
            htf_b_raw = htf_close[i] > htf_ema[i]
            htf_s_raw = htf_close[i] < htf_ema[i]
            htf_b_ok = (not use_htf) or (not np.isnan(htf_close[i]) and htf_b_raw)
            htf_s_ok = (not use_htf) or (not np.isnan(htf_close[i]) and htf_s_raw)

            btc_b_ok = (not use_btc_htf) or (btc_htf_bull[i] > 0)
            btc_s_ok = (not use_btc_htf) or (btc_htf_bull[i] < 0)

            if adx_mode == "off":
                adx_ok = True
            elif adx_mode == "min20":
                adx_ok = (not np.isnan(adx[i])) and (adx[i] >= 20.0)
            elif adx_mode == "max28":
                adx_ok = (not np.isnan(adx[i])) and (adx[i] < 28.0)
            elif adx_mode == "rising":
                adx_ok = (not np.isnan(adx[i])) and (adx_slope_3[i] > 0.0)
            else:
                adx_ok = True

            long_sig = st_bull and bull_bos and (bos_cnt <= max_bos) and htf_b_ok and btc_b_ok and adx_ok
            short_sig = st_bear and bear_bos and (bos_cnt <= max_bos) and htf_s_ok and btc_s_ok and adx_ok

            if long_sig or short_sig:
                sig_side = 1 if long_sig else -1
                bar_rng = max(hi[i] - lo[i], 1e-12)
                upper_w = hi[i] - max(op[i], cl[i])
                lower_w = min(op[i], cl[i]) - lo[i]
                opp_w_ratio = (upper_w if sig_side == 1 else lower_w) / bar_rng
                dir_w_ratio = (lower_w if sig_side == 1 else upper_w) / bar_rng

                rsi_val = float(rsi[i]) if not np.isnan(rsi[i]) else 50.0
                rsi_ok = (not use_rsi_cap) or ((sig_side == 1 and rsi_val < rsi_long_max) or (sig_side == -1 and rsi_val > rsi_short_min))
                wick_ok = (not use_opp_wick) or (opp_w_ratio < max_opp_wick)

                if not (rsi_ok and wick_ok):
                    continue

                if sig_side == 1:
                    sl_p = st_val[i] - atr[i] * sl_buffer_atr
                    planned = cl[i] if entry_mode == "Market on BOS" else (last_sh + (cl[i] - last_sh) * retest_ratio)
                    sl_dist = planned - sl_p
                    tp_p = planned + sl_dist * rr_ratio
                    piv_bar, bos_lvl = last_sh_bar, last_sh
                else:
                    sl_p = st_val[i] + atr[i] * sl_buffer_atr
                    planned = cl[i] if entry_mode == "Market on BOS" else (last_sl - (last_sl - cl[i]) * retest_ratio)
                    sl_dist = sl_p - planned
                    tp_p = planned - sl_dist * rr_ratio
                    piv_bar, bos_lvl = last_sl_bar, last_sl

                sl_cap_ok = (not use_sl_cap) or (sl_dist >= atr[i] * min_sl_atr and sl_dist <= atr[i] * max_sl_atr)
                if sl_dist > 1e-9 and sl_cap_ok and planned > 0 and equity > 0:
                    qty = min((equity * (risk_pct / 100.0)) / sl_dist, (equity * max_lev) / planned)
                    if qty > 0:
                        # Đếm số lệnh thua của chính coin này trong 24h gần nhất (0% lookahead)
                        t_now = int(ts[i])
                        cutoff_24h = t_now - 86400 * 1000
                        losses_24h = sum(1 for t_sl in recent_sl_times if cutoff_24h <= t_sl < t_now)

                        body_r = abs(cl[i] - op[i]) / bar_rng
                        close_pos = (cl[i] - lo[i]) / bar_rng
                        if sig_side == -1:
                            close_pos = 1.0 - close_pos
                        dist_ema_h = ((cl[i] - htf_ema[i]) / atr[i]) if not np.isnan(htf_ema[i]) else 0.0
                        if sig_side == -1:
                            dist_ema_h = -dist_ema_h
                        hr_rad = 2.0 * math.pi * hours_utc[i] / 24.0

                        feats = {
                            "body_ratio": body_r,
                            "opp_wick_ratio": opp_w_ratio,
                            "dir_wick_ratio": dir_w_ratio,
                            "candle_range_atr": bar_rng / atr[i],
                            "bos_break_atr": ((cl[i] - bos_lvl) if sig_side == 1 else (bos_lvl - cl[i])) / atr[i],
                            "close_pos_in_bar": close_pos,
                            "vol_ratio_20": float(vol_ratio_20[i]),
                            "vol_zscore_50": float(vol_zscore_50[i]),
                            "vol_x_opp_wick": float(vol_ratio_20[i]) * opp_w_ratio,
                            "prev_3bar_vol_ratio": float(prev_3bar_vol_ratio[i]),
                            "sl_dist_atr": sl_dist / atr[i],
                            "sl_dist_pct": (sl_dist / planned) * 100.0,
                            "bos_count_in_trend": float(bos_cnt),
                            "bars_since_st_flip": float(i - last_flip_bar),
                            "bars_since_pivot": float(max(0, i - piv_bar)),
                            "side": float(sig_side),
                            "adx_14": float(adx[i]) if not np.isnan(adx[i]) else 0.0,
                            "adx_slope_3": float(adx_slope_3[i]),
                            "rsi_14": rsi_val,
                            "dist_ema200_h1_atr": float(dist_ema_h),
                            "htf_ema_slope": float(htf_ema_slope[i]) if not np.isnan(htf_ema_slope[i]) else 0.0,
                            "htf_aligned": 1.0 if ((sig_side == 1 and htf_b_raw) or (sig_side == -1 and htf_s_raw)) else 0.0,
                            "atr_pct": (atr[i] / cl[i]) * 100.0,
                            "btc_ret_1h": float(btc_ret_1h[i]),
                            "btc_ret_4h": float(btc_ret_4h[i]),
                            "btc_htf_aligned": 1.0 if ((sig_side == 1 and btc_htf_bull[i] > 0) or (sig_side == -1 and btc_htf_bull[i] < 0)) else 0.0,
                            "hour_sin": math.sin(hr_rad),
                            "hour_cos": math.cos(hr_rad),
                            # Nhóm feature BTC Regime V2 mới (5 đặc trưng)
                            "btc_chop_1h": float(btc_chop_1h[i]),
                            "btc_chop_4h": float(btc_chop_4h[i]),
                            "btc_ema50_200_dist_4h": float(btc_ema_dist_4h[i]),
                            "btc_atr_ratio_4h": float(btc_atr_ratio_4h[i]),
                            "coin_losses_24h": float(losses_24h),
                        }

                        pending_type = 1 if entry_mode == "Market on BOS" else 2
                        pending_side = sig_side
                        pending_bar = i
                        pending_entry = planned
                        pending_sl = sl_p
                        pending_tp = tp_p
                        pending_risk = sl_dist
                        pending_qty = qty
                        pending_meta = {
                            "confirm_bar_idx": i,
                            "confirm_time": t_now,
                            "init_sl": sl_p,
                            "features": feats,
                        }

    trades_df = pd.DataFrame(trades)
    summary = compute_v2_metrics(trades_df, initial_capital=initial_capital)
    summary["symbol"] = symbol
    summary["coin_group"] = coin_group
    return trades_df, summary


def compute_v2_metrics(trades_df: pd.DataFrame, initial_capital: float = 10000.0) -> dict[str, Any]:
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "total_r": 0.0,
            "net_profit_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "expectancy_r": 0.0,
        }
    pnl = trades_df["pnl"].to_numpy(dtype=np.float64)
    r_vals = trades_df["r_mult"].to_numpy(dtype=np.float64)
    wins = pnl > 0
    gw = float(pnl[wins].sum())
    gl = float(np.abs(pnl[~wins].sum()))
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)

    ordered = trades_df.sort_values("exit_time")
    eq = initial_capital + np.cumsum(ordered["pnl"].to_numpy(dtype=np.float64))
    eq_full = np.concatenate([[initial_capital], eq])
    peak = np.maximum.accumulate(eq_full)
    dd = (peak - eq_full) / np.where(peak > 0, peak, 1.0) * 100.0

    return {
        "total_trades": int(len(trades_df)),
        "win_rate": round(float(wins.mean() * 100.0), 2),
        "profit_factor": round(float(pf), 3),
        "total_r": round(float(np.sum(r_vals)), 2),
        "net_profit_pct": round(float((eq_full[-1] - initial_capital) / initial_capital * 100.0), 2),
        "max_drawdown_pct": round(float(dd.max()), 2),
        "expectancy_r": round(float(np.mean(r_vals)), 4),
    }


V2_FEATURE_COLS = [
    "body_ratio", "opp_wick_ratio", "dir_wick_ratio", "candle_range_atr", "bos_break_atr", "close_pos_in_bar",
    "vol_ratio_20", "vol_zscore_50", "vol_x_opp_wick", "prev_3bar_vol_ratio",
    "sl_dist_atr", "sl_dist_pct", "bos_count_in_trend", "bars_since_st_flip", "bars_since_pivot", "side",
    "adx_14", "adx_slope_3", "rsi_14", "dist_ema200_h1_atr", "htf_ema_slope", "htf_aligned", "atr_pct",
    "btc_ret_1h", "btc_ret_4h", "btc_htf_aligned", "hour_sin", "hour_cos",
    # 5 BTC Regime & Coin Loss features mới của V2
    "btc_chop_1h", "btc_chop_4h", "btc_ema50_200_dist_4h", "btc_atr_ratio_4h", "coin_losses_24h",
]

"""
Bộ máy Backtest State-Machine khớp 1:1 với Strategy.txt (Supertrend + BOS Pro [v6]).
Mô phỏng chính xác:
- process_orders_on_close = false, pyramiding = 0
- Market on BOS & Pullback Retest Limit
- Hủy Limit sau pullbackMaxBars hoặc ST đảo chiều hoặc giá chạm TP
- Quy tắc bảo thủ: cùng 1 nến chạm cả SL lẫn TP -> tính SL trước (Thua)
- Tính phí 0.05% mỗi chiều, slippage, quản trị vốn Futures (riskPct & maxLeverage)
- Ghi nhận đầy đủ 26+ đặc trưng tại nến xác nhận (0% lookahead) + MAE_R, MFE_R, Exit Reason
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import pandas as pd

from src.indicators import enrich_indicators


def _apply_slippage(price: float, side: int, is_entry: bool, params: dict) -> float:
    """Áp dụng trượt giá bất lợi cho lệnh Market/SL (Limit & TP không bị trượt bất lợi)."""
    if params.get("use_tick_slippage") and params.get("mintick", 0.0) > 0:
        slip = 2.0 * float(params["mintick"])
    else:
        slip = price * (float(params.get("slippage_bps", 2.0)) / 10000.0)
    # Long entry / Short exit -> mua cao hơn; Short entry / Long exit -> bán thấp hơn
    buy_action = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + slip if buy_action else max(price - slip, 1e-12)


def run_backtest_single(
    df_raw: pd.DataFrame,
    params: dict,
    symbol: str = "BTC/USDT:USDT",
    coin_group: str = "Major",
    btc_context: pd.DataFrame | None = None,
    precomputed_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """
    Chạy backtest cho 1 coin. Trả về:
    - trades_df: Bảng từng lệnh đã đóng (kèm 26+ feature tại confirm_bar + MAE/MFE + PnL)
    - summary: Thống kê hiệu suất & thống kê lệnh Limit bị hủy
    """
    df = precomputed_df if precomputed_df is not None else enrich_indicators(df_raw, params)

    # Đồng bộ bối cảnh BTC theo timestamp nếu được cung cấp
    if btc_context is not None and not btc_context.empty:
        merged_btc = pd.merge_asof(
            df[["timestamp"]],
            btc_context[["timestamp", "btc_ret_1h", "btc_ret_4h", "btc_htf_bull"]],
            on="timestamp",
            direction="backward",
        )
        btc_ret_1h_arr = merged_btc["btc_ret_1h"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_ret_4h_arr = merged_btc["btc_ret_4h"].fillna(0.0).to_numpy(dtype=np.float64)
        btc_htf_bull_arr = merged_btc["btc_htf_bull"].fillna(0.0).to_numpy(dtype=np.float64)
    else:
        n_tmp = len(df)
        btc_ret_1h_arr = np.zeros(n_tmp, dtype=np.float64)
        btc_ret_4h_arr = np.zeros(n_tmp, dtype=np.float64)
        btc_htf_bull_arr = np.zeros(n_tmp, dtype=np.float64)

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    st_val = df["st_val"].to_numpy(dtype=np.float64)
    st_dir = df["st_dir"].to_numpy(dtype=np.int8)
    atr = df["atr"].to_numpy(dtype=np.float64)
    adx = df["adx"].to_numpy(dtype=np.float64)
    adx_slope_3 = df["adx_slope_3"].to_numpy(dtype=np.float64)
    rsi = df["rsi"].to_numpy(dtype=np.float64)
    ph = df["ph"].to_numpy(dtype=np.float64)
    pl = df["pl"].to_numpy(dtype=np.float64)
    htf_close = df["htf_close"].to_numpy(dtype=np.float64)
    htf_ema = df["htf_ema"].to_numpy(dtype=np.float64)
    htf_st_dir = df["htf_st_dir"].to_numpy(dtype=np.float64)
    htf_ema_slope = df["htf_ema_slope"].to_numpy(dtype=np.float64)
    vol_ratio_20 = df["vol_ratio_20"].to_numpy(dtype=np.float64)
    vol_zscore_50 = df["vol_zscore_50"].to_numpy(dtype=np.float64)
    prev_3bar_vol_ratio = df["prev_3bar_vol_ratio"].to_numpy(dtype=np.float64)

    # Trích giờ UTC cho hour_sin / hour_cos
    hours_utc = ((ts // 3600000) % 24).astype(np.float64)

    # Tham số chiến thuật
    swing_len = int(params["swingLen"])
    use_body_break = bool(params["useBodyBreak"])
    max_bos_per_trend = int(params["maxBosPerTrend"])
    entry_mode = str(params["entryMode"])
    retest_ratio = float(params["retestRatio"])
    pullback_max_bars = int(params["pullbackMaxBars"])

    use_htf_filter = bool(params["useHtfFilter"])
    htf_filter_type = str(params["htfFilterType"])
    use_adx_filter = bool(params["useAdxFilter"])
    adx_min = float(params["adxMin"])
    use_sl_cap = bool(params["useSlCap"])
    min_sl_atr = float(params["minSlAtr"])
    max_sl_atr = float(params["maxSlAtr"])

    equity = float(params["initial_capital"])
    initial_capital = equity
    risk_pct = float(params["riskPct"])
    max_leverage = float(params["maxLeverage"])
    rr_ratio = float(params["rrRatio"])
    sl_buffer_atr = float(params["slBufferAtr"])
    sl_mode = str(params["slMode"])
    use_be = bool(params["useBE"])
    be_trigger_rr = float(params["beTriggerRR"])
    exit_on_flip = bool(params["exitOnFlip"])
    commission = float(params["commission"])
    mintick = float(params.get("mintick", 0.0))

    # Trạng thái Market Structure
    last_swing_high = np.nan
    last_swing_high_bar = -1
    swing_high_broken = False

    last_swing_low = np.nan
    last_swing_low_bar = -1
    swing_low_broken = False

    bos_count_in_trend = 0
    last_st_flip_bar = 0

    # Trạng thái Lệnh chờ & Vị thế
    # pending_type: 0=None, 1=Market, 2=Limit
    pending_type = 0
    pending_side = 0
    pending_bar = -1
    pending_entry = 0.0
    pending_sl = 0.0
    pending_tp = 0.0
    pending_risk = 0.0
    pending_qty = 0.0
    pending_meta: dict[str, Any] = {}

    pos_side = 0  # 0=Flat, 1=Long, -1=Short
    pos_entry = 0.0
    pos_entry_bar = -1
    pos_entry_time = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk = 0.0
    pos_qty = 0.0
    pos_be_done = False
    pos_mae_r = 0.0
    pos_mfe_r = 0.0
    pos_close_next_open = False
    pos_meta: dict[str, Any] = {}

    # Đếm các lý do hủy Limit (phục vụ LLM Post-Mortem lỗi lỡ kèo)
    cancel_stats = {
        "Limit_Expired": 0,
        "Limit_ST_Flip": 0,
        "Limit_Missed_TP": 0,
    }

    trades: list[dict[str, Any]] = []
    n = len(df)

    def _record_close(exit_bar: int, exit_price: float, exit_reason: str) -> None:
        nonlocal equity, pos_side, pos_close_next_open
        gross_pnl = (exit_price - pos_entry) * pos_qty if pos_side == 1 else (pos_entry - exit_price) * pos_qty
        fee_open = pos_entry * pos_qty * commission
        fee_close = exit_price * pos_qty * commission
        net_pnl = gross_pnl - fee_open - fee_close
        risk_money = pos_risk * pos_qty
        r_mult = net_pnl / risk_money if risk_money > 0 else 0.0
        equity += net_pnl

        rec = {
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
            "qty": pos_qty,
            "gross_pnl": gross_pnl,
            "fees": fee_open + fee_close,
            "pnl": net_pnl,
            "r_mult": r_mult,
            "equity_after": equity,
            "y": 1 if net_pnl > 0.0 else 0,
            "exit_reason": exit_reason,
            "mae_r": pos_mae_r,
            "mfe_r": pos_mfe_r,
            **pos_meta["features"],
        }
        trades.append(rec)
        pos_side = 0
        pos_close_next_open = False

    for i in range(1, n):
        # =====================================================================
        # BƯỚC A: ĐẦU NẾN & TRONG NẾN i (KHỚP LỆNH CHỜ & KIỂM TRA SL/TP)
        # =====================================================================
        # 1. Nếu có lệnh đóng sớm (exitOnFlip) từ cuối nến i-1 -> đóng tại open[i]
        if pos_side != 0 and pos_close_next_open:
            ex_p = _apply_slippage(op[i], pos_side, is_entry=False, params=params)
            _record_close(i, ex_p, "ST_Flip")

        # 2. Khớp lệnh Market/Limit chờ từ nến i-1
        filled_this_bar = False
        if pos_side == 0 and pending_type != 0:
            if pending_type == 1:  # Market on BOS -> khớp tại open[i]
                fill_p = _apply_slippage(op[i], pending_side, is_entry=True, params=params)
                filled_this_bar = True
            elif pending_type == 2:  # Pullback Retest Limit
                if pending_side == 1 and lo[i] <= pending_entry:
                    fill_p = min(op[i], pending_entry)
                    filled_this_bar = True
                elif pending_side == -1 and hi[i] >= pending_entry:
                    fill_p = max(op[i], pending_entry)
                    filled_this_bar = True

            if filled_this_bar:
                pos_side = pending_side
                pos_entry = fill_p
                pos_entry_bar = i
                pos_entry_time = int(ts[i])
                pos_sl = pending_sl
                pos_tp = pending_tp
                pos_risk = pending_risk
                pos_qty = pending_qty
                pos_be_done = False
                pos_mae_r = 0.0
                pos_mfe_r = 0.0
                pos_close_next_open = False
                pos_meta = pending_meta
                pending_type = 0
                pending_side = 0

        # 3. Nếu đang giữ vị thế (kể cả vừa khớp trong nến i), cập nhật MAE/MFE & kiểm tra SL/TP
        if pos_side != 0:
            if pos_risk > 0:
                if pos_side == 1:
                    adv_r = max(0.0, (pos_entry - lo[i]) / pos_risk)
                    fav_r = max(0.0, (hi[i] - pos_entry) / pos_risk)
                else:
                    adv_r = max(0.0, (hi[i] - pos_entry) / pos_risk)
                    fav_r = max(0.0, (pos_entry - lo[i]) / pos_risk)
                if adv_r > pos_mae_r:
                    pos_mae_r = adv_r
                if fav_r > pos_mfe_r:
                    pos_mfe_r = fav_r

            # Quy tắc bảo thủ bắt buộc: kiểm tra SL trước TP nếu chạm cả hai trong cùng 1 nến
            if pos_side == 1:
                hit_sl = lo[i] <= pos_sl
                hit_tp = hi[i] >= pos_tp
                if hit_sl:
                    ex_p = min(op[i], pos_sl) if not filled_this_bar else pos_sl
                    ex_p = _apply_slippage(ex_p, 1, is_entry=False, params=params)
                    _record_close(i, ex_p, "BE/Trail" if pos_be_done else "SL")
                elif hit_tp:
                    ex_p = max(op[i], pos_tp) if not filled_this_bar else pos_tp
                    _record_close(i, ex_p, "TP")
            else:
                hit_sl = hi[i] >= pos_sl
                hit_tp = lo[i] <= pos_tp
                if hit_sl:
                    ex_p = max(op[i], pos_sl) if not filled_this_bar else pos_sl
                    ex_p = _apply_slippage(ex_p, -1, is_entry=False, params=params)
                    _record_close(i, ex_p, "BE/Trail" if pos_be_done else "SL")
                elif hit_tp:
                    ex_p = min(op[i], pos_tp) if not filled_this_bar else pos_tp
                    _record_close(i, ex_p, "TP")

        # =====================================================================
        # BƯỚC B: CUỐI NẾN i (CẬP NHẬT MARKET STRUCTURE, QUẢN LÝ LỆNH, TÍN HIỆU)
        # =====================================================================
        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        st_flip_bull = st_bull and (st_dir[i - 1] > 0)
        st_flip_bear = st_bear and (st_dir[i - 1] < 0)

        if st_flip_bull or st_flip_bear:
            bos_count_in_trend = 0
            last_st_flip_bar = i

        # Cập nhật Pivot High / Low TRƯỚC khi kiểm tra BOS (khớp Strategy.txt dòng 145-159)
        if not np.isnan(ph[i]):
            last_swing_high = ph[i]
            last_swing_high_bar = i - swing_len
            swing_high_broken = False
        if not np.isnan(pl[i]):
            last_swing_low = pl[i]
            last_swing_low_bar = i - swing_len
            swing_low_broken = False

        bull_break_src = (cl[i] > last_swing_high) if use_body_break else (hi[i] > last_swing_high)
        bear_break_src = (cl[i] < last_swing_low) if use_body_break else (lo[i] < last_swing_low)

        bull_bos = (not np.isnan(last_swing_high)) and (not swing_high_broken) and bull_break_src
        bear_bos = (not np.isnan(last_swing_low)) and (not swing_low_broken) and bear_break_src

        if bull_bos:
            swing_high_broken = True
        if bear_bos:
            swing_low_broken = True

        if bull_bos and st_bull:
            bos_count_in_trend += 1
        if bear_bos and st_bear:
            bos_count_in_trend += 1

        # Hủy lệnh Limit chưa khớp nếu quá hạn / đảo chiều ST / đã chạm TP
        if pending_type == 2 and pos_side == 0:
            if pending_side == 1:
                if (i - pending_bar >= pullback_max_bars):
                    cancel_stats["Limit_Expired"] += 1
                    pending_type = 0
                    pending_side = 0
                elif st_bear:
                    cancel_stats["Limit_ST_Flip"] += 1
                    pending_type = 0
                    pending_side = 0
                elif hi[i] >= pending_tp:
                    cancel_stats["Limit_Missed_TP"] += 1
                    pending_type = 0
                    pending_side = 0
            elif pending_side == -1:
                if (i - pending_bar >= pullback_max_bars):
                    cancel_stats["Limit_Expired"] += 1
                    pending_type = 0
                    pending_side = 0
                elif st_bull:
                    cancel_stats["Limit_ST_Flip"] += 1
                    pending_type = 0
                    pending_side = 0
                elif lo[i] <= pending_tp:
                    cancel_stats["Limit_Missed_TP"] += 1
                    pending_type = 0
                    pending_side = 0

        # Quản lý lệnh đang mở (BE / Trailing ST / Exit on Flip) cho nến i+1
        if pos_side == 1:
            if use_be and (not pos_be_done) and pos_risk > 0:
                if hi[i] >= pos_entry + pos_risk * be_trigger_rr:
                    pos_sl = max(pos_sl, pos_entry)
                    pos_be_done = True
            if sl_mode == "Trailing ST" and st_bull and not np.isnan(st_val[i]) and not np.isnan(atr[i]):
                trail = st_val[i] - atr[i] * sl_buffer_atr
                pos_sl = max(pos_sl, trail)
            if exit_on_flip and st_bear:
                pos_close_next_open = True
        elif pos_side == -1:
            if use_be and (not pos_be_done) and pos_risk > 0:
                if lo[i] <= pos_entry - pos_risk * be_trigger_rr:
                    pos_sl = min(pos_sl, pos_entry)
                    pos_be_done = True
            if sl_mode == "Trailing ST" and st_bear and not np.isnan(st_val[i]) and not np.isnan(atr[i]):
                trail = st_val[i] + atr[i] * sl_buffer_atr
                pos_sl = min(pos_sl, trail)
            if exit_on_flip and st_bull:
                pos_close_next_open = True

        # Kiểm tra tín hiệu vào lệnh mới khi đang trống lệnh
        if pos_side == 0 and pending_type == 0 and (not np.isnan(atr[i])) and atr[i] > 0 and (not np.isnan(st_val[i])):
            htf_bull_raw = (htf_close[i] > htf_ema[i]) if htf_filter_type == "EMA" else (htf_st_dir[i] < 0)
            htf_bear_raw = (htf_close[i] < htf_ema[i]) if htf_filter_type == "EMA" else (htf_st_dir[i] > 0)

            htf_bull_ok = (not use_htf_filter) or (not np.isnan(htf_close[i]) and htf_bull_raw)
            htf_bear_ok = (not use_htf_filter) or (not np.isnan(htf_close[i]) and htf_bear_raw)
            adx_ok = (not use_adx_filter) or (not np.isnan(adx[i]) and adx[i] >= adx_min)

            long_sig = st_bull and bull_bos and (bos_count_in_trend <= max_bos_per_trend) and htf_bull_ok and adx_ok
            short_sig = st_bear and bear_bos and (bos_count_in_trend <= max_bos_per_trend) and htf_bear_ok and adx_ok

            if long_sig or short_sig:
                sig_side = 1 if long_sig else -1
                if sig_side == 1:
                    sl_p = st_val[i] - atr[i] * sl_buffer_atr
                    planned_entry = cl[i] if entry_mode == "Market on BOS" else (last_swing_high + (cl[i] - last_swing_high) * retest_ratio)
                    sl_dist = planned_entry - sl_p
                    tp_p = planned_entry + sl_dist * rr_ratio
                    pivot_bar = last_swing_high_bar
                    bos_lvl = last_swing_high
                else:
                    sl_p = st_val[i] + atr[i] * sl_buffer_atr
                    planned_entry = cl[i] if entry_mode == "Market on BOS" else (last_swing_low - (last_swing_low - cl[i]) * retest_ratio)
                    sl_dist = sl_p - planned_entry
                    tp_p = planned_entry - sl_dist * rr_ratio
                    pivot_bar = last_swing_low_bar
                    bos_lvl = last_swing_low

                min_tick_ok = sl_dist >= max(mintick * 2.0, 1e-9)
                sl_cap_ok = (not use_sl_cap) or (sl_dist >= atr[i] * min_sl_atr and sl_dist <= atr[i] * max_sl_atr)

                if min_tick_ok and sl_cap_ok and planned_entry > 0 and equity > 0:
                    risk_money = equity * (risk_pct / 100.0)
                    raw_qty = risk_money / sl_dist
                    max_qty = (equity * max_leverage) / planned_entry
                    qty = min(raw_qty, max_qty)

                    if qty > 0:
                        # Trích xuất 26+ đặc trưng tại đúng nến xác nhận i (0% lookahead)
                        bar_range = max(hi[i] - lo[i], 1e-12)
                        body = abs(cl[i] - op[i])
                        upper_wick = hi[i] - max(op[i], cl[i])
                        lower_wick = min(op[i], cl[i]) - lo[i]
                        opp_wick = upper_wick if sig_side == 1 else lower_wick
                        dir_wick = lower_wick if sig_side == 1 else upper_wick
                        bos_break_dist = (cl[i] - bos_lvl) if sig_side == 1 else (bos_lvl - cl[i])
                        close_pos = (cl[i] - lo[i]) / bar_range
                        if sig_side == -1:
                            close_pos = 1.0 - close_pos

                        htf_aligned_val = 1.0 if ((sig_side == 1 and htf_bull_raw) or (sig_side == -1 and htf_bear_raw)) else 0.0
                        dist_ema_h1 = (cl[i] - htf_ema[i]) / atr[i] if not np.isnan(htf_ema[i]) else 0.0
                        if sig_side == -1:
                            dist_ema_h1 = -dist_ema_h1

                        btc_htf_aligned_val = 1.0 if ((sig_side == 1 and btc_htf_bull_arr[i] > 0) or (sig_side == -1 and btc_htf_bull_arr[i] < 0)) else 0.0
                        hr_rad = 2.0 * math.pi * hours_utc[i] / 24.0

                        feats = {
                            # 1. Hình thái nến BOS (6)
                            "body_ratio": body / bar_range,
                            "opp_wick_ratio": opp_wick / bar_range,
                            "dir_wick_ratio": dir_wick / bar_range,
                            "candle_range_atr": bar_range / atr[i],
                            "bos_break_atr": bos_break_dist / atr[i],
                            "close_pos_in_bar": close_pos,
                            # 2. Khối lượng (4)
                            "vol_ratio_20": float(vol_ratio_20[i]),
                            "vol_zscore_50": float(vol_zscore_50[i]),
                            "vol_x_opp_wick": float(vol_ratio_20[i]) * (opp_wick / bar_range),
                            "prev_3bar_vol_ratio": float(prev_3bar_vol_ratio[i]),
                            # 3. Hình học lệnh (6)
                            "sl_dist_atr": sl_dist / atr[i],
                            "sl_dist_pct": (sl_dist / planned_entry) * 100.0,
                            "bos_count_in_trend": float(bos_count_in_trend),
                            "bars_since_st_flip": float(i - last_st_flip_bar),
                            "bars_since_pivot": float(max(0, i - pivot_bar)),
                            "side": float(sig_side),
                            # 4. Xu hướng & Đa khung (7)
                            "adx_14": float(adx[i]) if not np.isnan(adx[i]) else 0.0,
                            "adx_slope_3": float(adx_slope_3[i]),
                            "rsi_14": float(rsi[i]) if not np.isnan(rsi[i]) else 50.0,
                            "dist_ema200_h1_atr": float(dist_ema_h1),
                            "htf_ema_slope": float(htf_ema_slope[i]) if not np.isnan(htf_ema_slope[i]) else 0.0,
                            "htf_aligned": htf_aligned_val,
                            "atr_pct": (atr[i] / cl[i]) * 100.0,
                            # 5. Bối cảnh BTC & Giờ (5)
                            "btc_ret_1h": float(btc_ret_1h_arr[i]),
                            "btc_ret_4h": float(btc_ret_4h_arr[i]),
                            "btc_htf_aligned": btc_htf_aligned_val,
                            "hour_sin": math.sin(hr_rad),
                            "hour_cos": math.cos(hr_rad),
                        }

                        pending_type = 1 if entry_mode == "Market on BOS" else 2
                        pending_side = sig_side
                        pending_bar = i
                        pending_entry = planned_entry
                        pending_sl = sl_p
                        pending_tp = tp_p
                        pending_risk = sl_dist
                        pending_qty = qty
                        pending_meta = {
                            "confirm_bar_idx": i,
                            "confirm_time": int(ts[i]),
                            "init_sl": sl_p,
                            "features": feats,
                        }

    trades_df = pd.DataFrame(trades)
    summary = compute_performance_metrics(trades_df, initial_capital=initial_capital)
    summary["symbol"] = symbol
    summary["coin_group"] = coin_group
    summary["cancel_stats"] = cancel_stats
    return trades_df, summary


def compute_performance_metrics(trades_df: pd.DataFrame, initial_capital: float = 10000.0) -> dict[str, Any]:
    if trades_df.empty:
        return {
            "total_trades": 0,
            "win_rate": 0.0,
            "profit_factor": 0.0,
            "net_profit_pct": 0.0,
            "max_drawdown_pct": 0.0,
            "expectancy_r": 0.0,
            "avg_r_win": 0.0,
            "avg_r_loss": 0.0,
            "avg_mae_r": 0.0,
            "avg_mfe_r": 0.0,
        }

    pnl = trades_df["pnl"].to_numpy(dtype=np.float64)
    r_vals = trades_df["r_mult"].to_numpy(dtype=np.float64)
    wins = pnl > 0
    gross_win = float(pnl[wins].sum())
    gross_loss = float(np.abs(pnl[~wins].sum()))
    pf = gross_win / gross_loss if gross_loss > 0 else (99.0 if gross_win > 0 else 0.0)

    # Tính đường cong vốn theo thứ tự thời gian đóng lệnh (rủi ro cố định 1% vốn ban đầu cho đa coin tổng hợp)
    ordered = trades_df.sort_values("exit_time")
    eq = initial_capital + np.cumsum(ordered["pnl"].to_numpy(dtype=np.float64))
    eq_full = np.concatenate([[initial_capital], eq])
    peak = np.maximum.accumulate(eq_full)
    dd = (peak - eq_full) / np.where(peak > 0, peak, 1.0) * 100.0

    return {
        "total_trades": int(len(trades_df)),
        "win_rate": round(float(wins.mean() * 100.0), 2),
        "profit_factor": round(float(pf), 3),
        "net_profit_pct": round(float((eq_full[-1] - initial_capital) / initial_capital * 100.0), 2),
        "max_drawdown_pct": round(float(dd.max()), 2),
        "expectancy_r": round(float(np.mean(r_vals)), 4),
        "avg_r_win": round(float(np.mean(r_vals[wins])) if wins.any() else 0.0, 3),
        "avg_r_loss": round(float(np.mean(r_vals[~wins])) if (~wins).any() else 0.0, 3),
        "avg_mae_r": round(float(trades_df["mae_r"].mean()), 3) if "mae_r" in trades_df else 0.0,
        "avg_mfe_r": round(float(trades_df["mfe_r"].mean()), 3) if "mfe_r" in trades_df else 0.0,
    }

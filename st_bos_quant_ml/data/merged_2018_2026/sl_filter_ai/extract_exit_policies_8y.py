"""
PHA A — BE Forensics & Counterfactual 5-Policy Exit Simulator (80 Coins, 8 Years, 31,893 Trades)
Mô phỏng chính xác từng cây nến M15 sau khi vào lệnh cho 5 Chính sách Thoát lệnh (Exit Policies)
với khối lượng CỐ ĐỊNH 1.0R (không phân bổ vốn!):
  - Policy A (DEFENSIVE_BE)    : Chạm +1.0R khóa ngay +0.2R, Trailing chặt ST 2H(3.0) + DC 20, TD 4h(+1.0R->+0.1R)
  - Policy B (STANDARD_K6E5)   : Nguyên bản K6-E5 (BE @1.4R -> +0.2R, ST 2H(3.9) + DC 30, TD 4h)
  - Policy C (BREATHE_ROOM)    : Tắt TD 4h; @1.4R kéo SL giảm rủi ro lên -0.25R (chống đá BE râu),
                                 @2.0R mới khóa sàn +0.5R, Trailing rộng ST 2H(4.8) (bỏ Donchian ngắn)
  - Policy D (PARTIAL_50_RUN)  : @1.4R chốt cứng 50% (+0.70R bỏ túi), 50% còn lại kéo SL lên -0.25R
                                 và thả chạy theo ST 2H(4.8) (khóa +0.5R khi chạm +2.2R)
  - Policy E (QUICK_TP_1.6R)   : Chốt dứt khoát 100% tại +1.6R (biến kèo sóng ngắn hay bị đá BE thành +1.6R!)

Đồng thời trích xuất Trạng Thái Động tại Điểm Quyết Định (ngay nến lệnh vừa chạm +1.0R):
  - reached_1r, bars_to_1r, min_r_before_1r, close_r_at_1r, btc_ret_to_1r_dir,
    oi_chg_to_1r, room_1h_at_1r, room_4h_at_1r, st_flips_since_entry, vol_ratio_at_1r
100% Zero-Lookahead & Khớp chính xác phí Taker Bitget 0.06%/chiều (0.12% khứ hồi).
"""
from __future__ import annotations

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
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"


def _resample_ohlcv(df_15m: pd.DataFrame, rule: str) -> pd.DataFrame:
    d = df_15m.copy()
    d["dt"] = pd.to_datetime(d["timestamp"], unit="ms", utc=True)
    d = d.set_index("dt")
    agg = d.resample(rule, label="left", closed="left").agg({
        "timestamp": "first", "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum",
    }).dropna(subset=["open", "high", "low", "close"])
    agg["timestamp"] = agg["timestamp"].astype(np.int64)
    return agg.reset_index(drop=True)


def _sim_trade_policy(
    policy: str,
    side: str,
    ent_bar: int,
    ep: float,
    init_sl: float,
    ru: float,
    fee_side: float,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    idx_2h: np.ndarray,
    st_tight: tuple[np.ndarray, np.ndarray, np.ndarray],
    st_std: tuple[np.ndarray, np.ndarray, np.ndarray],
    st_wide: tuple[np.ndarray, np.ndarray, np.ndarray],
    dc_20: tuple[np.ndarray, np.ndarray],
    dc_30: tuple[np.ndarray, np.ndarray],
    max_bars: int = 2000,
) -> tuple[float, str, float, int]:
    """
    Simulate exact bar-by-bar outcome of a single trade under `policy`.
    Returns: (net_r, exit_type, max_r, bars_held)
    """
    n = len(cl)
    is_long = side == "long"
    active_sl = init_sl
    trail_on = False
    td_trig = False
    breathe_armed = False
    partial_taken = False
    partial_r = 0.0
    max_r = 0.0
    bars_held = 0

    st_t_v, st_t_d, st_t_a = st_tight
    st_s_v, st_s_d, st_s_a = st_std
    st_w_v, st_w_d, st_w_a = st_wide
    dc20_lo, dc20_hi = dc_20
    dc30_lo, dc30_hi = dc_30

    end_b = min(n, ent_bar + max_bars)
    for i in range(ent_bar, end_b):
        # 1. Check SL hit intrabar
        hit_sl = (lo[i] <= active_sl) if is_long else (hi[i] >= active_sl)
        # For Policy E (Quick TP 1.6R), check TP vs SL conservatively (SL first if both on same bar)
        if policy == "E_QUICK_TP16":
            tp_px = (ep + ru * 1.60) if is_long else (ep - ru * 1.60)
            hit_tp = (hi[i] >= tp_px) if is_long else (lo[i] <= tp_px)
            if hit_sl:
                gr = (active_sl - ep) / ru if is_long else (ep - active_sl) / ru
                fee_r = ((ep + active_sl) * fee_side) / ru
                et = "sl" if (not trail_on and not td_trig) else ("trail" if gr >= 0.5 else "be")
                return float(gr - fee_r), et, float(max_r), bars_held
            if hit_tp:
                gr = 1.60
                fee_r = ((ep + tp_px) * fee_side) / ru
                return float(gr - fee_r), "trail", float(max(max_r, 1.60)), bars_held + 1

        if hit_sl:
            gr = (active_sl - ep) / ru if is_long else (ep - active_sl) / ru
            fee_r = ((ep + active_sl) * fee_side) / ru
            rem_net = gr - fee_r
            if partial_taken:
                tot_net = 0.5 * partial_r + 0.5 * rem_net
                et = "trail" if tot_net >= 0.45 else ("be" if tot_net > 0 else "sl")
                return float(tot_net), et, float(max_r), bars_held
            et = "sl" if (not trail_on and not td_trig and gr < 0.0) else ("trail" if gr >= 0.5 else "be")
            return float(rem_net), et, float(max_r), bars_held

        # 2. Bar close update
        bars_held += 1
        cur_best_r = ((hi[i] - ep) / ru) if is_long else ((ep - lo[i]) / ru)
        cur_close_r = ((cl[i] - ep) / ru) if is_long else ((ep - cl[i]) / ru)
        if cur_best_r > max_r:
            max_r = cur_best_r
        i2 = int(idx_2h[i])

        if policy == "A_DEFENSIVE_BE":
            if not trail_on and cur_best_r >= 1.0:
                lock = (ep + ru * 0.20) if is_long else (ep - ru * 0.20)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
            if trail_on:
                st_c = (st_t_v[i2] - st_t_a[i2] * 0.10) if (is_long and st_t_d[i2] < 0) else ((st_t_v[i2] + st_t_a[i2] * 0.10) if ((not is_long) and st_t_d[i2] > 0) else np.nan)
                dc_c = dc20_lo[i2] if is_long else dc20_hi[i2]
                cand = (max(st_c, dc_c) if (not np.isnan(st_c) and not np.isnan(dc_c)) else (st_c if not np.isnan(st_c) else dc_c)) if is_long else (min(st_c, dc_c) if (not np.isnan(st_c) and not np.isnan(dc_c)) else (st_c if not np.isnan(st_c) else dc_c))
                if not np.isnan(cand):
                    active_sl = max(active_sl, min(cand, cl[i])) if is_long else min(active_sl, max(cand, cl[i]))

        elif policy == "B_STANDARD":
            if not trail_on and cur_best_r >= 1.4:
                lock = (ep + ru * 0.20) if is_long else (ep - ru * 0.20)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
            elif not trail_on and bars_held >= 16 and max_r >= 1.0 and cur_close_r >= 0.2:
                lock = (ep + ru * 0.10) if is_long else (ep - ru * 0.10)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
                td_trig = True
            if trail_on:
                st_c = (st_s_v[i2] - st_s_a[i2] * 0.10) if (is_long and st_s_d[i2] < 0) else ((st_s_v[i2] + st_s_a[i2] * 0.10) if ((not is_long) and st_s_d[i2] > 0) else np.nan)
                dc_c = dc30_lo[i2] if is_long else dc30_hi[i2]
                cand = (max(st_c, dc_c) if (not np.isnan(st_c) and not np.isnan(dc_c)) else (st_c if not np.isnan(st_c) else dc_c)) if is_long else (min(st_c, dc_c) if (not np.isnan(st_c) and not np.isnan(dc_c)) else (st_c if not np.isnan(st_c) else dc_c))
                if not np.isnan(cand):
                    active_sl = max(active_sl, min(cand, cl[i])) if is_long else min(active_sl, max(cand, cl[i]))

        elif policy == "C_BREATHE_ROOM":
            # Anti-BE-Shakeout: NO Time-Decay 4h; @1.4R lift SL to -0.25R (reduce risk 75% without choking retest);
            # @2.0R lock +0.50R and start wide ST 2H(4.8) trailing (no tight Donchian)
            if not breathe_armed and cur_best_r >= 1.4:
                lock = (ep - ru * 0.25) if is_long else (ep + ru * 0.25)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                breathe_armed = True
            if not trail_on and cur_best_r >= 2.0:
                lock = (ep + ru * 0.50) if is_long else (ep - ru * 0.50)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
            if trail_on:
                st_c = (st_w_v[i2] - st_w_a[i2] * 0.10) if (is_long and st_w_d[i2] < 0) else ((st_w_v[i2] + st_w_a[i2] * 0.10) if ((not is_long) and st_w_d[i2] > 0) else np.nan)
                if not np.isnan(st_c):
                    active_sl = max(active_sl, min(st_c, cl[i])) if is_long else min(active_sl, max(st_c, cl[i]))

        elif policy == "D_PARTIAL_50_RUN":
            # @1.4R book 50% at +1.4R (+0.70R locked!), move remaining 50% SL to -0.25R,
            # @2.2R lock +0.50R & trail with wide ST 2H(4.8)
            if not partial_taken and cur_best_r >= 1.4:
                tp50_px = (ep + ru * 1.40) if is_long else (ep - ru * 1.40)
                fee_r50 = ((ep + tp50_px) * fee_side) / ru
                partial_r = 1.40 - fee_r50
                partial_taken = True
                lock = (ep - ru * 0.25) if is_long else (ep + ru * 0.25)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
            if partial_taken and not trail_on and cur_best_r >= 2.2:
                lock = (ep + ru * 0.50) if is_long else (ep - ru * 0.50)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
            if trail_on:
                st_c = (st_w_v[i2] - st_w_a[i2] * 0.10) if (is_long and st_w_d[i2] < 0) else ((st_w_v[i2] + st_w_a[i2] * 0.10) if ((not is_long) and st_w_d[i2] > 0) else np.nan)
                if not np.isnan(st_c):
                    active_sl = max(active_sl, min(st_c, cl[i])) if is_long else min(active_sl, max(st_c, cl[i]))

        elif policy == "C2_SOFT_BE_WIDE":
            # Anti-Shakeout Zero-Loss: NO Time-Decay 4h, NO tight Donchian 30!
            # @1.4R lock +0.05R (zero loss!), trail wide with ST 2H(4.8) so pullbacks don't kick out super-trends
            if not trail_on and cur_best_r >= 1.4:
                lock = (ep + ru * 0.05) if is_long else (ep - ru * 0.05)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
            if trail_on:
                st_c = (st_w_v[i2] - st_w_a[i2] * 0.10) if (is_long and st_w_d[i2] < 0) else ((st_w_v[i2] + st_w_a[i2] * 0.10) if ((not is_long) and st_w_d[i2] > 0) else np.nan)
                if not np.isnan(st_c):
                    active_sl = max(active_sl, min(st_c, cl[i])) if is_long else min(active_sl, max(st_c, cl[i]))

        elif policy == "E_QUICK_TP16":
            # Also protect via TD 4h if it fails to reach 1.6R quickly
            if not trail_on and bars_held >= 16 and max_r >= 1.0 and cur_close_r >= 0.2:
                lock = (ep + ru * 0.10) if is_long else (ep - ru * 0.10)
                active_sl = max(active_sl, min(lock, cl[i])) if is_long else min(active_sl, max(lock, cl[i]))
                trail_on = True
                td_trig = True

    # Fallback if reached end of data
    last_px = float(cl[end_b - 1])
    gr = (last_px - ep) / ru if is_long else (ep - last_px) / ru
    fee_r = ((ep + last_px) * fee_side) / ru
    rem_net = gr - fee_r
    if partial_taken:
        return float(0.5 * partial_r + 0.5 * rem_net), "trail", float(max_r), bars_held
    return float(rem_net), ("trail" if rem_net >= 0.5 else ("be" if rem_net > 0 else "sl")), float(max_r), bars_held


def process_one_coin_policies(args: tuple[str, pd.DataFrame, pd.DataFrame]) -> tuple[np.ndarray, pd.DataFrame]:
    coin, coin_trades, btc_df = args
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_sma, pine_supertrend

    ohlcv = pd.read_parquet(DATA_DIR / f"{coin}_USDT_15m.parquet").sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts = ohlcv["timestamp"].to_numpy(dtype=np.int64)
    op = ohlcv["open"].to_numpy(dtype=np.float64)
    hi = ohlcv["high"].to_numpy(dtype=np.float64)
    lo = ohlcv["low"].to_numpy(dtype=np.float64)
    cl = ohlcv["close"].to_numpy(dtype=np.float64)
    vol = ohlcv["volume"].to_numpy(dtype=np.float64)
    n = len(cl)
    ts_close = ts + 900_000

    _, st15_dir, _ = pine_supertrend(hi, lo, cl, 3.0, 21)
    vol_ma = pine_sma(vol, 20)

    df_1h = _resample_ohlcv(ohlcv, "1h")
    df_2h = _resample_ohlcv(ohlcv, "2h")
    df_4h = _resample_ohlcv(ohlcv, "4h")

    hi1, lo1 = df_1h["high"].to_numpy(dtype=np.float64), df_1h["low"].to_numpy(dtype=np.float64)
    wall_hi_1h = pd.Series(hi1).rolling(24).max().to_numpy()
    wall_lo_1h = pd.Series(lo1).rolling(24).min().to_numpy()
    ts_1h_c = df_1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000

    hi4, lo4 = df_4h["high"].to_numpy(dtype=np.float64), df_4h["low"].to_numpy(dtype=np.float64)
    wall_hi_4h = pd.Series(hi4).rolling(20).max().to_numpy()
    wall_lo_4h = pd.Series(lo4).rolling(20).min().to_numpy()
    ts_4h_c = df_4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000

    hi2, lo2, cl2 = df_2h["high"].to_numpy(dtype=np.float64), df_2h["low"].to_numpy(dtype=np.float64), df_2h["close"].to_numpy(dtype=np.float64)
    ts_2h_c = df_2h["timestamp"].to_numpy(dtype=np.int64) + 7_200_000

    st_tight = pine_supertrend(hi2, lo2, cl2, 3.0, 10)
    st_std = pine_supertrend(hi2, lo2, cl2, 3.9, 10)
    st_wide = pine_supertrend(hi2, lo2, cl2, 4.8, 10)
    dc_20 = (pd.Series(lo2).rolling(20).min().to_numpy(dtype=np.float64), pd.Series(hi2).rolling(20).max().to_numpy(dtype=np.float64))
    dc_30 = (pd.Series(lo2).rolling(30).min().to_numpy(dtype=np.float64), pd.Series(hi2).rolling(30).max().to_numpy(dtype=np.float64))

    idx_1h = np.clip(np.searchsorted(ts_1h_c, ts_close, side="right") - 1, 0, len(hi1) - 1)
    idx_2h = np.clip(np.searchsorted(ts_2h_c, ts_close, side="right") - 1, 0, len(hi2) - 1)
    idx_4h = np.clip(np.searchsorted(ts_4h_c, ts_close, side="right") - 1, 0, len(hi4) - 1)

    b_al = pd.merge_asof(pd.DataFrame({"timestamp": ts}), btc_df, on="timestamp", direction="backward", tolerance=900_000)
    btc_cl = b_al["btc_close"].ffill().to_numpy(dtype=np.float64)

    oi_val = np.full(n, np.nan, dtype=np.float64)
    dp = DERIV_DIR / f"{coin}_derivatives_15m.parquet"
    if dp.exists():
        ddf = pd.read_parquet(dp, columns=["ts", "sum_open_interest_value"]).sort_values("ts").drop_duplicates("ts")
        if len(ddf) > 10:
            m_oi = pd.merge_asof(pd.DataFrame({"ts": ts_close}), ddf, on="ts", direction="backward", tolerance=3_600_000)
            oi_val = m_oi["sum_open_interest_value"].astype(np.float64).replace(0, np.nan).to_numpy()

    ts_map = {int(t): idx for idx, t in enumerate(ts)}
    orig_idxs = coin_trades.index.to_numpy(dtype=np.int64)
    rows = []
    fee_side = 0.0006

    policies = ["A_DEFENSIVE_BE", "B_STANDARD", "C_BREATHE_ROOM", "C2_SOFT_BE_WIDE", "D_PARTIAL_50_RUN", "E_QUICK_TP16"]

    for _, tr in coin_trades.iterrows():
        ent_ts = int(tr["entry_ts"])
        side = str(tr["side"])
        is_long = side == "long"
        sgn = 1.0 if is_long else -1.0
        sl_pct = float(tr["sl_pct"])
        ent_bar = ts_map.get(ent_ts, -1)

        rec: dict[str, object] = {
            "reached_1r": 0,
            "bars_to_1r": np.nan,
            "min_r_before_1r": np.nan,
            "close_r_at_1r": np.nan,
            "btc_ret_to_1r_dir": np.nan,
            "oi_chg_to_1r": np.nan,
            "room_1h_at_1r": np.nan,
            "room_4h_at_1r": np.nan,
            "vol_ratio_at_1r": np.nan,
            "st_aligned_at_1r": np.nan,
            "body_ratio_at_1r": np.nan,
        }

        if ent_bar < 5 or ent_bar >= n - 1:
            for p in policies:
                rec[f"r_{p}"] = float(tr["net_r"])
                rec[f"et_{p}"] = str(tr["exit_type"])
            rows.append(rec)
            continue

        sig_bar = ent_bar - 1
        ep = float(op[ent_bar])
        ru = max(float(cl[sig_bar]) * (sl_pct / 100.0), 1e-9)
        init_sl = (float(cl[sig_bar]) - ru) if is_long else (float(cl[sig_bar]) + ru)

        # 1. Extract dynamic state right when trade first hits >= +1.0R (before hitting init_sl!)
        min_r_so_far = 0.0
        for b in range(ent_bar, min(n, ent_bar + 300)):
            if (lo[b] <= init_sl) if is_long else (hi[b] >= init_sl):
                break
            r_low = ((lo[b] - ep) / ru) if is_long else ((ep - hi[b]) / ru)
            if r_low < min_r_so_far:
                min_r_so_far = r_low
            r_hi = ((hi[b] - ep) / ru) if is_long else ((ep - lo[b]) / ru)
            if r_hi >= 1.0:
                rec["reached_1r"] = 1
                rec["bars_to_1r"] = float(b - ent_bar + 1)
                rec["min_r_before_1r"] = float(min_r_so_far)
                rec["close_r_at_1r"] = float(((cl[b] - ep) / ru) if is_long else ((ep - cl[b]) / ru))
                if btc_cl[sig_bar] > 1e-9:
                    rec["btc_ret_to_1r_dir"] = float(sgn * (btc_cl[b] / btc_cl[sig_bar] - 1.0))
                if not np.isnan(oi_val[sig_bar]) and not np.isnan(oi_val[b]) and oi_val[sig_bar] > 1e-9:
                    rec["oi_chg_to_1r"] = float(np.clip(oi_val[b] / oi_val[sig_bar] - 1.0, -0.5, 0.5))
                i1, i4 = int(idx_1h[b]), int(idx_4h[b])
                rec["room_1h_at_1r"] = float(((wall_hi_1h[i1] - cl[b]) / ru) if is_long else ((cl[b] - wall_lo_1h[i1]) / ru))
                rec["room_4h_at_1r"] = float(((wall_hi_4h[i4] - cl[b]) / ru) if is_long else ((cl[b] - wall_lo_4h[i4]) / ru))
                rec["vol_ratio_at_1r"] = float(vol[b] / max(vol_ma[b], 1e-9)) if not np.isnan(vol_ma[b]) else 1.0
                rec["st_aligned_at_1r"] = 1.0 if ((is_long and st15_dir[b] < 0) or ((not is_long) and st15_dir[b] > 0)) else 0.0
                br_b = max(hi[b] - lo[b], 1e-9)
                rec["body_ratio_at_1r"] = float(sgn * (cl[b] - op[b]) / br_b)
                break

        # 2. Simulate all 5 exit policies
        for p in policies:
            nr, et, _, _ = _sim_trade_policy(
                p, side, ent_bar, ep, init_sl, ru, fee_side,
                hi, lo, cl, idx_2h, st_tight, st_std, st_wide, dc_20, dc_30,
            )
            rec[f"r_{p}"] = nr
            rec[f"et_{p}"] = et
        rows.append(rec)

    return orig_idxs, pd.DataFrame(rows)


def main():
    t0 = time.time()
    print("=== PHA A: KHÁM NGHIỆM BE & MÔ PHỎNG 5 EXIT POLICIES (80 COIN, 8 NĂM, FIXED 1.0R) ===", flush=True)
    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    btc_df = pd.read_parquet(DATA_DIR / "BTC_USDT_15m.parquet", columns=["timestamp", "close"]).sort_values("timestamp").drop_duplicates("timestamp").rename(columns={"close": "btc_close"})

    parts = []
    groups = [(sym.split("/")[0], grp, btc_df) for sym, grp in df.groupby("symbol", sort=False)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(process_one_coin_policies, g) for g in groups]
        for fut in as_completed(futs):
            oidx, pdf = fut.result()
            pdf.index = oidx
            parts.append(pdf)

    pol_df = pd.concat(parts).sort_index()
    out_path = SL_AI_DIR / "exit_policies_80coins_8y.parquet"
    pol_df.to_parquet(out_path, index=False)

    # BE Forensics summary
    be_mask = (pol_df["et_B_STANDARD"] == "be").to_numpy()
    be_sub = pol_df[be_mask]
    n_be = len(be_sub)
    good_be = int((be_sub["r_C_BREATHE_ROOM"] < 0).sum())
    regret_be_win = int((be_sub["r_C_BREATHE_ROOM"] >= 1.5).sum())
    regret_be_super = int((be_sub["r_C_BREATHE_ROOM"] >= 3.0).sum())
    quick_tp_win = int((be_sub["r_E_QUICK_TP16"] >= 1.3).sum())

    print(f"\n[DONE PHA A] Lưu {len(pol_df):,} lệnh (5 Policies + Dynamic +1R State) -> {out_path} ({time.time()-t0:.1f}s)")
    print(f"\n=== KHÁM NGHIỆM {n_be:,} LỆNH BỊ ĐÁ BE (STANDARD K6-E5, 80 COIN 8 NĂM) ===")
    print(f"  - Tổng Net R của nhóm bị đá BE (Standard): {be_sub['r_B_STANDARD'].sum():+,.1f}R")
    print(f"  - Nếu nới thở (C_BREATHE_ROOM): {good_be:,} lệnh ({good_be/n_be*100:.1f}%) sập âm (Good BE cứu mạng!) | {regret_be_win:,} lệnh ({regret_be_win/n_be*100:.1f}%) chạy >=+1.5R | {regret_be_super:,} lệnh ({regret_be_super/n_be*100:.1f}%) thành SIÊU SÓNG >=+3.0R! -> Net R = {be_sub['r_C_BREATHE_ROOM'].sum():+,.1f}R")
    print(f"  - Nếu Partial 50% + Runner (D): Net R trên riêng nhóm BE = {be_sub['r_D_PARTIAL_50_RUN'].sum():+,.1f}R")
    print(f"  - Nếu chốt nhanh +1.6R (E)    : {quick_tp_win:,} lệnh ({quick_tp_win/n_be*100:.1f}%) chốt gọn +1.5R -> Net R trên nhóm BE = {be_sub['r_E_QUICK_TP16'].sum():+,.1f}R")

    print("\n=== SO SÁNH TĨNH 5 EXIT POLICIES TRÊN TOÀN BỘ 80 COIN (31,893 LỆNH, FIXED 1.0R) ===")
    for p in ["A_DEFENSIVE_BE", "B_STANDARD", "C_BREATHE_ROOM", "C2_SOFT_BE_WIDE", "D_PARTIAL_50_RUN", "E_QUICK_TP16"]:
        r = pol_df[f"r_{p}"].to_numpy()
        gp, gl = float(r[r > 0].sum()), float(-r[r < 0].sum())
        pf = gp / gl if gl > 0 else 99.0
        wr = float((r > 0).mean() * 100.0)
        et = pol_df[f"et_{p}"].to_numpy()
        print(f"  {p:18s} | Net {r.sum():+8.1f}R | PF {pf:.3f} | WR {wr:5.1f}% | SL {(et=='sl').mean()*100:4.1f}% | BE {(et=='be').mean()*100:4.1f}% | Trail {(et=='trail').mean()*100:4.1f}%")

    # Theoretical Oracle Upper Bound (if AI knew best policy for every trade reaching +1.0R)
    best_r = pol_df[[f"r_{p}" for p in ["A_DEFENSIVE_BE", "B_STANDARD", "C_BREATHE_ROOM", "C2_SOFT_BE_WIDE", "D_PARTIAL_50_RUN", "E_QUICK_TP16"]]].max(axis=1).to_numpy()
    print(f"  [ORACLE UPPER BOUND] Net {best_r.sum():+8.1f}R (dư địa tối ưu Exit: {best_r.sum() - pol_df['r_B_STANDARD'].sum():+,.1f}R!)")


if __name__ == "__main__":
    main()

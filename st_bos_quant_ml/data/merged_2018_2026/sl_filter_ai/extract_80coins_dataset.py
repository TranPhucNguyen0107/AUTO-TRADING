import os
import sys
import glob
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026"
BOT_DIR = os.path.join(DATA_DIR, "bitget_demo_bot")
OUT_DIR = os.path.join(DATA_DIR, "sl_filter_ai")
os.makedirs(OUT_DIR, exist_ok=True)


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


def process_one_coin(parquet_path: str) -> list[dict]:
    sys.path.insert(0, BOT_DIR)
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False

    from config import StrategyConfig
    from strategy_k6e5 import (
        pine_ema, pine_sma, pine_atr, pine_rsi,
        pine_supertrend, pine_bos_series, TrailContext, update_position_sl,
    )

    sym = os.path.basename(parquet_path).replace("_15m.parquet", "").replace("_", "/")
    cfg = StrategyConfig()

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

    dt_utc = pd.to_datetime(ts, unit="ms", utc=True)
    dow = dt_utc.dayofweek.to_numpy()
    hr = dt_utc.hour.to_numpy()

    st_val, st_dir, atr_core = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)
    ema50 = pine_ema(cl, 50)
    vol_ma = pine_sma(vol, cfg.vol_ma_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)
    bull_bos, bear_bos, _, _ = pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)

    # Extra sideway/whipsaw features on 15m (all strictly causal <= i)
    st_flip = np.zeros(len(cl), dtype=np.float64)
    st_flip[1:] = (st_dir[1:] != st_dir[:-1]).astype(np.float64)
    st_flips_6h = pd.Series(st_flip).rolling(24).sum().to_numpy()
    st_flips_12h = pd.Series(st_flip).rolling(48).sum().to_numpy()
    st_flips_24h = pd.Series(st_flip).rolling(96).sum().to_numpy()

    # Bars since last ST flip
    bars_since_flip = np.zeros(len(cl), dtype=np.float64)
    cnt = 0
    for k in range(1, len(cl)):
        if st_flip[k] > 0:
            cnt = 0
        else:
            cnt += 1
        bars_since_flip[k] = cnt

    above_e200 = (cl > ema200).astype(np.int8)
    e200_x = np.zeros(len(cl), dtype=np.float64)
    e200_x[1:] = (above_e200[1:] != above_e200[:-1]).astype(np.float64)
    ema200_x_12h = pd.Series(e200_x).rolling(48).sum().to_numpy()
    ema200_x_24h = pd.Series(e200_x).rolling(96).sum().to_numpy()

    above_e50 = (cl > ema50).astype(np.int8)
    e50_x = np.zeros(len(cl), dtype=np.float64)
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

    # Overlap / wickiness in last 8 bars (2 hours): avg body/range ratio
    bar_rng = np.maximum(hi - lo, 1e-9)
    body_arr = np.abs(cl - op) / bar_rng
    avg_body_2h = pd.Series(body_arr).rolling(8).mean().to_numpy()
    # Net displacement vs total path over 12h (Efficiency Ratio — Kaufman ER, low = pure sideway!)
    path_12h = pd.Series(np.abs(np.diff(cl, prepend=cl[0]))).rolling(48).sum().to_numpy()
    disp_12h = np.abs(cl - np.roll(cl, 48))
    er_12h = np.where(path_12h > 1e-12, disp_12h / path_12h, 0.0)
    path_6h = pd.Series(np.abs(np.diff(cl, prepend=cl[0]))).rolling(24).sum().to_numpy()
    disp_6h = np.abs(cl - np.roll(cl, 24))
    er_6h = np.where(path_6h > 1e-12, disp_6h / path_6h, 0.0)

    # HTF 1H
    hi_1h = df_1h["high"].to_numpy(dtype=np.float64)
    lo_1h = df_1h["low"].to_numpy(dtype=np.float64)
    cl_1h = df_1h["close"].to_numpy(dtype=np.float64)
    ema_1h = pine_ema(cl_1h, cfg.htf_ema_len)
    chop_1h = _calc_chop(hi_1h, lo_1h, cl_1h, 14)
    adx_1h = _calc_adx(hi_1h, lo_1h, cl_1h, 14)
    wall_hi_1h = pd.Series(hi_1h).rolling(24).max().to_numpy()
    wall_lo_1h = pd.Series(lo_1h).rolling(24).min().to_numpy()
    ts_1h_c = df_1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000

    # HTF 4H
    hi_4h = df_4h["high"].to_numpy(dtype=np.float64)
    lo_4h = df_4h["low"].to_numpy(dtype=np.float64)
    cl_4h = df_4h["close"].to_numpy(dtype=np.float64)
    ema_4h = pine_ema(cl_4h, cfg.htf_ema_len)
    wall_hi_4h = pd.Series(hi_4h).rolling(20).max().to_numpy()
    wall_lo_4h = pd.Series(lo_4h).rolling(20).min().to_numpy()
    ts_4h_c = df_4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000

    # HTF 2H for trailing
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

    fee_side = float(cfg.taker_fee_rate)
    pos = None
    trades = []
    n = len(cl)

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

            # Directional range positions (1.0 = right at the top/bottom wall of range!)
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

            feats = {
                "symbol": sym,
                "side": side,
                "is_long": int(side == "long"),
                "entry_ts": int(ts[i + 1]),
                "year": int(dt_utc[i].year),
                "hour_utc": int(hr[i]),
                "dow_utc": int(dow[i]),
                # Whipsaw / Sideway core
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
                # Range / Wall / Extension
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
                # Entry candle & HTF alignment
                "ok_4h": ok4_flag,
                "ok_1h": ok1_flag,
                "sl_pct": float(sl_pct),
                "vol_ratio": float(vr),
                "body_ratio": float(body_r),
                "opp_wick_ratio": float(opp_wick),
                "rsi_aligned": float(rsi14[i] if side == "long" else (100.0 - rsi14[i])),
                "m15_vol_ratio": float(m15vr),
            }

            pos = {
                "side": side, "entry_ts": int(ts[i + 1]), "entry_price": next_op,
                "init_sl": sl, "active_sl": sl, "risk_unit": sl_dist,
                "trail_on": False, "td_triggered": False, "max_r": 0.0, "bars_held": 0,
                "features": feats,
            }

    return trades


def main():
    t0 = time.time()
    files = sorted(glob.glob(os.path.join(DATA_DIR, "*_USDT_15m.parquet")))
    print(f"Bắt đầu trích xuất K6-E5 trên {len(files)} coin (12 workers)...")

    all_trades = []
    done = 0
    with ProcessPoolExecutor(max_workers=12) as ex:
        futs = {ex.submit(process_one_coin, f): os.path.basename(f) for f in files}
        for fut in as_completed(futs):
            done += 1
            res = fut.result()
            all_trades.extend(res)
            if done % 20 == 0 or done == len(files):
                print(f"  Hoàn tất {done}/{len(files)} coin | Tổng lệnh: {len(all_trades):,} ({time.time() - t0:.1f}s)")

    df = pd.DataFrame(all_trades).sort_values("entry_ts").reset_index(drop=True)

    # Label SL_NHAM: Full SL (net_r <= -0.85) AND either never ran far (max_r < 0.75) OR choppy sideway
    df["is_full_sl"] = (df["exit_type"] == "sl").astype(int)
    df["is_sl_nham"] = (
        (df["exit_type"] == "sl") & (df["max_r"] < 0.75)
    ).astype(int)
    df["is_super_win"] = (df["net_r"] >= 3.0).astype(int)

    out_path = os.path.join(OUT_DIR, "trades_80coins_k6e5.parquet")
    df.to_parquet(out_path, index=False)

    print(f"\n[DONE] Lưu {len(df):,} lệnh (80 coin, {df['year'].min()}-{df['year'].max()}) -> {out_path}")
    print(f"  Tổng Net R: {df['net_r'].sum():+,.1f}R | Full SL: {df['is_full_sl'].sum():,} ({df['is_full_sl'].mean()*100:.1f}%)")
    print(f"  SL nhảm (SL & max_r < 0.75R): {df['is_sl_nham'].sum():,} ({df['is_sl_nham'].mean()*100:.1f}%)")
    print(f"  Siêu sóng (>= +3R): {df['is_super_win'].sum():,} ({df['is_super_win'].mean()*100:.1f}%)")
    print(f"  Train (<=2023): {(df['year'] <= 2023).sum():,} lệnh | OOS Test (2024-2026): {(df['year'] >= 2024).sum():,} lệnh")


if __name__ == "__main__":
    main()

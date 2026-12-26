"""
Fast Interactive Backtest Engine cho Dashboard UI (TradingView-style Strategy Tester).
- 100% parity với strategy_k6e5.py (zero-lookahead).
- Cache dữ liệu Parquet + các chuỗi chỉ báo lõi trong RAM để đổi thông số chạy lại siêu nhanh (~0.3s / 1 coin, ~2-4s / 16 coin).
"""
from __future__ import annotations

import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from config import StrategyConfig, strategy_config_to_dict
from lm_v4_live import get_historical_lm_mult
from strategy_k6e5 import (
    TrailContext,
    pine_atr,
    pine_bos_series,
    pine_ema,
    pine_rsi,
    pine_sma,
    pine_supertrend,
    update_position_sl,
)

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_COINS_16 = [
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT",
    "XRP/USDT:USDT", "ADA/USDT:USDT", "DOGE/USDT:USDT", "LINK/USDT:USDT",
]

_CACHE_LOCK = threading.RLock()
_PARQUET_CACHE: dict[str, dict[str, Any]] = {}
_IND_CACHE: dict[tuple, Any] = {}
_MAX_IND_CACHE = 400


def _sym_to_base(sym: str) -> str:
    return sym.split("/")[0].strip().upper()


def _load_coin_data(sym: str) -> dict[str, Any] | None:
    base = _sym_to_base(sym)
    with _CACHE_LOCK:
        if base in _PARQUET_CACHE:
            return _PARQUET_CACHE[base]

    p = os.path.join(DATA_DIR, f"{base}_USDT_15m.parquet")
    if not os.path.exists(p):
        return None

    df = pd.read_parquet(p)
    df.rename(columns={c: c.lower() for c in df.columns}, inplace=True)
    if "timestamp" not in df.columns:
        df["timestamp"] = df["open_time"] if "open_time" in df.columns else (df.index.astype("int64") // 10**6)
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = df["timestamp"].astype("int64") // 10**6
    df = df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return None

    dt_all = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
    df_idx = df.copy()
    df_idx.index = dt_all

    def resamp(rule: str) -> pd.DataFrame:
        r = df_idx.resample(rule).agg({
            "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
        }).dropna()
        r["timestamp"] = (r.index.astype("int64") // 10**6).astype("int64")
        return r.reset_index(drop=True)

    df_1h = resamp("1h")
    df_2h = resamp("2h")
    df_4h = resamp("4h")

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    ts_m15_close = ts + 900_000
    ts_1h_c = df_1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000
    ts_2h_c = df_2h["timestamp"].to_numpy(dtype=np.int64) + 7_200_000
    ts_4h_c = df_4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000

    hi_1h = df_1h["high"].to_numpy(dtype=np.float64)
    lo_1h = df_1h["low"].to_numpy(dtype=np.float64)

    bundle = {
        "base": base,
        "op": df["open"].to_numpy(dtype=np.float64),
        "hi": df["high"].to_numpy(dtype=np.float64),
        "lo": df["low"].to_numpy(dtype=np.float64),
        "cl": df["close"].to_numpy(dtype=np.float64),
        "vol": df["volume"].to_numpy(dtype=np.float64),
        "ts": ts,
        "dow": dt_all.dt.dayofweek.to_numpy(dtype=np.int8),
        "hr": dt_all.dt.hour.to_numpy(dtype=np.int8),
        "cl_1h": df_1h["close"].to_numpy(dtype=np.float64),
        "box_hi_1h": pd.Series(hi_1h).rolling(24).max().to_numpy(dtype=np.float64),
        "box_lo_1h": pd.Series(lo_1h).rolling(24).min().to_numpy(dtype=np.float64),
        "hi_2h": df_2h["high"].to_numpy(dtype=np.float64),
        "lo_2h": df_2h["low"].to_numpy(dtype=np.float64),
        "cl_2h": df_2h["close"].to_numpy(dtype=np.float64),
        "cl_4h": df_4h["close"].to_numpy(dtype=np.float64),
        "ts_4h_c": ts_4h_c,
        "idx_1h": np.searchsorted(ts_1h_c, ts_m15_close, side="right") - 1,
        "idx_2h": np.searchsorted(ts_2h_c, ts_m15_close, side="right") - 1,
        "idx_4h": np.searchsorted(ts_4h_c, ts_m15_close, side="right") - 1,
    }
    with _CACHE_LOCK:
        _PARQUET_CACHE[base] = bundle
    return bundle


def _get_cached_ind(key: tuple, fn) -> Any:
    with _CACHE_LOCK:
        if key in _IND_CACHE:
            return _IND_CACHE[key]
    val = fn()
    with _CACHE_LOCK:
        if len(_IND_CACHE) >= _MAX_IND_CACHE:
            _IND_CACHE.clear()
        _IND_CACHE[key] = val
    return val


def _run_single_coin(sym: str, cfg: StrategyConfig) -> list[dict[str, Any]]:
    d = _load_coin_data(sym)
    if d is None:
        return []
    base = d["base"]
    op, hi, lo, cl, vol, ts = d["op"], d["hi"], d["lo"], d["cl"], d["vol"], d["ts"]
    dow, hr = d["dow"], d["hr"]
    idx_1h, idx_2h, idx_4h = d["idx_1h"], d["idx_2h"], d["idx_4h"]
    cl_1h, cl_4h = d["cl_1h"], d["cl_4h"]
    box_hi_1h, box_lo_1h = d["box_hi_1h"], d["box_lo_1h"]
    hi_2h, lo_2h, cl_2h = d["hi_2h"], d["lo_2h"], d["cl_2h"]
    n = len(cl)

    st_val, st_dir, atr_core = _get_cached_ind(
        (base, "st", cfg.st_atr_len, round(cfg.st_factor, 4)),
        lambda: pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len),
    )
    atr14, atr50 = _get_cached_ind(
        (base, "atr14_50"),
        lambda: (pine_atr(hi, lo, cl, 14), pine_atr(hi, lo, cl, 50)),
    )
    ema200 = _get_cached_ind(
        (base, "ema_m15", cfg.ema200_m15_len),
        lambda: pine_ema(cl, cfg.ema200_m15_len),
    )
    vol_ma = _get_cached_ind(
        (base, "vol_ma", cfg.vol_ma_len),
        lambda: pine_sma(vol, cfg.vol_ma_len),
    )
    rsi14 = _get_cached_ind(
        (base, "rsi", cfg.rsi_len),
        lambda: pine_rsi(cl, cfg.rsi_len),
    )
    bull_bos, bear_bos = _get_cached_ind(
        (base, "bos", cfg.swing_len, cfg.use_body_break),
        lambda: pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)[:2],
    )
    ema_1h = _get_cached_ind(
        (base, "ema_1h", cfg.htf_ema_len),
        lambda: pine_ema(cl_1h, cfg.htf_ema_len),
    )
    ema_4h = _get_cached_ind(
        (base, "ema_4h", cfg.htf_ema_len),
        lambda: pine_ema(cl_4h, cfg.htf_ema_len),
    )
    use_s9 = bool(getattr(cfg, "use_s9_btc_ema_guard", False))
    s9_thr = float(getattr(cfg, "s9_max_ema_dist_atr", 4.0))
    use_h2 = bool(getattr(cfg, "use_h2_short_4h_slope", False))
    btc_cl_4h = None
    btc_ema_4h = None
    idx_btc_4h = None
    if use_s9:
        d_btc = d if base == "BTC" else _load_coin_data("BTC/USDT:USDT")
        if d_btc is not None and "ts_4h_c" in d_btc:
            btc_cl_4h = d_btc["cl_4h"]
            btc_ema_4h = _get_cached_ind(
                ("BTC", "ema_4h", cfg.htf_ema_len),
                lambda: pine_ema(d_btc["cl_4h"], cfg.htf_ema_len),
            )
            idx_btc_4h = idx_4h if base == "BTC" else _get_cached_ind(
                (base, "idx_btc_4h"),
                lambda: np.searchsorted(d_btc["ts_4h_c"], ts + 900_000, side="right") - 1,
            )
    st2h_val, st2h_dir, st2h_atr = _get_cached_ind(
        (base, "st2h", cfg.trail_st_atr_len, round(cfg.trail_st_factor, 4)),
        lambda: pine_supertrend(hi_2h, lo_2h, cl_2h, cfg.trail_st_factor, cfg.trail_st_atr_len),
    )
    dc_lo_2h, dc_hi_2h = _get_cached_ind(
        (base, "dc2h", cfg.donchian_len),
        lambda: (
            pd.Series(lo_2h).rolling(cfg.donchian_len).min().to_numpy(dtype=np.float64),
            pd.Series(hi_2h).rolling(cfg.donchian_len).max().to_numpy(dtype=np.float64),
        ),
    )

    lb = max(1, int(cfg.st_flip_lookback))
    st_flip_arr = _get_cached_ind(
        (base, "st_flip", cfg.st_atr_len, round(cfg.st_factor, 4), lb),
        lambda: pd.Series((np.diff(st_dir, prepend=st_dir[0]) != 0).astype(np.int32)).rolling(lb).sum().to_numpy(dtype=np.float64),
    )
    ema_cross_arr = None
    if cfg.use_late_wall_filter:
        ema_cross_arr = _get_cached_ind(
            (base, "ema_x", cfg.ema200_m15_len, lb),
            lambda: pd.Series(np.abs(np.diff((cl > ema200).astype(np.int32), prepend=int(cl[0] > ema200[0])))).rolling(lb).sum().to_numpy(dtype=np.float64),
        )

    fee_side = float(cfg.taker_fee_rate)
    start_i = max(260, cfg.ema200_m15_len + 10, lb + 5)
    pos: dict[str, Any] | None = None
    trades: list[dict[str, Any]] = []

    for i in range(start_i, n - 1):
        i1, i2, i4 = int(idx_1h[i]), int(idx_2h[i]), int(idx_4h[i])
        if i1 < cfg.htf_ema_len or i4 < cfg.htf_ema_len or i2 < cfg.donchian_len:
            continue

        if pos is not None:
            side_p = pos["side"]
            # Fixed RR TP check when trailing is disabled
            if not cfg.use_trailing_st:
                tp_px = pos["entry_price"] + pos["risk_unit"] * cfg.fixed_rr if side_p == "long" else pos["entry_price"] - pos["risk_unit"] * cfg.fixed_rr
                hit_sl = (lo[i] <= pos["active_sl"]) if side_p == "long" else (hi[i] >= pos["active_sl"])
                hit_tp = (hi[i] >= tp_px) if side_p == "long" else (lo[i] <= tp_px)
                if hit_sl or hit_tp:
                    ex = pos["active_sl"] if hit_sl else tp_px
                    ep, ru = pos["entry_price"], pos["risk_unit"]
                    gr = (ex - ep) / ru if side_p == "long" else (ep - ex) / ru
                    fee_r = ((ep + ex) * fee_side) / ru
                    sm = float(pos.get("size_mult", 1.0))
                    trades.append({
                        "symbol": sym, "side": side_p, "entry_ts": pos["entry_ts"], "exit_ts": int(ts[i]),
                        "r": float((gr - fee_r) * sm), "gross_r": float(gr * sm), "fee_r": float(fee_r * sm),
                    })
                    pos = None
                    continue
                continue

            hit = (lo[i] <= pos["active_sl"]) if side_p == "long" else (hi[i] >= pos["active_sl"])
            if hit:
                ep, ex, ru = pos["entry_price"], pos["active_sl"], pos["risk_unit"]
                gr = (ex - ep) / ru if side_p == "long" else (ep - ex) / ru
                fee_r = ((ep + ex) * fee_side) / ru
                sm = float(pos.get("size_mult", 1.0))
                trades.append({
                    "symbol": sym, "side": side_p, "entry_ts": pos["entry_ts"], "exit_ts": int(ts[i]),
                    "r": float((gr - fee_r) * sm), "gross_r": float(gr * sm), "fee_r": float(fee_r * sm),
                })
                pos = None
                continue

            update_position_sl(
                pos, float(hi[i]), float(lo[i]), float(cl[i]),
                TrailContext(float(st2h_val[i2]), float(st2h_dir[i2]), float(st2h_atr[i2]), float(dc_lo_2h[i2]), float(dc_hi_2h[i2])),
                cfg,
            )
            continue

        if not (bull_bos[i] or bear_bos[i]):
            continue
        if cfg.use_r3_wknd and dow[i] in (5, 6) and hr[i] >= 18:
            continue
        if np.isnan(st_val[i]) or np.isnan(atr_core[i]) or np.isnan(ema200[i]) or np.isnan(ema_4h[i4]) or np.isnan(ema_1h[i1]):
            continue
        if cfg.use_st_flip_filter and st_flip_arr[i] >= cfg.max_st_flips_12h:
            continue

        ok4_b, ok4_s = cl_4h[i4] > ema_4h[i4], cl_4h[i4] < ema_4h[i4]
        ok1_b, ok1_s = cl_1h[i1] > ema_1h[i1], cl_1h[i1] < ema_1h[i1]
        htf_b = (not cfg.use_htf_4h) or ((ok4_b or ok1_b) if cfg.use_htf_1h_or else ok4_b)
        htf_s = (not cfg.use_htf_4h) or ((ok4_s or ok1_s) if cfg.use_htf_1h_or else ok4_s)

        vr = (vol[i] / vol_ma[i]) if (not np.isnan(vol_ma[i]) and vol_ma[i] > 0) else 1.0
        m15vr = (atr14[i] / atr50[i]) if (not np.isnan(atr50[i]) and atr50[i] > 0) else np.nan
        br = max(hi[i] - lo[i], 1e-12)
        if cfg.use_vol_confirm and vr < cfg.min_vol_ratio:
            continue
        if cfg.use_body_filter and abs(cl[i] - op[i]) / br < cfg.min_body_ratio:
            continue
        if cfg.use_squeeze_cap and (np.isnan(m15vr) or m15vr > cfg.max_m15_vol_ratio):
            continue

        side, sl, sl_dist = None, 0.0, 0.0
        ema_dist_atr = (abs(cl[i] - ema200[i]) / atr14[i]) if (not np.isnan(atr14[i]) and atr14[i] > 0.0) else 0.0
        btc4_b, btc4_s = True, True
        if use_s9 and btc_cl_4h is not None and btc_ema_4h is not None and idx_btc_4h is not None:
            ib4 = int(idx_btc_4h[i])
            if ib4 >= cfg.htf_ema_len and not np.isnan(btc_ema_4h[ib4]):
                btc4_b = btc_cl_4h[ib4] > btc_ema_4h[ib4]
                btc4_s = btc_cl_4h[ib4] < btc_ema_4h[ib4]

        if bull_bos[i] and st_dir[i] < 0 and (not cfg.use_ema200_m15 or cl[i] > ema200[i]) and htf_b:
            if use_s9 and (not btc4_b) and ema_dist_atr > s9_thr:
                continue
            if cfg.use_opp_wick_flt and (hi[i] - cl[i]) / br > cfg.max_opp_wick_ratio:
                continue
            if cfg.use_rsi_filter and not np.isnan(rsi14[i]) and rsi14[i] > cfg.rsi_long_max:
                continue
            sl = float(st_val[i] - atr_core[i] * cfg.sl_buffer_atr)
            sl_dist = float(cl[i] - sl)
            sl_pct = sl_dist / cl[i] * 100.0
            cap = min(cfg.max_sl_long_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_b) else cfg.max_sl_long_pct
            if sl_dist <= cl[i] * 1e-5 or (cfg.use_max_sl_pct and sl_pct > cap) or (cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct):
                continue
            side = "long"
        elif bear_bos[i] and st_dir[i] > 0 and (not cfg.use_ema200_m15 or cl[i] < ema200[i]) and htf_s:
            if use_h2 and i4 >= 6 and (not np.isnan(ema_4h[i4 - 6])) and ema_4h[i4] > ema_4h[i4 - 6]:
                continue
            if use_s9 and (not btc4_s) and ema_dist_atr > s9_thr:
                continue
            if cfg.use_opp_wick_flt and (cl[i] - lo[i]) / br > cfg.max_opp_wick_ratio:
                continue
            if cfg.use_rsi_filter and not np.isnan(rsi14[i]) and rsi14[i] < cfg.rsi_short_min:
                continue
            sl = float(st_val[i] + atr_core[i] * cfg.sl_buffer_atr)
            sl_dist = float(sl - cl[i])
            sl_pct = sl_dist / cl[i] * 100.0
            cap = min(cfg.max_sl_short_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_s) else cfg.max_sl_short_pct
            if sl_dist <= cl[i] * 1e-5 or (cfg.use_max_sl_pct and sl_pct > cap) or (cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct):
                continue
            side = "short"

        if side:
            next_op = float(op[i + 1])
            if (side == "long" and next_op <= sl) or (side == "short" and next_op >= sl):
                continue
            if cfg.use_late_wall_filter and ema_cross_arr is not None:
                if st_flip_arr[i] == 3 and ema_cross_arr[i] >= 4:
                    sgn = 1.0 if side == "long" else -1.0
                    room_r = ((box_hi_1h[i1] - next_op) / sl_dist) if side == "long" else ((next_op - box_lo_1h[i1]) / sl_dist)
                    rng16 = float(np.max(hi[i - 15 : i + 1]) - np.min(lo[i - 15 : i + 1]))
                    rng48 = max(float(np.max(hi[i - 47 : i + 1]) - np.min(lo[i - 47 : i + 1])), 1e-9)
                    imp4_r = sgn * (cl[i] - cl[i - 4]) / sl_dist
                    if room_r < 0.25 and (rng16 / rng48) >= 0.85 and imp4_r >= 0.65:
                        continue
            lm_mult = 1.0
            if getattr(cfg, "use_lm_filter", False):
                lm_mult = get_historical_lm_mult(sym, int(ts[i + 1]), float(getattr(cfg, "lm_boost_mult", 1.25)))
                if lm_mult <= 0.0:
                    continue
            pos = {
                "side": side,
                "entry_ts": int(ts[i + 1]),
                "entry_price": next_op,
                "init_sl": sl,
                "active_sl": sl,
                "risk_unit": sl_dist,
                "size_mult": lm_mult,
                "trail_on": False,
                "td_triggered": False,
                "max_r": 0.0,
                "bars_held": 0,
            }
    return trades


def _build_period_rows(buckets: dict[str, list[float]]) -> list[dict[str, Any]]:
    rows = []
    for period, vals in sorted(buckets.items(), key=lambda kv: kv[0], reverse=True):
        n = len(vals)
        if n == 0:
            continue
        wins = [v for v in vals if v > 0]
        losses = [v for v in vals if v <= 0]
        trail = sum(1 for v in vals if v >= 0.5)
        be = sum(1 for v in vals if 0 < v < 0.5)
        sl = len(losses)
        gp = sum(wins)
        gl = abs(sum(losses))
        pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
        tot = sum(vals)
        cum_p = peak_p = mdd_p = 0.0
        for v in vals:
            cum_p += v
            if cum_p > peak_p:
                peak_p = cum_p
            dd_p = peak_p - cum_p
            if dd_p > mdd_p:
                mdd_p = dd_p
        rows.append({
            "period": period, "n": n, "wr": round(len(wins) / n * 100.0, 1),
            "sl": sl, "be": be, "trail": trail, "pf": round(pf, 2),
            "total_r": round(tot, 2), "avg_r": round(tot / n, 2),
            "max_dd_r": round(mdd_p, 2),
            "max_r": round(max(vals), 2), "min_r": round(min(vals), 2),
        })
    return rows


def _aggregate_trades(trades: list[dict[str, Any]]) -> dict[str, Any]:
    trades_sorted = sorted(trades, key=lambda x: x["exit_ts"])
    n = len(trades_sorted)
    if n == 0:
        return {
            "total_trades": 0, "wins": 0, "losses": 0, "true_wins": 0, "be_wins": 0,
            "win_rate": 0.0, "total_r": 0.0, "total_gross_r": 0.0, "total_fee_r": 0.0,
            "expectancy_r": 0.0, "profit_factor": 0.0, "payoff_ratio": 0.0,
            "avg_win_r": 0.0, "avg_loss_r": 0.0, "best_r": 0.0, "worst_r": 0.0,
            "max_dd_r": 0.0, "cur_dd_r": 0.0, "recovery_factor": 0.0,
            "max_win_streak": 0, "max_loss_streak": 0,
            "by_side": {"long": {"n": 0, "wr": 0.0, "r": 0.0}, "short": {"n": 0, "wr": 0.0, "r": 0.0}},
            "by_exit": {"sl": {"n": 0, "r": 0.0}, "be": {"n": 0, "r": 0.0}, "trail": {"n": 0, "r": 0.0}},
            "by_year": [], "by_month": [], "by_week": [], "by_day": [], "equity_curve": [],
        }

    wins, losses = [], []
    true_wins = be_wins = sl_cnt = 0
    max_ws = max_ls = cur_ws = cur_ls = 0
    cum_r = peak_r = max_dd = 0.0
    tot_gross_r = tot_fee_r = 0.0

    by_side = {"long": {"n": 0, "w": 0, "r": 0.0}, "short": {"n": 0, "w": 0, "r": 0.0}}
    by_exit = {"sl": {"n": 0, "r": 0.0}, "be": {"n": 0, "r": 0.0}, "trail": {"n": 0, "r": 0.0}}
    yr_b: dict[str, list[float]] = {}
    mo_b: dict[str, list[float]] = {}
    wk_b: dict[str, list[float]] = {}
    day_b: dict[str, list[float]] = {}
    mo_last_ts: dict[str, tuple[int, float]] = {}

    for t in trades_sorted:
        rv = t["r"]
        tot_gross_r += t["gross_r"]
        tot_fee_r += t["fee_r"]
        cum_r += rv
        if cum_r > peak_r:
            peak_r = cum_r
        dd = peak_r - cum_r
        if dd > max_dd:
            max_dd = dd

        if rv > 0:
            wins.append(rv)
            cur_ws += 1
            cur_ls = 0
            if cur_ws > max_ws:
                max_ws = cur_ws
            if rv >= 0.5:
                true_wins += 1
                by_exit["trail"]["n"] += 1
                by_exit["trail"]["r"] += rv
            else:
                be_wins += 1
                by_exit["be"]["n"] += 1
                by_exit["be"]["r"] += rv
        else:
            losses.append(rv)
            sl_cnt += 1
            cur_ls += 1
            cur_ws = 0
            if cur_ls > max_ls:
                max_ls = cur_ls
            by_exit["sl"]["n"] += 1
            by_exit["sl"]["r"] += rv

        sd = t["side"]
        by_side[sd]["n"] += 1
        by_side[sd]["r"] += rv
        if rv > 0:
            by_side[sd]["w"] += 1

        dt = datetime.fromtimestamp(t["exit_ts"] / 1000.0, tz=timezone.utc)
        yk = f"{dt.year}"
        mk = f"{dt.year}-{dt.month:02d}"
        iso = dt.isocalendar()
        wk = f"{iso.year}-W{iso.week:02d}"
        dk = f"{dt.year}-{dt.month:02d}-{dt.day:02d}"
        yr_b.setdefault(yk, []).append(rv)
        mo_b.setdefault(mk, []).append(rv)
        wk_b.setdefault(wk, []).append(rv)
        day_b.setdefault(dk, []).append(rv)
        mo_last_ts[mk] = (int(t["exit_ts"] // 1000), round(cum_r, 2))

    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
    avg_w = (gp / len(wins)) if wins else 0.0
    avg_l = (gl / len(losses)) if losses else 0.0
    payoff = (avg_w / avg_l) if avg_l > 0 else 0.0
    recov = (cum_r / max_dd) if max_dd > 0 else 0.0
    eq_curve = [{"time": ts_s, "cum_r": cr} for _, (ts_s, cr) in sorted(mo_last_ts.items())]

    return {
        "total_trades": n,
        "wins": len(wins),
        "losses": sl_cnt,
        "true_wins": true_wins,
        "be_wins": be_wins,
        "win_rate": round(len(wins) / n * 100.0, 1),
        "total_r": round(cum_r, 2),
        "total_gross_r": round(tot_gross_r, 2),
        "total_fee_r": round(tot_fee_r, 2),
        "expectancy_r": round(cum_r / n, 2),
        "profit_factor": round(pf, 2),
        "payoff_ratio": round(payoff, 2),
        "avg_win_r": round(avg_w, 2),
        "avg_loss_r": round(avg_l, 2),
        "best_r": round(max(t["r"] for t in trades_sorted), 2),
        "worst_r": round(min(t["r"] for t in trades_sorted), 2),
        "max_dd_r": round(max_dd, 2),
        "cur_dd_r": round(peak_r - cum_r, 2),
        "recovery_factor": round(recov, 2),
        "max_win_streak": max_ws,
        "max_loss_streak": max_ls,
        "by_side": {
            "long": {
                "n": by_side["long"]["n"],
                "wr": round(by_side["long"]["w"] / by_side["long"]["n"] * 100.0, 1) if by_side["long"]["n"] else 0.0,
                "r": round(by_side["long"]["r"], 2),
            },
            "short": {
                "n": by_side["short"]["n"],
                "wr": round(by_side["short"]["w"] / by_side["short"]["n"] * 100.0, 1) if by_side["short"]["n"] else 0.0,
                "r": round(by_side["short"]["r"], 2),
            },
        },
        "by_exit": {
            "sl": {"n": by_exit["sl"]["n"], "r": round(by_exit["sl"]["r"], 2)},
            "be": {"n": by_exit["be"]["n"], "r": round(by_exit["be"]["r"], 2)},
            "trail": {"n": by_exit["trail"]["n"], "r": round(by_exit["trail"]["r"], 2)},
        },
        "by_year": _build_period_rows(yr_b),
        "by_month": _build_period_rows(mo_b),
        "by_week": _build_period_rows(wk_b),
        "by_day": _build_period_rows(day_b),
        "equity_curve": eq_curve,
    }


def run_interactive_backtest(
    cfg: StrategyConfig,
    symbols: list[str] | None = None,
    only_symbol: str = "ALL",
) -> dict[str, Any]:
    t0 = time.time()
    target_syms = list(symbols) if symbols else list(DEFAULT_COINS_16)
    if only_symbol and only_symbol != "ALL":
        target_syms = [only_symbol]

    all_trades: list[dict[str, Any]] = []
    by_coin_rows: list[dict[str, Any]] = []
    by_coin_detail: dict[str, dict[str, Any]] = {}

    if len(target_syms) > 1 and bool(getattr(cfg, "use_s9_btc_ema_guard", False)):
        _load_coin_data("BTC/USDT:USDT")

    if len(target_syms) > 1:
        max_w = min(len(target_syms), max(2, min(8, (os.cpu_count() or 4))))
        with ThreadPoolExecutor(max_workers=max_w, thread_name_prefix="BTWorker") as pool:
            coin_results = list(pool.map(lambda s: (s, _run_single_coin(s, cfg)), target_syms))
    else:
        coin_results = [(s, _run_single_coin(s, cfg)) for s in target_syms]

    for sym, c_trades in coin_results:
        all_trades.extend(c_trades)
        c_agg = _aggregate_trades(c_trades)
        by_coin_detail[sym] = c_agg
        by_coin_rows.append({
            "symbol": sym,
            "n": c_agg["total_trades"],
            "wr": c_agg["win_rate"],
            "pf": c_agg["profit_factor"],
            "total_r": c_agg["total_r"],
            "avg_r": c_agg["expectancy_r"],
            "best_r": c_agg["best_r"],
            "worst_r": c_agg["worst_r"],
        })

    by_coin_rows.sort(key=lambda x: x["total_r"], reverse=True)
    agg = _aggregate_trades(all_trades)

    if all_trades:
        min_dt = datetime.fromtimestamp(min(t["entry_ts"] for t in all_trades) / 1000.0, tz=timezone.utc).strftime("%d/%m/%Y")
        max_dt = datetime.fromtimestamp(max(t["exit_ts"] for t in all_trades) / 1000.0, tz=timezone.utc).strftime("%d/%m/%Y")
        rng_txt = f"{min_dt} → {max_dt} · {len(target_syms)} coin · Phí {cfg.taker_fee_rate*200:.2f}%/vòng"
    else:
        rng_txt = f"Không có lệnh nào khớp · {len(target_syms)} coin"

    agg["label"] = "Interactive Backtest"
    agg["range"] = rng_txt
    agg["coins"] = len(target_syms)
    agg["by_coin"] = by_coin_rows
    agg["by_coin_detail"] = by_coin_detail
    agg["elapsed_sec"] = round(time.time() - t0, 2)
    agg["config_used"] = strategy_config_to_dict(cfg)
    return agg

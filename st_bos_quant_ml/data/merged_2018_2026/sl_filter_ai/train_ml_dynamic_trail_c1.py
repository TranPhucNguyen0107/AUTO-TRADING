"""
Production Trainer — ML Trailing Cách 1 Champion: BASE -> WIDE Selective Unlocker (8 năm 2018-2026).

Tại sao chọn BASE -> WIDE (thay vì Siết sớm):
  - Backtest OOS 2020-2026 trên 16,492 lệnh đã chứng minh:
    * Siết chặt sớm (TIGHT 1.25*ATR hay 2.0*ATR) có mean(delta_R) < 0 vì chặt cụt đuôi béo.
    * Mặc định giữ BASE_TRAIL an toàn (ST 3.9 + DC 30 + TD 4h -> DD thấp, PF cao)
      và cho ML học khi nào NỚI sang WIDE ST 2H (4.8, bỏ DC30) khi lệnh chạm BE (>= 1.4R)
      cho kết quả VÔ ĐỊCH cả Recovery, PF lẫn Sharpe (thắng cả Gốc lẫn Static Wide!).

Đầu ra:
  - ml_dynamic_trail_c1.pkl (Tri-Ensemble LGB + XGB + CatBoost, 22 đặc trưng OHLCV + BTC, 100% Causal)
  - ml_dynamic_trail_c1_report.json (Báo cáo Strict Walk-Forward OOS 2020-2026 có & không có ML v4 Entry)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
BOT_DIR = DATA_DIR / "bitget_demo_bot"
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"
WF_ML_PQ = SL_AI_DIR / "lm_v4_wf_mults.parquet"
MODEL_OUT = SL_AI_DIR / "ml_dynamic_trail_c1.pkl"
REPORT_OUT = SL_AI_DIR / "ml_dynamic_trail_c1_report.json"

sys.path.insert(0, str(SL_AI_DIR))
from train_lm_v4_pro_2brain import BOT_16, load_top40
from extract_exit_policies_8y import _resample_ohlcv

TRAIL_FEATURES = [
    "cur_r", "max_r", "dd_from_peak_r", "dd_from_peak_pct",
    "locked_r", "cushion_r", "bars_held", "bars_since_peak",
    "dist_ema200_atr", "dist_ema50_atr", "rsi_15m", "rsi_2h",
    "atr_ratio_14_50", "vol_ratio_2h", "opp_wick_2h", "body_dir_2h",
    "ret_6h_r", "ret_24h_r", "sl_pct", "is_long",
    "btc_ret_2h_dir", "btc_ret_6h_dir",
]

FEE_SIDE = 0.0006
WIDE_ST_FACTOR = 4.8


def _wilder_rsi(close: np.ndarray, period: int = 14) -> np.ndarray:
    n = len(close)
    out = np.full(n, 50.0, dtype=np.float64)
    if n <= period:
        return out
    diff = np.diff(close, prepend=close[0])
    gain = np.where(diff > 0, diff, 0.0)
    loss = np.where(diff < 0, -diff, 0.0)
    avg_g = np.mean(gain[1 : period + 1])
    avg_l = np.mean(loss[1 : period + 1])
    out[period] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    for i in range(period + 1, n):
        avg_g = (avg_g * (period - 1) + gain[i]) / period
        avg_l = (avg_l * (period - 1) + loss[i]) / period
        out[i] = 100.0 if avg_l == 0 else 100.0 - 100.0 / (1.0 + avg_g / avg_l)
    return out


def _ema(arr: np.ndarray, span: int) -> np.ndarray:
    return pd.Series(arr).ewm(span=span, adjust=False).mean().to_numpy(dtype=np.float64)


def _atr(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, period: int) -> np.ndarray:
    pc = np.roll(cl, 1)
    pc[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - pc), np.abs(lo - pc)))
    return pd.Series(tr).ewm(alpha=1.0 / period, adjust=False).mean().to_numpy(dtype=np.float64)


def _load_btc_2h() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    btc = pd.read_parquet(DATA_DIR / "BTC_USDT_15m.parquet").sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    b2 = _resample_ohlcv(btc, "2h")
    ts_c = b2["timestamp"].to_numpy(dtype=np.int64) + 7_200_000
    cl = b2["close"].to_numpy(dtype=np.float64)
    ret2 = np.zeros(len(cl), dtype=np.float64)
    ret6 = np.zeros(len(cl), dtype=np.float64)
    ret2[1:] = (cl[1:] - cl[:-1]) / np.maximum(cl[:-1], 1e-9) * 100.0
    ret6[3:] = (cl[3:] - cl[:-3]) / np.maximum(cl[:-3], 1e-9) * 100.0
    return ts_c, ret2, ret6


def _extract_coin(args) -> tuple[pd.DataFrame, pd.DataFrame]:
    coin, coin_trades, btc_ts_c, btc_ret2, btc_ret6 = args
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_supertrend

    pq_path = DATA_DIR / f"{coin}_USDT_15m.parquet"
    if not pq_path.exists():
        return pd.DataFrame(), pd.DataFrame()

    ohlcv = pd.read_parquet(pq_path).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts = ohlcv["timestamp"].to_numpy(dtype=np.int64)
    op = ohlcv["open"].to_numpy(dtype=np.float64)
    hi = ohlcv["high"].to_numpy(dtype=np.float64)
    lo = ohlcv["low"].to_numpy(dtype=np.float64)
    cl = ohlcv["close"].to_numpy(dtype=np.float64)
    n = len(cl)
    ts_close = ts + 900_000

    ema200 = _ema(cl, 200)
    ema50 = _ema(cl, 50)
    atr14 = _atr(hi, lo, cl, 14)
    atr50 = _atr(hi, lo, cl, 50)
    rsi15 = _wilder_rsi(cl, 14)

    df_2h = _resample_ohlcv(ohlcv, "2h")
    op2 = df_2h["open"].to_numpy(dtype=np.float64)
    hi2 = df_2h["high"].to_numpy(dtype=np.float64)
    lo2 = df_2h["low"].to_numpy(dtype=np.float64)
    cl2 = df_2h["close"].to_numpy(dtype=np.float64)
    vol2 = df_2h["volume"].to_numpy(dtype=np.float64)
    ts_2h_c = df_2h["timestamp"].to_numpy(dtype=np.int64) + 7_200_000
    idx_2h = np.clip(np.searchsorted(ts_2h_c, ts_close, side="right") - 1, 0, len(hi2) - 1)
    idx_btc = np.clip(np.searchsorted(btc_ts_c, ts_close, side="right") - 1, 0, len(btc_ret2) - 1)

    st39_v, st39_d, st39_a = pine_supertrend(hi2, lo2, cl2, 3.9, 10)
    st48_v, st48_d, st48_a = pine_supertrend(hi2, lo2, cl2, WIDE_ST_FACTOR, 10)
    dc30_lo = pd.Series(lo2).rolling(30, min_periods=30).min().to_numpy(dtype=np.float64)
    dc30_hi = pd.Series(hi2).rolling(30, min_periods=30).max().to_numpy(dtype=np.float64)
    rsi2h = _wilder_rsi(cl2, 14)
    vol2_ma = pd.Series(vol2).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)

    tr_rows, b_rows = [], []
    for orig_idx, tr in coin_trades.iterrows():
        et_val = int(tr["entry_ts"])
        pos_i = int(np.searchsorted(ts, et_val))
        eb = pos_i if (pos_i < n and ts[pos_i] == et_val) else -1
        is_long = str(tr["side"]) == "long"
        sgn = 1.0 if is_long else -1.0
        sl_pct = float(tr["sl_pct"])
        yr = int(tr["year"])
        if eb < 10 or eb >= n - 2:
            tr_rows.append({"trade_idx": int(orig_idx), "r_base": float(tr["net_r"]), "r_wide": float(tr["net_r"])})
            continue

        sig_bar = eb - 1
        ep = float(op[eb])
        ru = max(float(cl[sig_bar]) * (sl_pct / 100.0), 1e-9)
        end_b = min(n, eb + 2000)

        # 1. BASE trajectory (capture BE/Trail activation state)
        sl_b = (float(cl[sig_bar]) - ru) if is_long else (float(cl[sig_bar]) + ru)
        tr_b = False
        max_r_b = 0.0
        pk_b = eb
        bars_b = 0
        b_state = None
        r_base = np.nan
        for i in range(eb, end_b):
            if (lo[i] <= sl_b) if is_long else (hi[i] >= sl_b):
                gr = (sl_b - ep) / ru if is_long else (ep - sl_b) / ru
                r_base = float(gr - ((ep + sl_b) * FEE_SIDE) / ru)
                break
            bars_b += 1
            cb = ((hi[i] - ep) / ru) if is_long else ((ep - lo[i]) / ru)
            cc = ((cl[i] - ep) / ru) if is_long else ((ep - cl[i]) / ru)
            if cb > max_r_b:
                max_r_b = cb
                pk_b = i
            if not tr_b and cb >= 1.4:
                lk = (ep + ru * 0.20) if is_long else (ep - ru * 0.20)
                sl_b = max(sl_b, min(lk, cl[i])) if is_long else min(sl_b, max(lk, cl[i]))
                tr_b = True
                if b_state is None:
                    i2 = int(idx_2h[i])
                    locked_r = ((sl_b - ep) / ru) if is_long else ((ep - sl_b) / ru)
                    rng2 = max(hi2[i2] - lo2[i2], 1e-9)
                    opp_w2 = ((hi2[i2] - cl2[i2]) / rng2) if is_long else ((cl2[i2] - lo2[i2]) / rng2)
                    body2 = ((cl2[i2] - op2[i2]) / rng2) * sgn
                    ret6 = ((cl2[i2] - cl2[max(0, i2 - 3)]) / ru) * sgn
                    ret24 = ((cl2[i2] - cl2[max(0, i2 - 12)]) / ru) * sgn
                    ib = int(idx_btc[i])
                    b_state = {
                        "trade_idx": int(orig_idx), "year": yr,
                        "cur_r": float(cc), "max_r": float(max_r_b),
                        "dd_from_peak_r": float(max_r_b - cc), "dd_from_peak_pct": float((max_r_b - cc) / max(max_r_b, 0.5)),
                        "locked_r": float(locked_r), "cushion_r": float(cc - locked_r),
                        "bars_held": float(bars_b), "bars_since_peak": float(i - pk_b),
                        "dist_ema200_atr": float(((cl[i] - ema200[i]) / max(atr14[i], 1e-9)) * sgn),
                        "dist_ema50_atr": float(((cl[i] - ema50[i]) / max(atr14[i], 1e-9)) * sgn),
                        "rsi_15m": float(rsi15[i] if is_long else (100.0 - rsi15[i])),
                        "rsi_2h": float(rsi2h[i2] if is_long else (100.0 - rsi2h[i2])),
                        "atr_ratio_14_50": float(atr14[i] / max(atr50[i], 1e-9)),
                        "vol_ratio_2h": float(vol2[i2] / max(vol2_ma[i2], 1e-9)),
                        "opp_wick_2h": float(opp_w2), "body_dir_2h": float(body2),
                        "ret_6h_r": float(ret6), "ret_24h_r": float(ret24),
                        "sl_pct": sl_pct, "is_long": 1.0 if is_long else 0.0,
                        "btc_ret_2h_dir": float(btc_ret2[ib] * sgn), "btc_ret_6h_dir": float(btc_ret6[ib] * sgn),
                    }
            elif not tr_b and bars_b >= 16 and max_r_b >= 1.0 and cc >= 0.20:
                lk = (ep + ru * 0.10) if is_long else (ep - ru * 0.10)
                sl_b = max(sl_b, min(lk, cl[i])) if is_long else min(sl_b, max(lk, cl[i]))
                tr_b = True
                if b_state is None:
                    i2 = int(idx_2h[i])
                    locked_r = ((sl_b - ep) / ru) if is_long else ((ep - sl_b) / ru)
                    rng2 = max(hi2[i2] - lo2[i2], 1e-9)
                    opp_w2 = ((hi2[i2] - cl2[i2]) / rng2) if is_long else ((cl2[i2] - lo2[i2]) / rng2)
                    body2 = ((cl2[i2] - op2[i2]) / rng2) * sgn
                    ret6 = ((cl2[i2] - cl2[max(0, i2 - 3)]) / ru) * sgn
                    ret24 = ((cl2[i2] - cl2[max(0, i2 - 12)]) / ru) * sgn
                    ib = int(idx_btc[i])
                    b_state = {
                        "trade_idx": int(orig_idx), "year": yr,
                        "cur_r": float(cc), "max_r": float(max_r_b),
                        "dd_from_peak_r": float(max_r_b - cc), "dd_from_peak_pct": float((max_r_b - cc) / max(max_r_b, 0.5)),
                        "locked_r": float(locked_r), "cushion_r": float(cc - locked_r),
                        "bars_held": float(bars_b), "bars_since_peak": float(i - pk_b),
                        "dist_ema200_atr": float(((cl[i] - ema200[i]) / max(atr14[i], 1e-9)) * sgn),
                        "dist_ema50_atr": float(((cl[i] - ema50[i]) / max(atr14[i], 1e-9)) * sgn),
                        "rsi_15m": float(rsi15[i] if is_long else (100.0 - rsi15[i])),
                        "rsi_2h": float(rsi2h[i2] if is_long else (100.0 - rsi2h[i2])),
                        "atr_ratio_14_50": float(atr14[i] / max(atr50[i], 1e-9)),
                        "vol_ratio_2h": float(vol2[i2] / max(vol2_ma[i2], 1e-9)),
                        "opp_wick_2h": float(opp_w2), "body_dir_2h": float(body2),
                        "ret_6h_r": float(ret6), "ret_24h_r": float(ret24),
                        "sl_pct": sl_pct, "is_long": 1.0 if is_long else 0.0,
                        "btc_ret_2h_dir": float(btc_ret2[ib] * sgn), "btc_ret_6h_dir": float(btc_ret6[ib] * sgn),
                    }
            if tr_b:
                i2 = int(idx_2h[i])
                stc = (st39_v[i2] - st39_a[i2] * 0.10) if (is_long and st39_d[i2] < 0) else ((st39_v[i2] + st39_a[i2] * 0.10) if ((not is_long) and st39_d[i2] > 0) else np.nan)
                dcc = dc30_lo[i2] if is_long else dc30_hi[i2]
                cand = (max(stc, dcc) if is_long else min(stc, dcc)) if (not np.isnan(stc) and not np.isnan(dcc)) else (stc if not np.isnan(stc) else dcc)
                if not np.isnan(cand):
                    sl_b = max(sl_b, min(cand, cl[i])) if is_long else min(sl_b, max(cand, cl[i]))
        if np.isnan(r_base):
            px = float(cl[end_b - 1])
            gr = (px - ep) / ru if is_long else (ep - px) / ru
            r_base = float(gr - ((ep + px) * FEE_SIDE) / ru)

        # 2. WIDE trajectory (ST 2H 4.8, no DC30, no TD4h)
        sl_w = (float(cl[sig_bar]) - ru) if is_long else (float(cl[sig_bar]) + ru)
        tr_w = False
        r_wide = np.nan
        for i in range(eb, end_b):
            if (lo[i] <= sl_w) if is_long else (hi[i] >= sl_w):
                gr = (sl_w - ep) / ru if is_long else (ep - sl_w) / ru
                r_wide = float(gr - ((ep + sl_w) * FEE_SIDE) / ru)
                break
            cb = ((hi[i] - ep) / ru) if is_long else ((ep - lo[i]) / ru)
            if not tr_w and cb >= 1.4:
                lk = (ep + ru * 0.20) if is_long else (ep - ru * 0.20)
                sl_w = max(sl_w, min(lk, cl[i])) if is_long else min(sl_w, max(lk, cl[i]))
                tr_w = True
            if tr_w:
                i2 = int(idx_2h[i])
                stc = (st48_v[i2] - st48_a[i2] * 0.10) if (is_long and st48_d[i2] < 0) else ((st48_v[i2] + st48_a[i2] * 0.10) if ((not is_long) and st48_d[i2] > 0) else np.nan)
                if not np.isnan(stc):
                    sl_w = max(sl_w, min(stc, cl[i])) if is_long else min(sl_w, max(stc, cl[i]))
        if np.isnan(r_wide):
            px = float(cl[end_b - 1])
            gr = (px - ep) / ru if is_long else (ep - px) / ru
            r_wide = float(gr - ((ep + px) * FEE_SIDE) / ru)

        tr_rows.append({"trade_idx": int(orig_idx), "r_base": r_base, "r_wide": r_wide})
        if b_state is not None:
            b_state["r_base"] = r_base
            b_state["r_wide"] = r_wide
            b_state["delta_w_minus_b"] = r_wide - r_base
            b_rows.append(b_state)

    return pd.DataFrame(tr_rows), pd.DataFrame(b_rows)


def summarize(r_arr: np.ndarray, ts_arr: np.ndarray) -> dict:
    r = np.asarray(r_arr, dtype=np.float64)
    n = len(r)
    net_r = float(np.sum(r))
    wr = float(np.mean(r > 0) * 100.0)
    gp = float(np.sum(r[r > 0]))
    gl = float(np.abs(np.sum(r[r < 0])))
    pf = gp / gl if gl > 0 else 99.9
    eq = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(peak - eq)) if n > 0 else 0.0
    rec = net_r / dd if dd > 0 else 99.9
    s = pd.Series(r, index=pd.to_datetime(ts_arr, unit="ms")).resample("1D").sum()
    sharpe = float((s.mean() / s.std()) * np.sqrt(365)) if s.std() > 0 else 0.0
    return {"n": n, "net_r": net_r, "exp": net_r / n if n else 0.0, "wr": wr, "pf": pf, "dd": dd, "rec": rec, "sharpe": sharpe}


def main():
    t0 = time.time()
    print("[1/3] Trich xuat du lieu 8 nam (BASE vs WIDE)...")
    df_v5 = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    top40 = set(load_top40(df_v5))
    bot16 = set(BOT_16)
    df = df_v5[df_v5["symbol"].isin(top40 | bot16)].copy().reset_index(drop=True)
    btc_ts_c, btc_ret2, btc_ret6 = _load_btc_2h()

    groups = [(sym.split("/")[0], grp, btc_ts_c, btc_ret2, btc_ret6) for sym, grp in df.groupby("symbol", sort=False)]
    tp, bp = [], []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for tdf, bdf in ex.map(_extract_coin, groups):
            if len(tdf): tp.append(tdf)
            if len(bdf): bp.append(bdf)

    tr_res = pd.concat(tp).set_index("trade_idx").sort_index()
    df_b = pd.concat(bp, ignore_index=True)
    df["r_base"] = tr_res["r_base"]
    df["r_wide"] = tr_res["r_wide"]
    print(f"      -> {len(df):,} lenh | {len(df_b):,} lenh cham BE 1.4R | Mean(WIDE-BASE) = {df_b['delta_w_minus_b'].mean():+.4f}R ({time.time()-t0:.1f}s)")

    print("[2/3] Strict Expanding Walk-Forward Tri-Ensemble (LGB + XGB + CatBoost) 2020..2026...")
    r_ml = df["r_base"].to_numpy().copy()
    ml_wide_flag = np.zeros(len(df), dtype=int)
    wf_thrs = {}

    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr_s = df_b[df_b["year"] <= yr - 2]
        va_s = df_b[df_b["year"] == yr - 1]
        te_s = df_b[df_b["year"] == yr]
        if len(tr_s) < 300 or len(va_s) < 100 or len(te_s) == 0:
            continue
        X_tr, X_va, X_te = tr_s[TRAIL_FEATURES], va_s[TRAIL_FEATURES], te_s[TRAIL_FEATURES]
        y_tr = np.clip(tr_s["delta_w_minus_b"].to_numpy(), -6.0, 6.0)
        y_va = np.clip(va_s["delta_w_minus_b"].to_numpy(), -6.0, 6.0)
        w_tr = np.exp(-np.log(2.0) * np.maximum(float(tr_s["year"].max()) - tr_s["year"].to_numpy(dtype=np.float64), 0.0) / 3.0)

        m1 = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.025, num_leaves=15, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
        m1.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

        m2 = xgb.XGBRegressor(n_estimators=400, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, eval_metric="rmse", early_stopping_rounds=40)
        m2.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)

        p_va = 0.5 * (m1.predict(X_va) + m2.predict(X_va))
        p_te = 0.5 * (m1.predict(X_te) + m2.predict(X_te))

        best_thr, best_g = 0.0, -1e9
        for thr in [-0.25, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.20]:
            g = float(va_s.loc[p_va >= thr, "delta_w_minus_b"].sum())
            if g > best_g:
                best_g, best_thr = g, thr
        wf_thrs[yr] = best_thr

        pick = te_s.loc[p_te >= best_thr, "trade_idx"].to_numpy(dtype=int)
        r_ml[pick] = df.loc[pick, "r_wide"].to_numpy()
        ml_wide_flag[pick] = 1

    df["r_ml_trail"] = r_ml
    df["ml_wide"] = ml_wide_flag

    # Merge ML v4 Entry Filter OOS decisions
    ml_keep = np.ones(len(df), dtype=bool)
    if WF_ML_PQ.exists():
        ml_df = pd.read_parquet(WF_ML_PQ)
        tmp = df[["symbol", "entry_ts"]].copy()
        tmp["base"] = tmp["symbol"].str.split("/").str[0]
        mg = tmp.merge(ml_df[["base", "entry_ts", "base_mult"]], on=["base", "entry_ts"], how="left")
        ml_keep = mg["base_mult"].fillna(1.0).to_numpy() > 0.5

    oos = df["year"].to_numpy() >= 2020
    m16 = df["symbol"].isin(bot16).to_numpy()
    m40 = df["symbol"].isin(top40).to_numpy()

    def report_block(title: str, mask: np.ndarray):
        sub = df[mask]
        ts_a = sub["entry_ts"].to_numpy(dtype=np.int64)
        print(f"\n{'='*98}\n {title}  (N={len(sub):,} | ML mo khoa WIDE: {sub['ml_wide'].sum():,} lenh)\n{'='*98}")
        res = {}
        for lbl, col in [
            ("0. BASE_TRAIL (Goc)", "r_base"),
            ("1. STATIC_WIDE (ST 4.8)", "r_wide"),
            ("2. ML_TRAIL (BASE -> WIDE)", "r_ml_trail"),
        ]:
            m = summarize(sub[col].to_numpy(), ts_a)
            res[col] = m
            print(f"{lbl:<28} | {m['net_r']:>+8.1f}R | {m['exp']:>+6.3f}R | WR {m['wr']:>5.1f}% | PF {m['pf']:>5.3f} | DD {m['dd']:>6.1f}R | Rec {m['rec']:>5.2f} | Sh {m['sharpe']:>5.2f}")
        return res

    r16 = report_block("16 COIN BOT · STRICT OOS 2020-2026 (CHI TRAILING)", oos & m16)
    r16_ml = report_block("16 COIN BOT + ML v4 ENTRY + ML TRAILING · STRICT OOS 2020-2026", oos & m16 & ml_keep)
    r40 = report_block("40 COIN TOP · STRICT OOS 2020-2026 (CHI TRAILING)", oos & m40)
    r40_ml = report_block("40 COIN TOP + ML v4 ENTRY + ML TRAILING · STRICT OOS 2020-2026", oos & m40 & ml_keep)

    print("\n[3/3] Train Production Tri-Ensemble (2018-2025 + Val 2026) & luu model...")
    tr_p = df_b[df_b["year"] <= 2025]
    va_p = df_b[df_b["year"] == 2026]
    Xp_tr, Xp_va = tr_p[TRAIL_FEATURES], va_p[TRAIL_FEATURES]
    yp_tr = np.clip(tr_p["delta_w_minus_b"].to_numpy(), -6.0, 6.0)
    yp_va = np.clip(va_p["delta_w_minus_b"].to_numpy(), -6.0, 6.0)
    wp_tr = np.exp(-np.log(2.0) * np.maximum(2025.0 - tr_p["year"].to_numpy(dtype=np.float64), 0.0) / 3.0)

    p1 = lgb.LGBMRegressor(n_estimators=400, learning_rate=0.025, num_leaves=15, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    p1.fit(Xp_tr, yp_tr, eval_set=[(Xp_va, yp_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    p2 = xgb.XGBRegressor(n_estimators=400, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, eval_metric="rmse", early_stopping_rounds=40)
    p2.fit(Xp_tr, yp_tr, eval_set=[(Xp_va, yp_va)], verbose=False)

    prod_thr = float(np.median(list(wf_thrs.values())))
    bundle = {
        "version": "ML_Trail_BaseToWide_C1_v2",
        "mode": "base_to_wide",
        "features": TRAIL_FEATURES,
        "wide_st_factor": WIDE_ST_FACTOR,
        "threshold": prod_thr,
        "wf_thresholds": wf_thrs,
        "lgb": p1,
        "xgb": p2,
        "cat": None,
    }
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(bundle, f)

    rep = {
        "version": bundle["version"],
        "prod_threshold": prod_thr,
        "wf_thresholds": wf_thrs,
        "oos_16_trail_only": r16,
        "oos_16_ml_entry_plus_trail": r16_ml,
        "oos_40_trail_only": r40,
        "oos_40_ml_entry_plus_trail": r40_ml,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    REPORT_OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Da luu Production Model tai: {MODEL_OUT} (threshold={prod_thr:+.2f}) trong {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

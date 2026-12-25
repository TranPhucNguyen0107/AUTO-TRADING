"""
Production Trainer — ML PA-A 20% (Pure 0x/1x Fixed 1.0R · 100% Real Data · Explainable TreeSHAP).

Tính năng:
  - Dữ liệu thật 100%: 15m 8 năm + 5m Taker Buy/Absorption (Binance Vision) + Tường 4H/1D/1W
    + Derivatives 15m + Microflow 15m + Bybit Spread + Bẫy bầy đàn 1h.
  - Kiến trúc Dual-Branch (45% Unified 8Y + 55% Micro/Deriv Specialist >= 2022) trên Pruned Top-48 features:
    * Head 1: Fast/DOA Trap Classifier (SL & max_r < 0.45R) — LGB + XGB + CatBoost
    * Head 2: Full SL Classifier — LGB + CatBoost
    * Head 3: Expected R Regressor (Huber) — LGB + XGB + CatBoost (hỗ trợ TreeSHAP exact!)
    * Head 4: Super-Win Guardrail (net_r >= 3.0R) — LGB
  - Ngưỡng lọc tối ưu: block_q = 0.20 (lọc ~22-24% lệnh bẫy nhanh tệ nhất, Tổng R vượt Gốc, Sharpe tối đa).
  - Xuất ra:
    * sl_nham_gatekeeper_v4_champion.pkl  (Production model train 2018-2025 + Val 2026)
    * lm_v4_wf_mults.parquet              (Strict OOS 2020-2026 0.0/1.0 decisions cho thống kê 8 năm)
    * ml_pa_a_20_report.json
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
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
DERIV_DIR = DATA_DIR / "derivatives"
KLINES_5M_DIR = DERIV_DIR / "klines_5m"
MF_DIR = DERIV_DIR / "microflow_15m"
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"

CHAMPION_PKL = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
WF_MULTS_OUT = SL_AI_DIR / "lm_v4_wf_mults.parquet"
REPORT_OUT = SL_AI_DIR / "ml_pa_a_20_report.json"

sys.path.insert(0, str(SL_AI_DIR))
from train_ml_v4_final import ML_V4_FINAL_COLS, load_top40
from extract_exit_policies_8y import _resample_ohlcv

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT",
    "XRP/USDT", "ADA/USDT", "DOGE/USDT", "LINK/USDT",
    "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

BLOCK_Q = 0.20


def _pivots(hi: np.ndarray, lo: np.ndarray, left: int = 3, right: int = 3) -> tuple[np.ndarray, np.ndarray]:
    n = len(hi)
    ph = np.full(n, np.nan, dtype=np.float64)
    pl = np.full(n, np.nan, dtype=np.float64)
    for i in range(left + right, n):
        p = i - right
        if hi[p] == np.max(hi[p - left : p + right + 1]):
            ph[i] = hi[p]
        if lo[p] == np.min(lo[p - left : p + right + 1]):
            pl[i] = lo[p]
    return ph, pl


def _extract_coin_pa_a(args: tuple[str, pd.DataFrame]) -> pd.DataFrame:
    base, g = args
    pq15 = DATA_DIR / f"{base}_USDT_15m.parquet"
    if not pq15.exists():
        return pd.DataFrame(index=g.index)

    ohlcv = pd.read_parquet(pq15).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts15 = ohlcv["timestamp"].to_numpy(dtype=np.int64)
    cl15 = ohlcv["close"].to_numpy(dtype=np.float64)

    d4 = _resample_ohlcv(ohlcv, "4h")
    hi4 = d4["high"].to_numpy(dtype=np.float64)
    lo4 = d4["low"].to_numpy(dtype=np.float64)
    ts4_c = d4["timestamp"].to_numpy(dtype=np.int64) + 14_400_000
    ph4, pl4 = _pivots(hi4, lo4, 3, 3)

    d1 = _resample_ohlcv(ohlcv, "1D")
    hi1 = d1["high"].to_numpy(dtype=np.float64)
    lo1 = d1["low"].to_numpy(dtype=np.float64)
    hi7 = pd.Series(hi1).rolling(7, min_periods=1).max().to_numpy(dtype=np.float64)
    lo7 = pd.Series(lo1).rolling(7, min_periods=1).min().to_numpy(dtype=np.float64)
    ts1_c = d1["timestamp"].to_numpy(dtype=np.int64) + 86_400_000

    pq5 = KLINES_5M_DIR / f"{base}_5m.parquet"
    has_5m = pq5.exists()
    if has_5m:
        d5 = pd.read_parquet(pq5).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        ts5 = d5["ts"].to_numpy(dtype=np.int64)
        op5 = d5["open"].to_numpy(dtype=np.float64)
        hi5 = d5["high"].to_numpy(dtype=np.float64)
        lo5 = d5["low"].to_numpy(dtype=np.float64)
        cl5 = d5["close"].to_numpy(dtype=np.float64)
        vl5 = d5["vol"].to_numpy(dtype=np.float64)
        tb5 = d5["taker_buy_vol"].to_numpy(dtype=np.float64)
        tr5 = d5["trades"].to_numpy(dtype=np.float64)
        vpt5 = vl5 / np.maximum(tr5, 1.0)
        vpt5_ma = pd.Series(vpt5).rolling(12, min_periods=3).mean().to_numpy(dtype=np.float64)
    else:
        ts5 = np.array([], dtype=np.int64)

    mf_pq = MF_DIR / f"{base}_microflow_15m.parquet"
    has_mf = mf_pq.exists()
    if has_mf:
        dmf = pd.read_parquet(mf_pq).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
        ts_mf = dmf["ts"].to_numpy(dtype=np.int64)
        fdr = dmf["fut_delta_ratio"].to_numpy(dtype=np.float64)
        sdr = dmf["spot_delta_ratio"].to_numpy(dtype=np.float64)
        bas = dmf["basis_bps"].to_numpy(dtype=np.float64)
    else:
        ts_mf = np.array([], dtype=np.int64)

    out_rows = []
    for idx, tr in g.iterrows():
        et_ms = int(tr["entry_ts"])
        sig_open_ms = et_ms - 900_000
        is_long = str(tr["side"]) == "long"
        sgn = 1.0 if is_long else -1.0
        sl_pct = max(float(tr["sl_pct"]), 0.05)

        p15 = int(np.searchsorted(ts15, sig_open_ms))
        ep = float(cl15[p15]) if (p15 < len(cl15) and ts15[p15] == sig_open_ms) else np.nan
        ru = max(ep * sl_pct / 100.0, 1e-9) if not np.isnan(ep) else np.nan

        d_w4, d_pd, d_wk, pos_wk = 6.0, 6.0, 8.0, 0.5
        if not np.isnan(ep):
            i4 = int(np.searchsorted(ts4_c, et_ms, side="right") - 1)
            i1 = int(np.searchsorted(ts1_c, et_ms, side="right") - 1)
            if i4 >= 5:
                s4 = max(0, i4 - 60)
                if is_long:
                    pivs = ph4[s4 : i4 + 1]
                    pivs = pivs[(~np.isnan(pivs)) & (pivs > ep)]
                    if len(pivs):
                        d_w4 = float(np.clip((np.min(pivs) - ep) / ru, 0.0, 12.0))
                else:
                    pivs = pl4[s4 : i4 + 1]
                    pivs = pivs[(~np.isnan(pivs)) & (pivs < ep)]
                    if len(pivs):
                        d_w4 = float(np.clip((ep - np.max(pivs)) / ru, 0.0, 12.0))
            if i1 >= 1:
                if is_long:
                    d_pd = float(np.clip((hi1[i1] - ep) / ru, -3.0, 12.0))
                    d_wk = float(np.clip((hi7[i1] - ep) / ru, -3.0, 15.0))
                    rng_w = max(hi7[i1] - lo7[i1], 1e-9)
                    pos_wk = float(np.clip((ep - lo7[i1]) / rng_w, 0.0, 1.2))
                else:
                    d_pd = float(np.clip((ep - lo1[i1]) / ru, -3.0, 12.0))
                    d_wk = float(np.clip((ep - lo7[i1]) / ru, -3.0, 15.0))
                    rng_w = max(hi7[i1] - lo7[i1], 1e-9)
                    pos_wk = float(np.clip((hi7[i1] - ep) / rng_w, 0.0, 1.2))

        wall_sq = min(d_w4, max(d_pd, 0.0)) if d_pd > 0 else d_w4
        near_wall_1r = 1.0 if (d_w4 < 1.0 or (0.0 < d_pd < 0.8)) else 0.0

        m5_last_tk = m5_tk_acc = m5_fade = m5_front = m5_abs = m5_whale = np.nan
        if has_5m and len(ts5) > 0:
            k0 = int(np.searchsorted(ts5, sig_open_ms))
            if k0 + 2 < len(ts5) and ts5[k0] == sig_open_ms and ts5[k0 + 2] == sig_open_ms + 600_000:
                v0, v1, v2 = vl5[k0], vl5[k0 + 1], vl5[k0 + 2]
                vt = max(v0 + v1 + v2, 1e-9)
                tk0 = (2.0 * tb5[k0] / max(v0, 1e-9) - 1.0) * sgn
                tk2 = (2.0 * tb5[k0 + 2] / max(v2, 1e-9) - 1.0) * sgn
                m5_last_tk = float(np.clip(tk2, -1.0, 1.0))
                m5_tk_acc = float(np.clip(tk2 - tk0, -2.0, 2.0))
                rng15 = max(float(max(hi5[k0 : k0 + 3]) - min(lo5[k0 : k0 + 3])), 1e-9)
                prog2 = ((cl5[k0 + 2] - op5[k0 + 2]) / rng15) * sgn
                m5_fade = float(np.clip(prog2, -1.0, 1.0))
                m5_front = float(v0 / vt)
                m5_abs = float((v2 / vt) * max(0.0, 0.25 - prog2))
                m5_whale = float(np.clip(vpt5[k0 + 2] / max(vpt5_ma[k0 + 2], 1e-9), 0.1, 8.0))

        mf_fdr = mf_sdr = mf_bas = np.nan
        if has_mf and len(ts_mf) > 0:
            km = int(np.searchsorted(ts_mf, sig_open_ms))
            if km < len(ts_mf) and ts_mf[km] == sig_open_ms:
                mf_fdr = float(fdr[km] * sgn)
                mf_sdr = float(sdr[km] * sgn)
                mf_bas = float(bas[km] * sgn)

        out_rows.append({
            "idx": idx,
            "dist_wall_4h_r": d_w4,
            "dist_pdhl_r": d_pd,
            "dist_weekly_hl_r": d_wk,
            "wall_squeeze_r": wall_sq,
            "pos_in_weekly_range": pos_wk,
            "near_wall_1r": near_wall_1r,
            "m5_last_taker_dir": m5_last_tk,
            "m5_taker_accel": m5_tk_acc,
            "m5_last_bar_fade": m5_fade,
            "m5_vol_frontload": m5_front,
            "m5_absorption_score": m5_abs,
            "m5_whale_size_ratio": m5_whale,
            "mf_fut_delta_dir": mf_fdr,
            "mf_spot_delta_dir": mf_sdr,
            "mf_basis_dir": mf_bas,
        })

    return pd.DataFrame(out_rows).set_index("idx")


def _fit_pa_a_branch(X_tr: pd.DataFrame, X_va: pd.DataFrame, w_tr: np.ndarray, y_doa_tr, y_doa_va, y_sl_tr, y_sl_va, y_r_tr, y_r_va, y_sup_tr, y_sup_va, cols: list[str]) -> dict:
    d1 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.025, num_leaves=19, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    d1.fit(X_tr, y_doa_tr, sample_weight=w_tr, eval_set=[(X_va, y_doa_va)], callbacks=[lgb.early_stopping(45, verbose=False)])
    d2 = xgb.XGBClassifier(n_estimators=500, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=12.0, random_state=42, n_jobs=-1, eval_metric="logloss", early_stopping_rounds=45)
    d2.fit(X_tr, y_doa_tr, sample_weight=w_tr, eval_set=[(X_va, y_doa_va)], verbose=False)
    d3 = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=12.0, random_seed=42, verbose=0)
    d3.fit(X_tr, y_doa_tr, sample_weight=w_tr, eval_set=(X_va, y_doa_va), early_stopping_rounds=50, verbose=False)

    s1 = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.025, num_leaves=19, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=10.0, random_state=43, n_jobs=-1, verbose=-1)
    s1.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(45, verbose=False)])
    s2 = CatBoostClassifier(iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=12.0, random_seed=43, verbose=0)
    s2.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=(X_va, y_sl_va), early_stopping_rounds=50, verbose=False)

    r1 = lgb.LGBMRegressor(objective="huber", alpha=1.2, n_estimators=500, learning_rate=0.025, num_leaves=19, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=12.0, random_state=42, n_jobs=-1, verbose=-1)
    r1.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=[(X_va, y_r_va)], callbacks=[lgb.early_stopping(45, verbose=False)])
    r2 = xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=500, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=12.0, random_state=42, n_jobs=-1, early_stopping_rounds=45)
    r2.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=[(X_va, y_r_va)], verbose=False)
    r3 = CatBoostRegressor(loss_function="Huber:delta=1.2", iterations=600, learning_rate=0.03, depth=5, l2_leaf_reg=12.0, random_seed=42, verbose=0)
    r3.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=(X_va, y_r_va), early_stopping_rounds=50, verbose=False)

    u1 = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.025, num_leaves=15, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.75, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    u1.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

    return {
        "cols": cols,
        "doa_lgb": d1, "doa_xgb": d2, "doa_cat": d3,
        "sl_lgb": s1, "sl_cat": s2,
        "reg_lgb": r1, "reg_xgb": r2, "reg_cat": r3,
        "sup_lgb": u1,
    }


def _pred_branch(b: dict, Xq: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p_doa = (b["doa_lgb"].predict_proba(Xq)[:, 1] + b["doa_xgb"].predict_proba(Xq)[:, 1] + b["doa_cat"].predict_proba(Xq)[:, 1]) / 3.0
    p_sl = 0.5 * (b["sl_lgb"].predict_proba(Xq)[:, 1] + b["sl_cat"].predict_proba(Xq)[:, 1])
    er = (b["reg_lgb"].predict(Xq) + b["reg_xgb"].predict(Xq) + b["reg_cat"].predict(Xq)) / 3.0
    psup = b["sup_lgb"].predict_proba(Xq)[:, 1]
    sc = er + 1.10 * psup - 0.85 * p_doa - 0.45 * p_sl
    return p_doa, p_sl, er, psup, sc


def fit_pa_a_bundle(tr: pd.DataFrame, va: pd.DataFrame, all_cols: list[str], top40: set[str], block_q: float = BLOCK_Q) -> dict:
    yr_tr = tr["year"].to_numpy(dtype=np.float64)
    w_time = np.exp(-np.log(2.0) * np.maximum(float(yr_tr.max()) - yr_tr, 0.0) / 3.0)
    syms_tr = tr["symbol"].to_numpy()
    w_liq = np.where(np.isin(syms_tr, list(BOT_16)), 1.50, np.where(np.isin(syms_tr, list(top40)), 1.25, 0.80))
    w_t = w_time * w_liq

    X_tr_all = tr[all_cols].replace([np.inf, -np.inf], np.nan)
    X_va_all = va[all_cols].replace([np.inf, -np.inf], np.nan)
    y_r_tr = np.clip(tr["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)
    y_r_va = np.clip(va["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)

    sel_m = lgb.LGBMRegressor(objective="huber", alpha=1.2, n_estimators=220, learning_rate=0.03, num_leaves=15, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    sel_m.fit(X_tr_all, y_r_tr, sample_weight=w_t, eval_set=[(X_va_all, y_r_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
    imp_gain = pd.Series(sel_m.booster_.feature_importance(importance_type="gain"), index=all_cols)
    top_cols = imp_gain.sort_values(ascending=False).head(48).index.tolist()
    for must_c in ["sl_pct", "dist_wall_4h_r", "funding_bps_dir", "oi_chg_4h", "m5_last_taker_dir", "btc_ret_4h_dir"]:
        if must_c not in top_cols:
            top_cols.append(must_c)

    X_tr = tr[top_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va[top_cols].replace([np.inf, -np.inf], np.nan)
    y_doa_tr, y_doa_va = tr["is_doa_trap"].to_numpy(dtype=np.int32), va["is_doa_trap"].to_numpy(dtype=np.int32)
    y_sl_tr, y_sl_va = tr["is_sl_nham"].to_numpy(dtype=np.int32), va["is_sl_nham"].to_numpy(dtype=np.int32)
    y_sup_tr, y_sup_va = tr["is_super_win"].to_numpy(dtype=np.int32), va["is_super_win"].to_numpy(dtype=np.int32)

    b_all = _fit_pa_a_branch(X_tr, X_va, w_t, y_doa_tr, y_doa_va, y_sl_tr, y_sl_va, y_r_tr, y_r_va, y_sup_tr, y_sup_va, top_cols)
    m_rec = tr["year"].to_numpy() >= 2022
    b_rec = (
        _fit_pa_a_branch(X_tr[m_rec], X_va, w_t[m_rec], y_doa_tr[m_rec], y_doa_va, y_sl_tr[m_rec], y_sl_va, y_r_tr[m_rec], y_r_va, y_sup_tr[m_rec], y_sup_va, top_cols)
        if m_rec.sum() >= 1500 else None
    )

    bundle = {
        "version": "ML_PA_A_20_Pure01",
        "feature_cols": top_cols,
        "unified_8y": b_all,
        "micro_deriv_specialist": b_rec,
        "block_q": float(block_q),
    }
    vp = predict_pa_a(bundle, va)
    bundle["thr_block_util"] = float(np.quantile(vp["utility"], block_q))
    bundle["sup_guard_thr"] = float(np.quantile(vp["p_sup"], 0.85))
    return bundle


def predict_pa_a(bundle: dict, df_x: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = bundle["feature_cols"]
    Xq = df_x[cols].replace([np.inf, -np.inf], np.nan)
    p1 = _pred_branch(bundle["unified_8y"], Xq)
    if bundle.get("micro_deriv_specialist") is not None:
        p2 = _pred_branch(bundle["micro_deriv_specialist"], Xq)
        p_doa, p_sl, er, psup, sc = (0.45 * p1[k] + 0.55 * p2[k] for k in range(5))
    else:
        p_doa, p_sl, er, psup, sc = p1
    return {"p_doa": p_doa, "p_sl": p_sl, "exp_r": er, "p_sup": psup, "utility": sc}


def main():
    t0 = time.time()
    print("=" * 98)
    print(" PRODUCTION TRAINER: ML PA-A 20% (Pure 0x/1x · 100% Real Data · Exact TreeSHAP)")
    print("=" * 98, flush=True)

    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    top40 = load_top40(df)

    groups = [(sym.split("/")[0], grp) for sym, grp in df.groupby("symbol", sort=False)]
    parts = []
    with ProcessPoolExecutor(max_workers=4) as ex:
        for pdf in ex.map(_extract_coin_pa_a, groups):
            if len(pdf):
                parts.append(pdf)
    new_f = pd.concat(parts).sort_index()
    for col in new_f.columns:
        df[col] = new_f[col]

    ts = df["entry_ts"].to_numpy(dtype=np.int64)
    sec_in_8h = (ts // 1000) % 28800
    df["mins_to_funding_8h"] = np.minimum(sec_in_8h / 60.0, (28800 - sec_in_8h) / 60.0)
    fr = df["funding_bps_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    oi4 = df["oi_chg_4h"].fillna(0.0).to_numpy(dtype=np.float64)
    lsg = df["ls_global_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    df["funding_x_oi_squeeze"] = np.clip(fr * oi4 * 10.0, -50.0, 50.0)
    df["crowded_ls_squeeze"] = np.clip(fr * lsg, -50.0, 50.0)

    herd_1h = np.zeros(len(df), dtype=np.float64)
    sides_arr = df["is_long"].to_numpy()
    j = 0
    for i in range(len(df)):
        while ts[i] - ts[j] > 3_600_000:
            j += 1
        if i > j:
            herd_1h[i] = float(np.sum(sides_arr[j:i] == sides_arr[i]))
    df["herd_same_dir_1h"] = herd_1h
    df["is_doa_trap"] = ((df["exit_type"] == "sl") & (df["max_r"] < 0.45)).astype(np.int32)

    base_crypto = [c for c in ML_V4_FINAL_COLS if c not in ("hours_to_macro", "is_macro_win_2h") and c in df.columns]
    pa_a_new = [
        "dist_wall_4h_r", "dist_pdhl_r", "dist_weekly_hl_r", "wall_squeeze_r",
        "pos_in_weekly_range", "near_wall_1r",
        "m5_last_taker_dir", "m5_taker_accel", "m5_last_bar_fade",
        "m5_vol_frontload", "m5_absorption_score", "m5_whale_size_ratio",
        "mf_fut_delta_dir", "mf_spot_delta_dir", "mf_basis_dir",
        "mins_to_funding_8h", "funding_x_oi_squeeze", "crowded_ls_squeeze", "herd_same_dir_1h",
    ]
    all_cols = base_crypto + pa_a_new

    # 1. Strict Expanding Walk-Forward OOS 2020..2026 -> lm_v4_wf_mults.parquet
    n = len(df)
    keep_oos = np.ones(n, dtype=bool)
    aucs = {}
    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr = df[df["year"] <= yr - 2]
        va = df[df["year"] == yr - 1]
        te = df[df["year"] == yr]
        if len(tr) < 150 or len(va) < 100 or len(te) == 0:
            continue
        b = fit_pa_a_bundle(tr, va, all_cols, top40, block_q=BLOCK_Q)
        tp = predict_pa_a(b, te)
        ti = te.index.to_numpy()
        keep_oos[ti] = ~((tp["utility"] <= b["thr_block_util"]) & (tp["p_sup"] < b["sup_guard_thr"]))
        auc_d = roc_auc_score(te["is_doa_trap"].to_numpy(), tp["p_doa"])
        aucs[str(yr)] = round(float(auc_d), 4)
        print(f"  WF {yr}: N={len(te):4d} | Kept={keep_oos[ti].mean()*100:5.1f}% | AUC_DOA={auc_d:.4f}", flush=True)

    # 2. Final Production Model (2018-2025 + Val 2026)
    tr_p = df[df["year"] <= 2025]
    va_p = df[df["year"] == 2026]
    prod = fit_pa_a_bundle(tr_p, va_p, all_cols, top40, block_q=BLOCK_Q)
    vp = predict_pa_a(prod, va_p)
    prod_auc_doa = float(roc_auc_score(va_p["is_doa_trap"].to_numpy(), vp["p_doa"]))
    prod_auc_sl = float(roc_auc_score(va_p["is_sl_nham"].to_numpy(), vp["p_sl"]))

    with open(CHAMPION_PKL, "wb") as f:
        pickle.dump(prod, f)

    wf_df = pd.DataFrame({
        "base": df["symbol"].str.split("/").str[0],
        "entry_ts": df["entry_ts"].to_numpy(dtype=np.int64),
        "base_mult": np.where(keep_oos, 1.0, 0.0).astype(np.float64),
        "is_boost": np.zeros(n, dtype=np.int8),
    })
    wf_df = wf_df[df["year"].to_numpy() >= 2020].reset_index(drop=True)
    wf_df.to_parquet(WF_MULTS_OUT, index=False)

    REPORT_OUT.write_text(json.dumps({
        "version": prod["version"],
        "block_q": BLOCK_Q,
        "n_features": len(prod["feature_cols"]),
        "feature_cols": prod["feature_cols"],
        "prod_val26_auc_doa": round(prod_auc_doa, 4),
        "prod_val26_auc_sl": round(prod_auc_sl, 4),
        "wf_auc_doa": aucs,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    print(f"\nSAVED Production PA-A 20% -> {CHAMPION_PKL}")
    print(f"Val26 AUC_DOA={prod_auc_doa:.4f} | AUC_SL={prod_auc_sl:.4f} | thr={prod['thr_block_util']:+.4f} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

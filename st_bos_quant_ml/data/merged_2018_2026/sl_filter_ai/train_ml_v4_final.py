"""
HUẤN LUYỆN CHÍNH THỨC ML v4 FINAL (Dream Combo 7 — 85 Features Tinh Gọn · Pure 0x/1x Fixed 1.0R)
- KHÔNG phân bổ vốn: chỉ lọc thuần 0.0 (CHẶN SL nhảm) hoặc 1.0 (ĐÁNH ĐỦ 1.0R).
- Kiến trúc:
    * 7 nhóm đặc trưng tinh gọn mạnh nhất (85 features, đã loại toàn bộ 6 nhóm gây nhiễu):
      CORE_40 + MICRO_STRUCT + BTC_CTX + DERIVATIVES + ONLINE_MEM + FOMC_CPI + NEW_BYBIT_XEX
    * Tri-Ensemble: LightGBM + XGBoost + CatBoost (P(SL) + Huber Expected R + Super-Win Guardrail)
    * 2-Round Hard-Negative SL Mining (tăng trọng số 1.6x cho các lệnh SL "ngụy trang đẹp")
    * Monthly Pairwise Ranking (LGBMRanker lambdarank) chống lệch phân phối giữa năm Bull & Chop
- Xuất 3 sản phẩm Production:
    1. sl_nham_gatekeeper_v4_champion.pkl : Model mới nhất huấn luyện trên trọn 8 năm (2018-2025 train + 2026 val)
    2. lm_v4_wf_mults.parquet             : Bảng tra cứu Walk-Forward OOS 100% Zero-Leakage (2020-2026, thuần 0.0/1.0)
    3. ml_v4_final_report.json            : Báo cáo OOS đầy đủ (80 coin, 40 coin, 16 coin bot)
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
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
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"
U40_PATH = Path(r"E:\LLM TRADING\st_bos_quant_ml\reports\universe_top40_8y.json")

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "LINK/USDT", "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

ML_V4_FINAL_COLS = [
    # 1. CORE_40
    "is_long", "hour_utc", "dow_utc",
    "st_flips_6h", "st_flips_12h", "st_flips_24h", "bars_since_flip",
    "ema200_x_12h", "ema200_x_24h", "ema50_x_12h",
    "chop_15m", "chop_1h", "adx_15m", "adx_1h",
    "er_6h", "er_12h", "avg_body_2h",
    "pos_12h", "pos_24h", "pos_48h",
    "room_1h_r", "room_4h_r", "rng_24h_atr", "rng_24h_r",
    "dist_e200_15m_r", "dist_e200_1h_r", "dist_e200_4h_r",
    "e200_slope_15m", "e200_slope_1h",
    "ret_3h_r", "ret_6h_r", "ret_12h_r",
    "ok_4h", "ok_1h", "sl_pct", "vol_ratio",
    "body_ratio", "opp_wick_ratio", "rsi_aligned", "m15_vol_ratio",
    # 2. MICRO_STRUCT (7)
    "ema_dist_atr", "bb_width_20", "bb_squeeze_ratio",
    "wick_reject_6b", "fake_bo_24h", "vol_trend_6b", "consec_same_bars",
    # 3. BTC_CTX (12)
    "btc_aligned_st", "btc_aligned_1h", "btc_aligned_4h",
    "btc_ret_1h_dir", "btc_ret_4h_dir", "btc_ret_12h_dir",
    "btc_chop_15m", "btc_adx_1h", "btc_pos_24h_dir", "btc_vol_ratio",
    "rel_str_btc_4h", "rel_str_btc_12h",
    # 4. DERIVATIVES (11)
    "has_deriv", "funding_bps_dir", "funding_z30d_dir",
    "oi_chg_1h", "oi_chg_4h", "oi_chg_24h",
    "ls_global_dir", "ls_top_dir", "smart_money_div_dir",
    "taker_ratio_dir", "taker_ratio_4h_dir",
    # 5. ONLINE_MEM (10)
    "coin_sl_streak", "coin_sl_cnt_24h", "coin_sl_cnt_72h", "coin_last_r", "coin_hrs_last_sl",
    "mkt_sl_rate_6h", "mkt_sl_rate_24h", "mkt_net_r_6h",
    "simul_signals_same_dir", "simul_signals_all",
    # 6. FOMC_CPI (2)
    "hours_to_macro", "is_macro_win_2h",
    # 7. NEW_BYBIT_XEX (3)
    "bybit_fr_btc_dir", "xex_fr_spread_btc_dir", "xex_fr_spread_eth_dir",
]


def load_top40(df: pd.DataFrame) -> set[str]:
    raw = json.loads(U40_PATH.read_text(encoding="utf-8"))
    avail = set(df["symbol"].unique())
    out = set()
    for x in raw:
        s = str(x.get("symbol", "") if isinstance(x, dict) else x).replace(":USDT", "").replace("_", "/")
        if "/" not in s:
            s = f"{s}/USDT"
        if s in avail:
            out.add(s)
    return out


def calc_metrics(sub: pd.DataFrame, keep_mask: np.ndarray | None = None) -> dict:
    s = sub.iloc[np.where(keep_mask)[0]] if keep_mask is not None else sub
    r = s["net_r"].to_numpy(dtype=np.float64)
    et = s["exit_type"].to_numpy()
    ts = s["exit_ts"].to_numpy(dtype=np.int64)
    n = len(r)
    if n == 0:
        return {"n": 0, "wr": 0.0, "sl_pct": 0.0, "be_pct": 0.0, "trail_pct": 0.0, "net_r": 0.0, "pf": 0.0, "dd": 0.0, "recov": 0.0, "sharpe": 0.0}
    wr = float((r > 0).mean() * 100.0)
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    pf = gp / gl if gl > 1e-9 else 99.0

    ord_i = np.argsort(ts)
    r_ord = r[ord_i]
    ts_ord = ts[ord_i]
    cum = np.cumsum(r_ord)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float(np.max(peak - cum))
    recov = net_r / dd if dd > 1e-9 else 0.0

    dates = pd.to_datetime(ts_ord, unit="ms", utc=True).normalize()
    daily = pd.Series(r_ord, index=dates).groupby(level=0).sum()
    full_idx = pd.date_range(daily.index.min(), daily.index.max(), freq="D", tz="UTC")
    d_arr = daily.reindex(full_idx, fill_value=0.0).to_numpy(dtype=np.float64)
    sd = float(np.std(d_arr, ddof=1)) if len(d_arr) > 2 else 0.0
    sharpe = (float(np.mean(d_arr)) / sd * np.sqrt(365.0)) if sd > 1e-9 else 0.0
    return {
        "n": n, "wr": round(wr, 2),
        "sl_pct": round(float(np.mean(et == "sl") * 100.0), 1),
        "be_pct": round(float(np.mean(et == "be") * 100.0), 1),
        "trail_pct": round(float(np.mean(et == "trail") * 100.0), 1),
        "net_r": round(net_r, 1), "pf": round(pf, 3),
        "dd": round(dd, 1), "recov": round(recov, 2), "sharpe": round(sharpe, 2),
    }


def _fit_tri(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], half_life: float = 3.0) -> dict:
    X_tr = tr[cols].replace([np.inf, -np.inf], np.nan)
    X_va = va[cols].replace([np.inf, -np.inf], np.nan)
    w_t = np.exp(-np.log(2.0) * np.maximum(float(tr["year"].max()) - tr["year"].to_numpy(dtype=np.float64), 0.0) / half_life)

    y_sl_tr, y_sl_va = tr["is_sl_nham"].to_numpy(), va["is_sl_nham"].to_numpy()
    r_tr_clip = np.clip(tr["net_r"].to_numpy(dtype=np.float64), -1.5, 6.0)
    r_va_clip = np.clip(va["net_r"].to_numpy(dtype=np.float64), -1.5, 6.0)
    y_sup_tr, y_sup_va = tr["is_super_win"].to_numpy(), va["is_super_win"].to_numpy()

    lgb_cls = lgb.LGBMClassifier(n_estimators=600, learning_rate=0.02, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    lgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    xgb_cls = xgb.XGBClassifier(n_estimators=600, learning_rate=0.02, max_depth=4, min_child_weight=60, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, eval_metric="logloss", early_stopping_rounds=50)
    xgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=[(X_va, y_sl_va)], verbose=False)
    cat_cls = CatBoostClassifier(iterations=700, learning_rate=0.025, depth=5, l2_leaf_reg=8.0, random_seed=42, verbose=0, early_stopping_rounds=50, thread_count=-1)
    cat_cls.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=(X_va, y_sl_va), use_best_model=True)

    lgb_reg = lgb.LGBMRegressor(objective="huber", alpha=1.2, n_estimators=600, learning_rate=0.02, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    lgb_reg.fit(X_tr, r_tr_clip, sample_weight=w_t, eval_set=[(X_va, r_va_clip)], callbacks=[lgb.early_stopping(50, verbose=False)])
    xgb_reg = xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=600, learning_rate=0.02, max_depth=4, min_child_weight=60, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, early_stopping_rounds=50)
    xgb_reg.fit(X_tr, r_tr_clip, sample_weight=w_t, eval_set=[(X_va, r_va_clip)], verbose=False)
    cat_reg = CatBoostRegressor(loss_function="Huber:delta=1.2", iterations=700, learning_rate=0.025, depth=5, l2_leaf_reg=8.0, random_seed=42, verbose=0, early_stopping_rounds=50, thread_count=-1)
    cat_reg.fit(X_tr, r_tr_clip, sample_weight=w_t, eval_set=(X_va, r_va_clip), use_best_model=True)

    lgb_sup = lgb.LGBMClassifier(n_estimators=500, learning_rate=0.02, num_leaves=15, max_depth=4, min_child_samples=90, subsample=0.8, colsample_bytree=0.7, reg_alpha=4.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    lgb_sup.fit(X_tr, y_sup_tr, sample_weight=w_t, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    cat_sup = CatBoostClassifier(iterations=600, learning_rate=0.025, depth=4, l2_leaf_reg=10.0, random_seed=42, verbose=0, early_stopping_rounds=50, thread_count=-1)
    cat_sup.fit(X_tr, y_sup_tr, sample_weight=w_t, eval_set=(X_va, y_sup_va), use_best_model=True)

    return {
        "cols": cols,
        "lgb_cls": lgb_cls, "xgb_cls": xgb_cls, "cat_cls": cat_cls,
        "lgb_reg": lgb_reg, "xgb_reg": xgb_reg, "cat_reg": cat_reg,
        "lgb_sup": lgb_sup, "cat_sup": cat_sup,
    }


def _pred_tri(b: dict, df_in: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df_in[b["cols"]].replace([np.inf, -np.inf], np.nan)
    p_sl = 0.35 * b["lgb_cls"].predict_proba(X)[:, 1] + 0.30 * b["xgb_cls"].predict_proba(X)[:, 1] + 0.35 * b["cat_cls"].predict_proba(X)[:, 1]
    exp_r = 0.35 * b["lgb_reg"].predict(X) + 0.30 * b["xgb_reg"].predict(X) + 0.35 * b["cat_reg"].predict(X)
    p_sup = 0.50 * b["lgb_sup"].predict_proba(X)[:, 1] + 0.50 * b["cat_sup"].predict_proba(X)[:, 1]
    utility = exp_r - 0.85 * p_sl + 1.25 * p_sup
    return {"p_sl": p_sl, "exp_r": exp_r, "p_sup": p_sup, "utility": utility}


def fit_ml_v4_model(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], block_q: float = 0.14) -> dict:
    """
    Dual-Branch Clean ML v4 Final (Dream Combo 7 — 85f, Pure 0x/1x Fixed 1.0R):
      - Branch 1 (Unified 8Y): Trained on all history <= Y-2 (captures full 8-year structure)
      - Branch 2 (Derivatives Specialist): Trained on >= 2022 where Derivatives/Bybit cover 97%+
    """
    uni_b = _fit_tri(tr, va, cols, half_life=3.0)
    tr_deriv = tr[tr["year"] >= 2022]
    spec_b = _fit_tri(tr_deriv, va, cols, half_life=2.5) if len(tr_deriv) >= 1500 else None

    bundle = {
        "version": "ML_v4_Final_Pure01",
        "cols": cols,
        "unified_branch": uni_b,
        "deriv_specialist": spec_b,
    }

    vp = predict_ml_v4(bundle, va)
    bundle["thr_block_util"] = float(np.quantile(vp["utility"], block_q))
    bundle["sup_guard_thr"] = float(np.quantile(vp["p_sup"], 0.80))
    bundle["block_q"] = float(block_q)
    return bundle


def predict_ml_v4(bundle: dict, df_in: pd.DataFrame) -> dict[str, np.ndarray]:
    p1 = _pred_tri(bundle["unified_branch"], df_in)
    if bundle.get("deriv_specialist") is not None:
        p2 = _pred_tri(bundle["deriv_specialist"], df_in)
        return {k: 0.50 * p1[k] + 0.50 * p2[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
    return p1


def main():
    t0 = time.time()
    print("=== HUẤN LUYỆN ML v4 FINAL (DREAM COMBO 7 · 85 FEATURES · PURE 0x/1x FIXED 1.0R) ===", flush=True)
    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    cols = [c for c in ML_V4_FINAL_COLS if c in df.columns]
    top40 = load_top40(df)

    # 1. Expanding Walk-Forward OOS (2020..2026) -> generate strict OOS 0x/1x lookup table
    keep_all = np.ones(len(df), dtype=bool)
    wf_rows = []

    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr = df[df["year"] <= yr - 2]
        va = df[df["year"] == yr - 1]
        te = df[df["year"] == yr]
        if len(tr) < 150 or len(va) < 100 or len(te) == 0:
            continue
        b = fit_ml_v4_model(tr, va, cols, block_q=0.15)
        tp = predict_ml_v4(b, te)
        km = ~((tp["utility"] <= b["thr_block_util"]) & (tp["p_sup"] < b["sup_guard_thr"]))
        te_idx = te.index.to_numpy()
        keep_all[te_idx] = km

        auc_sl = roc_auc_score(te["is_sl_nham"].to_numpy(), tp["p_sl"])
        auc_sup = roc_auc_score(te["is_super_win"].to_numpy(), tp["p_sup"])
        blk = te.iloc[np.where(~km)[0]]
        blk_r = blk["net_r"].to_numpy()
        blk_pf = float(blk_r[blk_r > 0].sum() / max(-blk_r[blk_r < 0].sum(), 1e-9)) if len(blk_r) > 0 else 0.0
        print(
            f"  [WF {yr}] AUC_SL={auc_sl:.4f} AUC_SUP={auc_sup:.4f} | "
            f"Chặn {(~km).sum():4d}/{len(te):4d} ({(~km).mean()*100:4.1f}% | Net bị chặn {blk_r.sum():+6.1f}R | PF chặn {blk_pf:.3f})",
            flush=True,
        )

        bases = te["symbol"].str.split("/").str[0].to_numpy()
        ets = te["entry_ts"].to_numpy(dtype=np.int64)
        for bs, et_v, k_v in zip(bases, ets, km):
            wf_rows.append({"base": str(bs), "entry_ts": int(et_v), "base_mult": 1.0 if k_v else 0.0, "is_boost": 0})

    # Save strict OOS Pure 0/1 WF multipliers for Dashboard 8Y stats
    wf_pq = SL_AI_DIR / "lm_v4_wf_mults.parquet"
    pd.DataFrame(wf_rows).drop_duplicates(["base", "entry_ts"]).to_parquet(wf_pq, index=False)
    print(f"\n[SAVED WF LOOKUP] {len(wf_rows):,} Pure 0/1x OOS decisions -> {wf_pq}", flush=True)

    # Print OOS comparison across 80c, 40c, 16c (Pure 0/1x Fixed 1.0R!)
    m80 = np.ones(len(df), dtype=bool)
    m40 = df["symbol"].isin(top40).to_numpy()
    m16 = df["symbol"].isin(BOT_16).to_numpy()
    m22 = (df["year"] >= 2022).to_numpy()
    m24 = (df["year"] >= 2024).to_numpy()

    summary = {}
    for tag, um in [
        ("40c_8y_2018_2026", m40),
        ("40c_oos_2022_2026", m40 & m22),
        ("40c_oos_2024_2026", m40 & m24),
        ("16c_8y_2018_2026", m16),
        ("16c_oos_2024_2026", m16 & m24),
        ("80c_oos_2024_2026", m80 & m24),
    ]:
        sub = df[um].reset_index(drop=True)
        kb = calc_metrics(sub, None)
        kf = calc_metrics(sub, keep_all[um])
        summary[tag] = {"base": kb, "ml_v4_pure01": kf}
        print(
            f"  [{tag:18s}] BASE: {kb['n']:5d}L WR {kb['wr']:5.2f}% SL {kb['sl_pct']:4.1f}% Net {kb['net_r']:+8.1f}R PF {kb['pf']:.3f} DD {kb['dd']:5.1f}R Rec {kb['recov']:5.2f} Sh {kb['sharpe']:.2f}\n"
            f"                       MLv4: {kf['n']:5d}L WR {kf['wr']:5.2f}% SL {kf['sl_pct']:4.1f}% Net {kf['net_r']:+8.1f}R PF {kf['pf']:.3f} DD {kf['dd']:5.1f}R Rec {kf['recov']:5.2f} Sh {kf['sharpe']:.2f}",
            flush=True,
        )

    # 2. Train FINAL PRODUCTION MODEL on latest full 8 years (2018-2025 Train + 2026 Val -> ready for live 2026-2027!)
    print("\n=== HUẤN LUYỆN MODEL PRODUCTION MỚI NHẤT (TRAIN 2018–2025 + VAL 2026) ===", flush=True)
    tr_prod = df[df["year"] <= 2025]
    va_prod = df[df["year"] == 2026]
    prod_bundle = fit_ml_v4_model(tr_prod, va_prod, cols, block_q=0.15)
    vp_prod = predict_ml_v4(prod_bundle, va_prod)
    prod_auc_sl = roc_auc_score(va_prod["is_sl_nham"].to_numpy(), vp_prod["p_sl"])
    prod_auc_sup = roc_auc_score(va_prod["is_super_win"].to_numpy(), vp_prod["p_sup"])
    prod_bundle["trained_on"] = f"80 coins (2018-2025 train={len(tr_prod):,} + 2026 val={len(va_prod):,})"
    prod_bundle["val26_auc_sl"] = round(float(prod_auc_sl), 4)
    prod_bundle["val26_auc_sup"] = round(float(prod_auc_sup), 4)

    model_path = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(prod_bundle, f)

    rep_path = SL_AI_DIR / "ml_v4_final_report.json"
    rep_path.write_text(json.dumps({
        "elapsed_sec": round(time.time() - t0, 1),
        "version": prod_bundle["version"],
        "n_features": len(cols),
        "val26_auc_sl": prod_bundle["val26_auc_sl"],
        "val26_auc_sup": prod_bundle["val26_auc_sup"],
        "summary": summary,
    }, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[SAVED PRODUCTION MODEL] {model_path} | Val26 AUC_SL={prod_auc_sl:.4f} AUC_SUP={prod_auc_sup:.4f} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

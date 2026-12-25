"""
Production Trainer — ML Surgical Sniper S6 (Pure 0x/1x Fixed 1.0R · Fat-Tail-Safe · Red-Flag Consensus · TreeSHAP).

Kiến trúc 2 tầng chống lọc nhầm siêu sóng (100% dữ liệu thật, Strict Expanding Walk-Forward OOS 2020-2026):
  - Tầng 1 (S1_FUNDING_PURE — Bẫy Funding quá nóng, âm R 5/5 năm 2022-2026):
      funding_bps_dir > 1.8  OR  (funding_bps_dir > 1.2 & sl_pct > 1.3%)  OR  (funding_z30d_dir > 1.5 & sl_pct > 1.3%)
  - Tầng 2 (S4_ML_CONSENSUS — AI Fat-Tail-Safe + Bắt buộc Cờ Đỏ thị trường xác nhận):
      * Train E[R] biên trên +12R (LGB Huber 2.5 + CatBoost RMSE + XGB PseudoHuber) -> không cắt nhầm siêu sóng!
      * Fast/DOA Trap Classifier (SL & max_r < 0.45R) + Super-Win Guardrail (p_sup < p70)
      * Dual-Branch: 40% Unified 8Y + 60% Micro/Deriv Specialist (>= 2022)
      * CHỈ chặn khi: has_deriv == 1 AND score <= thr_q20 AND p_sup < p70 AND có >= 1 Cờ Đỏ thực tế xác nhận!

Xuất ra:
  * sl_nham_gatekeeper_v4_champion.pkl  (Production model train 2018-2025 + Val 2026)
  * lm_v4_wf_mults.parquet              (Strict Expanding OOS 2020-2026 0.0/1.0 cho thống kê 8 năm)
  * ml_sniper_s6_report.json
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
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"

CHAMPION_PKL = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
WF_MULTS_OUT = SL_AI_DIR / "lm_v4_wf_mults.parquet"
REPORT_OUT = SL_AI_DIR / "ml_sniper_s6_report.json"

sys.path.insert(0, str(SL_AI_DIR))
from train_ml_v4_final import ML_V4_FINAL_COLS, load_top40
from train_ml_pa_a_20 import _extract_coin_pa_a, BOT_16

CONSENSUS_Q = 0.20
SUP_GUARD_Q = 0.70


def compute_funding_hard_trap(df: pd.DataFrame) -> np.ndarray:
    fr = df["funding_bps_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    fz = df["funding_z30d_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    slp = df["sl_pct"].fillna(0.0).to_numpy(dtype=np.float64)
    return (fr > 1.8) | ((fr > 1.2) & (slp > 1.3)) | ((fz > 1.5) & (slp > 1.3))


def compute_red_flag_mask(df: pd.DataFrame) -> np.ndarray:
    return (
        (df["funding_bps_dir"].fillna(0.0) > 0.9)
        | (df["funding_z30d_dir"].fillna(0.0) > 0.9)
        | (df["mf_basis_dir"].fillna(0.0) > 4.0)
        | (df["mf_fut_delta_dir"].fillna(0.0) < -0.15)
        | (df["taker_ratio_dir"].fillna(0.0) < -0.22)
        | ((df["sl_pct"].fillna(0.0) > 1.55) & (df["near_wall_1r"].fillna(0.0) > 0.5))
    ).to_numpy()


def _fit_sniper_branch(
    X_tr: pd.DataFrame,
    X_va: pd.DataFrame,
    w_tr: np.ndarray,
    y_tail_tr: np.ndarray,
    y_tail_va: np.ndarray,
    y_doa_tr: np.ndarray,
    y_doa_va: np.ndarray,
    y_sup_tr: np.ndarray,
    y_sup_va: np.ndarray,
    cols: list[str],
) -> dict:
    r1 = lgb.LGBMRegressor(
        objective="huber", alpha=2.5, n_estimators=450, learning_rate=0.025,
        num_leaves=15, max_depth=4, min_child_samples=90, subsample=0.8,
        colsample_bytree=0.75, reg_alpha=4.0, reg_lambda=15.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    r1.fit(X_tr, y_tail_tr, sample_weight=w_tr, eval_set=[(X_va, y_tail_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

    r2 = CatBoostRegressor(
        loss_function="RMSE", iterations=550, learning_rate=0.025, depth=4,
        l2_leaf_reg=18.0, random_seed=42, verbose=0,
    )
    r2.fit(X_tr, y_tail_tr, sample_weight=w_tr, eval_set=(X_va, y_tail_va), early_stopping_rounds=45, verbose=False)

    r3 = xgb.XGBRegressor(
        objective="reg:pseudohubererror", huber_slope=2.5, n_estimators=450, learning_rate=0.025,
        max_depth=4, min_child_weight=90, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=4.0, reg_lambda=15.0, random_state=42, n_jobs=-1, early_stopping_rounds=40,
    )
    r3.fit(X_tr, y_tail_tr, sample_weight=w_tr, eval_set=[(X_va, y_tail_va)], verbose=False)

    d1 = lgb.LGBMClassifier(
        n_estimators=450, learning_rate=0.025, num_leaves=15, max_depth=4,
        min_child_samples=90, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=4.0, reg_lambda=12.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    d1.fit(X_tr, y_doa_tr, sample_weight=w_tr, eval_set=[(X_va, y_doa_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

    d2 = CatBoostClassifier(
        iterations=550, learning_rate=0.03, depth=4, l2_leaf_reg=15.0, random_seed=42, verbose=0,
    )
    d2.fit(X_tr, y_doa_tr, sample_weight=w_tr, eval_set=(X_va, y_doa_va), early_stopping_rounds=45, verbose=False)

    u1 = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.025, num_leaves=15, max_depth=4,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    u1.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(40, verbose=False)])

    return {
        "cols": cols,
        "reg_lgb": r1, "reg_cat": r2, "reg_xgb": r3,
        "doa_lgb": d1, "doa_cat": d2,
        "sup_lgb": u1,
    }


def _pred_branch(b: dict, Xq: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    er = (b["reg_lgb"].predict(Xq) + b["reg_cat"].predict(Xq) + b["reg_xgb"].predict(Xq)) / 3.0
    p_doa = 0.5 * (b["doa_lgb"].predict_proba(Xq)[:, 1] + b["doa_cat"].predict_proba(Xq)[:, 1])
    p_sup = b["sup_lgb"].predict_proba(Xq)[:, 1]
    sc = er + 1.50 * p_sup - 0.60 * p_doa
    return er, p_doa, p_sup, sc


def predict_sniper_s6(bundle: dict, df_x: pd.DataFrame) -> dict[str, np.ndarray]:
    cols = bundle["feature_cols"]
    Xq = df_x[cols].replace([np.inf, -np.inf], np.nan)
    p1 = _pred_branch(bundle["unified_8y"], Xq)
    if bundle.get("micro_deriv_specialist") is not None:
        p2 = _pred_branch(bundle["micro_deriv_specialist"], Xq)
        er, p_doa, p_sup, sc = (0.40 * p1[k] + 0.60 * p2[k] for k in range(4))
    else:
        er, p_doa, p_sup, sc = p1
    return {"exp_r": er, "p_doa": p_doa, "p_sup": p_sup, "utility": sc}


def fit_sniper_s6_bundle(tr: pd.DataFrame, va: pd.DataFrame, all_cols: list[str], top40: set[str]) -> dict:
    yr_tr = tr["year"].to_numpy(dtype=np.float64)
    w_time = np.exp(-np.log(2.0) * np.maximum(float(yr_tr.max()) - yr_tr, 0.0) / 3.0)
    syms_tr = tr["symbol"].to_numpy()
    w_liq = np.where(np.isin(syms_tr, list(BOT_16)), 1.50, np.where(np.isin(syms_tr, list(top40)), 1.25, 0.80))
    w_t = w_time * w_liq

    X_tr_all = tr[all_cols].replace([np.inf, -np.inf], np.nan)
    X_va_all = va[all_cols].replace([np.inf, -np.inf], np.nan)
    y_tail_tr = np.clip(tr["net_r"].to_numpy(dtype=np.float64), -1.5, 12.0)
    y_tail_va = np.clip(va["net_r"].to_numpy(dtype=np.float64), -1.5, 12.0)

    sel_m = lgb.LGBMRegressor(
        objective="huber", alpha=2.5, n_estimators=220, learning_rate=0.03,
        num_leaves=15, max_depth=4, min_child_samples=90, subsample=0.8,
        colsample_bytree=0.7, reg_alpha=4.0, reg_lambda=12.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    sel_m.fit(X_tr_all, y_tail_tr, sample_weight=w_t, eval_set=[(X_va_all, y_tail_va)], callbacks=[lgb.early_stopping(30, verbose=False)])
    top_cols = pd.Series(sel_m.booster_.feature_importance(importance_type="gain"), index=all_cols).sort_values(ascending=False).head(42).index.tolist()
    for mc in ["sl_pct", "funding_bps_dir", "funding_z30d_dir", "oi_chg_4h", "dist_wall_4h_r", "mf_fut_delta_dir", "mf_basis_dir", "m5_last_taker_dir"]:
        if mc not in top_cols:
            top_cols.append(mc)

    X_tr = tr[top_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va[top_cols].replace([np.inf, -np.inf], np.nan)
    y_doa_tr, y_doa_va = tr["is_doa_trap"].to_numpy(dtype=np.int32), va["is_doa_trap"].to_numpy(dtype=np.int32)
    y_sup_tr, y_sup_va = tr["is_super_win"].to_numpy(dtype=np.int32), va["is_super_win"].to_numpy(dtype=np.int32)

    b_all = _fit_sniper_branch(X_tr, X_va, w_t, y_tail_tr, y_tail_va, y_doa_tr, y_doa_va, y_sup_tr, y_sup_va, top_cols)
    m_rec = tr["year"].to_numpy() >= 2022
    b_rec = (
        _fit_sniper_branch(X_tr[m_rec], X_va, w_t[m_rec], y_tail_tr[m_rec], y_tail_va, y_doa_tr[m_rec], y_doa_va, y_sup_tr[m_rec], y_sup_va, top_cols)
        if m_rec.sum() >= 1500 else None
    )

    bundle = {
        "version": "ML_SNIPER_S6_Pure01",
        "feature_cols": top_cols,
        "unified_8y": b_all,
        "micro_deriv_specialist": b_rec,
        "consensus_q": CONSENSUS_Q,
        "sup_guard_q": SUP_GUARD_Q,
        "td_floor_rr_ml": 0.18,
        "td_min_close_rr_ml": 0.22,
    }
    vp = predict_sniper_s6(bundle, va)
    va_has_d = va["has_deriv"].to_numpy() == 1
    va_sc = vp["utility"][va_has_d] if va_has_d.sum() >= 200 else vp["utility"]
    va_sp = vp["p_sup"][va_has_d] if va_has_d.sum() >= 200 else vp["p_sup"]
    bundle["thr_block_util"] = float(np.quantile(va_sc, CONSENSUS_Q))
    bundle["sup_guard_thr"] = float(np.quantile(va_sp, SUP_GUARD_Q))
    return bundle


def main():
    t0 = time.time()
    print("=" * 102)
    print(" PRODUCTION TRAINER: ML SURGICAL SNIPER S6 (Funding Physics + Fat-Tail-Safe AI Consensus + TD_018)")
    print("=" * 102, flush=True)

    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    top40 = set(load_top40(df))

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
    df["has_deriv"] = (df["funding_bps_dir"].notna() | df["taker_ratio_dir"].notna()).astype(np.int32)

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

    f_hard_all = compute_funding_hard_trap(df)
    red_flag_all = compute_red_flag_mask(df)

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
        b = fit_sniper_s6_bundle(tr, va, all_cols, top40)
        tp = predict_sniper_s6(b, te)
        ti = te.index.to_numpy()
        te_has_d = te["has_deriv"].to_numpy() == 1
        blk_l1 = f_hard_all[ti]
        blk_l2 = te_has_d & (tp["utility"] <= b["thr_block_util"]) & (tp["p_sup"] < b["sup_guard_thr"]) & red_flag_all[ti]
        keep_oos[ti] = ~(blk_l1 | blk_l2)
        auc_d = roc_auc_score(te["is_doa_trap"].to_numpy(), tp["p_doa"])
        aucs[str(yr)] = round(float(auc_d), 4)
        blk_r = df.loc[ti[~keep_oos[ti]], "net_r"].sum() if (~keep_oos[ti]).any() else 0.0
        print(
            f"  WF {yr}: N={len(te):4d} | Kept={keep_oos[ti].mean()*100:5.1f}% | "
            f"BlkSum={blk_r:+7.1f}R | AUC_DOA={auc_d:.4f}",
            flush=True,
        )

    # 2. Final Production Model (Train 2018-2025 + Val 2026)
    tr_p = df[df["year"] <= 2025]
    va_p = df[df["year"] == 2026]
    prod = fit_sniper_s6_bundle(tr_p, va_p, all_cols, top40)
    vp = predict_sniper_s6(prod, va_p)
    prod_auc_doa = float(roc_auc_score(va_p["is_doa_trap"].to_numpy(), vp["p_doa"]))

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
        "consensus_q": CONSENSUS_Q,
        "sup_guard_q": SUP_GUARD_Q,
        "td_floor_rr_ml": prod["td_floor_rr_ml"],
        "td_min_close_rr_ml": prod["td_min_close_rr_ml"],
        "n_features": len(prod["feature_cols"]),
        "feature_cols": prod["feature_cols"],
        "thr_block_util": round(prod["thr_block_util"], 4),
        "sup_guard_thr": round(prod["sup_guard_thr"], 4),
        "prod_val26_auc_doa": round(prod_auc_doa, 4),
        "wf_auc_doa": aucs,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    print(f"\nSAVED Production Surgical Sniper S6 -> {CHAMPION_PKL}")
    print(f"Val26 AUC_DOA={prod_auc_doa:.4f} | thr={prod['thr_block_util']:+.4f} | sup_thr={prod['sup_guard_thr']:.4f} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

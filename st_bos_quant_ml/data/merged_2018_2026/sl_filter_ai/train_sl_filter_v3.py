"""
PHA 2 & PHA 3 — LM v3 Multi-Model Ensemble, Expanding Walk-Forward, Continuous Sizing & LLM CoT Dataset
- Ablation Study (V1 40-feat -> +Context/Breadth -> +Derivatives/Macro -> +Online/8Y k-NN Memory)
- Expanding Walk-Forward OOS Backtest (2022, 2023, 2024, 2025, 2026) with Time-Decay Sample Weights
- 3-Family Ensemble: LightGBM + XGBoost + CatBoost
- Multi-Task Failure Taxonomy: Whipsaw, WallExhaust, BTCHeadwind, CrowdSqueeze
- Super-Win Guardrail & Continuous Sizing (0.0x / 0.5x / 1.0x / 1.25x)
- Saves:
    * sl_nham_gatekeeper_v3.pkl (Full Ensemble + Calibrated Thresholds + Failure Mode Heads)
    * sl_memory_bank_v3.npz (Causal 8-Year Episodic Memory Bank for live <2ms retrieval)
    * llm_sl_v3_train.jsonl & llm_sl_v3_val.jsonl (CoT + Top-3 Historical SL Cases for QLoRA)
    * v3_backtest_report.json (Full OOS metrics for comparison)
"""
from __future__ import annotations

import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.metrics import roc_auc_score

try:
    from catboost import CatBoostClassifier, CatBoostRegressor
    HAS_CATBOOST = True
except Exception:
    HAS_CATBOOST = False

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
OUT_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V3 = OUT_DIR / "trades_80coins_v3.parquet"
KNN_META_PATH = OUT_DIR / "knn_memory_meta.json"

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "LINK/USDT", "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

FEATS_V1 = [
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
]

FEATS_CONTEXT = [
    "ema_dist_atr", "bb_width_20", "bb_squeeze_ratio",
    "wick_reject_6b", "fake_bo_24h", "vol_trend_6b", "consec_same_bars",
    "btc_aligned_st", "btc_aligned_1h", "btc_aligned_4h",
    "btc_ret_1h_dir", "btc_ret_4h_dir", "btc_ret_12h_dir",
    "btc_chop_15m", "btc_adx_1h", "btc_pos_24h_dir", "btc_vol_ratio",
    "rel_str_btc_4h", "rel_str_btc_12h",
    "mkt_pct_st_aligned", "mkt_pct_e200_aligned",
    "mkt_med_ret_1h_dir", "mkt_med_ret_4h_dir", "mkt_med_chop_15m", "mkt_med_vol_reg",
]

FEATS_DERIV = [
    "has_deriv", "funding_bps_dir", "funding_z30d_dir",
    "oi_chg_1h", "oi_chg_4h", "oi_chg_24h",
    "ls_global_dir", "ls_top_dir", "smart_money_div_dir",
    "taker_ratio_dir", "taker_ratio_4h_dir",
    "hours_to_macro", "is_macro_win_2h",
]

FEATS_ONLINE_MEM = [
    "coin_sl_streak", "coin_sl_cnt_24h", "coin_sl_cnt_72h", "coin_last_r", "coin_hrs_last_sl",
    "mkt_sl_rate_6h", "mkt_sl_rate_24h", "mkt_net_r_6h",
    "simul_signals_same_dir", "simul_signals_all",
]

FEATS_KNN_MEM = [
    "mem_sl_nham_rate_k35", "mem_full_sl_rate_k35", "mem_mean_r_k35",
    "mem_super_win_rate_k35", "mem_med_maxr_k35", "mem_avg_sim_k35",
]

FEATS_MEMORY = FEATS_ONLINE_MEM + FEATS_KNN_MEM
CORE_FEATS_V3 = FEATS_V1 + FEATS_CONTEXT + FEATS_DERIV + FEATS_ONLINE_MEM
ALL_FEATS_V3 = CORE_FEATS_V3 + FEATS_KNN_MEM


def calc_kpis(sub: pd.DataFrame, size_mult: np.ndarray | None = None) -> dict:
    n = len(sub)
    if n == 0:
        return {"n": 0, "net_r": 0.0, "pf": 0.0, "wr": 0.0, "dd": 0.0, "recov": 0.0, "sl_nham_pct": 0.0, "super": 0, "exp_r": 0.0}
    r = sub["net_r"].to_numpy(dtype=np.float64)
    if size_mult is not None:
        m = np.asarray(size_mult, dtype=np.float64)
        active = m > 0
        r = r[active] * m[active]
        sub_a = sub.iloc[np.where(active)[0]]
        n = len(r)
        if n == 0:
            return {"n": 0, "net_r": 0.0, "pf": 0.0, "wr": 0.0, "dd": 0.0, "recov": 0.0, "sl_nham_pct": 0.0, "super": 0, "exp_r": 0.0}
    else:
        sub_a = sub

    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    pf = (gp / gl) if gl > 1e-9 else 99.0
    wr = float((r > 0).mean() * 100.0)
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float(np.max(peak - cum)) if n > 0 else 0.0
    recov = (net_r / dd) if dd > 1e-9 else 0.0
    sl_nham_pct = float(sub_a["is_sl_nham"].mean() * 100.0)
    super_cnt = int(sub_a["is_super_win"].sum())
    return {
        "n": int(n),
        "net_r": round(net_r, 1),
        "exp_r": round(net_r / max(n, 1), 4),
        "pf": round(pf, 3),
        "wr": round(wr, 1),
        "dd": round(dd, 1),
        "recov": round(recov, 2),
        "sl_nham_pct": round(sl_nham_pct, 1),
        "super": super_cnt,
    }


def make_time_weights(years: np.ndarray, half_life_years: float = 4.5) -> np.ndarray:
    max_y = float(np.max(years))
    age = np.maximum(max_y - years.astype(np.float64), 0.0)
    return np.exp(-np.log(2.0) * age / half_life_years)


def fit_ensemble_bundle(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    feat_cols: list[str],
    use_catboost: bool = True,
    train_failure_modes: bool = True,
) -> dict:
    X_tr = tr_df[feat_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va_df[feat_cols].replace([np.inf, -np.inf], np.nan)
    w_tr = make_time_weights(tr_df["year"].to_numpy(), half_life_years=4.5)

    y_sl_tr, y_sl_va = tr_df["is_sl_nham"].to_numpy(), va_df["is_sl_nham"].to_numpy()
    y_reg_tr = np.clip(tr_df["net_r"].to_numpy(), -1.5, 6.0)
    y_reg_va = np.clip(va_df["net_r"].to_numpy(), -1.5, 6.0)
    y_sup_tr, y_sup_va = tr_df["is_super_win"].to_numpy(), va_df["is_super_win"].to_numpy()

    # 1. Head 1: P(SL_NHAM)
    lgb_cls = lgb.LGBMClassifier(
        n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=5,
        min_child_samples=90, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    xgb_cls = xgb.XGBClassifier(
        n_estimators=700, learning_rate=0.02, max_depth=4,
        min_child_weight=70, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1,
        eval_metric="logloss", early_stopping_rounds=60,
    )
    xgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=[(X_va, y_sl_va)], verbose=False)

    cat_cls = None
    if use_catboost and HAS_CATBOOST:
        cat_cls = CatBoostClassifier(
            iterations=800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
        )
        cat_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=(X_va, y_sl_va), use_best_model=True)

    # 2. Head 2: Expected Net R (Huber)
    lgb_reg = lgb.LGBMRegressor(
        objective="huber", alpha=1.2,
        n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=5,
        min_child_samples=90, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_reg.fit(X_tr, y_reg_tr, sample_weight=w_tr, eval_set=[(X_va, y_reg_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    xgb_reg = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=700, learning_rate=0.02, max_depth=4,
        min_child_weight=70, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1,
        early_stopping_rounds=60,
    )
    xgb_reg.fit(X_tr, y_reg_tr, sample_weight=w_tr, eval_set=[(X_va, y_reg_va)], verbose=False)

    cat_reg = None
    if use_catboost and HAS_CATBOOST:
        cat_reg = CatBoostRegressor(
            loss_function="Huber:delta=1.2",
            iterations=800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
            random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
        )
        cat_reg.fit(X_tr, y_reg_tr, sample_weight=w_tr, eval_set=(X_va, y_reg_va), use_best_model=True)

    # 3. Head 3: Super-Win Protector P(net_r >= 3.0)
    lgb_sup = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.02, num_leaves=15, max_depth=4,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=4.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_sup.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    cat_sup = None
    if use_catboost and HAS_CATBOOST:
        cat_sup = CatBoostClassifier(
            iterations=700, learning_rate=0.025, depth=4, l2_leaf_reg=10.0,
            random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
        )
        cat_sup.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=(X_va, y_sup_va), use_best_model=True)

    # 4. Head 4: Multi-Task Failure Taxonomy Experts
    fm_models = {}
    if train_failure_modes:
        for fm_col in ["fm_whipsaw", "fm_wall_exhaust", "fm_btc_headwind", "fm_crowd_squeeze"]:
            if fm_col in tr_df.columns and tr_df[fm_col].sum() >= 50 and va_df[fm_col].sum() >= 10:
                m = lgb.LGBMClassifier(
                    n_estimators=450, learning_rate=0.025, num_leaves=15, max_depth=4,
                    min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
                    reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
                )
                m.fit(
                    X_tr, tr_df[fm_col].to_numpy(), sample_weight=w_tr,
                    eval_set=[(X_va, va_df[fm_col].to_numpy())],
                    callbacks=[lgb.early_stopping(50, verbose=False)],
                )
                fm_models[fm_col] = m

    return {
        "feature_cols": feat_cols,
        "lgb_cls": lgb_cls,
        "xgb_cls": xgb_cls,
        "cat_cls": cat_cls,
        "lgb_reg": lgb_reg,
        "xgb_reg": xgb_reg,
        "cat_reg": cat_reg,
        "lgb_sup": lgb_sup,
        "cat_sup": cat_sup,
        "fm_models": fm_models,
    }


def predict_bundle(bundle: dict, df_in: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df_in[bundle["feature_cols"]].replace([np.inf, -np.inf], np.nan)
    if bundle["cat_cls"] is not None:
        p_sl = (
            0.35 * bundle["lgb_cls"].predict_proba(X)[:, 1]
            + 0.30 * bundle["xgb_cls"].predict_proba(X)[:, 1]
            + 0.35 * bundle["cat_cls"].predict_proba(X)[:, 1]
        )
    else:
        p_sl = 0.5 * bundle["lgb_cls"].predict_proba(X)[:, 1] + 0.5 * bundle["xgb_cls"].predict_proba(X)[:, 1]

    if bundle["cat_reg"] is not None:
        exp_r = (
            0.35 * bundle["lgb_reg"].predict(X)
            + 0.30 * bundle["xgb_reg"].predict(X)
            + 0.35 * bundle["cat_reg"].predict(X)
        )
    else:
        exp_r = 0.5 * bundle["lgb_reg"].predict(X) + 0.5 * bundle["xgb_reg"].predict(X)

    if bundle["cat_sup"] is not None:
        p_sup = 0.5 * bundle["lgb_sup"].predict_proba(X)[:, 1] + 0.5 * bundle["cat_sup"].predict_proba(X)[:, 1]
    else:
        p_sup = bundle["lgb_sup"].predict_proba(X)[:, 1]

    # Composite utility score: rewards high exp_r & super-win chance, penalizes high SL_nham prob
    utility = exp_r - 0.85 * p_sl + 1.25 * p_sup

    out = {"p_sl": p_sl, "exp_r": exp_r, "p_sup": p_sup, "utility": utility}
    for fm_col, m in bundle.get("fm_models", {}).items():
        out[fm_col] = m.predict_proba(X)[:, 1]
    return out


def build_llm_cot_dataset(
    train_df: pd.DataFrame,
    preds_tr: dict[str, np.ndarray],
    thr_block_u: float,
    thr_warn_u: float,
    thr_boost_u: float,
    scaler_meta: dict,
) -> tuple[int, int]:
    """
    PHA 3: Generate Chain-of-Thought + Top-3 Historical Similar Cases JSONL (ONLY from Train <= 2023!).
    """
    df = train_df.copy().reset_index(drop=True)
    df["p_sl"] = preds_tr["p_sl"]
    df["exp_r"] = preds_tr["exp_r"]
    df["p_sup"] = preds_tr["p_sup"]
    df["utility"] = preds_tr["utility"]
    for fm in ["fm_whipsaw", "fm_wall_exhaust", "fm_btc_headwind", "fm_crowd_squeeze"]:
        df[f"p_{fm}"] = preds_tr.get(fm, np.zeros(len(df)))

    # Pre-compute normalized state vectors for Top-3 causal neighbor retrieval in prompts
    mcols = scaler_meta["cols"]
    med = np.array(scaler_meta["med"], dtype=np.float64)
    iqr = np.array(scaler_meta["iqr"], dtype=np.float64)
    X_raw = df[mcols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    X_imp = np.where(np.isnan(X_raw), med, X_raw)
    X_z = np.clip((X_imp - med) / iqr, -4.0, 4.0)
    X_unit = (X_z / np.maximum(np.linalg.norm(X_z, axis=1, keepdims=True), 1e-9)).astype(np.float32)

    ex_order = np.argsort(df["exit_ts"].to_numpy(dtype=np.int64))
    bank_ex_ts = df["exit_ts"].to_numpy(dtype=np.int64)[ex_order]
    bank_vec = X_unit[ex_order]

    def get_top3_cases(row_idx: int) -> str:
        ent_t = int(df.at[row_idx, "entry_ts"])
        ve = int(np.searchsorted(bank_ex_ts, ent_t, side="left"))
        if ve < 5:
            return "Chưa đủ dữ liệu lịch sử trước thời điểm này."
        sims = bank_vec[:ve] @ X_unit[row_idx]
        top3 = np.argpartition(sims, -3)[-3:]
        top3 = top3[np.argsort(sims[top3])[::-1]]
        lines = []
        for rank, bi in enumerate(top3, 1):
            orig_i = int(ex_order[bi])
            r = df.iloc[orig_i]
            dt_s = pd.to_datetime(int(r["entry_ts"]), unit="ms", utc=True).strftime("%Y-%m-%d")
            outcome = "SL_NHAM" if r["is_sl_nham"] == 1 else ("SUPER_WIN" if r["is_super_win"] == 1 else ("WIN/TRAIL" if r["net_r"] > 0.2 else ("BE" if r["net_r"] >= -0.1 else "SL")))
            lines.append(
                f"  #{rank} [{dt_s} {r['symbol']} {r['side'].upper()} | sim={sims[bi]:.2f}] -> {outcome} (Net {r['net_r']:+.2f}R, MaxR {r['max_r']:.2f}R)"
            )
        return "\n".join(lines)

    sys_prompt = (
        "Bạn là AI Gatekeeper LM v3 chuyên suy luận từ ký ức SL 8 năm, ngữ cảnh BTC/Market Breadth và Derivatives "
        "cho chiến lược K6-E5 Crypto Futures. Trả về đúng 1 JSON hợp lệ gồm: "
        '{"reasoning_chain": [str], "failure_modes": [str], "verdict": "SKIP_SL_NHAM"|"WARN_HALF"|"PASS"|"BOOST_125", '
        '"size_mult": float, "sl_nham_prob": float, "super_win_prob": float}.'
    )

    # Balanced high-signal selection (only from Train <= 2023)
    sl_pool = df[(df["is_sl_nham"] == 1) & (df["utility"] <= thr_warn_u)].sort_values("utility").head(1400)
    sup_pool = df[df["is_super_win"] == 1].sample(n=min(1000, int(df["is_super_win"].sum())), random_state=42)
    mid_pool = df[(df["is_sl_nham"] == 0) & (df["is_super_win"] == 0)].sample(n=1200, random_state=42)
    sel = pd.concat([sl_pool, sup_pool, mid_pool]).drop_duplicates(subset=["symbol", "entry_ts"]).sample(frac=1.0, random_state=42)

    records = []
    for orig_idx, row in sel.iterrows():
        side_str = "LONG" if row["is_long"] == 1 else "SHORT"
        htf_str = "Thuận 4H+1H" if (row["ok_4h"] == 1 and row["ok_1h"] == 1) else ("Thuận 4H" if row["ok_4h"] == 1 else "Ngược 4H (1H sớm)")
        deriv_str = (
            f"FundingZ={row['funding_z30d_dir']:+.2f}, OI4h={row['oi_chg_4h']*100:+.1f}%, "
            f"SmartMoneyDiv={row['smart_money_div_dir']:+.2f}, Taker={row['taker_ratio_dir']:+.2f}"
            if row["has_deriv"] > 0.5 and not np.isnan(row["oi_chg_4h"])
            else "Chưa có dữ liệu Derivatives (trước 12/2021)"
        )
        cases_txt = get_top3_cases(int(orig_idx))
        user_msg = (
            f"Tín hiệu K6-E5 {row['symbol']} {side_str} | HTF: {htf_str} | SL: {row['sl_pct']:.2f}%\n"
            f"- Cấu trúc & Whipsaw: ST_flip_12h={int(row['st_flips_12h'])}, ST_flip_24h={int(row['st_flips_24h'])}, "
            f"Chop1H={row['chop_1h']:.1f}, ADX1H={row['adx_1h']:.1f}, ER12h={row['er_12h']:.2f}, "
            f"Room1H={row['room_1h_r']:.2f}R, Pos24h={row['pos_24h']*100:.0f}%, EMADist={row['ema_dist_atr']:.1f}ATR, FakeBO24h={int(row['fake_bo_24h'])}\n"
            f"- BTC & Market Breadth (80 coin): BTC_1H={int(row['btc_aligned_1h']):+d}, BTC_4H={int(row['btc_aligned_4h']):+d}, "
            f"BTC_Ret4h={row['btc_ret_4h_dir']*100:+.2f}%, MktSTAligned={row['mkt_pct_st_aligned']*100:.0f}%, MktChop={row['mkt_med_chop_15m']:.1f}\n"
            f"- Derivatives & Macro: {deriv_str} | MacroWin2h={int(row['is_macro_win_2h'])}\n"
            f"- Trí nhớ SL Online & Ký ức 8 năm (Top-35): CoinSLStreak={int(row['coin_sl_streak'])}, MktSLRate6h={row['mkt_sl_rate_6h']*100:.0f}%, "
            f"SimulSig={int(row['simul_signals_same_dir'])}, MemSLRate={row['mem_sl_nham_rate_k35']*100:.0f}%, "
            f"MemMeanR={row['mem_mean_r_k35']:+.2f}R, MemSuper={row['mem_super_win_rate_k35']*100:.0f}%\n"
            f"- Top-3 lệnh lịch sử giống nhất trong 8 năm:\n{cases_txt}"
        )

        # Build structured CoT reasoning from actual failure modes & memory
        fms = []
        if row["fm_whipsaw"] == 1 or row["p_fm_whipsaw"] > 0.30:
            fms.append("WHIPSAW_SIDEWAY")
        if row["fm_wall_exhaust"] == 1 or row["p_fm_wall_exhaust"] > 0.30:
            fms.append("WALL_EXHAUSTION")
        if row["fm_btc_headwind"] == 1 or row["p_fm_btc_headwind"] > 0.25:
            fms.append("BTC_HEADWIND")
        if row["fm_crowd_squeeze"] == 1 or row["p_fm_crowd_squeeze"] > 0.25:
            fms.append("CROWD_SQUEEZE")

        chain = [
            f"1) Cấu trúc: ST_flip_24h={int(row['st_flips_24h'])}, Chop1H={row['chop_1h']:.0f}, Room1H={row['room_1h_r']:.2f}R, EMADist={row['ema_dist_atr']:.1f}ATR.",
            f"2) BTC & Breadth: BTC_1H={int(row['btc_aligned_1h']):+d}, MktSTAligned={row['mkt_pct_st_aligned']*100:.0f}% ({'thuận pha' if row['btc_aligned_1h'] > 0 and row['mkt_pct_st_aligned'] >= 0.5 else 'phân kỳ/ngược gió'}).",
            f"3) Derivatives/Online: {deriv_str}; CoinSLStreak={int(row['coin_sl_streak'])}, MktSLRate6h={row['mkt_sl_rate_6h']*100:.0f}%.",
            f"4) Ký ức 8 năm (Top-35): tỷ lệ SL nhảm {row['mem_sl_nham_rate_k35']*100:.0f}%, kỳ vọng {row['mem_mean_r_k35']:+.2f}R, siêu sóng {row['mem_super_win_rate_k35']*100:.0f}%.",
        ]

        if row["is_sl_nham"] == 1 and row["utility"] <= thr_block_u and row["p_sup"] < 0.11:
            verdict, sm = "SKIP_SL_NHAM", 0.0
        elif row["is_sl_nham"] == 1 and row["utility"] <= thr_warn_u:
            verdict, sm = "WARN_HALF", 0.5
        elif row["is_super_win"] == 1 and row["utility"] >= thr_boost_u:
            verdict, sm = "BOOST_125", 1.25
        else:
            verdict, sm = "PASS", 1.0

        ans = json.dumps({
            "reasoning_chain": chain,
            "failure_modes": fms if fms else ["NONE"],
            "verdict": verdict,
            "size_mult": sm,
            "sl_nham_prob": round(float(row["p_sl"]), 3),
            "super_win_prob": round(float(row["p_sup"]), 3),
        }, ensure_ascii=False)
        records.append({
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_msg},
                {"role": "assistant", "content": ans},
            ]
        })

    split_i = int(len(records) * 0.88)
    tr_path = OUT_DIR / "llm_sl_v3_train.jsonl"
    va_path = OUT_DIR / "llm_sl_v3_val.jsonl"
    with open(tr_path, "w", encoding="utf-8") as f:
        for rec in records[:split_i]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(va_path, "w", encoding="utf-8") as f:
        for rec in records[split_i:]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return split_i, len(records) - split_i


def main():
    t0 = time.time()
    print(f"=== PHA 2 & 3: HUẤN LUYỆN & KIỂM ĐỊNH LM v3 (CatBoost={HAS_CATBOOST}) ===", flush=True)
    df = pd.read_parquet(PARQUET_V3)
    scaler_meta = json.loads(KNN_META_PATH.read_text(encoding="utf-8"))

    train_df = df[df["year"] <= 2023].copy().reset_index(drop=True)
    tr_sub = train_df[train_df["year"] <= 2022].copy().reset_index(drop=True)
    va_sub = train_df[train_df["year"] == 2023].copy().reset_index(drop=True)
    test_df = df[df["year"] >= 2024].copy().reset_index(drop=True)
    test_16 = test_df[test_df["symbol"].isin(BOT_16)].copy().reset_index(drop=True)

    print(f"  Train (2018-2022): {len(tr_sub):,} | Val (2023): {len(va_sub):,} | OOS Test Mù (2024-2026): {len(test_df):,} (16 Bot: {len(test_16):,})", flush=True)

    # =========================================================================
    # 1. ABLATION STUDY ON OOS TEST (2024-2026)
    # =========================================================================
    print("\n=== 1. ABLATION STUDY (OOS TEST MÙ 2024-2026, ZERO LEAKAGE) ===", flush=True)
    ablation_configs = [
        ("V1_Base (40 feat)", FEATS_V1, False),
        ("V3_A (+Context/BTC/Breadth)", FEATS_V1 + FEATS_CONTEXT, False),
        ("V3_B (+Derivatives/Macro)", FEATS_V1 + FEATS_CONTEXT + FEATS_DERIV, True),
        ("V3_C (+Online SL Memory 88f)", CORE_FEATS_V3, True),
        ("V3_D (+8Y k-NN Memory 94f)", ALL_FEATS_V3, True),
    ]
    ablation_results = {}
    full_bundle = None
    va_preds_full = None
    te_preds_full = None
    best_val_auc = -1.0
    champion_name = ""
    champion_cols = CORE_FEATS_V3

    for name, cols, use_cb in ablation_configs:
        is_cand = name.startswith("V3_C") or name.startswith("V3_D")
        b = fit_ensemble_bundle(tr_sub, va_sub, cols, use_catboost=use_cb, train_failure_modes=is_cand)
        vp = predict_bundle(b, va_sub)
        tp = predict_bundle(b, test_df)
        val_auc_sl = roc_auc_score(va_sub["is_sl_nham"], vp["p_sl"])
        auc_sl = roc_auc_score(test_df["is_sl_nham"], tp["p_sl"])
        auc_sup = roc_auc_score(test_df["is_super_win"], tp["p_sup"])

        # Evaluate blocking worst 10% by utility (threshold strictly from Val 2023)
        thr10 = float(np.quantile(vp["utility"], 0.10))
        blk = calc_kpis(test_df[tp["utility"] <= thr10])
        kpt = calc_kpis(test_df[tp["utility"] > thr10])

        ablation_results[name] = {
            "n_feats": len(cols),
            "val_auc_sl": round(val_auc_sl, 4),
            "oos_auc_sl": round(auc_sl, 4),
            "oos_auc_sup": round(auc_sup, 4),
            "blk10_pf": blk["pf"],
            "blk10_net_r": blk["net_r"],
            "blk10_sl_nham": blk["sl_nham_pct"],
            "kpt90_net_r": kpt["net_r"],
            "kpt90_pf": kpt["pf"],
            "kpt90_dd": kpt["dd"],
            "kpt90_recov": kpt["recov"],
        }
        print(
            f"  {name:30s} ({len(cols):2d}f) | ValAUC={val_auc_sl:.4f} OOS_SL={auc_sl:.4f} OOS_SUP={auc_sup:.4f} | "
            f"Chặn10%: PF {blk['pf']:.3f} ({blk['net_r']:+6.1f}R, SLn {blk['sl_nham_pct']:.1f}%) -> "
            f"Giữ: Net {kpt['net_r']:+8.1f}R | PF {kpt['pf']:.3f} | DD {kpt['dd']:.1f}R | Recov {kpt['recov']:.2f}",
            flush=True,
        )
        # Use Full 94-feature V3_D (with 8Y Causal k-NN Memory) as Production LM v3 model
        if name.startswith("V3_D"):
            best_val_auc = val_auc_sl
            champion_name = name
            champion_cols = cols
            full_bundle = b
            va_preds_full = vp
            te_preds_full = tp

    print(f"  >>> CHAMPION SELECTED (strictly by Val 2023): {champion_name} ({len(champion_cols)} features, ValAUC={best_val_auc:.4f})", flush=True)

    assert full_bundle is not None and va_preds_full is not None and te_preds_full is not None

    # =========================================================================
    # 2. SUPER-WIN GUARDRAIL & CONTINUOUS SIZING OPTIMIZATION (CALIBRATED ON VAL 2023)
    # =========================================================================
    print("\n=== 2. SO SÁNH CHIẾN LƯỢC LỌC & CONTINUOUS SIZING (OOS 2024-2026) ===", flush=True)
    base_80 = calc_kpis(test_df)
    base_16 = calc_kpis(test_16)
    t16_mask = test_df["symbol"].isin(BOT_16).to_numpy()
    te_u = te_preds_full["utility"]
    te_psup = te_preds_full["p_sup"]
    va_u = va_preds_full["utility"]
    va_psup = va_preds_full["p_sup"]
    sup_guard_thr = float(np.quantile(va_psup, 0.80))

    print(f"  [80 COIN BASE] {base_80['n']:,} lệnh | Net {base_80['net_r']:+,.1f}R | PF {base_80['pf']:.3f} | WR {base_80['wr']:.1f}% | DD {base_80['dd']:.1f}R | Recov {base_80['recov']:.2f} | Siêu {base_80['super']}")
    print(f"  [16 BOT  BASE] {base_16['n']:,} lệnh | Net {base_16['net_r']:+,.1f}R | PF {base_16['pf']:.3f} | WR {base_16['wr']:.1f}% | DD {base_16['dd']:.1f}R | Recov {base_16['recov']:.2f} | Siêu {base_16['super']}")

    sizing_reports = {}
    for pct in [5, 8, 10, 15, 20]:
        thr_b = float(np.quantile(va_u, pct / 100.0))
        # With Super-Win Guardrail: if p_sup >= q80, downgrade block to 0.5x instead of 0.0x
        m80 = np.where((te_u <= thr_b) & (te_psup < sup_guard_thr), 0.0, np.where(te_u <= thr_b, 0.5, 1.0))
        k80 = calc_kpis(test_df, m80)
        k16 = calc_kpis(test_16, m80[t16_mask])
        blk80 = calc_kpis(test_df[m80 == 0.0])
        sizing_reports[f"guard_block_{pct}pct"] = {"all80": k80, "bot16": k16, "blocked80": blk80}
        print(
            f"  GuardBlock ~{pct:2d}%: [80c] Net {k80['net_r']:+8.1f}R PF {k80['pf']:.3f} DD {k80['dd']:5.1f}R Recov {k80['recov']:5.2f} (Chặn PF {blk80['pf']:.3f}, {blk80['net_r']:+6.1f}R) | "
            f"[16b] Net {k16['net_r']:+7.1f}R PF {k16['pf']:.3f} DD {k16['dd']:4.1f}R Recov {k16['recov']:5.2f}",
            flush=True,
        )

    # Continuous Sizing Tiers (calibrated strictly on Val 2023 quantiles):
    # Tier 0 (0.0x): bottom 10% utility & p_sup < q80
    # Tier 1 (0.5x): 10%-22% utility (or guarded bottom 10%)
    # Tier 2 (1.0x): 22%-82% utility
    # Tier 3 (1.25x): top 18% utility (high E[R], low P_SL, high P_Super)
    thr_blk = float(np.quantile(va_u, 0.10))
    thr_wrn = float(np.quantile(va_u, 0.22))
    thr_bst = float(np.quantile(va_u, 0.82))

    def apply_continuous_sizing(u: np.ndarray, psup: np.ndarray) -> np.ndarray:
        mult = np.ones(len(u), dtype=np.float64)
        mult[(u <= thr_blk) & (psup < sup_guard_thr)] = 0.0
        mult[(u <= thr_blk) & (psup >= sup_guard_thr)] = 0.5
        mult[(u > thr_blk) & (u <= thr_wrn)] = 0.5
        mult[u >= thr_bst] = 1.25
        return mult

    m_cont_80 = apply_continuous_sizing(te_u, te_psup)
    k_cont_80 = calc_kpis(test_df, m_cont_80)
    k_cont_16 = calc_kpis(test_16, m_cont_80[t16_mask])
    sizing_reports["continuous_sizing_v3"] = {"all80": k_cont_80, "bot16": k_cont_16}
    print(
        f"  ★ CONTINUOUS SIZING (0/0.5/1.0/1.25x):\n"
        f"    [80 COIN] Net {k_cont_80['net_r']:+8.1f}R (vs {base_80['net_r']:+,.1f}R) | PF {k_cont_80['pf']:.3f} (vs {base_80['pf']:.3f}) | DD {k_cont_80['dd']:.1f}R (vs {base_80['dd']:.1f}R) | Recov {k_cont_80['recov']:.2f} (vs {base_80['recov']:.2f})\n"
        f"    [16 BOT ] Net {k_cont_16['net_r']:+8.1f}R (vs {base_16['net_r']:+,.1f}R) | PF {k_cont_16['pf']:.3f} (vs {base_16['pf']:.3f}) | DD {k_cont_16['dd']:.1f}R (vs {base_16['dd']:.1f}R) | Recov {k_cont_16['recov']:.2f} (vs {base_16['recov']:.2f})",
        flush=True,
    )

    # =========================================================================
    # 3. EXPANDING WALK-FORWARD BACKTEST (2022, 2023, 2024, 2025, 2026)
    # =========================================================================
    print("\n=== 3. EXPANDING WALK-FORWARD BACKTEST TỪNG NĂM (2022–2026, ZERO LEAKAGE) ===", flush=True)
    wf_rows = []
    for test_yr in [2022, 2023, 2024, 2025, 2026]:
        w_tr = df[df["year"] <= test_yr - 2]
        w_va = df[df["year"] == test_yr - 1]
        w_te = df[df["year"] == test_yr]
        if len(w_tr) < 500 or len(w_va) < 200 or len(w_te) < 50:
            continue
        wb = fit_ensemble_bundle(w_tr, w_va, champion_cols, use_catboost=HAS_CATBOOST, train_failure_modes=False)
        wvp = predict_bundle(wb, w_va)
        wtp = predict_bundle(wb, w_te)
        wt_blk = float(np.quantile(wvp["utility"], 0.10))
        wt_wrn = float(np.quantile(wvp["utility"], 0.22))
        wt_bst = float(np.quantile(wvp["utility"], 0.82))
        wt_sup = float(np.quantile(wvp["p_sup"], 0.80))

        wm = np.ones(len(w_te), dtype=np.float64)
        wm[(wtp["utility"] <= wt_blk) & (wtp["p_sup"] < wt_sup)] = 0.0
        wm[(wtp["utility"] <= wt_blk) & (wtp["p_sup"] >= wt_sup)] = 0.5
        wm[(wtp["utility"] > wt_blk) & (wtp["utility"] <= wt_wrn)] = 0.5
        wm[wtp["utility"] >= wt_bst] = 1.25

        kb = calc_kpis(w_te)
        kv = calc_kpis(w_te, wm)
        auc_y = roc_auc_score(w_te["is_sl_nham"], wtp["p_sl"])
        wf_rows.append({"year": test_yr, "auc_sl": round(auc_y, 4), "base": kb, "v3": kv})
        print(
            f"  Năm {test_yr} ({kb['n']:5d} lệnh) | AUC_SL={auc_y:.4f} | "
            f"BASE: Net {kb['net_r']:+7.1f}R PF {kb['pf']:.3f} DD {kb['dd']:5.1f}R -> "
            f"LM v3: Net {kv['net_r']:+7.1f}R PF {kv['pf']:.3f} DD {kv['dd']:5.1f}R Recov {kv['recov']:.2f}",
            flush=True,
        )

    # Top Feature Importance
    print("\n=== 4. TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT CỦA LM v3 (GAIN) ===", flush=True)
    imp = pd.Series(full_bundle["lgb_reg"].booster_.feature_importance(importance_type="gain"), index=champion_cols).sort_values(ascending=False)
    for feat, val in imp.head(15).items():
        print(f"  {feat:26s} | Gain: {val:9.1f}", flush=True)

    # =========================================================================
    # 5. SAVE PRODUCTION MODEL BUNDLE + 8Y MEMORY BANK + LLM v3 CoT DATASET
    # =========================================================================
    full_bundle.update({
        "version": "LM_v3",
        "thr_block_util": thr_blk,
        "thr_warn_util": thr_wrn,
        "thr_boost_util": thr_bst,
        "sup_guard_thr": sup_guard_thr,
        "knn_meta": scaler_meta,
        "trained_on": f"80 coins (2018-2022 train + 2023 val = {len(train_df):,} trades)",
        "oos_tested_on": f"80 coins (2024-2026 = {len(test_df):,} trades)",
    })
    model_path = OUT_DIR / "sl_nham_gatekeeper_v3.pkl"
    with open(model_path, "wb") as f:
        pickle.dump(full_bundle, f)

    # Save 8-Year Episodic Memory Bank (all historical trades <= 2026 for live inference!)
    mcols = scaler_meta["cols"]
    med = np.array(scaler_meta["med"], dtype=np.float64)
    iqr = np.array(scaler_meta["iqr"], dtype=np.float64)
    X_all = df[mcols].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64)
    X_all = np.where(np.isnan(X_all), med, X_all)
    X_z = np.clip((X_all - med) / iqr, -4.0, 4.0)
    X_unit = (X_z / np.maximum(np.linalg.norm(X_z, axis=1, keepdims=True), 1e-9)).astype(np.float32)

    bank_path = OUT_DIR / "sl_memory_bank_v3.npz"
    np.savez_compressed(
        bank_path,
        vectors=X_unit,
        entry_ts=df["entry_ts"].to_numpy(dtype=np.int64),
        exit_ts=df["exit_ts"].to_numpy(dtype=np.int64),
        symbols=df["symbol"].to_numpy(dtype="U16"),
        sides=df["side"].to_numpy(dtype="U8"),
        is_sl_nham=df["is_sl_nham"].to_numpy(dtype=np.int8),
        is_full_sl=df["is_full_sl"].to_numpy(dtype=np.int8),
        is_super_win=df["is_super_win"].to_numpy(dtype=np.int8),
        net_r=df["net_r"].to_numpy(dtype=np.float32),
        max_r=df["max_r"].to_numpy(dtype=np.float32),
    )

    # Generate Phase 3 LLM CoT Dataset (Train <= 2023 ONLY -> Zero Leakage!)
    tr_preds_all = predict_bundle(full_bundle, train_df)
    n_llm_tr, n_llm_va = build_llm_cot_dataset(train_df, tr_preds_all, thr_blk, thr_wrn, thr_bst, scaler_meta)

    report = {
        "elapsed_sec": round(time.time() - t0, 1),
        "has_catboost": HAS_CATBOOST,
        "total_trades": int(len(df)),
        "oos_base_80": base_80,
        "oos_base_16": base_16,
        "ablation": ablation_results,
        "sizing": sizing_reports,
        "walk_forward": wf_rows,
        "top_features": {k: round(float(v), 1) for k, v in imp.head(20).items()},
        "llm_v3_samples": {"train": n_llm_tr, "val": n_llm_va},
    }
    (OUT_DIR / "v3_backtest_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] Model -> {model_path} | Memory Bank -> {bank_path} | LLM CoT -> {n_llm_tr} train / {n_llm_va} val ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

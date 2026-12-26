"""
PHA B & PHA C — LM v4-Pro 2-Brain Architecture (100% FIXED 1.0R — KHÔNG PHÂN BỔ VỐN!)
  - Brain #1 (Pure Entry SL Filter 0x / 1x):
      Dream Combo 7 (85f) + Cost-Sensitive Weighting + Pairwise Monthly Ranking + 2-Round Hard-Negative SL Mining.
      Mọi lệnh vượt qua đều đánh đúng 1.0R (không 0.5x, không 1.25x!).
  - Brain #2 (Adaptive Trailing Stop Bandit tại mốc chạm +1.0R):
      Học trực tiếp từ phản thực tế (Counterfactual 5 Exit Policies) của 31,893 lệnh lịch sử (đặc biệt ~12,600 lệnh BE)
      bằng Multi-Policy Delta-R Predictors (LightGBM + CatBoost) đọc trạng thái Entry + trạng thái động tại +1.0R.

Strict Zero-Leakage Expanding Walk-Forward (2020..2026; 2018-2019 warmup):
  Mỗi năm Y chỉ train trên <= Y-2, hiệu chỉnh ngưỡng lọc & ngưỡng chuyển Policy trên Val = Y-1, test mù hoàn toàn trên Y!
"""
from __future__ import annotations

import json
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

SL_AI_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026\sl_filter_ai")
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"
POLICIES_PQ = SL_AI_DIR / "exit_policies_80coins_8y.parquet"
U40_PATH = Path(r"E:\LLM TRADING\st_bos_quant_ml\reports\universe_top40_8y.json")

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "LINK/USDT", "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

DREAM_7_COLS = [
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
    "ema_dist_atr", "bb_width_20", "bb_squeeze_ratio",
    "wick_reject_6b", "fake_bo_24h", "vol_trend_6b", "consec_same_bars",
    "btc_aligned_st", "btc_aligned_1h", "btc_aligned_4h",
    "btc_ret_1h_dir", "btc_ret_4h_dir", "btc_ret_12h_dir",
    "btc_chop_15m", "btc_adx_1h", "btc_pos_24h_dir", "btc_vol_ratio",
    "rel_str_btc_4h", "rel_str_btc_12h",
    "has_deriv", "funding_bps_dir", "funding_z30d_dir",
    "oi_chg_1h", "oi_chg_4h", "oi_chg_24h",
    "ls_global_dir", "ls_top_dir", "smart_money_div_dir",
    "taker_ratio_dir", "taker_ratio_4h_dir",
    "coin_sl_streak", "coin_sl_cnt_24h", "coin_sl_cnt_72h", "coin_last_r", "coin_hrs_last_sl",
    "mkt_sl_rate_6h", "mkt_sl_rate_24h", "mkt_net_r_6h",
    "simul_signals_same_dir", "simul_signals_all",
    "hours_to_macro", "is_macro_win_2h",
    "bybit_fr_btc_dir", "xex_fr_spread_btc_dir", "xex_fr_spread_eth_dir",
]

DYNAMIC_1R_COLS = [
    "bars_to_1r", "min_r_before_1r", "close_r_at_1r",
    "btc_ret_to_1r_dir", "oi_chg_to_1r",
    "room_1h_at_1r", "room_4h_at_1r",
    "vol_ratio_at_1r", "st_aligned_at_1r", "body_ratio_at_1r",
]

ALT_POLICIES = ["C_BREATHE_ROOM", "C2_SOFT_BE_WIDE", "D_PARTIAL_50_RUN"]
ALL_POLICIES = ["B_STANDARD"] + ALT_POLICIES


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


def calc_metrics(r: np.ndarray, et: np.ndarray, exit_ts: np.ndarray, keep_mask: np.ndarray | None = None) -> dict:
    if keep_mask is not None:
        r = r[keep_mask]
        et = et[keep_mask]
        exit_ts = exit_ts[keep_mask]
    n = len(r)
    if n == 0:
        return {"n": 0, "wr": 0.0, "sl": 0, "sl_pct": 0.0, "be": 0, "be_pct": 0.0, "trail": 0, "trail_pct": 0.0, "net_r": 0.0, "pf": 0.0, "dd": 0.0, "recov": 0.0, "sharpe": 0.0}

    sl_c = int(np.sum(et == "sl"))
    be_c = int(np.sum(et == "be"))
    tr_c = int(np.sum(et == "trail"))
    wr = float((r > 0).mean() * 100.0)
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    pf = gp / gl if gl > 1e-9 else 99.0

    ord_i = np.argsort(exit_ts)
    r_ord = r[ord_i]
    ts_ord = exit_ts[ord_i]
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
        "sl": sl_c, "sl_pct": round(sl_c / n * 100.0, 1),
        "be": be_c, "be_pct": round(be_c / n * 100.0, 1),
        "trail": tr_c, "trail_pct": round(tr_c / n * 100.0, 1),
        "net_r": round(net_r, 1), "pf": round(pf, 3),
        "dd": round(dd, 1), "recov": round(recov, 2), "sharpe": round(sharpe, 2),
    }


def fit_brain1_pure_filter(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Brain #1: Pure Entry Filter (0x or 1x, Fixed 1.0R)
      - Cost-Sensitive Weights (|net_r|)
      - 2-Round Hard-Negative SL Mining (boost weight 1.6x on SL trades that fooled Round 1!)
      - Monthly Pairwise LGBMRanker + Tri-Ensemble (LGBM + XGB + CatBoost)
    Returns: (keep_mask_te, p_sl_te, utility_te)
    """
    X_tr = tr[cols].replace([np.inf, -np.inf], np.nan)
    X_va = va[cols].replace([np.inf, -np.inf], np.nan)
    X_te = te[cols].replace([np.inf, -np.inf], np.nan)

    w_time = np.exp(-np.log(2.0) * np.maximum(float(tr["year"].max()) - tr["year"].to_numpy(dtype=np.float64), 0.0) / 3.0)
    r_tr_clip = np.clip(tr["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)
    r_va_clip = np.clip(va["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)
    # Cost-sensitive weight: super-wins and full SLs carry higher weight than small BEs
    w_cost = w_time * (0.75 + 0.45 * np.abs(r_tr_clip))

    y_sl_tr, y_sl_va = tr["is_sl_nham"].to_numpy(), va["is_sl_nham"].to_numpy()
    y_sup_tr, y_sup_va = tr["is_super_win"].to_numpy(), va["is_super_win"].to_numpy()

    # Round 1 quick model to discover Hard-Negative SL traps (SL trades that looked good!)
    r1 = lgb.LGBMClassifier(n_estimators=250, learning_rate=0.03, num_leaves=19, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=11, n_jobs=-1, verbose=-1)
    r1.fit(X_tr, y_sl_tr, sample_weight=w_cost)
    p_sl_tr_r1 = r1.predict_proba(X_tr)[:, 1]
    hard_sl = (y_sl_tr == 1) & (p_sl_tr_r1 < np.quantile(p_sl_tr_r1, 0.45))
    w_hn = np.where(hard_sl, w_cost * 1.60, w_cost)

    # Round 2 Tri-Ensemble P(SL) with Hard-Negative Mining
    lc = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.022, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    lc.fit(X_tr, y_sl_tr, sample_weight=w_hn, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(50, verbose=False)])
    xc = xgb.XGBClassifier(n_estimators=550, learning_rate=0.022, max_depth=4, min_child_weight=60, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, eval_metric="logloss", early_stopping_rounds=50)
    xc.fit(X_tr, y_sl_tr, sample_weight=w_hn, eval_set=[(X_va, y_sl_va)], verbose=False)
    cc = CatBoostClassifier(iterations=650, learning_rate=0.025, depth=5, l2_leaf_reg=8.0, random_seed=42, verbose=0, early_stopping_rounds=50, thread_count=-1)
    cc.fit(X_tr, y_sl_tr, sample_weight=w_hn, eval_set=(X_va, y_sl_va), use_best_model=True)

    # Expected Net R Tri-Ensemble
    lr = lgb.LGBMRegressor(objective="huber", alpha=1.2, n_estimators=550, learning_rate=0.022, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    lr.fit(X_tr, r_tr_clip, sample_weight=w_time, eval_set=[(X_va, r_va_clip)], callbacks=[lgb.early_stopping(50, verbose=False)])
    xr = xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=550, learning_rate=0.022, max_depth=4, min_child_weight=60, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, early_stopping_rounds=50)
    xr.fit(X_tr, r_tr_clip, sample_weight=w_time, eval_set=[(X_va, r_va_clip)], verbose=False)
    cr = CatBoostRegressor(loss_function="Huber:delta=1.2", iterations=650, learning_rate=0.025, depth=5, l2_leaf_reg=8.0, random_seed=42, verbose=0, early_stopping_rounds=50, thread_count=-1)
    cr.fit(X_tr, r_tr_clip, sample_weight=w_time, eval_set=(X_va, r_va_clip), use_best_model=True)

    # Monthly Pairwise LGBMRanker (learns relative quality within each month!)
    dt_tr = pd.to_datetime(tr["entry_ts"], unit="ms", utc=True)
    ym_tr = (dt_tr.dt.year * 100 + dt_tr.dt.month).to_numpy()
    ord_g = np.argsort(ym_tr, kind="mergesort")
    _, grp_tr = np.unique(ym_tr[ord_g], return_counts=True)
    # Discrete relevance labels 0..4: Full SL=0, BE=1, Win 0.5..1.5=2, Win 1.5..3=3, Super>=3=4
    rel_tr = np.where(r_tr_clip >= 3.0, 4, np.where(r_tr_clip >= 1.5, 3, np.where(r_tr_clip >= 0.5, 2, np.where(r_tr_clip > -0.2, 1, 0))))
    dt_va = pd.to_datetime(va["entry_ts"], unit="ms", utc=True)
    ym_va = (dt_va.dt.year * 100 + dt_va.dt.month).to_numpy()
    ord_gv = np.argsort(ym_va, kind="mergesort")
    _, grp_va = np.unique(ym_va[ord_gv], return_counts=True)
    rel_va = np.where(r_va_clip >= 3.0, 4, np.where(r_va_clip >= 1.5, 3, np.where(r_va_clip >= 0.5, 2, np.where(r_va_clip > -0.2, 1, 0))))

    ranker = lgb.LGBMRanker(objective="lambdarank", n_estimators=400, learning_rate=0.025, num_leaves=19, max_depth=4, min_child_samples=60, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    ranker.fit(
        X_tr.iloc[ord_g], rel_tr[ord_g], group=grp_tr,
        eval_set=[(X_va.iloc[ord_gv], rel_va[ord_gv])], eval_group=[grp_va],
        callbacks=[lgb.early_stopping(40, verbose=False)],
    )
    rk_va = ranker.predict(X_va)
    rk_te = ranker.predict(X_te)
    rk_mu, rk_sd = float(np.mean(rk_va)), max(float(np.std(rk_va)), 1e-6)
    rk_va_z = (rk_va - rk_mu) / rk_sd
    rk_te_z = (rk_te - rk_mu) / rk_sd

    # Super-Win Guardrail
    ls = lgb.LGBMClassifier(n_estimators=450, learning_rate=0.022, num_leaves=15, max_depth=4, min_child_samples=90, subsample=0.8, colsample_bytree=0.7, reg_alpha=4.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    ls.fit(X_tr, y_sup_tr, sample_weight=w_time, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

    va_psl = 0.35 * lc.predict_proba(X_va)[:, 1] + 0.30 * xc.predict_proba(X_va)[:, 1] + 0.35 * cc.predict_proba(X_va)[:, 1]
    te_psl = 0.35 * lc.predict_proba(X_te)[:, 1] + 0.30 * xc.predict_proba(X_te)[:, 1] + 0.35 * cc.predict_proba(X_te)[:, 1]
    va_er = 0.35 * lr.predict(X_va) + 0.30 * xr.predict(X_va) + 0.35 * cr.predict(X_va)
    te_er = 0.35 * lr.predict(X_te) + 0.30 * xr.predict(X_te) + 0.35 * cr.predict(X_te)
    va_psup = ls.predict_proba(X_va)[:, 1]
    te_psup = ls.predict_proba(X_te)[:, 1]

    va_u = va_er - 0.85 * va_psl + 1.25 * va_psup + 0.12 * rk_va_z
    te_u = te_er - 0.85 * te_psl + 1.25 * te_psup + 0.12 * rk_te_z

    # Pure Binary Filter 0x / 1x: block only genuinely negative-EV tail (8%..15% worst) calibrated on Val Y-1
    sup_guard = float(np.quantile(va_psup, 0.80))
    best_q = 0.12
    best_val_score = -1e9
    r_va_raw = va["net_r"].to_numpy()
    for q in [0.08, 0.10, 0.12, 0.15]:
        thr = float(np.quantile(va_u, q))
        km = ~((va_u <= thr) & (va_psup < sup_guard))
        rv = r_va_raw[km]
        gp, gl = float(rv[rv > 0].sum()), float(-rv[rv < 0].sum())
        pf_v = gp / gl if gl > 1e-9 else 0.0
        # Reward strictly higher Net R AND higher PF (no over-blocking profitable trades!)
        score = float(rv.sum()) * (pf_v ** 0.35)
        if score > best_val_score:
            best_val_score = score
            best_q = q

    thr_final = float(np.quantile(va_u, best_q))
    keep_te = ~((te_u <= thr_final) & (te_psup < sup_guard))
    return keep_te, te_psl, te_u


def fit_brain2_adaptive_trailing(tr: pd.DataFrame, va: pd.DataFrame, te: pd.DataFrame, cols: list[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """
    Brain #2: Adaptive Trailing Stop Bandit at +1.0R Trigger Point.
    Learns directly from Counterfactual Exit Policies on historical trades reaching +1.0R!
    Predicts Delta_p = clip(r_p - r_STANDARD, -2.5, +4.0) for each alternative policy p.
    Switches from STANDARD -> argmax_p(Delta_p) ONLY when predicted gain > calibrated margin tau on Val Y-1.
    Returns: (chosen_net_r_te, chosen_exit_type_te, chosen_policy_names_te)
    """
    all_cols = cols + DYNAMIC_1R_COLS
    tr1 = tr[tr["reached_1r"] == 1].reset_index(drop=True)
    va1 = va[va["reached_1r"] == 1].reset_index(drop=True)
    te1_mask = (te["reached_1r"] == 1).to_numpy()
    te1 = te[te1_mask].reset_index(drop=True)

    r_out = te["r_B_STANDARD"].to_numpy(dtype=np.float64).copy()
    et_out = te["et_B_STANDARD"].to_numpy(dtype=object).copy()
    pol_out = ["B_STANDARD"] * len(te)

    if len(tr1) < 200 or len(va1) < 80 or len(te1) == 0:
        return r_out, et_out, pol_out

    X_tr = tr1[all_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va1[all_cols].replace([np.inf, -np.inf], np.nan)
    X_te = te1[all_cols].replace([np.inf, -np.inf], np.nan)
    w_tr = np.exp(-np.log(2.0) * np.maximum(float(tr1["year"].max()) - tr1["year"].to_numpy(dtype=np.float64), 0.0) / 3.5)

    # Train Multi-Policy Delta-R Predictors using TRUE EXPECTATION (MSE, unclipped up to +15R so Fat-Tail super-trends are preserved!)
    va_deltas = {}
    te_deltas = {}
    for p in ALT_POLICIES:
        y_tr_d = np.clip(tr1[f"r_{p}"].to_numpy() - tr1["r_B_STANDARD"].to_numpy(), -6.0, 12.0)
        y_va_d = np.clip(va1[f"r_{p}"].to_numpy() - va1["r_B_STANDARD"].to_numpy(), -6.0, 12.0)

        m_lgb = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=500, learning_rate=0.02, num_leaves=15, max_depth=4,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=4.0, reg_lambda=12.0, random_state=42, n_jobs=-1, verbose=-1,
        )
        m_lgb.fit(X_tr, y_tr_d, sample_weight=w_tr, eval_set=[(X_va, y_va_d)], callbacks=[lgb.early_stopping(45, verbose=False)])

        m_cat = CatBoostRegressor(
            loss_function="RMSE",
            iterations=600, learning_rate=0.025, depth=4, l2_leaf_reg=12.0,
            random_seed=42, verbose=0, early_stopping_rounds=45, thread_count=-1,
        )
        m_cat.fit(X_tr, y_tr_d, sample_weight=w_tr, eval_set=(X_va, y_va_d), use_best_model=True)

        va_deltas[p] = 0.5 * m_lgb.predict(X_va) + 0.5 * m_cat.predict(X_va)
        te_deltas[p] = 0.5 * m_lgb.predict(X_te) + 0.5 * m_cat.predict(X_te)

    # Stack (N, 4) expected delta matrix where col 0 = B_STANDARD (delta = 0.0)
    va_mat = np.column_stack([np.zeros(len(va1))] + [va_deltas[p] for p in ALT_POLICIES])
    te_mat = np.column_stack([np.zeros(len(te1))] + [te_deltas[p] for p in ALT_POLICIES])

    # Calibrate switching margin tau strictly on Val Y-1 to maximize Net R * PF^0.7 (protects PF & DD!)
    va_pol_r = {p: va1[f"r_{p}"].to_numpy(dtype=np.float64) for p in ALL_POLICIES}
    best_tau = 0.08
    best_vscore = -1e9
    for tau in [0.02, 0.05, 0.08, 0.12, 0.18, 0.25, 0.35]:
        best_alt_idx = np.argmax(va_mat[:, 1:], axis=1) + 1
        best_alt_val = np.max(va_mat[:, 1:], axis=1)
        chosen_idx = np.where(best_alt_val > tau, best_alt_idx, 0)
        rv = np.array([va_pol_r[ALL_POLICIES[c]][i] for i, c in enumerate(chosen_idx)], dtype=np.float64)
        gp, gl = float(rv[rv > 0].sum()), float(-rv[rv < 0].sum())
        pf_v = gp / gl if gl > 1e-9 else 0.0
        sc = float(rv.sum()) * (pf_v ** 0.70)
        if sc > best_vscore:
            best_vscore = sc
            best_tau = tau

    # Apply calibrated tau to Test Year Y (100% zero leakage!)
    best_alt_idx_te = np.argmax(te_mat[:, 1:], axis=1) + 1
    best_alt_val_te = np.max(te_mat[:, 1:], axis=1)
    chosen_idx_te = np.where(best_alt_val_te > best_tau, best_alt_idx_te, 0)

    te1_positions = np.where(te1_mask)[0]
    for loc_i, g_pos in enumerate(te1_positions):
        pname = ALL_POLICIES[int(chosen_idx_te[loc_i])]
        r_out[g_pos] = float(te1.at[loc_i, f"r_{pname}"])
        et_out[g_pos] = str(te1.at[loc_i, f"et_{pname}"])
        pol_out[g_pos] = pname

    return r_out, et_out, pol_out


def main():
    t0 = time.time()
    print("=== PHA B & C: HUẤN LUYỆN 2 BỘ NÃO LM v4-PRO (100% FIXED 1.0R — KHÔNG PHÂN BỔ VỐN) ===", flush=True)
    df_v5 = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    pol_df = pd.read_parquet(POLICIES_PQ).reset_index(drop=True)
    df = pd.concat([df_v5, pol_df], axis=1)

    cols = [c for c in DREAM_7_COLS if c in df.columns]
    top40 = load_top40(df)
    n = len(df)

    # Outputs across all 8 years (2018-2019 = warmup kept as standard 1.0R; 2020..2026 = strictly WF OOS!)
    keep_b1 = np.ones(n, dtype=bool)
    r_b2 = df["r_B_STANDARD"].to_numpy(dtype=np.float64).copy()
    et_b2 = df["et_B_STANDARD"].to_numpy(dtype=object).copy()
    pol_b2 = np.array(["B_STANDARD"] * n, dtype=object)

    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr = df[df["year"] <= yr - 2]
        va = df[df["year"] == yr - 1]
        te = df[df["year"] == yr]
        if len(tr) < 150 or len(va) < 100 or len(te) == 0:
            continue
        te_idx = te.index.to_numpy()

        # Brain #1: Pure Entry Filter (0x / 1x)
        km_te, psl_te, _ = fit_brain1_pure_filter(tr, va, te, cols)
        keep_b1[te_idx] = km_te

        # Brain #2: Adaptive Trailing Bandit at +1.0R
        r_te_b2, et_te_b2, pol_te_b2 = fit_brain2_adaptive_trailing(tr, va, te, cols)
        r_b2[te_idx] = r_te_b2
        et_b2[te_idx] = et_te_b2
        pol_b2[te_idx] = pol_te_b2

        auc_y = roc_auc_score(te["is_sl_nham"].to_numpy(), psl_te)
        # Distribution of chosen policies on trades reaching +1R
        p_counts = pd.Series(np.array(pol_te_b2, dtype=object)[te["reached_1r"].to_numpy() == 1]).value_counts().to_dict()
        print(f"  [WF {yr}] Brain1 AUC_SL={auc_y:.4f} (Giữ {km_te.mean()*100:.1f}%) | Brain2 Policies @+1R: {p_counts}", flush=True)

    r_std = df["r_B_STANDARD"].to_numpy(dtype=np.float64)
    et_std = df["et_B_STANDARD"].to_numpy(dtype=object)
    ex_ts = df["exit_ts"].to_numpy(dtype=np.int64)

    def print_universe_report(title: str, umask: np.ndarray):
        print(f"\n================================================================================================")
        print(f"  {title} (100% FIXED 1.0R — KHÔNG PHÂN BỔ VỐN)")
        print(f"================================================================================================")
        layers = [
            ("1. BASE GỐC K6-E5          ", r_std[umask], et_std[umask], None),
            ("2. Brain 1 (Pure SL Filter)", r_std[umask], et_std[umask], keep_b1[umask]),
            ("3. Brain 2 (Adaptive Trail)", r_b2[umask], et_b2[umask], None),
            ("4. ★ LM v4-Pro (B1 + B2)   ", r_b2[umask], et_b2[umask], keep_b1[umask]),
        ]
        res_map = {}
        for name, rr, ee, km in layers:
            k = calc_metrics(rr, ee, ex_ts[umask], km)
            res_map[name.strip()] = k
            print(
                f"  {name} | {k['n']:5d}L | WR {k['wr']:5.2f}% | "
                f"SL {k['sl']:4d} ({k['sl_pct']:4.1f}%) | BE {k['be']:4d} ({k['be_pct']:4.1f}%) | Trail {k['trail']:4d} ({k['trail_pct']:4.1f}%) | "
                f"Net {k['net_r']:+8.1f}R | PF {k['pf']:.3f} | DD {k['dd']:5.1f}R | Rec {k['recov']:5.2f} | Sh {k['sharpe']:.2f}"
            )
        return res_map

    m40 = df["symbol"].isin(top40).to_numpy()
    m16 = df["symbol"].isin(BOT_16).to_numpy()
    m_22 = (df["year"] >= 2022).to_numpy()
    m_24 = (df["year"] >= 2024).to_numpy()

    r40_8y = print_universe_report("40 COIN — TOÀN BỘ 8 NĂM (2018–2026)", m40)
    r40_22 = print_universe_report("40 COIN — OOS ĐỦ DERIVATIVES (2022–2026)", m40 & m_22)
    r40_24 = print_universe_report("40 COIN — OOS MÙ GẦN NHẤT (2024–2026)", m40 & m_24)
    r16_24 = print_universe_report("16 COIN BOT — OOS MÙ (2024–2026)", m16 & m_24)

    # Yearly breakdown on 40 Coins
    print("\n=== CHI TIẾT TỪNG NĂM 40 COIN: BASE GỐC vs ★ LM v4-Pro FULL (FIXED 1.0R) ===")
    for yr in sorted(df["year"].unique()):
        ym = m40 & (df["year"] == yr).to_numpy()
        kb = calc_metrics(r_std[ym], et_std[ym], ex_ts[ym], None)
        kp = calc_metrics(r_b2[ym], et_b2[ym], ex_ts[ym], keep_b1[ym])
        tag = " (Warm)" if yr <= 2019 else " (OOS) "
        print(
            f"  {yr}{tag} | BASE: {kb['n']:4d}L WR {kb['wr']:4.1f}% SL {kb['sl_pct']:4.1f}% BE {kb['be_pct']:4.1f}% Net {kb['net_r']:+7.1f}R PF {kb['pf']:.3f} Sh {kb['sharpe']:4.2f} "
            f"-> v4-Pro: {kp['n']:4d}L WR {kp['wr']:4.1f}% SL {kp['sl_pct']:4.1f}% BE {kp['be_pct']:4.1f}% Trail {kp['trail_pct']:4.1f}% Net {kp['net_r']:+7.1f}R PF {kp['pf']:.3f} DD {kp['dd']:5.1f}R Sh {kp['sharpe']:4.2f}"
        )

    rep = {"elapsed_sec": round(time.time() - t0, 1), "40c_8y": r40_8y, "40c_22_26": r40_22, "40c_24_26": r40_24, "16c_24_26": r16_24}
    (SL_AI_DIR / "v4_pro_2brain_fixed1r_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Saved v4_pro_2brain_fixed1r_report.json ({time.time()-t0:.1f}s)")


if __name__ == "__main__":
    main()

"""
LM v5 Experiment — Mục 1 (Coinbase Premium + Deribit DVOL + Bybit Spread + Macro)
                 + Mục 3 (4-Regime GMM Mixture of Experts + Isotonic Calibration + Epistemic Uncertainty-Aware Fractional Kelly)
Expanding Walk-Forward OOS Backtest (2024, 2025, 2026 — 17,038 trades, 100% Zero Leakage).
KHÔNG chạm vào bitget_demo_bot — chỉ nghiên cứu & báo cáo so sánh trực tiếp với LM v4 Champion!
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
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import roc_auc_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import RobustScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm_v4 import (
    BOT_16,
    FEATS_DERIV_MICRO_CS,
    FEATS_STRUCTURAL_8Y,
    OUT_DIR,
    SEQ_V4,
    calc_kpis_from_r,
    fit_tri_ensemble,
    make_time_weights,
    predict_tri,
    train_cnn_oof_and_predict,
)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

PARQUET_V5 = OUT_DIR / "trades_80coins_v5.parquet"

FEATS_EXT_ALPHA_V5 = [
    "cb_prem_bps_dir", "cb_prem_z7d_dir", "cb_prem_chg_4h_dir", "cb_vol_ratio",
    "dvol_btc", "dvol_eth", "dvol_eth_btc_ratio", "dvol_btc_z30d", "dvol_btc_chg_4h", "dvol_btc_chg_24h",
    "bybit_fr_btc_dir", "xex_fr_spread_btc_dir", "xex_fr_spread_eth_dir",
    "ndx_ret1d_dir", "ndx_ret5d_dir", "dxy_ret1d_dir", "dxy_ret5d_dir",
    "vix_close", "vix_ret1d", "us10y_ret5d", "gold_ret5d_dir", "is_us_session",
]

REGIME_INPUT_COLS = [
    "btc_ret_12h_dir", "btc_chop_15m", "btc_adx_1h",
    "mkt_med_chop_15m", "mkt_med_vol_reg", "dvol_btc_z30d",
]


def select_top_features(tr_df: pd.DataFrame, va_df: pd.DataFrame, cand_cols: list[str], top_k: int = 70) -> list[str]:
    X_tr = tr_df[cand_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va_df[cand_cols].replace([np.inf, -np.inf], np.nan)
    m = lgb.LGBMClassifier(
        n_estimators=400, learning_rate=0.03, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, tr_df["is_sl_nham"].to_numpy(), eval_set=[(X_va, va_df["is_sl_nham"].to_numpy())], callbacks=[lgb.early_stopping(40, verbose=False)])
    imp = pd.Series(m.booster_.feature_importance(importance_type="gain"), index=cand_cols).sort_values(ascending=False)
    return imp.head(top_k).index.tolist()


def fit_regime_gmm(tr_df: pd.DataFrame, va_df: pd.DataFrame, te_df: pd.DataFrame, n_regimes: int = 4):
    """Strictly causal 4-Regime GMM fitted ONLY on tr_df."""
    rcols = [c for c in REGIME_INPUT_COLS if c in tr_df.columns]
    med = tr_df[rcols].median()
    Xtr = tr_df[rcols].fillna(med).replace([np.inf, -np.inf], 0.0).to_numpy(dtype=np.float64)
    Xva = va_df[rcols].fillna(med).replace([np.inf, -np.inf], 0.0).to_numpy(dtype=np.float64)
    Xte = te_df[rcols].fillna(med).replace([np.inf, -np.inf], 0.0).to_numpy(dtype=np.float64)

    scaler = RobustScaler()
    Ztr = np.clip(scaler.fit_transform(Xtr), -4.0, 4.0)
    Zva = np.clip(scaler.transform(Xva), -4.0, 4.0)
    Zte = np.clip(scaler.transform(Xte), -4.0, 4.0)

    gmm = GaussianMixture(n_components=n_regimes, covariance_type="diag", random_state=42, n_init=3)
    gmm.fit(Ztr)
    return gmm.predict_proba(Ztr), gmm.predict_proba(Zva), gmm.predict_proba(Zte)


def fit_predict_regime_moe(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    cols: list[str],
    p_reg_tr: np.ndarray,
    p_reg_va: np.ndarray,
    p_reg_te: np.ndarray,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    4-Regime Mixture of Experts (Soft-Gated):
    Each expert r is trained with sample_weight = time_weight * (0.20 + p_reg_tr[:, r])
    so it specializes in regime r while retaining statistical stability.
    """
    n_reg = p_reg_tr.shape[1]
    X_tr = tr_df[cols].replace([np.inf, -np.inf], np.nan)
    X_va = va_df[cols].replace([np.inf, -np.inf], np.nan)
    X_te = te_df[cols].replace([np.inf, -np.inf], np.nan)
    w_time = make_time_weights(tr_df["year"].to_numpy(), half_life=3.0)

    y_sl_tr, y_sl_va = tr_df["is_sl_nham"].to_numpy(), va_df["is_sl_nham"].to_numpy()
    y_r_tr = np.clip(tr_df["net_r"].to_numpy(), -1.5, 6.0)
    y_r_va = np.clip(va_df["net_r"].to_numpy(), -1.5, 6.0)
    y_sup_tr, y_sup_va = tr_df["is_super_win"].to_numpy(), va_df["is_super_win"].to_numpy()

    va_sl = np.zeros(len(va_df), dtype=np.float64)
    te_sl = np.zeros(len(te_df), dtype=np.float64)
    va_r = np.zeros(len(va_df), dtype=np.float64)
    te_r = np.zeros(len(te_df), dtype=np.float64)
    va_sup = np.zeros(len(va_df), dtype=np.float64)
    te_sup = np.zeros(len(te_df), dtype=np.float64)

    for r_id in range(n_reg):
        w_r = w_time * (0.20 + p_reg_tr[:, r_id])
        m_cls = lgb.LGBMClassifier(
            n_estimators=550, learning_rate=0.02, num_leaves=19, max_depth=4,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=3.5, reg_lambda=9.0, random_state=100 + r_id, n_jobs=-1, verbose=-1,
        )
        m_cls.fit(X_tr, y_sl_tr, sample_weight=w_r, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        m_reg = lgb.LGBMRegressor(
            objective="huber", alpha=1.2,
            n_estimators=550, learning_rate=0.02, num_leaves=19, max_depth=4,
            min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=3.5, reg_lambda=9.0, random_state=200 + r_id, n_jobs=-1, verbose=-1,
        )
        m_reg.fit(X_tr, y_r_tr, sample_weight=w_r, eval_set=[(X_va, y_r_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        m_sup = lgb.LGBMClassifier(
            n_estimators=450, learning_rate=0.02, num_leaves=15, max_depth=4,
            min_child_samples=90, subsample=0.8, colsample_bytree=0.7,
            reg_alpha=4.0, reg_lambda=10.0, random_state=300 + r_id, n_jobs=-1, verbose=-1,
        )
        m_sup.fit(X_tr, y_sup_tr, sample_weight=w_r, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(50, verbose=False)])

        va_sl += p_reg_va[:, r_id] * m_cls.predict_proba(X_va)[:, 1]
        te_sl += p_reg_te[:, r_id] * m_cls.predict_proba(X_te)[:, 1]
        va_r += p_reg_va[:, r_id] * m_reg.predict(X_va)
        te_r += p_reg_te[:, r_id] * m_reg.predict(X_te)
        va_sup += p_reg_va[:, r_id] * m_sup.predict_proba(X_va)[:, 1]
        te_sup += p_reg_te[:, r_id] * m_sup.predict_proba(X_te)[:, 1]

    va_out = {"p_sl": va_sl, "exp_r": va_r, "p_sup": va_sup, "utility": va_r - 0.85 * va_sl + 1.25 * va_sup}
    te_out = {"p_sl": te_sl, "exp_r": te_r, "p_sup": te_sup, "utility": te_r - 0.85 * te_sl + 1.25 * te_sup}
    return va_out, te_out


def individual_sl_probs(b: dict, df_in: pd.DataFrame) -> np.ndarray:
    """Return (N, 3) matrix of [LGBM, XGB, CatBoost] P(SL) for epistemic uncertainty calculation."""
    X = df_in[b["cols"]].replace([np.inf, -np.inf], np.nan)
    return np.column_stack([
        b["lgb_cls"].predict_proba(X)[:, 1],
        b["xgb_cls"].predict_proba(X)[:, 1],
        b["cat_cls"].predict_proba(X)[:, 1],
    ])


def main():
    t0 = time.time()
    print("=== LM v5 EXPERIMENT: MỤC 1 (EXTERNAL ALPHA) + MỤC 3 (REGIME MoE + CALIBRATION + UNCERTAINTY KELLY) ===", flush=True)
    df = pd.read_parquet(PARQUET_V5).reset_index(drop=True)
    seqs = np.load(SEQ_V4)

    ext_cols = [c for c in FEATS_EXT_ALPHA_V5 if c in df.columns]
    v4_all_cols = FEATS_STRUCTURAL_8Y + FEATS_DERIV_MICRO_CS
    v5_all_cols = v4_all_cols + ext_cols
    spec_v5_cols = FEATS_DERIV_MICRO_CS + ext_cols + [
        "mkt_med_chop_15m", "btc_ret_12h_dir", "btc_chop_15m", "btc_adx_1h",
        "mkt_pct_e200_aligned", "mkt_med_vol_reg", "mkt_net_r_6h", "mkt_sl_rate_24h",
        "hours_to_macro", "dow_utc", "sl_pct", "room_1h_r", "ema_dist_atr",
        "mem_sl_nham_rate_k35", "mem_mean_r_k35", "mem_super_win_rate_k35",
    ]

    oos_idx = []
    # Track 2 variants across WF 2024-2026:
    # (A) V5_Data (same architecture as V4 Champion, adding Mục 1 external alpha)
    # (B) V5_Full (+Mục 3: 4-Regime MoE + Isotonic Calibration + Epistemic Uncertainty-Aware Kelly Sizing)
    v5d_psl, v5d_psup, v5d_m125, v5d_m140 = [], [], [], []
    v5f_psl, v5f_psup, v5f_m_tier, v5f_m_kelly = [], [], [], []
    wf_rows = []
    last_imp = None

    for test_yr in [2024, 2025, 2026]:
        tr_mask = (df["year"] <= test_yr - 2).to_numpy()
        va_mask = (df["year"] == test_yr - 1).to_numpy()
        te_mask = (df["year"] == test_yr).to_numpy()

        cnn_sl, cnn_sup, _ = train_cnn_oof_and_predict(seqs, df, tr_mask, va_mask, te_mask, epochs=8)
        df_f = df.copy()
        df_f["cnn_p_sl"] = cnn_sl
        df_f["cnn_p_sup"] = cnn_sup

        tr_df = df_f[tr_mask].copy().reset_index(drop=True)
        va_df = df_f[va_mask].copy().reset_index(drop=True)
        te_df = df_f[te_mask].copy().reset_index(drop=True)

        # 4-Regime GMM (causal, fitted only on tr_df)
        reg_tr, reg_va, reg_te = fit_regime_gmm(tr_df, va_df, te_df, n_regimes=4)
        for r_i in range(4):
            tr_df[f"reg_p{r_i}"] = reg_tr[:, r_i]
            va_df[f"reg_p{r_i}"] = reg_va[:, r_i]
            te_df[f"reg_p{r_i}"] = reg_te[:, r_i]
        reg_cols = [f"reg_p{r_i}" for r_i in range(4)]

        # 1. V5_Data: Unified Pruned Top-70 + Specialist (same structure as V4 Champion + Mục 1 data)
        top70 = select_top_features(tr_df, va_df, v5_all_cols + ["cnn_p_sl", "cnn_p_sup"], top_k=70)
        b_uni = fit_tri_ensemble(tr_df, va_df, top70, half_life=3.0)
        va_uni = predict_tri(b_uni, va_df)
        te_uni = predict_tri(b_uni, te_df)

        tr_deriv = tr_df[tr_df["year"] >= 2022].copy().reset_index(drop=True)
        s_cols = spec_v5_cols + ["cnn_p_sl", "cnn_p_sup"]
        b_spec = fit_tri_ensemble(tr_deriv, va_df, s_cols, half_life=2.5)
        va_spec = predict_tri(b_spec, va_df)
        te_spec = predict_tri(b_spec, te_df)

        va_d = {k: 0.50 * va_uni[k] + 0.50 * va_spec[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
        te_d = {k: 0.50 * te_uni[k] + 0.50 * te_spec[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}

        # 2. Mục 3: 4-Regime Mixture of Experts (using top70 + regime probabilities)
        va_moe, te_moe = fit_predict_regime_moe(tr_df, va_df, te_df, top70 + reg_cols, reg_tr, reg_va, reg_te)

        # Blend: 40% Unified + 35% Derivatives/External Specialist + 25% 4-Regime MoE
        va_f_raw = {k: 0.40 * va_uni[k] + 0.35 * va_spec[k] + 0.25 * va_moe[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
        te_f_raw = {k: 0.40 * te_uni[k] + 0.35 * te_spec[k] + 0.25 * te_moe[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}

        # Isotonic Calibration on Val (test_yr - 1) for P(SL) and P(Super_Win)
        iso_sl = IsotonicRegression(out_of_bounds="clip").fit(va_f_raw["p_sl"], va_df["is_sl_nham"].to_numpy())
        iso_sup = IsotonicRegression(out_of_bounds="clip").fit(va_f_raw["p_sup"], va_df["is_super_win"].to_numpy())
        va_cal_sl = iso_sl.predict(va_f_raw["p_sl"])
        te_cal_sl = iso_sl.predict(te_f_raw["p_sl"])
        va_cal_sup = iso_sup.predict(va_f_raw["p_sup"])
        te_cal_sup = iso_sup.predict(te_f_raw["p_sup"])

        # Epistemic Uncertainty: std across [Uni_LGB, Uni_XGB, Uni_CAT, Spec_P_SL, MoE_P_SL]
        va_ens_mat = np.column_stack([individual_sl_probs(b_uni, va_df), va_spec["p_sl"], va_moe["p_sl"]])
        te_ens_mat = np.column_stack([individual_sl_probs(b_uni, te_df), te_spec["p_sl"], te_moe["p_sl"]])
        va_unc = np.std(va_ens_mat, axis=1)
        te_unc = np.std(te_ens_mat, axis=1)
        unc_mu, unc_sd = float(np.mean(va_unc)), max(float(np.std(va_unc)), 1e-6)
        va_unc_z = np.clip((va_unc - unc_mu) / unc_sd, -2.0, 3.0)
        te_unc_z = np.clip((te_unc - unc_mu) / unc_sd, -2.0, 3.0)

        # Calibrated Uncertainty-Penalized Utility
        va_u_adj = va_f_raw["exp_r"] - 0.85 * va_cal_sl + 1.25 * va_cal_sup - 0.03 * np.maximum(va_unc_z, 0.0)
        te_u_adj = te_f_raw["exp_r"] - 0.85 * te_cal_sl + 1.25 * te_cal_sup - 0.03 * np.maximum(te_unc_z, 0.0)

        # Standard tiered sizing (same quantiles as V4 Champion for apples-to-apples comparison)
        def tiered_mult(vu, vps, tu, tps, boost_v):
            tb = float(np.quantile(vu, 0.12))
            tw = float(np.quantile(vu, 0.25))
            tbst = float(np.quantile(vu, 0.80))
            st = float(np.quantile(vps, 0.80))
            m = np.ones(len(tu), dtype=np.float64)
            m[(tu <= tb) & (tps < st)] = 0.0
            m[(tu <= tb) & (tps >= st)] = 0.5
            m[(tu > tb) & (tu <= tw)] = 0.5
            m[tu >= tbst] = boost_v
            return m

        md125 = tiered_mult(va_d["utility"], va_d["p_sup"], te_d["utility"], te_d["p_sup"], 1.25)
        md140 = tiered_mult(va_d["utility"], va_d["p_sup"], te_d["utility"], te_d["p_sup"], 1.40)
        mf125 = tiered_mult(va_u_adj, va_cal_sup, te_u_adj, te_cal_sup, 1.25)

        # Smooth Uncertainty-Aware Fractional Kelly Sizing (continuous 0.0x .. 1.40x)
        q12 = float(np.quantile(va_u_adj, 0.12))
        q50 = float(np.quantile(va_u_adj, 0.50))
        q95 = float(np.quantile(va_u_adj, 0.95))
        sup80 = float(np.quantile(va_cal_sup, 0.80))

        # Map utility smoothly: <=q12 -> 0.0 (unless super guard -> 0.45), q12..q50 -> 0.45..1.0, q50..q95 -> 1.0..1.45
        m_kelly = np.ones(len(te_df), dtype=np.float64)
        for i in range(len(te_df)):
            u_i = te_u_adj[i]
            if u_i <= q12:
                m_kelly[i] = 0.45 if te_cal_sup[i] >= sup80 else 0.0
            elif u_i <= q50:
                frac = (u_i - q12) / max(q50 - q12, 1e-6)
                m_kelly[i] = 0.45 + 0.55 * frac
            else:
                frac = min(1.0, (u_i - q50) / max(q95 - q50, 1e-6))
                m_kelly[i] = 1.0 + 0.45 * frac
            # Extra uncertainty damping if models strongly disagree (unc_z > 1.2)
            if te_unc_z[i] > 1.2 and m_kelly[i] > 0.5:
                m_kelly[i] = max(0.5, m_kelly[i] * 0.80)

        r_y = te_df["net_r"].to_numpy()
        sl_y = te_df["is_sl_nham"].to_numpy()
        sup_y = te_df["is_super_win"].to_numpy()

        auc_d = roc_auc_score(sl_y, te_d["p_sl"])
        auc_f = roc_auc_score(sl_y, te_f_raw["p_sl"])
        auc_sup_f = roc_auc_score(sup_y, te_f_raw["p_sup"])
        kd = calc_kpis_from_r(r_y, sl_y, md125)
        kf = calc_kpis_from_r(r_y, sl_y, mf125)
        kk = calc_kpis_from_r(r_y, sl_y, m_kelly)
        wf_rows.append({"year": test_yr, "auc_v5d": round(auc_d, 4), "auc_v5f": round(auc_f, 4), "auc_sup_v5f": round(auc_sup_f, 4), "v5d_125": kd, "v5f_125": kf, "v5f_kelly": kk})

        print(
            f"  [WF {test_yr}] AUC_SL: V5_Data={auc_d:.4f} | V5_Full(MoE)={auc_f:.4f} (Sup={auc_sup_f:.4f}) | "
            f"V5_Data(1.25x): Net {kd['net_r']:+7.1f}R PF {kd['pf']:.3f} | "
            f"V5_Full(Kelly): Net {kk['net_r']:+7.1f}R PF {kk['pf']:.3f} DD {kk['dd']:5.1f}R Recov {kk['recov']:.2f}",
            flush=True,
        )

        oos_idx.append(np.where(te_mask)[0])
        v5d_psl.append(te_d["p_sl"]); v5d_psup.append(te_d["p_sup"]); v5d_m125.append(md125); v5d_m140.append(md140)
        v5f_psl.append(te_f_raw["p_sl"]); v5f_psup.append(te_f_raw["p_sup"]); v5f_m_tier.append(mf125); v5f_m_kelly.append(m_kelly)

        if test_yr == 2026:
            last_imp = pd.Series(b_spec["lgb_reg"].booster_.feature_importance(importance_type="gain"), index=s_cols).sort_values(ascending=False)

    idx_cat = np.concatenate(oos_idx)
    order = np.argsort(idx_cat)
    oos_df = df.iloc[idx_cat[order]].reset_index(drop=True)
    t16 = oos_df["symbol"].isin(BOT_16).to_numpy()
    r_all = oos_df["net_r"].to_numpy()
    sl_all = oos_df["is_sl_nham"].to_numpy()
    sup_all = oos_df["is_super_win"].to_numpy()

    psl_d = np.concatenate(v5d_psl)[order]; psup_d = np.concatenate(v5d_psup)[order]
    md125_c = np.concatenate(v5d_m125)[order]; md140_c = np.concatenate(v5d_m140)[order]
    psl_f = np.concatenate(v5f_psl)[order]; psup_f = np.concatenate(v5f_psup)[order]
    mf125_c = np.concatenate(v5f_m_tier)[order]; mkelly_c = np.concatenate(v5f_m_kelly)[order]

    # Load LM v4 Champion report for direct side-by-side comparison
    v4_rep = json.loads((OUT_DIR / "v4_champion_wf_report.json").read_text(encoding="utf-8"))

    k80_b = calc_kpis_from_r(r_all, sl_all)
    k80_d125 = calc_kpis_from_r(r_all, sl_all, md125_c)
    k80_d140 = calc_kpis_from_r(r_all, sl_all, md140_c)
    k80_f125 = calc_kpis_from_r(r_all, sl_all, mf125_c)
    k80_fkel = calc_kpis_from_r(r_all, sl_all, mkelly_c)

    k16_b = calc_kpis_from_r(r_all[t16], sl_all[t16])
    k16_d125 = calc_kpis_from_r(r_all[t16], sl_all[t16], md125_c[t16])
    k16_d140 = calc_kpis_from_r(r_all[t16], sl_all[t16], md140_c[t16])
    k16_f125 = calc_kpis_from_r(r_all[t16], sl_all[t16], mf125_c[t16])
    k16_fkel = calc_kpis_from_r(r_all[t16], sl_all[t16], mkelly_c[t16])

    print("\n===========================================================================================")
    print(f"  ĐỐI CHIẾU OOS WALK-FORWARD 2024–2026 (17,038 LỆNH) — LM v4 CHAMPION vs LM v5 (MỤC 1 + 3)")
    print("===========================================================================================")
    print(f"  AUC P(SL)  : V4={v4_rep['oos_auc_sl']:.4f} | V5_Data={roc_auc_score(sl_all, psl_d):.4f} | V5_Full(MoE)={roc_auc_score(sl_all, psl_f):.4f}")
    print(f"  AUC P(SUP) : V4={v4_rep['oos_auc_sup']:.4f} | V5_Data={roc_auc_score(sup_all, psup_d):.4f} | V5_Full(MoE)={roc_auc_score(sup_all, psup_f):.4f}")
    print("  -----------------------------------------------------------------------------------------")
    print(f"  [80 COIN] BASE K6-E5            : Net {k80_b['net_r']:+8.1f}R | PF {k80_b['pf']:.3f} | DD {k80_b['dd']:5.1f}R | Recov {k80_b['recov']:.2f}")
    print(f"  [80 COIN] LM v4 Champion (1.25x): Net {v4_rep['all80']['v4_wf_125']['net_r']:+8.1f}R | PF {v4_rep['all80']['v4_wf_125']['pf']:.3f} | DD {v4_rep['all80']['v4_wf_125']['dd']:5.1f}R | Recov {v4_rep['all80']['v4_wf_125']['recov']:.2f}")
    print(f"  [80 COIN] V5_Data (Mục 1, 1.25x): Net {k80_d125['net_r']:+8.1f}R | PF {k80_d125['pf']:.3f} | DD {k80_d125['dd']:5.1f}R | Recov {k80_d125['recov']:.2f}")
    print(f"  [80 COIN] V5_Full (Mục 1+3 1.25): Net {k80_f125['net_r']:+8.1f}R | PF {k80_f125['pf']:.3f} | DD {k80_f125['dd']:5.1f}R | Recov {k80_f125['recov']:.2f}")
    print(f"  [80 COIN] ★ V5_Full (Unc-Kelly) : Net {k80_fkel['net_r']:+8.1f}R | PF {k80_fkel['pf']:.3f} | DD {k80_fkel['dd']:5.1f}R | Recov {k80_fkel['recov']:.2f}")
    print("  -----------------------------------------------------------------------------------------")
    print(f"  [16 BOT ] BASE K6-E5            : Net {k16_b['net_r']:+8.1f}R | PF {k16_b['pf']:.3f} | DD {k16_b['dd']:5.1f}R | Recov {k16_b['recov']:.2f}")
    print(f"  [16 BOT ] LM v4 Champion (1.25x): Net {v4_rep['bot16']['v4_wf_125']['net_r']:+8.1f}R | PF {v4_rep['bot16']['v4_wf_125']['pf']:.3f} | DD {v4_rep['bot16']['v4_wf_125']['dd']:5.1f}R | Recov {v4_rep['bot16']['v4_wf_125']['recov']:.2f}")
    print(f"  [16 BOT ] V5_Data (Mục 1, 1.25x): Net {k16_d125['net_r']:+8.1f}R | PF {k16_d125['pf']:.3f} | DD {k16_d125['dd']:5.1f}R | Recov {k16_d125['recov']:.2f}")
    print(f"  [16 BOT ] V5_Full (Mục 1+3 1.25): Net {k16_f125['net_r']:+8.1f}R | PF {k16_f125['pf']:.3f} | DD {k16_f125['dd']:5.1f}R | Recov {k16_f125['recov']:.2f}")
    print(f"  [16 BOT ] ★ V5_Full (Unc-Kelly) : Net {k16_fkel['net_r']:+8.1f}R | PF {k16_fkel['pf']:.3f} | DD {k16_fkel['dd']:5.1f}R | Recov {k16_fkel['recov']:.2f}")

    if last_imp is not None:
        print("\n=== TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT CỦA LM v5 (2026 SPECIALIST GAIN) ===")
        for fn, gv in last_imp.head(15).items():
            tag = " [MỤC 1 NEW]" if fn in ext_cols else ""
            print(f"  {fn:26s} | Gain: {gv:9.1f}{tag}")

    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "oos_auc_sl": {"v4": v4_rep["oos_auc_sl"], "v5_data": round(float(roc_auc_score(sl_all, psl_d)), 4), "v5_full_moe": round(float(roc_auc_score(sl_all, psl_f)), 4)},
        "oos_auc_sup": {"v4": v4_rep["oos_auc_sup"], "v5_data": round(float(roc_auc_score(sup_all, psup_d)), 4), "v5_full_moe": round(float(roc_auc_score(sup_all, psup_f)), 4)},
        "all80": {"base": k80_b, "v4_125": v4_rep["all80"]["v4_wf_125"], "v5_data_125": k80_d125, "v5_data_140": k80_d140, "v5_full_125": k80_f125, "v5_full_kelly": k80_fkel},
        "bot16": {"base": k16_b, "v4_125": v4_rep["bot16"]["v4_wf_125"], "v5_data_125": k16_d125, "v5_data_140": k16_d140, "v5_full_125": k16_f125, "v5_full_kelly": k16_fkel},
        "wf_yearly": wf_rows,
        "top_features": {k: round(float(v), 1) for k, v in last_imp.head(20).items()} if last_imp is not None else {},
    }
    (OUT_DIR / "v5_experiment_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE LM v5 EXPERIMENT] Saved v5_experiment_report.json ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

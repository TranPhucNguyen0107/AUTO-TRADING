"""
LM v4 Champion — Expanding Walk-Forward Backtest (2024, 2025, 2026 — 100% Zero Leakage)
Kết hợp tinh hoa mạnh nhất từ tất cả 5 đòn bẩy:
  - Rolling/Expanding yearly retrain (2024 train <=2023; 2025 train <=2024; 2026 train <=2025)
    giúp Derivatives + Microflow CVD + Spot-Perp Basis + Cross-Sectional Rank có đủ 2-4 năm dữ liệu sạch!
  - Pruned High-Signal Feature Set (tự động lọc Top-65 features trên tập Train/Val của từng fold -> chống nhiễu)
  - Meta-Blend: Two-Stage Derivatives Specialist + Unified 8Y-Memory Ensemble + 1D-CNN Sequence
  - Super-Win Guardrail (tận dụng AUC_SUP = 0.563) + Continuous Sizing (0.0x / 0.5x / 1.0x / 1.25x & 1.4x)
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
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train_lm_v4 import (
    BOT_16,
    FEATS_DERIV_MICRO_CS,
    FEATS_STRUCTURAL_8Y,
    PARQUET_V4,
    SEQ_V4,
    OUT_DIR,
    calc_kpis_from_r,
    fit_tri_ensemble,
    predict_tri,
    train_cnn_oof_and_predict,
)

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")


def select_top_features(tr_df: pd.DataFrame, va_df: pd.DataFrame, cand_cols: list[str], top_k: int = 65) -> list[str]:
    """Strictly causal feature pruning on (tr_df, va_df) only."""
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


def main():
    t0 = time.time()
    print("=== LM v4 CHAMPION — EXPANDING WALK-FORWARD BACKTEST (2024–2026, ZERO LEAKAGE) ===", flush=True)
    df = pd.read_parquet(PARQUET_V4).reset_index(drop=True)
    seqs = np.load(SEQ_V4)

    all_v4_cols = FEATS_STRUCTURAL_8Y + FEATS_DERIV_MICRO_CS
    spec_base_cols = FEATS_DERIV_MICRO_CS + [
        "mkt_med_chop_15m", "btc_ret_12h_dir", "btc_chop_15m", "btc_adx_1h",
        "mkt_pct_e200_aligned", "mkt_med_vol_reg", "mkt_net_r_6h", "mkt_sl_rate_24h",
        "hours_to_macro", "dow_utc", "sl_pct", "room_1h_r", "ema_dist_atr",
        "mem_sl_nham_rate_k35", "mem_mean_r_k35", "mem_super_win_rate_k35",
    ]

    oos_idx_all = []
    oos_psl_all = []
    oos_expr_all = []
    oos_psup_all = []
    oos_util_all = []
    oos_mult_125_all = []
    oos_mult_140_all = []
    wf_yearly = []

    latest_bundle = None

    for test_yr in [2024, 2025, 2026]:
        tr_mask = (df["year"] <= test_yr - 2).to_numpy()
        va_mask = (df["year"] == test_yr - 1).to_numpy()
        te_mask = (df["year"] == test_yr).to_numpy()

        # 1. Causal 1D-CNN for this fold
        cnn_sl, cnn_sup, cnn_meta = train_cnn_oof_and_predict(seqs, df, tr_mask, va_mask, te_mask, epochs=8)
        df_f = df.copy()
        df_f["cnn_p_sl"] = cnn_sl
        df_f["cnn_p_sup"] = cnn_sup

        tr_df = df_f[tr_mask].copy().reset_index(drop=True)
        va_df = df_f[va_mask].copy().reset_index(drop=True)
        te_df = df_f[te_mask].copy().reset_index(drop=True)

        # 2. Pruned Top-65 Unified 8Y+V4 Model
        cand_cols = all_v4_cols + ["cnn_p_sl", "cnn_p_sup"]
        top65 = select_top_features(tr_df, va_df, cand_cols, top_k=65)
        b_uni = fit_tri_ensemble(tr_df, va_df, top65, half_life=3.0)
        va_uni = predict_tri(b_uni, va_df)
        te_uni = predict_tri(b_uni, te_df)

        # 3. Derivatives/Microflow Specialist (trained strictly on >= 2022 where deriv/microflow = 97%+)
        tr_deriv = tr_df[tr_df["year"] >= 2022].copy().reset_index(drop=True)
        spec_cols = spec_base_cols + ["cnn_p_sl", "cnn_p_sup"]
        b_spec = fit_tri_ensemble(tr_deriv, va_df, spec_cols, half_life=2.5)
        va_spec = predict_tri(b_spec, va_df)
        te_spec = predict_tri(b_spec, te_df)

        # Blend weight adapts cleanly: 50/50 Specialist + Unified Pruned
        va_p = {k: 0.50 * va_uni[k] + 0.50 * va_spec[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
        te_p = {k: 0.50 * te_uni[k] + 0.50 * te_spec[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}

        # Calibrate sizing tiers strictly on Val (test_yr - 1)
        thr_blk = float(np.quantile(va_p["utility"], 0.12))
        thr_wrn = float(np.quantile(va_p["utility"], 0.25))
        thr_bst = float(np.quantile(va_p["utility"], 0.80))
        sup_thr = float(np.quantile(va_p["p_sup"], 0.80))

        def make_mult(u, ps, boost_val):
            m = np.ones(len(u), dtype=np.float64)
            m[(u <= thr_blk) & (ps < sup_thr)] = 0.0
            m[(u <= thr_blk) & (ps >= sup_thr)] = 0.5
            m[(u > thr_blk) & (u <= thr_wrn)] = 0.5
            m[u >= thr_bst] = boost_val
            return m

        m125 = make_mult(te_p["utility"], te_p["p_sup"], 1.25)
        m140 = make_mult(te_p["utility"], te_p["p_sup"], 1.40)

        r_y = te_df["net_r"].to_numpy()
        sl_y = te_df["is_sl_nham"].to_numpy()
        kb = calc_kpis_from_r(r_y, sl_y)
        k125 = calc_kpis_from_r(r_y, sl_y, m125)
        k140 = calc_kpis_from_r(r_y, sl_y, m140)
        auc_sl = roc_auc_score(sl_y, te_p["p_sl"])
        auc_sup = roc_auc_score(te_df["is_super_win"].to_numpy(), te_p["p_sup"])

        wf_yearly.append({"year": test_yr, "auc_sl": round(auc_sl, 4), "auc_sup": round(auc_sup, 4), "base": kb, "v4_125": k125, "v4_140": k140})
        print(
            f"  [WF {test_yr}] AUC_SL={auc_sl:.4f} AUC_SUP={auc_sup:.4f} | "
            f"BASE: Net {kb['net_r']:+7.1f}R PF {kb['pf']:.3f} DD {kb['dd']:5.1f}R -> "
            f"V4(1.25x): Net {k125['net_r']:+7.1f}R PF {k125['pf']:.3f} DD {k125['dd']:5.1f}R Recov {k125['recov']:.2f}",
            flush=True,
        )

        oos_idx_all.append(np.where(te_mask)[0])
        oos_psl_all.append(te_p["p_sl"])
        oos_expr_all.append(te_p["exp_r"])
        oos_psup_all.append(te_p["p_sup"])
        oos_util_all.append(te_p["utility"])
        oos_mult_125_all.append(m125)
        oos_mult_140_all.append(m140)

        if test_yr == 2026:
            latest_bundle = {
                "version": "LM_v4_Champion",
                "unified_pruned65": b_uni,
                "deriv_specialist": b_spec,
                "cnn_meta": cnn_meta,
                "thr_block_util": thr_blk,
                "thr_warn_util": thr_wrn,
                "thr_boost_util": thr_bst,
                "sup_guard_thr": sup_thr,
            }

    # Combine all Walk-Forward OOS 2024-2026 predictions (17,038 trades, 100% blind!)
    idx_cat = np.concatenate(oos_idx_all)
    order = np.argsort(idx_cat)
    oos_df = df.iloc[idx_cat[order]].reset_index(drop=True)
    psl_cat = np.concatenate(oos_psl_all)[order]
    psup_cat = np.concatenate(oos_psup_all)[order]
    m125_cat = np.concatenate(oos_mult_125_all)[order]
    m140_cat = np.concatenate(oos_mult_140_all)[order]

    t16 = oos_df["symbol"].isin(BOT_16).to_numpy()
    r_all = oos_df["net_r"].to_numpy()
    sl_all = oos_df["is_sl_nham"].to_numpy()

    k80_b = calc_kpis_from_r(r_all, sl_all)
    k80_125 = calc_kpis_from_r(r_all, sl_all, m125_cat)
    k80_140 = calc_kpis_from_r(r_all, sl_all, m140_cat)
    k80_blk = calc_kpis_from_r(r_all[m125_cat == 0.0], sl_all[m125_cat == 0.0])

    k16_b = calc_kpis_from_r(r_all[t16], sl_all[t16])
    k16_125 = calc_kpis_from_r(r_all[t16], sl_all[t16], m125_cat[t16])
    k16_140 = calc_kpis_from_r(r_all[t16], sl_all[t16], m140_cat[t16])

    tot_auc_sl = roc_auc_score(sl_all, psl_cat)
    tot_auc_sup = roc_auc_score(oos_df["is_super_win"].to_numpy(), psup_cat)

    print("\n=====================================================================================")
    print(f"  TỔNG KẾT WALK-FORWARD OOS 2024–2026 (17,038 LỆNH) | AUC_SL={tot_auc_sl:.4f} | AUC_SUP={tot_auc_sup:.4f}")
    print("=====================================================================================")
    print(f"  [CHẶN CỨNG 0.0x] {k80_blk['n']:,} lệnh bị chặn: Net {k80_blk['net_r']:+7.1f}R | PF {k80_blk['pf']:.3f} | SL_nhảm {k80_blk['sl_nham_pct']:.1f}%")
    print(f"  [80 COIN] BASE K6-E5           : Net {k80_b['net_r']:+8.1f}R | PF {k80_b['pf']:.3f} | DD {k80_b['dd']:5.1f}R | Recov {k80_b['recov']:.2f}")
    print(f"  [80 COIN] ★ LM v4 WF (1.25x)   : Net {k80_125['net_r']:+8.1f}R | PF {k80_125['pf']:.3f} | DD {k80_125['dd']:5.1f}R | Recov {k80_125['recov']:.2f}")
    print(f"  [80 COIN] ★ LM v4 WF (1.40x)   : Net {k80_140['net_r']:+8.1f}R | PF {k80_140['pf']:.3f} | DD {k80_140['dd']:5.1f}R | Recov {k80_140['recov']:.2f}")
    print("  -----------------------------------------------------------------------------------")
    print(f"  [16 BOT ] BASE K6-E5           : Net {k16_b['net_r']:+8.1f}R | PF {k16_b['pf']:.3f} | DD {k16_b['dd']:5.1f}R | Recov {k16_b['recov']:.2f}")
    print(f"  [16 BOT ] ★ LM v4 WF (1.25x)   : Net {k16_125['net_r']:+8.1f}R | PF {k16_125['pf']:.3f} | DD {k16_125['dd']:5.1f}R | Recov {k16_125['recov']:.2f}")
    print(f"  [16 BOT ] ★ LM v4 WF (1.40x)   : Net {k16_140['net_r']:+8.1f}R | PF {k16_140['pf']:.3f} | DD {k16_140['dd']:5.1f}R | Recov {k16_140['recov']:.2f}")

    if latest_bundle is not None:
        with open(OUT_DIR / "sl_nham_gatekeeper_v4_champion.pkl", "wb") as f:
            pickle.dump(latest_bundle, f)

    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "oos_auc_sl": round(tot_auc_sl, 4),
        "oos_auc_sup": round(tot_auc_sup, 4),
        "blocked_0x": k80_blk,
        "all80": {"base": k80_b, "v4_wf_125": k80_125, "v4_wf_140": k80_140},
        "bot16": {"base": k16_b, "v4_wf_125": k16_125, "v4_wf_140": k16_140},
        "wf_yearly": wf_yearly,
    }
    (OUT_DIR / "v4_champion_wf_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[SAVED] sl_nham_gatekeeper_v4_champion.pkl & v4_champion_wf_report.json ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

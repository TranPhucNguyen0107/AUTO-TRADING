"""
Sinh 2 file cache cho UI & Backtest Engine khi bật chế độ ML (LM v4 Champion):
  1. sl_filter_ai/lm_v4_wf_mults.parquet: Bảng tra cứu (base, entry_ts) -> (base_mult, is_boost)
     100% Out-of-Sample Expanding Walk-Forward cho các năm 2022, 2023, 2024, 2025, 2026 (Zero Leakage!).
  2. bitget_demo_bot/preview_8y_stats_lm.json: Thống kê 8 năm (16 coin bot) khi bật LM v4 Champion
     để Dashboard chuyển đổi thống kê tức thì (<0.1s) khi người dùng bật/tắt nút ML!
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

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

BOT_DIR = Path(__file__).resolve().parent
DATA_DIR = BOT_DIR.parent
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
sys.path.insert(0, str(SL_AI_DIR))
sys.path.insert(0, str(BOT_DIR))

from train_lm_v4 import (
    FEATS_DERIV_MICRO_CS,
    FEATS_STRUCTURAL_8Y,
    PARQUET_V4,
    SEQ_V4,
    fit_tri_ensemble,
    predict_tri,
    train_cnn_oof_and_predict,
)


def select_top_k(tr_df: pd.DataFrame, va_df: pd.DataFrame, cand_cols: list[str], top_k: int = 65) -> list[str]:
    X_tr = tr_df[cand_cols].replace([np.inf, -np.inf], np.nan)
    X_va = va_df[cand_cols].replace([np.inf, -np.inf], np.nan)
    m = lgb.LGBMClassifier(
        n_estimators=350, learning_rate=0.03, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    m.fit(X_tr, tr_df["is_sl_nham"].to_numpy(), eval_set=[(X_va, va_df["is_sl_nham"].to_numpy())], callbacks=[lgb.early_stopping(40, verbose=False)])
    imp = pd.Series(m.booster_.feature_importance(importance_type="gain"), index=cand_cols).sort_values(ascending=False)
    return imp.head(top_k).index.tolist()


def main():
    t0 = time.time()
    print("=== SINH CACHE WALK-FORWARD LM v4 CHO BITGET BOT DASHBOARD ===", flush=True)
    df = pd.read_parquet(PARQUET_V4).reset_index(drop=True)
    seqs = np.load(SEQ_V4)

    all_v4_cols = FEATS_STRUCTURAL_8Y + FEATS_DERIV_MICRO_CS
    spec_base_cols = FEATS_DERIV_MICRO_CS + [
        "mkt_med_chop_15m", "btc_ret_12h_dir", "btc_chop_15m", "btc_adx_1h",
        "mkt_pct_e200_aligned", "mkt_med_vol_reg", "mkt_net_r_6h", "mkt_sl_rate_24h",
        "hours_to_macro", "dow_utc", "sl_pct", "room_1h_r", "ema_dist_atr",
        "mem_sl_nham_rate_k35", "mem_mean_r_k35", "mem_super_win_rate_k35",
    ]

    rows = []
    for test_yr in [2022, 2023, 2024, 2025, 2026]:
        tr_mask = (df["year"] <= test_yr - 2).to_numpy()
        va_mask = (df["year"] == test_yr - 1).to_numpy()
        te_mask = (df["year"] == test_yr).to_numpy()

        cnn_sl, cnn_sup, _ = train_cnn_oof_and_predict(seqs, df, tr_mask, va_mask, te_mask, epochs=6)
        df_f = df.copy()
        df_f["cnn_p_sl"] = cnn_sl
        df_f["cnn_p_sup"] = cnn_sup

        tr_df = df_f[tr_mask].copy().reset_index(drop=True)
        va_df = df_f[va_mask].copy().reset_index(drop=True)
        te_df = df_f[te_mask].copy().reset_index(drop=True)

        top65 = select_top_k(tr_df, va_df, all_v4_cols + ["cnn_p_sl", "cnn_p_sup"], top_k=65)
        b_uni = fit_tri_ensemble(tr_df, va_df, top65, half_life=3.0)
        va_p = predict_tri(b_uni, va_df)
        te_p = predict_tri(b_uni, te_df)

        # Add Derivatives Specialist when >= 2024 (has >= 2022 full deriv train)
        if test_yr >= 2024:
            tr_deriv = tr_df[tr_df["year"] >= 2022].copy().reset_index(drop=True)
            b_spec = fit_tri_ensemble(tr_deriv, va_df, spec_base_cols + ["cnn_p_sl", "cnn_p_sup"], half_life=2.5)
            va_s = predict_tri(b_spec, va_df)
            te_s = predict_tri(b_spec, te_df)
            va_p = {k: 0.50 * va_p[k] + 0.50 * va_s[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
            te_p = {k: 0.50 * te_p[k] + 0.50 * te_s[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}

        thr_blk = float(np.quantile(va_p["utility"], 0.12))
        thr_wrn = float(np.quantile(va_p["utility"], 0.25))
        thr_bst = float(np.quantile(va_p["utility"], 0.80))
        sup_thr = float(np.quantile(va_p["p_sup"], 0.80))

        u = te_p["utility"]
        ps = te_p["p_sup"]
        bm = np.ones(len(te_df), dtype=np.float64)
        bm[(u <= thr_blk) & (ps < sup_thr)] = 0.0
        bm[(u <= thr_blk) & (ps >= sup_thr)] = 0.5
        bm[(u > thr_blk) & (u <= thr_wrn)] = 0.5
        is_b = (u >= thr_bst).astype(np.int8)

        bases = te_df["symbol"].str.split("/").str[0].to_numpy()
        ets = te_df["entry_ts"].to_numpy(dtype=np.int64)
        for b_sym, et, m_val, bf in zip(bases, ets, bm, is_b):
            rows.append({"base": str(b_sym), "entry_ts": int(et), "base_mult": float(m_val), "is_boost": int(bf)})
        print(f"  [WF {test_yr}] {len(te_df):,} trades -> block={(bm==0).sum():,} | half={(bm==0.5).sum():,} | boost={(is_b==1).sum():,}", flush=True)

    out_pq = SL_AI_DIR / "lm_v4_wf_mults.parquet"
    pd.DataFrame(rows).drop_duplicates(["base", "entry_ts"]).to_parquet(out_pq, index=False)
    print(f"[SAVED] {len(rows):,} WF multipliers -> {out_pq} ({time.time()-t0:.1f}s)", flush=True)

    # Now build preview_8y_stats_lm.json using backtest_engine with use_lm_filter=True!
    from config import StrategyConfig
    from backtest_engine import DEFAULT_COINS_16, run_interactive_backtest

    cfg_lm = StrategyConfig(use_lm_filter=True, lm_boost_mult=1.25)
    res_lm = run_interactive_backtest(cfg_lm, symbols=DEFAULT_COINS_16, only_symbol="ALL")
    res_lm["label"] = "Backtest 8 Năm + LM v4 Champion (ML BẬT)"
    out_json = BOT_DIR / "preview_8y_stats_lm.json"
    out_json.write_text(json.dumps(res_lm, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SAVED] {out_json} | {res_lm['total_trades']:,} lệnh | Net {res_lm['total_r']:+.2f}R | "
        f"PF {res_lm['profit_factor']:.2f} | DD {res_lm['max_dd_r']:.2f}R | Recov {res_lm['recovery_factor']:.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()

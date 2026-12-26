"""
LM v4 — Full 5-Lever Upgrade & Zero-Leakage Backtest:
  Lever #1: Two-Stage Stacking (8-Year Structural Prior + Derivatives/Microflow Specialist)
  Lever #2: Cross-Sectional Percentile Ranking across 80 coins at exact 15m bar
  Lever #3: Microflow Futures CVD + Spot CVD + Spot-Perp Basis/Premium
  Lever #4: PyTorch 1D-CNN ResNet Sequence Model on 32-bar x 8-channel normalized tensor
  Lever #5: AI Post-Entry Early-Cut SL Monitor (Bellman Optimal Stopping at +2, +4, +8 bars)

Strict Zero-Leakage:
  - All thresholds, sizing quantiles & early-cut margins calibrated ONLY on Val 2023 (or Y-1 in Walk-Forward).
  - OOS Test 2024-2026 (17,038 trades; 16 Bot coins = 4,741 trades) is 100% blind.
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
import torch
import torch.nn as nn
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
from torch.utils.data import DataLoader, TensorDataset
import xgboost as xgb

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
OUT_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V4 = OUT_DIR / "trades_80coins_v4.parquet"
SEQ_V4 = OUT_DIR / "seq_32bars_v4.npy"

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "LINK/USDT", "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

FEATS_STRUCTURAL_8Y = [
    # 40 original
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
    # Micro-structure + BTC + Breadth
    "ema_dist_atr", "bb_width_20", "bb_squeeze_ratio",
    "wick_reject_6b", "fake_bo_24h", "vol_trend_6b", "consec_same_bars",
    "btc_aligned_st", "btc_aligned_1h", "btc_aligned_4h",
    "btc_ret_1h_dir", "btc_ret_4h_dir", "btc_ret_12h_dir",
    "btc_chop_15m", "btc_adx_1h", "btc_pos_24h_dir", "btc_vol_ratio",
    "rel_str_btc_4h", "rel_str_btc_12h",
    "mkt_pct_st_aligned", "mkt_pct_e200_aligned",
    "mkt_med_ret_1h_dir", "mkt_med_ret_4h_dir", "mkt_med_chop_15m", "mkt_med_vol_reg",
    # Macro + Online/8Y Memory
    "hours_to_macro", "is_macro_win_2h",
    "coin_sl_streak", "coin_sl_cnt_24h", "coin_sl_cnt_72h", "coin_last_r", "coin_hrs_last_sl",
    "mkt_sl_rate_6h", "mkt_sl_rate_24h", "mkt_net_r_6h",
    "simul_signals_same_dir", "simul_signals_all",
    "mem_sl_nham_rate_k35", "mem_full_sl_rate_k35", "mem_mean_r_k35",
    "mem_super_win_rate_k35", "mem_med_maxr_k35", "mem_avg_sim_k35",
]

FEATS_DERIV_MICRO_CS = [
    # Derivatives
    "has_deriv", "funding_bps_dir", "funding_z30d_dir",
    "oi_chg_1h", "oi_chg_4h", "oi_chg_24h",
    "ls_global_dir", "ls_top_dir", "smart_money_div_dir",
    "taker_ratio_dir", "taker_ratio_4h_dir",
    # Microflow CVD + Spot-Perp Basis
    "has_micro", "fut_delta_entry_dir", "fut_cvd_1h_dir", "fut_cvd_4h_dir", "fut_cvd_12h_dir",
    "spot_delta_entry_dir", "spot_cvd_4h_dir", "cvd_spot_fut_div_dir",
    "basis_bps_dir", "basis_z7d_dir", "basis_chg_1h_dir", "spot_vol_share", "fut_trades_ratio",
    # Cross-Sectional Ranks (80 coins at exact bar)
    "rk_cs_oi_1h", "rk_cs_oi_4h", "rk_cs_funding", "rk_cs_ls_glob",
    "rk_cs_smart_div", "rk_cs_taker", "rk_cs_basis", "rk_cs_fcvd_4h",
]


def calc_kpis_from_r(r_arr: np.ndarray, sl_nham_arr: np.ndarray | None = None, size_mult: np.ndarray | None = None) -> dict:
    r = np.asarray(r_arr, dtype=np.float64)
    if size_mult is not None:
        m = np.asarray(size_mult, dtype=np.float64)
        active = m > 0
        r = r[active] * m[active]
        sl_a = sl_nham_arr[active] if sl_nham_arr is not None else None
    else:
        sl_a = sl_nham_arr
    n = len(r)
    if n == 0:
        return {"n": 0, "net_r": 0.0, "pf": 0.0, "wr": 0.0, "dd": 0.0, "recov": 0.0, "sl_nham_pct": 0.0}
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    pf = (gp / gl) if gl > 1e-9 else 99.0
    wr = float((r > 0).mean() * 100.0)
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float(np.max(peak - cum))
    recov = (net_r / dd) if dd > 1e-9 else 0.0
    sl_p = float(np.mean(sl_a) * 100.0) if sl_a is not None else 0.0
    return {
        "n": int(n), "net_r": round(net_r, 1), "pf": round(pf, 3),
        "wr": round(wr, 1), "dd": round(dd, 1), "recov": round(recov, 2),
        "sl_nham_pct": round(sl_p, 1),
    }


def make_time_weights(years: np.ndarray, half_life: float = 3.5) -> np.ndarray:
    max_y = float(np.max(years))
    return np.exp(-np.log(2.0) * np.maximum(max_y - years.astype(np.float64), 0.0) / half_life)


# =============================================================================
# LEVER #4: 1D-CNN ResNet Sequence Model (PyTorch CPU, fast & regularized)
# =============================================================================
class TradingCNN1D(nn.Module):
    def __init__(self, in_ch: int = 8):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_ch, 32, kernel_size=3, padding=1),
            nn.BatchNorm1d(32),
            nn.GELU(),
        )
        self.block1 = nn.Sequential(
            nn.Conv1d(32, 48, kernel_size=3, padding=1),
            nn.BatchNorm1d(48),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Conv1d(48, 48, kernel_size=5, padding=2),
            nn.BatchNorm1d(48),
            nn.GELU(),
        )
        self.skip1 = nn.Conv1d(32, 48, kernel_size=1)
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 4, 64),
            nn.GELU(),
            nn.Dropout(0.30),
            nn.Linear(64, 2),  # logits: [is_sl_nham, is_super_win]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stem(x)
        h = self.block1(h) + self.skip1(h)
        h = self.pool(h)
        return self.head(h)


def train_cnn_oof_and_predict(
    seqs: np.ndarray,
    df: pd.DataFrame,
    tr_mask: np.ndarray,
    va_mask: np.ndarray,
    te_mask: np.ndarray,
    epochs: int = 10,
    batch_size: int = 256,
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Strict Zero-Leakage 1D-CNN: 4-fold OOF on train, full train -> val & test."""
    t0 = time.time()
    torch.manual_seed(42)
    np.random.seed(42)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    y_all = np.stack([df["is_sl_nham"].to_numpy(dtype=np.float32), df["is_super_win"].to_numpy(dtype=np.float32)], axis=1)
    n = len(df)
    p_sl_out = np.full(n, 0.41, dtype=np.float32)
    p_sup_out = np.full(n, 0.06, dtype=np.float32)

    def fit_one(idx_tr: np.ndarray, idx_eval: np.ndarray) -> tuple[np.ndarray, TradingCNN1D]:
        model = TradingCNN1D(in_ch=seqs.shape[1])
        opt = torch.optim.AdamW(model.parameters(), lr=1.5e-3, weight_decay=2e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.BCEWithLogitsLoss()
        ds = TensorDataset(torch.from_numpy(seqs[idx_tr]), torch.from_numpy(y_all[idx_tr]))
        dl = DataLoader(ds, batch_size=batch_size, shuffle=True)
        model.train()
        for _ in range(epochs):
            for xb, yb in dl:
                opt.zero_grad()
                loss = loss_fn(model(xb), yb)
                loss.backward()
                opt.step()
            sched.step()
        model.eval()
        preds = []
        with torch.no_grad():
            for s in range(0, len(idx_eval), 1024):
                xb = torch.from_numpy(seqs[idx_eval[s:s + 1024]])
                preds.append(torch.sigmoid(model(xb)).numpy())
        return np.vstack(preds), model

    tr_idx = np.where(tr_mask)[0]
    va_idx = np.where(va_mask)[0]
    te_idx = np.where(te_mask)[0]

    # 3-fold OOF inside tr_idx so Stage 2 stacking has zero overfit on train!
    kf = KFold(n_splits=3, shuffle=False)  # chronological blocks
    for f_tr, f_va in kf.split(tr_idx):
        pr, _ = fit_one(tr_idx[f_tr], tr_idx[f_va])
        p_sl_out[tr_idx[f_va]] = pr[:, 0]
        p_sup_out[tr_idx[f_va]] = pr[:, 1]

    # Fit on full tr_idx -> predict va_idx & te_idx
    eval_both = np.concatenate([va_idx, te_idx])
    pr_both, final_cnn = fit_one(tr_idx, eval_both)
    p_sl_out[eval_both] = pr_both[:, 0]
    p_sup_out[eval_both] = pr_both[:, 1]

    auc_va = roc_auc_score(df["is_sl_nham"].to_numpy()[va_idx], p_sl_out[va_idx])
    auc_te = roc_auc_score(df["is_sl_nham"].to_numpy()[te_idx], p_sl_out[te_idx])
    auc_sup_te = roc_auc_score(df["is_super_win"].to_numpy()[te_idx], p_sup_out[te_idx])
    print(f"  [1D-CNN 32-BAR] Val23 AUC_SL={auc_va:.4f} | OOS24-26 AUC_SL={auc_te:.4f} AUC_SUP={auc_sup_te:.4f} ({time.time()-t0:.1f}s)", flush=True)
    return p_sl_out, p_sup_out, {"state_dict": final_cnn.state_dict(), "in_ch": seqs.shape[1]}


# =============================================================================
# ENSEMBLE HELPER (LGBM + XGB + CatBoost)
# =============================================================================
def fit_tri_ensemble(tr_df: pd.DataFrame, va_df: pd.DataFrame, cols: list[str], half_life: float = 3.5) -> dict:
    X_tr = tr_df[cols].replace([np.inf, -np.inf], np.nan)
    X_va = va_df[cols].replace([np.inf, -np.inf], np.nan)
    w_tr = make_time_weights(tr_df["year"].to_numpy(), half_life=half_life)

    y_sl_tr, y_sl_va = tr_df["is_sl_nham"].to_numpy(), va_df["is_sl_nham"].to_numpy()
    y_r_tr = np.clip(tr_df["net_r"].to_numpy(), -1.5, 6.0)
    y_r_va = np.clip(va_df["net_r"].to_numpy(), -1.5, 6.0)
    y_sup_tr, y_sup_va = tr_df["is_super_win"].to_numpy(), va_df["is_super_win"].to_numpy()

    lgb_cls = lgb.LGBMClassifier(
        n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    xgb_cls = xgb.XGBClassifier(
        n_estimators=700, learning_rate=0.02, max_depth=4,
        min_child_weight=60, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1,
        eval_metric="logloss", early_stopping_rounds=60,
    )
    xgb_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=[(X_va, y_sl_va)], verbose=False)

    cat_cls = CatBoostClassifier(
        iterations=800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
        random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
    )
    cat_cls.fit(X_tr, y_sl_tr, sample_weight=w_tr, eval_set=(X_va, y_sl_va), use_best_model=True)

    lgb_reg = lgb.LGBMRegressor(
        objective="huber", alpha=1.2,
        n_estimators=700, learning_rate=0.02, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_reg.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=[(X_va, y_r_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    xgb_reg = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=700, learning_rate=0.02, max_depth=4,
        min_child_weight=60, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1,
        early_stopping_rounds=60,
    )
    xgb_reg.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=[(X_va, y_r_va)], verbose=False)

    cat_reg = CatBoostRegressor(
        loss_function="Huber:delta=1.2",
        iterations=800, learning_rate=0.025, depth=5, l2_leaf_reg=8.0,
        random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
    )
    cat_reg.fit(X_tr, y_r_tr, sample_weight=w_tr, eval_set=(X_va, y_r_va), use_best_model=True)

    lgb_sup = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.02, num_leaves=15, max_depth=4,
        min_child_samples=90, subsample=0.8, colsample_bytree=0.7,
        reg_alpha=4.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_sup.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(60, verbose=False)])

    cat_sup = CatBoostClassifier(
        iterations=700, learning_rate=0.025, depth=4, l2_leaf_reg=10.0,
        random_seed=42, verbose=0, early_stopping_rounds=60, thread_count=-1,
    )
    cat_sup.fit(X_tr, y_sup_tr, sample_weight=w_tr, eval_set=(X_va, y_sup_va), use_best_model=True)

    return {
        "cols": cols,
        "lgb_cls": lgb_cls, "xgb_cls": xgb_cls, "cat_cls": cat_cls,
        "lgb_reg": lgb_reg, "xgb_reg": xgb_reg, "cat_reg": cat_reg,
        "lgb_sup": lgb_sup, "cat_sup": cat_sup,
    }


def predict_tri(b: dict, df_in: pd.DataFrame) -> dict[str, np.ndarray]:
    X = df_in[b["cols"]].replace([np.inf, -np.inf], np.nan)
    p_sl = 0.35 * b["lgb_cls"].predict_proba(X)[:, 1] + 0.30 * b["xgb_cls"].predict_proba(X)[:, 1] + 0.35 * b["cat_cls"].predict_proba(X)[:, 1]
    exp_r = 0.35 * b["lgb_reg"].predict(X) + 0.30 * b["xgb_reg"].predict(X) + 0.35 * b["cat_reg"].predict(X)
    p_sup = 0.50 * b["lgb_sup"].predict_proba(X)[:, 1] + 0.50 * b["cat_sup"].predict_proba(X)[:, 1]
    util = exp_r - 0.85 * p_sl + 1.25 * p_sup
    return {"p_sl": p_sl, "exp_r": exp_r, "p_sup": p_sup, "utility": util}


# =============================================================================
# LEVER #5: AI Post-Entry Early-Cut SL Monitor (+2, +4, +8 bars)
# =============================================================================
def train_and_apply_early_cut(
    tr_df: pd.DataFrame,
    va_df: pd.DataFrame,
    te_df: pd.DataFrame,
    entry_scores_tr: dict[str, np.ndarray],
    entry_scores_va: dict[str, np.ndarray],
    entry_scores_te: dict[str, np.ndarray],
) -> tuple[np.ndarray, dict]:
    """
    Bellman Optimal Stopping Monitor at +2, +4, +8 bars:
    Only considers cutting when trade is still alive AND currently losing (cur_r < -0.15R).
    Predicts expected future gain of holding: y_hold_gain = clip(net_r, -1.5, 4.0) - cur_r.
    If predicted hold gain < -margin AND P(Super_Win) < sup_cap -> Early Cut at cur_r!
    Margin calibrated strictly on Val 2023.
    """
    print("\n=== LEVER #5: AI POST-ENTRY EARLY-CUT SL MONITOR (+2, +4, +8 NẾN M15) ===", flush=True)

    def add_entry_scores(d: pd.DataFrame, sc: dict[str, np.ndarray]) -> pd.DataFrame:
        out = d.copy()
        out["_ent_psl"] = sc["p_sl"]
        out["_ent_expr"] = sc["exp_r"]
        out["_ent_psup"] = sc["p_sup"]
        return out

    tr_w = add_entry_scores(tr_df, entry_scores_tr)
    va_w = add_entry_scores(va_df, entry_scores_va)
    te_w = add_entry_scores(te_df, entry_scores_te)

    base_ctx = [
        "_ent_psl", "_ent_expr", "_ent_psup",
        "is_long", "ok_4h", "sl_pct", "chop_1h", "adx_1h",
        "btc_ret_4h_dir", "mkt_pct_st_aligned", "oi_chg_1h", "funding_z30d_dir",
    ]

    monitors = {}
    va_preds_k = {}
    te_preds_k = {}

    for k in (2, 4, 8):
        pe_cols = [
            f"pe{k}_cur_r", f"pe{k}_max_r", f"pe{k}_min_r",
            f"pe{k}_btc_ret_dir", f"pe{k}_oi_chg", f"pe{k}_delta_dir", f"pe{k}_st_aligned",
        ]
        cols_k = base_ctx + pe_cols

        m_tr = (tr_w[f"pe{k}_alive"] == 1) & (tr_w[f"pe{k}_cur_r"] < -0.15)
        m_va = (va_w[f"pe{k}_alive"] == 1) & (va_w[f"pe{k}_cur_r"] < -0.15)
        sub_tr = tr_w[m_tr]
        sub_va = va_w[m_va]

        y_tr = np.clip(sub_tr["net_r"].to_numpy(), -1.5, 4.0) - sub_tr[f"pe{k}_cur_r"].to_numpy()
        y_va = np.clip(sub_va["net_r"].to_numpy(), -1.5, 4.0) - sub_va[f"pe{k}_cur_r"].to_numpy()

        reg = lgb.LGBMRegressor(
            objective="huber", alpha=1.0,
            n_estimators=500, learning_rate=0.02, num_leaves=15, max_depth=4,
            min_child_samples=60, subsample=0.8, colsample_bytree=0.75,
            reg_alpha=3.0, reg_lambda=8.0, random_state=42 + k, n_jobs=-1, verbose=-1,
        )
        reg.fit(
            sub_tr[cols_k].replace([np.inf, -np.inf], np.nan), y_tr,
            eval_set=[(sub_va[cols_k].replace([np.inf, -np.inf], np.nan), y_va)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        monitors[f"k{k}"] = {"cols": cols_k, "model": reg}
        va_preds_k[k] = reg.predict(va_w[cols_k].replace([np.inf, -np.inf], np.nan))
        te_preds_k[k] = reg.predict(te_w[cols_k].replace([np.inf, -np.inf], np.nan))

    # Calibrate margin strictly on Val 2023 to maximize Val Net R / Recovery
    def simulate_early_cut(d: pd.DataFrame, preds_k: dict[int, np.ndarray], margin: float, max_cur_r: float = -0.25) -> tuple[np.ndarray, int, float]:
        r_out = d["net_r"].to_numpy(dtype=np.float64).copy()
        cut_cnt = 0
        saved_r = 0.0
        n = len(d)
        for i in range(n):
            for k in (2, 4, 8):
                if d.at[i, f"pe{k}_alive"] == 1.0:
                    cur_r = float(d.at[i, f"pe{k}_cur_r"])
                    if cur_r <= max_cur_r and preds_k[k][i] < -margin:
                        saved_r += (cur_r - r_out[i])
                        r_out[i] = cur_r
                        cut_cnt += 1
                        break
        return r_out, cut_cnt, saved_r

    best_margin = 0.15
    best_val_gain = -1e9
    for mg in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        _, cnt_v, sav_v = simulate_early_cut(va_w.reset_index(drop=True), va_preds_k, mg)
        if sav_v > best_val_gain:
            best_val_gain = sav_v
            best_margin = mg

    te_r_ec, cut_cnt_te, saved_r_te = simulate_early_cut(te_w.reset_index(drop=True), te_preds_k, best_margin)
    print(f"  Calibrated margin on Val23: -{best_margin:.2f}R (Val saved: {best_val_gain:+.1f}R)", flush=True)
    print(f"  OOS 2024-2026 Early-Cut: cắt sớm {cut_cnt_te:,}/{len(te_df):,} lệnh ({cut_cnt_te/len(te_df)*100:.1f}%) -> tiết kiệm ròng {saved_r_te:+.1f}R!", flush=True)
    return te_r_ec, {"monitors": monitors, "best_margin": best_margin, "oos_cuts": cut_cnt_te, "oos_saved_r": round(saved_r_te, 1)}


def main():
    t0 = time.time()
    print("=== HUẤN LUYỆN & BACKTEST LM v4 (5 ĐÒN BẨY TOÀN DIỆN, ZERO-LEAKAGE) ===", flush=True)
    df = pd.read_parquet(PARQUET_V4).reset_index(drop=True)
    seqs = np.load(SEQ_V4)

    tr_mask = (df["year"] <= 2022).to_numpy()
    va_mask = (df["year"] == 2023).to_numpy()
    te_mask = (df["year"] >= 2024).to_numpy()

    # 1. Lever #4: PyTorch 1D-CNN Sequence Model (OOF Zero-Leakage)
    cnn_psl, cnn_psup, cnn_meta = train_cnn_oof_and_predict(seqs, df, tr_mask, va_mask, te_mask, epochs=10)
    df["cnn_p_sl"] = cnn_psl
    df["cnn_p_sup"] = cnn_psup

    tr_df = df[tr_mask].copy().reset_index(drop=True)
    va_df = df[va_mask].copy().reset_index(drop=True)
    te_df = df[te_mask].copy().reset_index(drop=True)
    t16_mask = te_df["symbol"].isin(BOT_16).to_numpy()

    # 2. Lever #1 Stage 1: 8-Year Structural Prior (3-fold chronological OOF on <=2022)
    print("\n=== LEVER #1 (STAGE 1): 8-YEAR STRUCTURAL PRIOR (2018-2026) ===", flush=True)
    prior_tr_sl = np.zeros(len(tr_df), dtype=np.float64)
    prior_tr_r = np.zeros(len(tr_df), dtype=np.float64)
    prior_tr_sup = np.zeros(len(tr_df), dtype=np.float64)

    kf = KFold(n_splits=3, shuffle=False)
    for f_tr, f_va in kf.split(tr_df):
        b_f = fit_tri_ensemble(tr_df.iloc[f_tr], tr_df.iloc[f_va], FEATS_STRUCTURAL_8Y, half_life=4.5)
        pf = predict_tri(b_f, tr_df.iloc[f_va])
        prior_tr_sl[f_va] = pf["p_sl"]
        prior_tr_r[f_va] = pf["exp_r"]
        prior_tr_sup[f_va] = pf["p_sup"]

    stage1_bundle = fit_tri_ensemble(tr_df, va_df, FEATS_STRUCTURAL_8Y, half_life=4.5)
    p1_va = predict_tri(stage1_bundle, va_df)
    p1_te = predict_tri(stage1_bundle, te_df)
    print(f"  [STAGE 1 PRIOR] OOS AUC_SL={roc_auc_score(te_df['is_sl_nham'], p1_te['p_sl']):.4f} | AUC_SUP={roc_auc_score(te_df['is_super_win'], p1_te['p_sup']):.4f}", flush=True)

    tr_df["prior_p_sl"], tr_df["prior_exp_r"], tr_df["prior_p_sup"] = prior_tr_sl, prior_tr_r, prior_tr_sup
    va_df["prior_p_sl"], va_df["prior_exp_r"], va_df["prior_p_sup"] = p1_va["p_sl"], p1_va["exp_r"], p1_va["p_sup"]
    te_df["prior_p_sl"], te_df["prior_exp_r"], te_df["prior_p_sup"] = p1_te["p_sl"], p1_te["exp_r"], p1_te["p_sup"]

    # 3. Compare Two-Stage Specialist (only >=2022 deriv era) vs Unified V4 Stacking (8Y + Deriv + CVD + CS-Rank + CNN)
    print("\n=== LEVER #1 + #2 + #3 + #4: SO SÁNH KIẾN TRÚC LM v4 TRÊN OOS 2024-2026 ===", flush=True)
    stage2_cols = ["prior_p_sl", "prior_exp_r", "prior_p_sup", "cnn_p_sl", "cnn_p_sup"] + FEATS_DERIV_MICRO_CS + [
        "mkt_med_chop_15m", "btc_ret_12h_dir", "btc_chop_15m", "mkt_pct_e200_aligned",
        "mkt_net_r_6h", "mkt_sl_rate_24h", "hours_to_macro", "dow_utc", "sl_pct", "room_1h_r", "ema_dist_atr",
    ]
    unified_v4_cols = FEATS_STRUCTURAL_8Y + FEATS_DERIV_MICRO_CS + ["cnn_p_sl", "cnn_p_sup"]

    # Model 4A: Pure Derivatives-Era Specialist (trained on 2022 where deriv=100%, val=2023)
    tr_deriv = tr_df[tr_df["year"] >= 2022].copy().reset_index(drop=True)
    b_spec = fit_tri_ensemble(tr_deriv, va_df, stage2_cols, half_life=2.5)
    va_spec = predict_tri(b_spec, va_df)
    te_spec = predict_tri(b_spec, te_df)

    # Model 4B: Unified V4 Full (8Y + Deriv + CVD/Basis + CS-Rank + 1D-CNN, fast time-decay half_life=2.5y)
    b_uni = fit_tri_ensemble(tr_df, va_df, unified_v4_cols, half_life=2.5)
    va_uni = predict_tri(b_uni, va_df)
    te_uni = predict_tri(b_uni, te_df)

    # Model 4C: Meta-Blend (50% Two-Stage Specialist + 50% Unified V4 Full)
    va_blend = {k: 0.50 * va_spec[k] + 0.50 * va_uni[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
    te_blend = {k: 0.50 * te_spec[k] + 0.50 * te_uni[k] for k in ["p_sl", "exp_r", "p_sup", "utility"]}
    tr_blend = {
        k: 0.50 * predict_tri(b_spec, tr_df)[k] + 0.50 * predict_tri(b_uni, tr_df)[k]
        for k in ["p_sl", "exp_r", "p_sup", "utility"]
    }

    for label, vp, tp in [
        ("V4_A (Two-Stage Specialist)", va_spec, te_spec),
        ("V4_B (Unified 117f + CNN)", va_uni, te_uni),
        ("V4_C (Meta-Blend A+B)", va_blend, te_blend),
    ]:
        auc_v = roc_auc_score(va_df["is_sl_nham"], vp["p_sl"])
        auc_sl = roc_auc_score(te_df["is_sl_nham"], tp["p_sl"])
        auc_sup = roc_auc_score(te_df["is_super_win"], tp["p_sup"])
        t10 = float(np.quantile(vp["utility"], 0.10))
        blk = calc_kpis_from_r(te_df["net_r"].to_numpy()[tp["utility"] <= t10], te_df["is_sl_nham"].to_numpy()[tp["utility"] <= t10])
        kpt = calc_kpis_from_r(te_df["net_r"].to_numpy()[tp["utility"] > t10], te_df["is_sl_nham"].to_numpy()[tp["utility"] > t10])
        print(
            f"  {label:28s} | Val23={auc_v:.4f} OOS_SL={auc_sl:.4f} OOS_SUP={auc_sup:.4f} | "
            f"Chặn10%: PF {blk['pf']:.3f} ({blk['net_r']:+6.1f}R) -> Giữ: Net {kpt['net_r']:+8.1f}R PF {kpt['pf']:.3f} DD {kpt['dd']:5.1f}R Recov {kpt['recov']:.2f}",
            flush=True,
        )

    # Select best among 4A/4B/4C strictly by Val 2023 AUC
    cands = [
        ("V4_A_Specialist", va_spec, te_spec),
        ("V4_B_Unified", va_uni, te_uni),
        ("V4_C_MetaBlend", va_blend, te_blend),
    ]
    champ_name, va_ch, te_ch = max(cands, key=lambda x: roc_auc_score(va_df["is_sl_nham"], x[1]["p_sl"]))
    print(f"  >>> CHAMPION ENTRY V4 (by Val 2023): {champ_name} (OOS AUC_SL={roc_auc_score(te_df['is_sl_nham'], te_ch['p_sl']):.4f})", flush=True)

    # 4. Calibrate Continuous Sizing on Val 2023
    thr_blk = float(np.quantile(va_ch["utility"], 0.10))
    thr_wrn = float(np.quantile(va_ch["utility"], 0.22))
    thr_bst = float(np.quantile(va_ch["utility"], 0.82))
    sup_thr = float(np.quantile(va_ch["p_sup"], 0.80))

    m_v4 = np.ones(len(te_df), dtype=np.float64)
    m_v4[(te_ch["utility"] <= thr_blk) & (te_ch["p_sup"] < sup_thr)] = 0.0
    m_v4[(te_ch["utility"] <= thr_blk) & (te_ch["p_sup"] >= sup_thr)] = 0.5
    m_v4[(te_ch["utility"] > thr_blk) & (te_ch["utility"] <= thr_wrn)] = 0.5
    m_v4[te_ch["utility"] >= thr_bst] = 1.25

    # 5. Lever #5: AI Post-Entry Early-Cut SL Monitor
    te_r_ec, ec_meta = train_and_apply_early_cut(tr_df, va_df, te_df, tr_blend, va_ch, te_ch)

    # 6. Final Head-to-Head Comparison (OOS 2024-2026)
    r_raw = te_df["net_r"].to_numpy()
    sln_raw = te_df["is_sl_nham"].to_numpy()

    k80_base = calc_kpis_from_r(r_raw, sln_raw)
    k80_v4_ent = calc_kpis_from_r(r_raw, sln_raw, m_v4)
    k80_v4_ec_only = calc_kpis_from_r(te_r_ec, sln_raw)
    k80_v4_full = calc_kpis_from_r(te_r_ec, sln_raw, m_v4)

    k16_base = calc_kpis_from_r(r_raw[t16_mask], sln_raw[t16_mask])
    k16_v4_ent = calc_kpis_from_r(r_raw[t16_mask], sln_raw[t16_mask], m_v4[t16_mask])
    k16_v4_full = calc_kpis_from_r(te_r_ec[t16_mask], sln_raw[t16_mask], m_v4[t16_mask])

    print("\n=================================================================================")
    print("  TỔNG KẾT BACKTEST OOS MÙ (2024–2026) — BASE vs LM v4 (ENTRY + EARLY-CUT SL)")
    print("=================================================================================")
    print(f"  [80 COIN] BASE K6-E5          : Net {k80_base['net_r']:+8.1f}R | PF {k80_base['pf']:.3f} | WR {k80_base['wr']:.1f}% | DD {k80_base['dd']:5.1f}R | Recov {k80_base['recov']:.2f}")
    print(f"  [80 COIN] LM v4 (Entry Only)  : Net {k80_v4_ent['net_r']:+8.1f}R | PF {k80_v4_ent['pf']:.3f} | WR {k80_v4_ent['wr']:.1f}% | DD {k80_v4_ent['dd']:5.1f}R | Recov {k80_v4_ent['recov']:.2f}")
    print(f"  [80 COIN] LM v4 (EarlyCutOnly): Net {k80_v4_ec_only['net_r']:+8.1f}R | PF {k80_v4_ec_only['pf']:.3f} | WR {k80_v4_ec_only['wr']:.1f}% | DD {k80_v4_ec_only['dd']:5.1f}R | Recov {k80_v4_ec_only['recov']:.2f}")
    print(f"  [80 COIN] ★ LM v4 FULL (ALL 5): Net {k80_v4_full['net_r']:+8.1f}R | PF {k80_v4_full['pf']:.3f} | WR {k80_v4_full['wr']:.1f}% | DD {k80_v4_full['dd']:5.1f}R | Recov {k80_v4_full['recov']:.2f}")
    print("  -------------------------------------------------------------------------------")
    print(f"  [16 BOT ] BASE K6-E5          : Net {k16_base['net_r']:+8.1f}R | PF {k16_base['pf']:.3f} | WR {k16_base['wr']:.1f}% | DD {k16_base['dd']:5.1f}R | Recov {k16_base['recov']:.2f}")
    print(f"  [16 BOT ] LM v4 (Entry Only)  : Net {k16_v4_ent['net_r']:+8.1f}R | PF {k16_v4_ent['pf']:.3f} | WR {k16_v4_ent['wr']:.1f}% | DD {k16_v4_ent['dd']:5.1f}R | Recov {k16_v4_ent['recov']:.2f}")
    print(f"  [16 BOT ] ★ LM v4 FULL (ALL 5): Net {k16_v4_full['net_r']:+8.1f}R | PF {k16_v4_full['pf']:.3f} | WR {k16_v4_full['wr']:.1f}% | DD {k16_v4_full['dd']:5.1f}R | Recov {k16_v4_full['recov']:.2f}")

    # Yearly breakdown on OOS 2024, 2025, 2026
    print("\n=== HIỆU SUẤT TỪNG NĂM OOS (2024, 2025, 2026) — LM v4 FULL ===")
    yr_rows = []
    for yr in [2024, 2025, 2026]:
        ym = (te_df["year"] == yr).to_numpy()
        kb = calc_kpis_from_r(r_raw[ym], sln_raw[ym])
        ke = calc_kpis_from_r(r_raw[ym], sln_raw[ym], m_v4[ym])
        kf_y = calc_kpis_from_r(te_r_ec[ym], sln_raw[ym], m_v4[ym])
        auc_y = roc_auc_score(sln_raw[ym], te_ch["p_sl"][ym])
        yr_rows.append({"year": yr, "auc_sl": round(auc_y, 4), "base": kb, "v4_entry": ke, "v4_full": kf_y})
        print(
            f"  Năm {yr} | AUC_SL={auc_y:.4f} | BASE: Net {kb['net_r']:+7.1f}R PF {kb['pf']:.3f} DD {kb['dd']:5.1f}R -> "
            f"V4_Entry: Net {ke['net_r']:+7.1f}R PF {ke['pf']:.3f} DD {ke['dd']:5.1f}R -> "
            f"V4_Full: Net {kf_y['net_r']:+7.1f}R PF {kf_y['pf']:.3f} DD {kf_y['dd']:5.1f}R Recov {kf_y['recov']:.2f}",
            flush=True,
        )

    # Top 15 features in Specialist + Unified
    print("\n=== TOP 15 ĐẶC TRƯNG QUAN TRỌNG NHẤT CỦA LM v4 (SPECIALIST GAIN) ===", flush=True)
    imp_s = pd.Series(b_spec["lgb_reg"].booster_.feature_importance(importance_type="gain"), index=stage2_cols).sort_values(ascending=False)
    for f_name, val in imp_s.head(15).items():
        print(f"  {f_name:26s} | Gain: {val:9.1f}", flush=True)

    # Save LM v4 production bundle
    v4_bundle = {
        "version": "LM_v4",
        "champion": champ_name,
        "stage1_bundle": stage1_bundle,
        "stage2_specialist": b_spec,
        "unified_v4": b_uni,
        "cnn_meta": cnn_meta,
        "early_cut": ec_meta,
        "thr_block_util": thr_blk,
        "thr_warn_util": thr_wrn,
        "thr_boost_util": thr_bst,
        "sup_guard_thr": sup_thr,
    }
    with open(OUT_DIR / "sl_nham_gatekeeper_v4.pkl", "wb") as f:
        pickle.dump(v4_bundle, f)

    rep = {
        "elapsed_sec": round(time.time() - t0, 1),
        "champion": champ_name,
        "oos_auc_sl": round(float(roc_auc_score(te_df["is_sl_nham"], te_ch["p_sl"])), 4),
        "oos_auc_sup": round(float(roc_auc_score(te_df["is_super_win"], te_ch["p_sup"])), 4),
        "all80": {"base": k80_base, "v4_entry": k80_v4_ent, "v4_earlycut_only": k80_v4_ec_only, "v4_full": k80_v4_full},
        "bot16": {"base": k16_base, "v4_entry": k16_v4_ent, "v4_full": k16_v4_full},
        "yearly_oos": yr_rows,
        "early_cut_summary": {"margin": ec_meta["best_margin"], "oos_cuts": ec_meta["oos_cuts"], "oos_saved_r": ec_meta["oos_saved_r"]},
        "top_specialist_features": {k: round(float(v), 1) for k, v in imp_s.head(20).items()},
    }
    (OUT_DIR / "v4_backtest_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE LM v4] Saved sl_nham_gatekeeper_v4.pkl & v4_backtest_report.json ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

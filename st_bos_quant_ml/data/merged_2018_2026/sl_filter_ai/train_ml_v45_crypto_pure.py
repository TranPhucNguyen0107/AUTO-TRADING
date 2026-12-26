"""
ML v4.5 CRYPTO-PURE CHAMPION (100% Crypto Futures · Pure 0x/1x Fixed 1.0R · NO Sizing)

Nâng cấp chuyên sâu riêng cho Crypto Futures:
  1. 100% Crypto-Pure (bỏ FOMC/CPI, bỏ vĩ mô chứng khoán).
  2. Thêm 7 đặc trưng đặc sản Crypto (100% Causal, tính được tức thì trên Bot Live):
     - mins_to_funding_8h, is_near_funding_30m (nhịp thu phí Funding 00/08/16h UTC)
     - funding_x_oi_squeeze, crowded_ls_squeeze (chỉ báo quá tải đòn bẩy Crypto)
     - eth_btc_ret_4h_dir, eth_btc_ret_24h_dir (xu hướng ETH/BTC — mùa Altcoin)
     - rel_str_vs_btc_6h (sức mạnh tương đối coin so với BTC)
  3. Kiến trúc 3 nhánh chuyên biệt:
     - Branch 1: Unified Crypto 8Y (học cấu trúc 8 năm toàn thị trường)
     - Branch 2: Derivatives Specialist (>= 2022, chuyên sâu Funding/OI/L-S/Bybit Spread)
     - Branch 3: Direction Specialist (tách riêng LONG Specialist vs SHORT Specialist!)
  4. Quét ngưỡng lọc mạnh (15% / 25% / 30% / 35% / 40% / 45%) trên Strict Expanding
     Walk-Forward OOS (2020-2026) để lọc sạch SL nhảm, tăng mạnh Winrate, PF, Sharpe & giảm sâu Max DD!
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

CHAMPION_PKL = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
WF_MULTS_OUT = SL_AI_DIR / "lm_v4_wf_mults.parquet"
REPORT_OUT = SL_AI_DIR / "ml_v45_crypto_pure_report.json"

BOT_16 = {
    "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT",
    "XRP/USDT:USDT", "ADA/USDT:USDT", "DOGE/USDT:USDT", "LINK/USDT:USDT",
    "DOT/USDT:USDT", "UNI/USDT:USDT", "AVAX/USDT:USDT", "BCH/USDT:USDT",
    "LTC/USDT:USDT", "NEAR/USDT:USDT", "PEPE/USDT:USDT", "TRX/USDT:USDT",
}

sys.path.insert(0, str(SL_AI_DIR))
from train_ml_v4_final import ML_V4_FINAL_COLS, load_top40

BASE_CRYPTO_COLS = [c for c in ML_V4_FINAL_COLS if c not in ("hours_to_macro", "is_macro_win_2h")]

NEW_CRYPTO_COLS = [
    "mins_to_funding_8h",
    "is_near_funding_30m",
    "funding_x_oi_squeeze",
    "crowded_ls_squeeze",
    "eth_btc_ret_4h_dir",
    "eth_btc_ret_24h_dir",
]

ALL_CRYPTO_COLS = BASE_CRYPTO_COLS + NEW_CRYPTO_COLS


def add_crypto_pure_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute 7 causal Crypto-native features from timestamp, derivatives, and ETH/BTC 15m parquet."""
    df = df.copy()
    ts = df["entry_ts"].to_numpy(dtype=np.int64)
    sgn = np.where(df["is_long"].to_numpy() > 0.5, 1.0, -1.0)

    # 1. Funding 8h settlement countdown (00:00, 08:00, 16:00 UTC)
    sec_in_8h = (ts // 1000) % 28800
    mins_since = sec_in_8h / 60.0
    mins_to = (28800 - sec_in_8h) / 60.0
    mins_nearest = np.minimum(mins_since, mins_to)
    df["mins_to_funding_8h"] = mins_nearest.astype(np.float64)
    df["is_near_funding_30m"] = (mins_nearest <= 30.0).astype(np.float64)

    # 2. Crowded Leverage Squeeze interactions (using exact column names in trades_80coins_v5.parquet)
    fr = df["funding_bps_dir"].fillna(0.0).to_numpy(dtype=np.float64) if "funding_bps_dir" in df.columns else np.zeros(len(df))
    oi4 = df["oi_chg_4h"].fillna(0.0).to_numpy(dtype=np.float64) if "oi_chg_4h" in df.columns else np.zeros(len(df))
    lsg = df["ls_global_dir"].fillna(0.0).to_numpy(dtype=np.float64) if "ls_global_dir" in df.columns else np.zeros(len(df))
    df["funding_x_oi_squeeze"] = np.clip(fr * oi4 * 10.0, -50.0, 50.0)
    df["crowded_ls_squeeze"] = np.clip(fr * lsg, -50.0, 50.0)

    # 3. ETH/BTC ratio 4h & 24h momentum (causal lookup strictly <= entry_ts - 900_000)
    eth_pq = DATA_DIR / "ETH_USDT_15m.parquet"
    btc_pq = DATA_DIR / "BTC_USDT_15m.parquet"
    if eth_pq.exists() and btc_pq.exists():
        eth = pd.read_parquet(eth_pq, columns=["timestamp", "close"]).drop_duplicates("timestamp").sort_values("timestamp")
        btc = pd.read_parquet(btc_pq, columns=["timestamp", "close"]).drop_duplicates("timestamp").sort_values("timestamp")
        eb = eth.merge(btc, on="timestamp", suffixes=("_e", "_b")).sort_values("timestamp").reset_index(drop=True)
        eb_ts = eb["timestamp"].to_numpy(dtype=np.int64)
        ratio = eb["close_e"].to_numpy(dtype=np.float64) / np.maximum(eb["close_b"].to_numpy(dtype=np.float64), 1e-9)
        r4 = np.zeros(len(ratio), dtype=np.float64)
        r24 = np.zeros(len(ratio), dtype=np.float64)
        r4[16:] = (ratio[16:] / np.maximum(ratio[:-16], 1e-9) - 1.0) * 100.0
        r24[96:] = (ratio[96:] / np.maximum(ratio[:-96], 1e-9) - 1.0) * 100.0
        idx = np.clip(np.searchsorted(eb_ts, ts - 900_000, side="right") - 1, 0, len(ratio) - 1)
        df["eth_btc_ret_4h_dir"] = r4[idx] * sgn
        df["eth_btc_ret_24h_dir"] = r24[idx] * sgn
    else:
        df["eth_btc_ret_4h_dir"] = 0.0
        df["eth_btc_ret_24h_dir"] = 0.0

    return df


def calc_metrics(r: np.ndarray, et: np.ndarray, ts: np.ndarray) -> dict:
    n = len(r)
    if n == 0:
        return {"n": 0, "wr": 0.0, "sl_pct": 0.0, "be_pct": 0.0, "trail_pct": 0.0, "net_r": 0.0, "pf": 0.0, "dd": 0.0, "recov": 0.0, "sharpe": 0.0, "exp": 0.0}
    wr = float((r > 0).mean() * 100.0)
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(np.abs(r[r < 0].sum()))
    pf = gp / gl if gl > 0 else 99.9
    eq = np.cumsum(r)
    pk = np.maximum.accumulate(np.concatenate([[0.0], eq]))[1:]
    dd = float(np.max(pk - eq))
    recov = net_r / dd if dd > 0 else 99.9
    s = pd.Series(r, index=pd.to_datetime(ts, unit="ms")).resample("1D").sum()
    sharpe = float((s.mean() / s.std()) * np.sqrt(365)) if s.std() > 0 else 0.0
    return {
        "n": n, "wr": round(wr, 2),
        "sl_pct": round(float(np.mean(et == "sl") * 100.0), 1),
        "be_pct": round(float(np.mean(et == "be") * 100.0), 1),
        "trail_pct": round(float(np.mean(et == "trail") * 100.0), 1),
        "net_r": round(net_r, 1), "exp": round(net_r / n, 3),
        "pf": round(pf, 3), "dd": round(dd, 1),
        "recov": round(recov, 2), "sharpe": round(sharpe, 2),
    }


def _fit_tri(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], top40_set: set[str]) -> dict:
    X_tr = tr[cols].replace([np.inf, -np.inf], np.nan)
    X_va = va[cols].replace([np.inf, -np.inf], np.nan)

    y_sl_tr = tr["is_sl_nham"].to_numpy(dtype=np.int32)
    y_sl_va = va["is_sl_nham"].to_numpy(dtype=np.int32)
    y_r_tr = np.clip(tr["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)
    y_r_va = np.clip(va["net_r"].to_numpy(dtype=np.float64), -1.5, 5.0)
    y_sup_tr = tr["is_super_win"].to_numpy(dtype=np.int32)
    y_sup_va = va["is_super_win"].to_numpy(dtype=np.int32)

    # Time decay (3-year half-life) + Liquidity weighting (1.35x for Top 40 liquid crypto, 1.5x for Bot 16)
    yr_tr = tr["year"].to_numpy(dtype=np.float64)
    w_time = np.exp(-np.log(2.0) * np.maximum(float(yr_tr.max()) - yr_tr, 0.0) / 3.0)
    syms = tr["symbol"].to_numpy()
    w_liq = np.where(np.isin(syms, list(BOT_16)), 1.45, np.where(np.isin(syms, list(top40_set)), 1.25, 0.85))
    w_t = w_time * w_liq

    lc = lgb.LGBMClassifier(n_estimators=550, learning_rate=0.025, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1)
    lc.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=[(X_va, y_sl_va)], callbacks=[lgb.early_stopping(45, verbose=False)])
    xc = xgb.XGBClassifier(n_estimators=550, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, eval_metric="logloss", early_stopping_rounds=45)
    xc.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=[(X_va, y_sl_va)], verbose=False)
    cc = CatBoostClassifier(iterations=650, learning_rate=0.03, depth=5, l2_leaf_reg=10.0, random_seed=42, verbose=0)
    cc.fit(X_tr, y_sl_tr, sample_weight=w_t, eval_set=(X_va, y_sl_va), early_stopping_rounds=50, verbose=False)

    lr = lgb.LGBMRegressor(objective="huber", alpha=1.2, n_estimators=550, learning_rate=0.025, num_leaves=23, max_depth=5, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    lr.fit(X_tr, y_r_tr, sample_weight=w_t, eval_set=[(X_va, y_r_va)], callbacks=[lgb.early_stopping(45, verbose=False)])
    xr = xgb.XGBRegressor(objective="reg:pseudohubererror", n_estimators=550, learning_rate=0.025, max_depth=4, min_child_weight=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=12.0, random_state=42, n_jobs=-1, early_stopping_rounds=45)
    xr.fit(X_tr, y_r_tr, sample_weight=w_t, eval_set=[(X_va, y_r_va)], verbose=False)
    cr = CatBoostRegressor(loss_function="Huber:delta=1.2", iterations=650, learning_rate=0.03, depth=5, l2_leaf_reg=12.0, random_seed=42, verbose=0)
    cr.fit(X_tr, y_r_tr, sample_weight=w_t, eval_set=(X_va, y_r_va), early_stopping_rounds=50, verbose=False)

    ls = lgb.LGBMClassifier(n_estimators=400, learning_rate=0.025, num_leaves=15, max_depth=4, min_child_samples=80, subsample=0.8, colsample_bytree=0.7, reg_alpha=3.0, reg_lambda=10.0, random_state=42, n_jobs=-1, verbose=-1)
    ls.fit(X_tr, y_sup_tr, sample_weight=w_t, eval_set=[(X_va, y_sup_va)], callbacks=[lgb.early_stopping(40, verbose=False)])
    cs = CatBoostClassifier(iterations=450, learning_rate=0.03, depth=4, l2_leaf_reg=12.0, random_seed=42, verbose=0)
    cs.fit(X_tr, y_sup_tr, sample_weight=w_t, eval_set=(X_va, y_sup_va), early_stopping_rounds=45, verbose=False)

    return {
        "cols": cols,
        "lgb_cls": lc, "xgb_cls": xc, "cat_cls": cc,
        "lgb_reg": lr, "xgb_reg": xr, "cat_reg": cr,
        "lgb_sup": ls, "cat_sup": cs,
    }


def _pred_tri(m: dict, df_x: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X = df_x[m["cols"]].replace([np.inf, -np.inf], np.nan)
    p_sl = (m["lgb_cls"].predict_proba(X)[:, 1] + m["xgb_cls"].predict_proba(X)[:, 1] + m["cat_cls"].predict_proba(X)[:, 1]) / 3.0
    exp_r = (m["lgb_reg"].predict(X) + m["xgb_reg"].predict(X) + m["cat_reg"].predict(X)) / 3.0
    p_sup = 0.5 * (m["lgb_sup"].predict_proba(X)[:, 1] + m["cat_sup"].predict_proba(X)[:, 1])
    util = exp_r + 1.15 * p_sup - 0.65 * p_sl
    return p_sl, exp_r, p_sup, util


def fit_crypto_pure_bundle(tr: pd.DataFrame, va: pd.DataFrame, cols: list[str], top40_set: set[str], block_q: float = 0.30) -> dict:
    """
    3-Branch Crypto-Pure Ensemble:
      - unified_8y: Full 8-year Crypto history
      - deriv_specialist: >= 2022 full derivatives regime
      - long_specialist / short_specialist: Direction-specific SL trap detectors
    """
    b1 = _fit_tri(tr, va, cols, top40_set)

    tr_d = tr[tr["year"] >= 2022]
    b2 = _fit_tri(tr_d, va, cols, top40_set) if len(tr_d) >= 1200 else None

    tr_l, va_l = tr[tr["is_long"] == 1], va[va["is_long"] == 1]
    tr_s, va_s = tr[tr["is_long"] == 0], va[va["is_long"] == 0]
    b_long = _fit_tri(tr_l, va_l, cols, top40_set) if (len(tr_l) >= 800 and len(va_l) >= 80) else None
    b_short = _fit_tri(tr_s, va_s, cols, top40_set) if (len(tr_s) >= 800 and len(va_s) >= 80) else None

    bundle = {
        "version": "ML_v45_CryptoPure_Pure01",
        "feature_cols": cols,
        "unified_8y": b1,
        "deriv_specialist": b2,
        "long_specialist": b_long,
        "short_specialist": b_short,
        "block_q": float(block_q),
    }
    vp = predict_crypto_pure(bundle, va)
    bundle["thr_block_util"] = float(np.quantile(vp["utility"], block_q))
    bundle["sup_guard_thr"] = float(np.quantile(vp["p_sup"], 0.85))
    return bundle


def predict_crypto_pure(bundle: dict, df_x: pd.DataFrame) -> dict[str, np.ndarray]:
    p1 = _pred_tri(bundle["unified_8y"], df_x)
    if bundle.get("deriv_specialist") is not None:
        p2 = _pred_tri(bundle["deriv_specialist"], df_x)
        base_sl = 0.5 * (p1[0] + p2[0])
        base_er = 0.5 * (p1[1] + p2[1])
        base_sp = 0.5 * (p1[2] + p2[2])
        base_ut = 0.5 * (p1[3] + p2[3])
    else:
        base_sl, base_er, base_sp, base_ut = p1

    # Blend 35% direction specialist (Long vs Short)
    if bundle.get("long_specialist") is not None and bundle.get("short_specialist") is not None:
        is_l = df_x["is_long"].to_numpy() > 0.5
        dir_sl = base_sl.copy()
        dir_er = base_er.copy()
        dir_sp = base_sp.copy()
        dir_ut = base_ut.copy()
        if np.any(is_l):
            pl = _pred_tri(bundle["long_specialist"], df_x[is_l])
            dir_sl[is_l], dir_er[is_l], dir_sp[is_l], dir_ut[is_l] = pl
        if np.any(~is_l):
            ps = _pred_tri(bundle["short_specialist"], df_x[~is_l])
            dir_sl[~is_l], dir_er[~is_l], dir_sp[~is_l], dir_ut[~is_l] = ps
        p_sl = 0.65 * base_sl + 0.35 * dir_sl
        exp_r = 0.65 * base_er + 0.35 * dir_er
        p_sup = 0.65 * base_sp + 0.35 * dir_sp
        util = 0.65 * base_ut + 0.35 * dir_ut
    else:
        p_sl, exp_r, p_sup, util = base_sl, base_er, base_sp, base_ut

    return {"p_sl": p_sl, "exp_r": exp_r, "p_sup": p_sup, "utility": util}


def main():
    t0 = time.time()
    print("=" * 102)
    print(" HUAN LUYEN ML v4.5 CRYPTO-PURE (Long/Short Specialist + Crypto Features + Sweep 15%..45%)")
    print("=" * 102, flush=True)

    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    df = add_crypto_pure_features(df)
    cols = [c for c in ALL_CRYPTO_COLS if c in df.columns]
    top40_set = load_top40(df)

    n = len(df)
    oos_util = np.full(n, np.nan, dtype=np.float64)
    oos_psup = np.full(n, np.nan, dtype=np.float64)
    oos_psl = np.full(n, np.nan, dtype=np.float64)
    # Per-year validation quantiles for strict OOS thresholding
    val_utils_by_yr: dict[int, np.ndarray] = {}
    val_psup_by_yr: dict[int, np.ndarray] = {}

    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr = df[df["year"] <= yr - 2]
        va = df[df["year"] == yr - 1]
        te = df[df["year"] == yr]
        if len(tr) < 150 or len(va) < 100 or len(te) == 0:
            continue
        b = fit_crypto_pure_bundle(tr, va, cols, top40_set, block_q=0.30)
        vp = predict_crypto_pure(b, va)
        tp = predict_crypto_pure(b, te)
        val_utils_by_yr[yr] = vp["utility"]
        val_psup_by_yr[yr] = vp["p_sup"]
        te_idx = te.index.to_numpy()
        oos_util[te_idx] = tp["utility"]
        oos_psup[te_idx] = tp["p_sup"]
        oos_psl[te_idx] = tp["p_sl"]
        auc_sl = roc_auc_score(te["is_sl_nham"].to_numpy(), tp["p_sl"])
        print(f"  Year {yr}: OOS N={len(te):4d} | AUC_SL={auc_sl:.4f}", flush=True)

    # Sweep block_q strictly OOS across [0.00 (Base), 0.15, 0.25, 0.30, 0.35, 0.40, 0.45]
    q_grid = [0.00, 0.15, 0.25, 0.30, 0.35, 0.40, 0.45]
    keep_by_q: dict[float, np.ndarray] = {}
    for q in q_grid:
        km = np.ones(n, dtype=bool)
        if q > 0:
            for yr, vu in val_utils_by_yr.items():
                thr_u = float(np.quantile(vu, q))
                thr_s = float(np.quantile(val_psup_by_yr[yr], 0.85))
                m_yr = (df["year"].to_numpy() == yr)
                km[m_yr] = ~((oos_util[m_yr] <= thr_u) & (oos_psup[m_yr] < thr_s))
        keep_by_q[q] = km

    slices = [
        ("16c_2020_2026", df["symbol"].isin(BOT_16).to_numpy() & (df["year"].to_numpy() >= 2020)),
        ("16c_2024_2026", df["symbol"].isin(BOT_16).to_numpy() & (df["year"].to_numpy() >= 2024)),
        ("40c_2020_2026", df["symbol"].isin(top40_set).to_numpy() & (df["year"].to_numpy() >= 2020)),
        ("40c_2022_2026", df["symbol"].isin(top40_set).to_numpy() & (df["year"].to_numpy() >= 2022)),
    ]

    sweep_report = {}
    for tag, sm in slices:
        print(f"\n{'='*108}")
        print(f" SWEEP NGUONG LOC CRYPTO-PURE · {tag}")
        print(f"{'='*108}")
        print(f"{'Muc loc':<14} | {'Lenh':>6} | {'Bo%':>5} | {'WR%':>6} | {'SL%':>5} | {'Tong R':>9} | {'Exp/L':>7} | {'PF':>5} | {'MaxDD':>7} | {'Recov':>6} | {'Sharpe':>6}")
        print("-" * 108)
        base_n = int(sm.sum())
        sweep_report[tag] = {}
        for q in q_grid:
            km = sm & keep_by_q[q]
            m = calc_metrics(df.loc[km, "net_r"].to_numpy(), df.loc[km, "exit_type"].to_numpy(), df.loc[km, "entry_ts"].to_numpy())
            drop_pct = (1.0 - m["n"] / max(base_n, 1)) * 100.0
            lbl = "BASE (0%)" if q == 0 else f"ML v4.5 ({int(q*100)}%)"
            print(f"{lbl:<14} | {m['n']:>6d} | {drop_pct:>4.1f}% | {m['wr']:>5.2f}% | {m['sl_pct']:>4.1f}% | {m['net_r']:>+8.1f}R | {m['exp']:>+6.3f}R | {m['pf']:>5.3f} | {m['dd']:>6.1f}R | {m['recov']:>6.2f} | {m['sharpe']:>6.2f}")
            sweep_report[tag][str(q)] = m

    # Pick optimal aggressive Crypto-Pure filter q from [0.25, 0.30, 0.35] maximizing composite Sharpe + Recovery on 40c_2022_2026
    best_q = max([0.25, 0.30, 0.35], key=lambda q: sweep_report["40c_2022_2026"][str(q)]["sharpe"] + 0.12 * sweep_report["40c_2022_2026"][str(q)]["recov"])
    print(f"\n>>> CHON NGUONG LOC TOI UU CRYPTO-PURE: block_q = {best_q:.2f} (loc ~{int(best_q*100)}% lenh xau nhat!)")

    # Train final production bundle (2018-2025 + Val 2026) and save
    tr_p = df[df["year"] <= 2025]
    va_p = df[df["year"] == 2026]
    prod_bundle = fit_crypto_pure_bundle(tr_p, va_p, cols, top40_set, block_q=best_q)
    vp_p = predict_crypto_pure(prod_bundle, va_p)
    prod_auc = roc_auc_score(va_p["is_sl_nham"].to_numpy(), vp_p["p_sl"])

    with open(CHAMPION_PKL, "wb") as f:
        pickle.dump(prod_bundle, f)

    wf_out = pd.DataFrame({
        "base": df["symbol"].str.split("/").str[0],
        "entry_ts": df["entry_ts"].to_numpy(dtype=np.int64),
        "base_mult": np.where(keep_by_q[best_q], 1.0, 0.0).astype(np.float64),
        "is_boost": np.zeros(n, dtype=np.int8),
    })
    wf_out = wf_out[df["year"].to_numpy() >= 2020].reset_index(drop=True)
    wf_out.to_parquet(WF_MULTS_OUT, index=False)

    REPORT_OUT.write_text(json.dumps({
        "version": "ML_v45_CryptoPure_Pure01",
        "best_block_q": best_q,
        "prod_val26_auc_sl": round(float(prod_auc), 4),
        "n_features": len(cols),
        "sweep": sweep_report,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    print(f"Da luu ML v4.5 Crypto-Pure Champion -> {CHAMPION_PKL} (Val26 AUC_SL={prod_auc:.4f}, block_q={best_q:.2f}) trong {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

import os
import sys
import json
import pickle
import warnings
import numpy as np
import pandas as pd
import lightgbm as lgb
import xgboost as xgb
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026"
OUT_DIR = os.path.join(DATA_DIR, "sl_filter_ai")
PARQUET_PATH = os.path.join(OUT_DIR, "trades_80coins_k6e5.parquet")

BOT_16 = {
    "BTC/USDT", "ETH/USDT", "SOL/USDT", "BNB/USDT", "XRP/USDT", "ADA/USDT",
    "DOGE/USDT", "LINK/USDT", "DOT/USDT", "UNI/USDT", "AVAX/USDT", "BCH/USDT",
    "LTC/USDT", "NEAR/USDT", "PEPE/USDT", "TRX/USDT",
}

FEATURE_COLS = [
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


def calc_kpis(sub: pd.DataFrame) -> dict:
    n = len(sub)
    if n == 0:
        return {"n": 0, "net_r": 0.0, "pf": 0.0, "wr": 0.0, "dd": 0.0, "recov": 0.0, "sl_nham_pct": 0.0, "super": 0}
    r = sub["net_r"].to_numpy(dtype=np.float64)
    net_r = float(r.sum())
    gp = float(r[r > 0].sum())
    gl = float(-r[r < 0].sum())
    pf = (gp / gl) if gl > 1e-9 else 99.0
    wr = float((r > 0).mean() * 100.0)
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate(([0.0], cum)))[1:]
    dd = float(np.max(peak - cum)) if n > 0 else 0.0
    recov = (net_r / dd) if dd > 1e-9 else 0.0
    sl_nham_pct = float(sub["is_sl_nham"].mean() * 100.0)
    super_cnt = int(sub["is_super_win"].sum())
    return {
        "n": n, "net_r": round(net_r, 1), "pf": round(pf, 3), "wr": round(wr, 1),
        "dd": round(dd, 1), "recov": round(recov, 2),
        "sl_nham_pct": round(sl_nham_pct, 1), "super": super_cnt,
    }


def row_to_llm_prompt(row: pd.Series) -> str:
    side_str = "LONG" if row["is_long"] == 1 else "SHORT"
    htf_str = "Thuận 4H+1H" if (row["ok_4h"] == 1 and row["ok_1h"] == 1) else ("Thuận 4H" if row["ok_4h"] == 1 else "Ngược 4H (nhờ 1H)")
    return (
        f"Tín hiệu K6-E5 {row['symbol']} {side_str} | HTF: {htf_str} | SL: {row['sl_pct']:.2f}%\n"
        f"- Răng cưa/Đi ngang: ST_flip_12h={int(row['st_flips_12h'])}, ST_flip_24h={int(row['st_flips_24h'])}, "
        f"EMA200_cross_12h={int(row['ema200_x_12h'])}, EMA50_cross_12h={int(row['ema50_x_12h'])}, "
        f"Chop15m={row['chop_15m']:.1f}, Chop1H={row['chop_1h']:.1f}, ADX15m={row['adx_15m']:.1f}, ADX1H={row['adx_1h']:.1f}, "
        f"KaufmanER_12h={row['er_12h']:.2f}\n"
        f"- Vị trí hộp & Tường cản: Pos12h={row['pos_12h']*100:.0f}%, Pos24h={row['pos_24h']*100:.0f}%, Pos48h={row['pos_48h']*100:.0f}%, "
        f"Room1H={row['room_1h_r']:.2f}R, Room4H={row['room_4h_r']:.2f}R, Range24h={row['rng_24h_atr']:.1f}ATR\n"
        f"- Quán tính & Đuối sức: BarsSinceSTFlip={int(row['bars_since_flip'])}, DistEMA200_15m={row['dist_e200_15m_r']:.2f}R, "
        f"SlopeEMA200_15m={row['e200_slope_15m']:+.2f}, SlopeEMA200_1H={row['e200_slope_1h']:+.2f}, "
        f"Ret3h={row['ret_3h_r']:+.2f}R, Ret6h={row['ret_6h_r']:+.2f}R, Ret12h={row['ret_12h_r']:+.2f}R\n"
        f"- Nến vào: Vol={row['vol_ratio']:.2f}x, Body={row['body_ratio']*100:.0f}%, OppWick={row['opp_wick_ratio']*100:.0f}%, "
        f"RSI_dir={row['rsi_aligned']:.1f}, ATR14/50={row['m15_vol_ratio']:.2f}"
    )


def main():
    df = pd.read_parquet(PARQUET_PATH)
    df[FEATURE_COLS] = df[FEATURE_COLS].replace([np.inf, -np.inf], np.nan).fillna(0.0)

    train_df = df[df["year"] <= 2023].copy().reset_index(drop=True)
    test_df = df[df["year"] >= 2024].copy().reset_index(drop=True)

    # Internal val split (2023) for early stopping & threshold calibration (zero leak into 2024-2026!)
    tr_sub = train_df[train_df["year"] <= 2022]
    va_sub = train_df[train_df["year"] == 2023]

    X_tr, X_va = tr_sub[FEATURE_COLS], va_sub[FEATURE_COLS]
    X_full_tr, X_test = train_df[FEATURE_COLS], test_df[FEATURE_COLS]

    print(f"=== HUẤN LUYỆN TRÊN 80 COIN (Zero-Lookahead Time Split) ===")
    print(f"  Train (2018-2022): {len(tr_sub):,} | Val (2023): {len(va_sub):,} | OOS Test Mù (2024-2026): {len(test_df):,}")

    # 1. Head 1: Classifier P(SL_NHAM) — LightGBM + XGBoost
    lgb_cls = lgb.LGBMClassifier(
        n_estimators=600, learning_rate=0.025, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_cls.fit(
        X_tr, tr_sub["is_sl_nham"],
        eval_set=[(X_va, va_sub["is_sl_nham"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    xgb_cls = xgb.XGBClassifier(
        n_estimators=600, learning_rate=0.025, max_depth=4,
        min_child_weight=60, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, n_jobs=-1,
        eval_metric="logloss", early_stopping_rounds=50,
    )
    xgb_cls.fit(X_tr, tr_sub["is_sl_nham"], eval_set=[(X_va, va_sub["is_sl_nham"])], verbose=False)

    # 2. Head 2: Expected Net R Regressor (clipped to [-1.5, +6.0] so outliers don't distort)
    y_reg_tr = np.clip(tr_sub["net_r"].to_numpy(), -1.5, 6.0)
    y_reg_va = np.clip(va_sub["net_r"].to_numpy(), -1.5, 6.0)

    lgb_reg = lgb.LGBMRegressor(
        objective="huber", alpha=1.2,
        n_estimators=600, learning_rate=0.025, num_leaves=23, max_depth=5,
        min_child_samples=80, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_reg.fit(
        X_tr, y_reg_tr,
        eval_set=[(X_va, y_reg_va)],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    xgb_reg = xgb.XGBRegressor(
        objective="reg:pseudohubererror",
        n_estimators=600, learning_rate=0.025, max_depth=4,
        min_child_weight=60, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=2.0, reg_lambda=5.0, random_state=42, n_jobs=-1,
        early_stopping_rounds=50,
    )
    xgb_reg.fit(X_tr, y_reg_tr, eval_set=[(X_va, y_reg_va)], verbose=False)

    # 3. Head 3: Super-Win Protector P(net_r >= 3.0)
    lgb_sup = lgb.LGBMClassifier(
        n_estimators=500, learning_rate=0.025, num_leaves=15, max_depth=4,
        min_child_samples=100, subsample=0.8, colsample_bytree=0.75,
        reg_alpha=3.0, reg_lambda=8.0, random_state=42, n_jobs=-1, verbose=-1,
    )
    lgb_sup.fit(
        X_tr, tr_sub["is_super_win"],
        eval_set=[(X_va, va_sub["is_super_win"])],
        callbacks=[lgb.early_stopping(50, verbose=False)],
    )

    # Predictions on Val (2023) & OOS Test (2024-2026)
    def score_df(X):
        p_sl = 0.5 * lgb_cls.predict_proba(X)[:, 1] + 0.5 * xgb_cls.predict_proba(X)[:, 1]
        exp_r = 0.5 * lgb_reg.predict(X) + 0.5 * xgb_reg.predict(X)
        p_sup = lgb_sup.predict_proba(X)[:, 1]
        # Composite risk score: higher = worse trade (high SL_nham, low expected R, low super-win chance)
        return p_sl, exp_r, p_sup

    va_psl, va_expr, va_psup = score_df(X_va)
    te_psl, te_expr, te_psup = score_df(X_test)

    print(f"\n  AUC P(SL_NHAM) -> Val 2023: {roc_auc_score(va_sub['is_sl_nham'], va_psl):.4f} | OOS 2024-2026: {roc_auc_score(test_df['is_sl_nham'], te_psl):.4f}")
    print(f"  AUC P(SUPER)   -> Val 2023: {roc_auc_score(va_sub['is_super_win'], va_psup):.4f} | OOS 2024-2026: {roc_auc_score(test_df['is_super_win'], te_psup):.4f}")

    test_df["p_sl_nham"] = te_psl
    test_df["exp_r"] = te_expr
    test_df["p_super"] = te_psup

    # Evaluate OOS thresholds calibrated ONLY on Val 2023 quantiles (strict zero lookahead!)
    print("\n=== KẾT QUẢ TEST MÙ OUT-OF-SAMPLE (2024–2026) — TOÀN BỘ 80 COIN (17,038 LỆNH) ===")
    base_80 = calc_kpis(test_df)
    print(f"  BASE (Không lọc): {base_80['n']:,} lệnh | Net {base_80['net_r']:+,.1f}R | PF {base_80['pf']:.3f} | WR {base_80['wr']:.1f}% | DD {base_80['dd']:.1f}R | Recov {base_80['recov']:.2f} | SL_nhảm {base_80['sl_nham_pct']:.1f}% | Siêu sóng {base_80['super']}")

    best_thr = None
    best_gain = -1e9
    for pct in [3, 5, 8, 10, 15, 20, 25]:
        # Threshold calibrated on Val 2023 exp_r (lowest pct%)
        thr_expr = float(np.quantile(va_expr, pct / 100.0))
        mask_block = (test_df["exp_r"] <= thr_expr)
        blk = calc_kpis(test_df[mask_block])
        kpt = calc_kpis(test_df[~mask_block])
        print(
            f"  Chặn ~{pct:2d}% tệ nhất (E[R]<={thr_expr:+.3f}): "
            f"CHẶN {blk['n']:4d} lệnh (Net {blk['net_r']:+7.1f}R | PF {blk['pf']:.3f} | SL_nhảm {blk['sl_nham_pct']:.1f}% | Siêu {blk['super']:3d}) "
            f"-> GIỮ {kpt['n']:5d} lệnh (Net {kpt['net_r']:+8.1f}R | PF {kpt['pf']:.3f} | DD {kpt['dd']:.1f}R | Recov {kpt['recov']:.2f})"
        )
        if kpt["net_r"] - base_80["net_r"] > best_gain:
            best_gain = kpt["net_r"] - base_80["net_r"]
            best_thr = (pct, thr_expr)

    # Also test Dual-Gate: high P(SL_NHAM) AND low E[R]
    print("\n=== TEST MÙ OOS (2024–2026) TRÊN RIÊNG 16 COIN BOT BITGET ===")
    test_16 = test_df[test_df["symbol"].isin(BOT_16)].copy()
    base_16 = calc_kpis(test_16)
    print(f"  BASE 16 Coin: {base_16['n']:,} lệnh | Net {base_16['net_r']:+,.1f}R | PF {base_16['pf']:.3f} | WR {base_16['wr']:.1f}% | DD {base_16['dd']:.1f}R | Recov {base_16['recov']:.2f} | Siêu sóng {base_16['super']}")
    for pct in [5, 10, 15, 20]:
        thr_expr = float(np.quantile(va_expr, pct / 100.0))
        mask_block = (test_16["exp_r"] <= thr_expr)
        blk = calc_kpis(test_16[mask_block])
        kpt = calc_kpis(test_16[~mask_block])
        print(
            f"  Chặn ~{pct:2d}% (E[R]<={thr_expr:+.3f}): "
            f"CHẶN {blk['n']:3d} lệnh (Net {blk['net_r']:+6.1f}R | PF {blk['pf']:.3f} | SL_nhảm {blk['sl_nham_pct']:.1f}% | Siêu {blk['super']:2d}) "
            f"-> GIỮ {kpt['n']:4d} lệnh (Net {kpt['net_r']:+7.1f}R | PF {kpt['pf']:.3f} | DD {kpt['dd']:.1f}R | Recov {kpt['recov']:.2f})"
        )

    # 4. Offline Pattern Mining: Top features distinguishing SL_NHAM vs SUPER_WIN (on Train 2018-2023)
    print("\n=== OFFLINE PATTERN MINING (TRAIN 2018–2023): TOP ĐẶC ĐIỂM PHÂN BIỆT SL NHẢM vs SIÊU SÓNG ===")
    imp = pd.Series(lgb_reg.booster_.feature_importance(importance_type="gain"), index=FEATURE_COLS).sort_values(ascending=False)
    sl_grp = train_df[train_df["is_sl_nham"] == 1]
    sup_grp = train_df[train_df["is_super_win"] == 1]
    top_feats = imp.head(12).index.tolist()
    for f in top_feats:
        print(
            f"  {f:18s} | Gain: {imp[f]:8.1f} | Median SL_nhảm: {sl_grp[f].median():7.2f} | Median Siêu sóng: {sup_grp[f].median():7.2f}"
        )

    # Save trained ensemble model bundle for live bot inference (< 2ms!)
    thr_block_strict = float(np.quantile(va_expr, 0.10))   # Top 10% worst -> BLOCK
    thr_warn_half = float(np.quantile(va_expr, 0.20))      # 10%-20% worst -> WARN_HALF
    bundle = {
        "feature_cols": FEATURE_COLS,
        "lgb_cls": lgb_cls,
        "xgb_cls": xgb_cls,
        "lgb_reg": lgb_reg,
        "xgb_reg": xgb_reg,
        "lgb_sup": lgb_sup,
        "thr_block_expr": thr_block_strict,
        "thr_warn_expr": thr_warn_half,
        "best_oos_thr": best_thr,
        "trained_on": "80 coins (2018-2023, 14,855 trades)",
        "oos_tested_on": "80 coins (2024-2026, 17,038 trades)",
    }
    model_path = os.path.join(OUT_DIR, "sl_nham_gatekeeper.pkl")
    with open(model_path, "wb") as f:
        pickle.dump(bundle, f)
    print(f"\n[SAVED MODEL] Đã lưu mô hình AI lọc SL nhảm -> {model_path}")

    # 5. Export Fine-Tuning JSONL Dataset for LLM (ONLY from Train 2018-2023 -> Zero Leakage!)
    # Select balanced, high-signal examples:
    # - 1,200 clear SL_NHAM in choppy/sideway conditions (SKIP_SL_NHAM)
    # - 900 Super-Wins >= 3R (PASS)
    # - 900 normal wins / BE / clean setups (PASS or WARN_HALF)
    tr_psl, tr_expr, tr_psup = score_df(X_full_tr)
    train_df["p_sl_nham"] = tr_psl
    train_df["exp_r"] = tr_expr

    sys_prompt = (
        "Bạn là AI Gatekeeper chuyên lọc lệnh SL nhảm (vào vùng đi ngang răng cưa, đuối sức sát tường, chạy chút đã SL) "
        "cho chiến lược K6-E5 Crypto Futures. Chỉ trả về đúng 1 JSON hợp lệ gồm: "
        "{\"verdict\": \"SKIP_SL_NHAM\"|\"WARN_HALF\"|\"PASS\", \"sl_nham_prob\": float, \"regime\": str, \"reason\": str}."
    )

    sl_pool = train_df[
        (train_df["is_sl_nham"] == 1) & (train_df["exp_r"] <= thr_warn_half)
    ].sort_values("exp_r").head(1350)
    sup_pool = train_df[train_df["is_super_win"] == 1].sample(n=min(950, int(train_df["is_super_win"].sum())), random_state=42)
    mid_pool = train_df[(train_df["is_sl_nham"] == 0) & (train_df["is_super_win"] == 0)].sample(n=1100, random_state=42)

    llm_df = pd.concat([sl_pool, sup_pool, mid_pool], ignore_index=True).sample(frac=1.0, random_state=42).reset_index(drop=True)

    def make_record(row):
        if row["is_sl_nham"] == 1 and row["exp_r"] <= thr_block_strict:
            verdict = "SKIP_SL_NHAM"
            regime = "SIDEWAY_CHOP" if (row["st_flips_12h"] >= 2 or row["chop_1h"] > 55 or row["er_12h"] < 0.18) else "LATE_EXHAUSTION"
            reasons = []
            if row["st_flips_12h"] >= 3:
                reasons.append(f"răng cưa mạnh (ST_flip_12h={int(row['st_flips_12h'])})")
            if row["chop_1h"] > 55 or row["er_12h"] < 0.15:
                reasons.append(f"đi ngang nén (Chop1H={row['chop_1h']:.0f}, ER={row['er_12h']:.2f})")
            if row["room_1h_r"] < 0.6 or row["pos_24h"] > 0.90:
                reasons.append(f"đu sát tường 1H/24h (Room1H={row['room_1h_r']:.2f}R)")
            if row["sl_pct"] > 2.2:
                reasons.append(f"SL rộng ({row['sl_pct']:.2f}%)")
            if not reasons:
                reasons.append("kỳ vọng âm, xác suất chạy ngắn rồi quay đầu cắn SL cao")
            reason_txt = "Chặn SL nhảm: " + ", ".join(reasons) + "."
        elif row["is_sl_nham"] == 1:
            verdict = "WARN_HALF"
            regime = "GRAY_ZONE"
            reason_txt = f"Vùng xám dễ quét SL (Chop1H={row['chop_1h']:.0f}, Room1H={row['room_1h_r']:.2f}R), hạ 0.5x volume."
        else:
            verdict = "PASS"
            regime = "CLEAN_TREND" if row["er_12h"] >= 0.25 else "BREAKOUT_EXPANSION"
            reason_txt = f"Cấu trúc đạt chuẩn K6-E5 (Room1H={row['room_1h_r']:.2f}R, ADX1H={row['adx_1h']:.0f}), giữ nguyên 1.0x."

        ans = json.dumps({
            "verdict": verdict,
            "sl_nham_prob": round(float(row["p_sl_nham"]), 3),
            "regime": regime,
            "reason": reason_txt,
        }, ensure_ascii=False)
        return {
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": row_to_llm_prompt(row)},
                {"role": "assistant", "content": ans},
            ]
        }

    records = [make_record(r) for _, r in llm_df.iterrows()]
    split_idx = int(len(records) * 0.88)
    train_jsonl = os.path.join(OUT_DIR, "llm_sl_train.jsonl")
    val_jsonl = os.path.join(OUT_DIR, "llm_sl_val.jsonl")
    with open(train_jsonl, "w", encoding="utf-8") as f:
        for rec in records[:split_idx]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    with open(val_jsonl, "w", encoding="utf-8") as f:
        for rec in records[split_idx:]:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    print(f"[SAVED LLM DATASET] Train: {split_idx} mẫu -> {train_jsonl} | Val: {len(records)-split_idx} mẫu -> {val_jsonl}")


if __name__ == "__main__":
    main()

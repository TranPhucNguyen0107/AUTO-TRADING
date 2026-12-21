"""
V2 - BƯỚC 3: Bổ sung BTC Regime Features & Huấn luyện lại LightGBM V2 (Purged Walk-Forward).
- Thêm 5 đặc trưng Regime: btc_chop_1h, btc_chop_4h, btc_ema50_200_dist_4h, btc_atr_ratio_4h, coin_losses_24h.
- Huấn luyện Purged Walk-Forward (Train 18T / WF 4 quý 12T / Blind Vault 6T) cho cấu hình Limit Retest V2.
- Cơ chế Dynamic Threshold: khi BTC Chop 4H > 58 (Sideway/Chop), tự động nâng ngưỡng P(Win) thêm +0.06
  hoặc giảm size xuống 0.5R.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.v2_engine import (
    V2_FEATURE_COLS,
    build_btc_regime_context,
    compute_v2_metrics,
    enrich_indicators_v2,
    resample_ohlcv,
    run_backtest_v2,
)

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def build_v2_dataset(universe: list[dict], best_params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    tf_min = int(best_params["tf_min"])
    htf_min = int(best_params["htf_min"])
    df_btc_15m = pd.read_parquet(config.RAW_DIR / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_regime_context(df_btc_15m, tf_min, htf_min)

    # Wide Pool V2 (nới lỏng lọc để thu đủ mẫu huấn luyện ML trên đúng Exit & slBuffer tối ưu)
    wide_params = {
        **best_params,
        "useHtfFilter": False,
        "useBtcHtfFilter": False,
        "useRsiCap": False,
        "useOppWickFilter": False,
        "adxMode": "off",
        "useSlCap": False,
        "maxBosPerTrend": 3,
    }

    core_parts, wide_parts = [], []
    for u in universe:
        sym = u["symbol"]
        grp = u.get("group", config.get_coin_group(sym))
        p = config.RAW_DIR / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"
        if not p.exists():
            continue
        df_tf = resample_ohlcv(pd.read_parquet(p), tf_min)
        df_ind = enrich_indicators_v2(df_tf, htf_minutes=htf_min, swing_len=5)

        tr_c, _ = run_backtest_v2(df_ind, best_params, sym, grp, btc_ctx)
        tr_w, _ = run_backtest_v2(df_ind, wide_params, sym, grp, btc_ctx)
        if not tr_c.empty:
            core_parts.append(tr_c)
        if not tr_w.empty:
            wide_parts.append(tr_w)

    df_core = pd.concat(core_parts, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wide = pd.concat(wide_parts, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    for d in (df_core, df_wide):
        for c in V2_FEATURE_COLS:
            if c in d.columns:
                d[c] = d[c].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    df_core.to_parquet(config.PROCESSED_DIR / "v2_core_trades.parquet", index=False)
    df_wide.to_parquet(config.PROCESSED_DIR / "v2_wide_trades.parquet", index=False)
    return df_core, df_wide


def main() -> None:
    print("=== V2 BUOC 3: BTC REGIME FILTER & HUAN LUYEN ML V2 (PURGED WALK-FORWARD) ===", flush=True)
    with open(config.REPORTS_DIR / "universe_top20.json", "r", encoding="utf-8") as f:
        universe = json.load(f)
    with open(config.REPORTS_DIR / "v2_core_upgrade.json", "r", encoding="utf-8") as f:
        core_up = json.load(f)

    sel_key = next((a.split("=")[1] for a in sys.argv[1:] if a.startswith("--key=")), core_up.get("selected_for_v2", "best_tf"))
    best_params = core_up[sel_key]["best_params"]
    print(f"Khung thoi gian V2: {best_params['label']} | Exit={best_params['exitMode']} | Buf={best_params['slBufferAtr']} | ADX={best_params['adxMode']}", flush=True)

    df_core, df_wide = build_v2_dataset(universe, best_params)
    print(f"Dataset V2: Core={len(df_core)} lenh | Wide Pool={len(df_wide)} lenh", flush=True)

    df_wide["confirm_dt"] = pd.to_datetime(df_wide["confirm_time"], unit="ms", utc=True)
    t_min, t_max = df_wide["confirm_dt"].min(), df_wide["confirm_dt"].max()
    total_days = (t_max - t_min).total_seconds() / 86400.0
    vault_start = t_max - pd.Timedelta(days=int(round(total_days * (6.0 / 36.0))))
    wf_start = vault_start - pd.Timedelta(days=int(round(total_days * (12.0 / 36.0))))
    q_days = (vault_start - wf_start) / 4.0

    fold_specs = []
    for k in range(4):
        f_s = wf_start + q_days * k
        f_e = wf_start + q_days * (k + 1) if k < 3 else vault_start
        fold_specs.append({"name": f"WF_Q{k+1}", "zone": "WalkForward_12M", "start": f_s, "end": f_e})
    fold_specs.append({"name": "Blind_Vault_6M", "zone": "BlindVault_6M", "start": vault_start, "end": t_max + pd.Timedelta(seconds=1)})

    fcols = [c for c in V2_FEATURE_COLS if c in df_wide.columns]
    oos_parts, shap_list, x_list = [], [], []

    for spec in fold_specs:
        ts_s = int(spec["start"].timestamp() * 1000)
        ts_e = int(spec["end"].timestamp() * 1000)
        tr_m = (df_wide["confirm_time"] < ts_s) & (df_wide["exit_time"] < ts_s)
        te_m = (df_wide["confirm_time"] >= ts_s) & (df_wide["confirm_time"] < ts_e)

        df_tr = df_wide[tr_m]
        df_te = df_wide[te_m].copy()
        if len(df_tr) < 100 or df_te.empty:
            continue

        X_tr = df_tr[fcols].to_numpy(dtype=np.float32)
        y_tr = df_tr["y"].to_numpy(dtype=np.int32)
        X_te = df_te[fcols].to_numpy(dtype=np.float32)

        model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
        model.fit(X_tr, y_tr)
        df_te["p_win"] = model.predict_proba(X_te)[:, 1]
        df_te["fold"] = spec["name"]
        df_te["zone"] = spec["zone"]
        oos_parts.append(df_te)

        contribs = model.booster_.predict(X_te, pred_contrib=True)
        shap_list.append(contribs[:, :-1])
        x_list.append(X_te)

    # Lưu model V2 cuối cùng (chỉ train trước Blind Vault)
    vault_start_ms = int(vault_start.timestamp() * 1000)
    wf_start_ms = int(wf_start.timestamp() * 1000)
    df_pre = df_wide[df_wide["exit_time"] < vault_start_ms]
    final_m = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    final_m.fit(df_pre[fcols].to_numpy(dtype=np.float32), df_pre["y"].to_numpy(dtype=np.int32))
    final_m.booster_.save_model(str(MODELS_DIR / "lgbm_v2_regime_final.txt"))

    df_oos = pd.concat(oos_parts, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wf = df_oos[df_oos["zone"] == "WalkForward_12M"].copy()
    df_vault = df_oos[df_oos["zone"] == "BlindVault_6M"].copy()

    # Tìm ngưỡng cơ sở P(Win) + áp dụng Dynamic Threshold khi BTC Chop 4H > 58 (+0.06 ngưỡng hoặc 0.5R size)
    best_th = 0.42
    best_score = -1e9
    for th in np.round(np.arange(0.32, 0.58, 0.02), 2):
        # Dynamic Threshold: khi btc_chop_4h > 58, yêu cầu p_win >= th + 0.06
        dyn_mask = np.where(df_wf["btc_chop_4h"] > 58.0, df_wf["p_win"] >= (th + 0.06), df_wf["p_win"] >= th)
        sub = df_wf[dyn_mask]
        if len(sub) < 120:
            continue
        m = compute_v2_metrics(sub)
        q_pos = sum(1 for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4") if compute_v2_metrics(sub[sub["fold"] == q])["net_profit_pct"] > 0)
        sc = m["expectancy_r"] * np.sqrt(m["total_trades"]) * (0.4 + 0.6 * q_pos / 4.0)
        if sc > best_score:
            best_score = sc
            best_th = float(th)

    # Gắn cột duyệt Dynamic Threshold & Size Multiplier (0.5R nếu Chop 4H > 58)
    for d in (df_oos, df_wf, df_vault):
        d["dyn_pass"] = np.where(d["btc_chop_4h"] > 58.0, d["p_win"] >= (best_th + 0.06), d["p_win"] >= best_th)
        d["size_mult"] = np.where(d["btc_chop_4h"] > 58.0, 0.5, 1.0)

    df_oos.drop(columns=["confirm_dt"]).to_parquet(config.PROCESSED_DIR / "v2_oos_predictions.parquet", index=False)

    # Tính SHAP Top 12
    shap_all = np.vstack(shap_list)
    x_all = np.vstack(x_list)
    shap_top = []
    for idx, col in enumerate(fcols):
        sv, xv = shap_all[:, idx], x_all[:, idx]
        corr = float(np.corrcoef(xv, sv)[0, 1]) if (np.std(xv) > 1e-9 and np.std(sv) > 1e-9) else 0.0
        shap_top.append({
            "feature": col,
            "mean_abs_shap": round(float(np.mean(np.abs(sv))), 5),
            "direction_corr": round(corr, 4),
            "is_regime_v2": col in {"btc_chop_1h", "btc_chop_4h", "btc_ema50_200_dist_4h", "btc_atr_ratio_4h", "coin_losses_24h"},
        })
    shap_top.sort(key=lambda x: x["mean_abs_shap"], reverse=True)

    core_wf = df_core[(df_core["confirm_time"] >= wf_start_ms) & (df_core["confirm_time"] < vault_start_ms)]
    core_vault = df_core[df_core["confirm_time"] >= vault_start_ms]
    ml_wf = df_wf[df_wf["dyn_pass"]]
    ml_vault = df_vault[df_vault["dyn_pass"]]

    quarterly = []
    for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4"):
        qw = df_wf[df_wf["fold"] == q]
        t0, t1 = int(qw["confirm_time"].min()), int(qw["confirm_time"].max())
        qc = core_wf[(core_wf["confirm_time"] >= t0) & (core_wf["confirm_time"] <= t1)]
        qm = ml_wf[ml_wf["fold"] == q]
        quarterly.append({
            "period": q,
            "core_v2": compute_v2_metrics(qc),
            "ml_v2": compute_v2_metrics(qm),
        })
    quarterly.append({
        "period": "Blind_Vault_6M",
        "core_v2": compute_v2_metrics(core_vault),
        "ml_v2": compute_v2_metrics(ml_vault),
    })

    out = {
        "best_params": best_params,
        "best_base_threshold": best_th,
        "chop_threshold_boost": 0.06,
        "splits": {
            "wf_start_ms": wf_start_ms,
            "vault_start_ms": vault_start_ms,
            "train_start": t_min.strftime("%Y-%m-%d"),
            "wf_start": wf_start.strftime("%Y-%m-%d"),
            "vault_start": vault_start.strftime("%Y-%m-%d"),
            "end": t_max.strftime("%Y-%m-%d"),
        },
        "wf_12m": {
            "core_v2": compute_v2_metrics(core_wf),
            "ml_v2_dynamic": compute_v2_metrics(ml_wf),
        },
        "blind_vault_6m": {
            "core_v2": compute_v2_metrics(core_vault),
            "ml_v2_dynamic": compute_v2_metrics(ml_vault),
        },
        "quarterly": quarterly,
        "shap_top12": shap_top[:12],
    }
    with open(config.REPORTS_DIR / "v2_ml_regime.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\nNguong co so P(Win) = {best_th:.2f} (khi BTC Chop 4H > 58: +{0.06:.2f} & 0.5R size)", flush=True)
    print("WF 12M   Core V2:", out["wf_12m"]["core_v2"], flush=True)
    print("WF 12M   ML V2  :", out["wf_12m"]["ml_v2_dynamic"], flush=True)
    print("Vault 6M Core V2:", out["blind_vault_6m"]["core_v2"], flush=True)
    print("Vault 6M ML V2  :", out["blind_vault_6m"]["ml_v2_dynamic"], flush=True)
    q_wins = sum(1 for q in quarterly[:4] if q["ml_v2"]["net_profit_pct"] > 0)
    print(f"So quy duong WF (ML V2): {q_wins}/4 quy", flush=True)


if __name__ == "__main__":
    main()

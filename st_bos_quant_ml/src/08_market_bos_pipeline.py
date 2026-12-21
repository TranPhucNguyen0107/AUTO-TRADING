"""
Hướng 1: Chạy toàn bộ Backtest 3 năm (Top 20 Bitget Futures 15m) theo chế độ
entryMode = "Market on BOS" (đóng nến xác nhận BOS là vào lệnh Market ngay, không chờ Limit).
So sánh trực diện với bản gốc (Pullback Retest), huấn luyện LightGBM Purged Walk-Forward,
tự rút kinh nghiệm (Error Post-Mortem + TreeSHAP), chưng cất bộ luật & hàm điểm f_mlScore()
vào Pine Script v6 hoàn chỉnh (reports/Strategy_v6_Market_BOS_Final.pine).
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import compute_performance_metrics, run_backtest_single
from src.indicators import enrich_indicators

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)

MARKET_BASE_PARAMS = {
    **config.DEFAULT_STRATEGY_PARAMS,
    "entryMode": "Market on BOS",
}
MARKET_WIDE_PARAMS = {
    **config.WIDE_POOL_PARAMS,
    "entryMode": "Market on BOS",
}


def build_btc_context() -> pd.DataFrame:
    df_btc = pd.read_parquet(config.RAW_DIR / "BTC_USDT_15m.parquet")
    df_btc = enrich_indicators(df_btc, MARKET_BASE_PARAMS)
    cl = df_btc["close"].astype(float)
    df_btc["btc_ret_1h"] = cl.pct_change(4).fillna(0.0) * 100.0
    df_btc["btc_ret_4h"] = cl.pct_change(16).fillna(0.0) * 100.0
    df_btc["btc_htf_bull"] = np.where(
        df_btc["htf_close"] > df_btc["htf_ema"], 1.0,
        np.where(df_btc["htf_close"] < df_btc["htf_ema"], -1.0, 0.0),
    )
    return df_btc[["timestamp", "btc_ret_1h", "btc_ret_4h", "btc_htf_bull"]].sort_values("timestamp")


def _process_coin_market(args: tuple[str, str, str, pd.DataFrame]) -> dict:
    symbol, group, parquet_str, btc_ctx = args
    df_raw = pd.read_parquet(parquet_str)
    df_ind = enrich_indicators(df_raw, MARKET_BASE_PARAMS)

    base_tr, base_sum = run_backtest_single(
        df_raw, MARKET_BASE_PARAMS, symbol=symbol, coin_group=group, btc_context=btc_ctx, precomputed_df=df_ind
    )
    wide_tr, wide_sum = run_backtest_single(
        df_raw, MARKET_WIDE_PARAMS, symbol=symbol, coin_group=group, btc_context=btc_ctx, precomputed_df=df_ind
    )
    return {
        "symbol": symbol,
        "group": group,
        "base_tr": base_tr,
        "base_sum": base_sum,
        "wide_tr": wide_tr,
        "wide_sum": wide_sum,
    }


def train_and_distill_market_bos(df_wide: pd.DataFrame, df_base: pd.DataFrame) -> dict:
    df_wide = df_wide.sort_values("confirm_time").reset_index(drop=True)
    df_base = df_base.sort_values("confirm_time").reset_index(drop=True)

    df_wide["confirm_dt"] = pd.to_datetime(df_wide["confirm_time"], unit="ms", utc=True)
    t_min = df_wide["confirm_dt"].min()
    t_max = df_wide["confirm_dt"].max()
    total_days = (t_max - t_min).total_seconds() / 86400.0

    vault_start = t_max - pd.Timedelta(days=int(round(total_days * (6.0 / 36.0))))
    wf_start = vault_start - pd.Timedelta(days=int(round(total_days * (12.0 / 36.0))))
    q_days = (vault_start - wf_start) / 4.0

    feature_cols = [c for c in config.FEATURE_COLS if c in df_wide.columns]

    fold_specs = []
    for k in range(4):
        f_start = wf_start + q_days * k
        f_end = wf_start + q_days * (k + 1) if k < 3 else vault_start
        fold_specs.append({"name": f"WF_Q{k+1}", "zone": "WalkForward_12M", "start": f_start, "end": f_end})
    fold_specs.append({"name": "Blind_Vault_6M", "zone": "BlindVault_6M", "start": vault_start, "end": t_max + pd.Timedelta(seconds=1)})

    # 8 đặc trưng dễ tính 100% trong Pine Script v6 để chưng cất thành hàm f_mlScore()
    pine_feats = [
        "rsi_14",
        "adx_14",
        "adx_slope_3",
        "dist_ema200_h1_atr",
        "htf_aligned",
        "btc_htf_aligned",
        "btc_ret_1h",
        "bos_count_in_trend",
        "sl_dist_atr",
        "body_ratio",
    ]

    oos_parts = []
    shap_list = []
    x_list = []

    for spec in fold_specs:
        ts_start = int(spec["start"].timestamp() * 1000)
        ts_end = int(spec["end"].timestamp() * 1000)

        tr_mask = (df_wide["confirm_time"] < ts_start) & (df_wide["exit_time"] < ts_start)
        te_mask = (df_wide["confirm_time"] >= ts_start) & (df_wide["confirm_time"] < ts_end)

        df_tr = df_wide[tr_mask]
        df_te = df_wide[te_mask].copy()

        # 1. LightGBM đầy đủ (28 đặc trưng)
        X_tr = df_tr[feature_cols].to_numpy(dtype=np.float32)
        y_tr = df_tr["y"].to_numpy(dtype=np.int32)
        X_te = df_te[feature_cols].to_numpy(dtype=np.float32)

        lgbm = lgb.LGBMClassifier(**config.LGBM_PARAMS)
        lgbm.fit(X_tr, y_tr)
        df_te["p_win"] = lgbm.predict_proba(X_te)[:, 1]

        contribs = lgbm.booster_.predict(X_te, pred_contrib=True)
        shap_list.append(contribs[:, :-1])
        x_list.append(X_te)

        # 2. Mô hình Chấm điểm Tuyến tính gọn (10 đặc trưng viết được 100% bằng Pine Script v6)
        scaler = StandardScaler()
        Xp_tr = scaler.fit_transform(df_tr[pine_feats].to_numpy(dtype=np.float64))
        Xp_te = scaler.transform(df_te[pine_feats].to_numpy(dtype=np.float64))
        lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
        lr.fit(Xp_tr, y_tr)
        df_te["p_pine_score"] = lr.predict_proba(Xp_te)[:, 1]

        df_te["fold"] = spec["name"]
        df_te["zone"] = spec["zone"]
        oos_parts.append(df_te)

    # Lưu mô hình LightGBM & Bộ trọng số Pine Score cuối cùng (huấn luyện trên Vùng 1+2 để không rò rỉ Blind Vault)
    vault_start_ms = int(vault_start.timestamp() * 1000)
    wf_start_ms = int(wf_start.timestamp() * 1000)
    df_pre_vault = df_wide[df_wide["exit_time"] < vault_start_ms]

    final_lgbm = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    final_lgbm.fit(df_pre_vault[feature_cols].to_numpy(dtype=np.float32), df_pre_vault["y"].to_numpy(dtype=np.int32))
    final_lgbm.booster_.save_model(str(MODELS_DIR / "lgbm_market_bos_final.txt"))

    final_scaler = StandardScaler()
    Xp_pre = final_scaler.fit_transform(df_pre_vault[pine_feats].to_numpy(dtype=np.float64))
    final_lr = LogisticRegression(C=0.2, max_iter=500, random_state=42)
    final_lr.fit(Xp_pre, df_pre_vault["y"].to_numpy(dtype=np.int32))

    # Quy đổi trọng số chuẩn hóa về hệ số thô trên giá trị thật: logit = intercept + sum(w_raw[i] * x[i])
    w_raw = final_lr.coef_[0] / np.where(final_scaler.scale_ > 1e-9, final_scaler.scale_, 1.0)
    b_raw = float(final_lr.intercept_[0] - np.sum(w_raw * final_scaler.mean_))

    df_oos = pd.concat(oos_parts, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wf = df_oos[df_oos["zone"] == "WalkForward_12M"]
    df_vault = df_oos[df_oos["zone"] == "BlindVault_6M"]

    base_wf = df_base[(df_base["confirm_time"] >= wf_start_ms) & (df_base["confirm_time"] < vault_start_ms)]
    base_vault = df_base[df_base["confirm_time"] >= vault_start_ms]

    # Tìm ngưỡng tối ưu cho LightGBM và cho Pine Score CHỈ trên Vùng 2 (Walk-Forward 12T)
    def _pick_best_th(col: str, min_trades: int = 250) -> float:
        best_t, best_sc = 0.40, -1e9
        for th in np.round(np.arange(0.32, 0.56, 0.01), 2):
            sub = df_wf[df_wf[col] >= th]
            if len(sub) < min_trades:
                continue
            m = compute_performance_metrics(sub)
            q_pos = sum(1 for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4") if compute_performance_metrics(sub[sub["fold"] == q])["net_profit_pct"] > 0)
            sc = m["expectancy_r"] * np.sqrt(m["total_trades"]) * (0.5 + 0.5 * q_pos / 4.0)
            if sc > best_sc:
                best_sc = sc
                best_t = float(th)
        return best_t

    best_th_lgb = _pick_best_th("p_win", min_trades=250)
    best_th_pine = _pick_best_th("p_pine_score", min_trades=300)

    ml_wf = df_wf[df_wf["p_win"] >= best_th_lgb]
    ml_vault = df_vault[df_vault["p_win"] >= best_th_lgb]
    pine_wf = df_wf[df_wf["p_pine_score"] >= best_th_pine]
    pine_vault = df_vault[df_vault["p_pine_score"] >= best_th_pine]

    # Phân rã theo 4 quý + Blind Vault 6M
    quarterly = []
    for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4"):
        q_w = df_wf[df_wf["fold"] == q]
        t0, t1 = int(q_w["confirm_time"].min()), int(q_w["confirm_time"].max())
        q_b = base_wf[(base_wf["confirm_time"] >= t0) & (base_wf["confirm_time"] <= t1)]
        q_p = pine_wf[pine_wf["fold"] == q]
        q_m = ml_wf[ml_wf["fold"] == q]
        quarterly.append({
            "period": q,
            "base": compute_performance_metrics(q_b),
            "pine_score": compute_performance_metrics(q_p),
            "ml": compute_performance_metrics(q_m),
        })
    quarterly.append({
        "period": "Blind Vault 6T",
        "base": compute_performance_metrics(base_vault),
        "pine_score": compute_performance_metrics(pine_vault),
        "ml": compute_performance_metrics(ml_vault),
    })

    # TreeSHAP Top 10
    shap_all = np.vstack(shap_list)
    x_all = np.vstack(x_list)
    shap_top = []
    for idx, col in enumerate(feature_cols):
        sv, xv = shap_all[:, idx], x_all[:, idx]
        corr = float(np.corrcoef(xv, sv)[0, 1]) if (np.std(xv) > 1e-9 and np.std(sv) > 1e-9) else 0.0
        shap_top.append({
            "feature": col,
            "mean_abs_shap": round(float(np.mean(np.abs(sv))), 5),
            "direction_corr": round(corr, 4),
            "effect": "Càng cao → Càng dễ thắng" if corr > 0.05 else ("Càng cao → Càng dễ thua" if corr < -0.05 else "Ảnh hưởng phi tuyến"),
        })
    shap_top.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    # Phân tích lỗi sai dễ hiểu trên tập Market on BOS (Walk-Forward 12T)
    avg_wr = compute_performance_metrics(df_wf)["win_rate"]
    error_lessons = []
    checks = [
        ("Vào lệnh khi RSI quá nóng (Long RSI > 70 / Short RSI < 30)",
         ((df_wf["side"] == 1) & (df_wf["rsi_14"] > 70)) | ((df_wf["side"] == -1) & (df_wf["rsi_14"] < 30)),
         "Không đuổi lệnh khi RSI đã quá mua/quá bán."),
        ("Đánh ngược xu hướng 1H của BTC",
         df_wf["btc_htf_aligned"] < 0.5,
         "Chỉ đánh Altcoin thuận chiều xu hướng 1H của BTC."),
        ("Đánh ngược EMA200 khung 1H của chính coin đó",
         df_wf["htf_aligned"] < 0.5,
         "Luôn bật lọc khung lớn HTF 1H EMA200."),
        ("Phá BOS lần thứ 2–3 trong cùng sóng (FOMO cuối sóng)",
         df_wf["bos_count_in_trend"] >= 2,
         "Giữ maxBosPerTrend = 1 (chỉ đánh nhịp phá vỡ đầu tiên)."),
        ("Vào lệnh khi thị trường đi ngang (ADX < 20)",
         df_wf["adx_14"] < 20.0,
         "Bật lọc ADX >= 20 để né vùng Sideway."),
        ("SL quá sát (< 0.5 ATR) hoặc quá xa (> 3.5 ATR)",
         (df_wf["sl_dist_atr"] < 0.5) | (df_wf["sl_dist_atr"] > 3.5),
         "Giữ giới hạn khoảng cách SL theo ATR (SL Cap)."),
    ]
    for title, mask, fix in checks:
        m_bad = compute_performance_metrics(df_wf[mask])
        m_good = compute_performance_metrics(df_wf[~mask])
        error_lessons.append({
            "mistake": title,
            "bad_trades": m_bad["total_trades"],
            "bad_wr": m_bad["win_rate"],
            "bad_pf": m_bad["profit_factor"],
            "good_wr": m_good["win_rate"],
            "good_pf": m_good["profit_factor"],
            "lesson": fix,
        })

    # Lưu dữ liệu Market OOS
    df_oos.drop(columns=["confirm_dt"]).to_parquet(config.PROCESSED_DIR / "market_bos_oos.parquet", index=False)

    return {
        "best_th_lgb": best_th_lgb,
        "best_th_pine": best_th_pine,
        "pine_score_model": {
            "features": pine_feats,
            "weights": [round(float(w), 6) for w in w_raw],
            "intercept": round(b_raw, 6),
            "threshold_prob": best_th_pine,
            "threshold_logit": round(float(np.log(best_th_pine / (1.0 - best_th_pine))), 6),
        },
        "full_3y_baseline_market": compute_performance_metrics(df_base),
        "full_3y_wide_market": compute_performance_metrics(df_wide),
        "wf_12m": {
            "wide": compute_performance_metrics(df_wf),
            "base": compute_performance_metrics(base_wf),
            "pine_score": compute_performance_metrics(pine_wf),
            "ml": compute_performance_metrics(ml_wf),
        },
        "blind_vault_6m": {
            "wide": compute_performance_metrics(df_vault),
            "base": compute_performance_metrics(base_vault),
            "pine_score": compute_performance_metrics(pine_vault),
            "ml": compute_performance_metrics(ml_vault),
        },
        "quarterly": quarterly,
        "shap_top10": shap_top[:10],
        "error_lessons": error_lessons,
    }


def export_final_market_pine_v6(res: dict) -> Path:
    """Xuất file Pine Script v6 hoàn chỉnh cho Hướng 1 (Market on BOS + Hàm chấm điểm f_mlScore)."""
    orig_code = (ROOT.parent / "Strategy.txt").read_text(encoding="utf-8")
    pm = res["pine_score_model"]
    w = dict(zip(pm["features"], pm["weights"]))

    code = orig_code.replace(
        'title                   = "Supertrend + BOS Pro [v6]"',
        'title                   = "Supertrend + BOS Pro [v6 — Market BOS + ML Score]"',
    ).replace(
        'shorttitle              = "ST+BOS Pro"',
        'shorttitle              = "ST+BOS Market ML"',
    ).replace(
        'entryMode       = input.string("Pullback Retest", "Chế độ vào lệnh", options = ["Market on BOS", "Pullback Retest"], group = grpEnt)',
        'entryMode       = input.string("Market on BOS", "Chế độ vào lệnh", options = ["Market on BOS", "Pullback Retest"], group = grpEnt)',
    )

    ml_inputs = f"""
grpML          = "4B. Bộ lọc Chấm điểm ML (Tự học 3 Năm — Market on BOS)"
useMlScore     = input.bool(true, "Bật bộ lọc điểm xác suất ML (f_mlScore)", group = grpML)
mlMinProb      = input.float({pm['threshold_prob']:.2f}, "Ngưỡng xác suất thắng tối thiểu P(Win)", minval = 0.25, maxval = 0.65, step = 0.01, group = grpML)
mlBtcSymbol    = input.symbol("BITGET:BTCUSDT.P", "Mã BTC tham chiếu (Futures)", group = grpML)
"""
    code = code.replace(
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n',
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n' + ml_inputs,
    )

    ml_calc = f"""
// === HÀM CHẤM ĐIỂM XÁC SUẤT ML CHƯNG CẤT (100% NON-REPAINTING) ===
mlRsi14      = ta.rsi(close, 14)
mlAdxSlope3  = adxVal - nz(adxVal[3], adxVal)
mlBarRange   = math.max(high - low, syminfo.mintick)
mlBodyRatio  = math.abs(close - open) / mlBarRange

[btcHtfC, btcHtfEma] = request.security(mlBtcSymbol, htfTf, [close[1], ta.ema(close, htfEmaLen)[1]], gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_on)
btcRet1hPct          = request.security(mlBtcSymbol, timeframe.period, (close - close[4]) / math.max(close[4], syminfo.mintick) * 100.0, gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)

f_mlProb(bool _isLong, float _slDistAtr) =>
    float _htfAl  = (_isLong ? (htfClose > htfEma) : (htfClose < htfEma)) ? 1.0 : 0.0
    float _btcAl  = (_isLong ? (btcHtfC > btcHtfEma) : (btcHtfC < btcHtfEma)) ? 1.0 : 0.0
    float _distE  = (not na(htfEma) and atrVal > 0) ? ((_isLong ? (close - htfEma) : (htfEma - close)) / atrVal) : 0.0
    float _logit  = {pm['intercept']}
      + ({w['rsi_14']}) * mlRsi14
      + ({w['adx_14']}) * adxVal
      + ({w['adx_slope_3']}) * mlAdxSlope3
      + ({w['dist_ema200_h1_atr']}) * _distE
      + ({w['htf_aligned']}) * _htfAl
      + ({w['btc_htf_aligned']}) * _btcAl
      + ({w['btc_ret_1h']}) * nz(btcRet1hPct, 0.0)
      + ({w['bos_count_in_trend']}) * float(bosCountInTrend)
      + ({w['sl_dist_atr']}) * _slDistAtr
      + ({w['body_ratio']}) * mlBodyRatio
    1.0 / (1.0 + math.exp(-_logit))

mlLongSlAtr  = atrVal > 0 ? math.max(0.0, (close - (stVal - atrVal * slBufferAtr)) / atrVal) : 1.0
mlShortSlAtr = atrVal > 0 ? math.max(0.0, ((stVal + atrVal * slBufferAtr) - close) / atrVal) : 1.0
mlLongOk     = not useMlScore or (f_mlProb(true, mlLongSlAtr) >= mlMinProb)
mlShortOk    = not useMlScore or (f_mlProb(false, mlShortSlAtr) >= mlMinProb)
"""
    code = code.replace(
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n',
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n' + ml_calc,
    )

    code = code.replace(
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk',
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk and mlLongOk',
    ).replace(
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk',
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk and mlShortOk',
    )

    out_path = config.REPORTS_DIR / "Strategy_v6_Market_BOS_Final.pine"
    out_path.write_text(code, encoding="utf-8")
    return out_path


def main() -> None:
    print("=== HUONG 1: BACKTEST 3 NAM MARKET ON BOS (20 COIN BITGET 15M) ===", flush=True)
    with open(config.REPORTS_DIR / "universe_top20.json", "r", encoding="utf-8") as f:
        universe = json.load(f)

    btc_ctx = build_btc_context()
    tasks = []
    for meta in universe:
        sym = meta["symbol"]
        p = config.RAW_DIR / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"
        if p.exists():
            tasks.append((sym, meta.get("group", config.get_coin_group(sym)), str(p), btc_ctx))

    base_dfs, wide_dfs, per_coin_base = [], [], []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(_process_coin_market, t) for t in tasks]):
            r = fut.result()
            if not r["base_tr"].empty:
                base_dfs.append(r["base_tr"])
            if not r["wide_tr"].empty:
                wide_dfs.append(r["wide_tr"])
            per_coin_base.append(r["base_sum"])

    df_base = pd.concat(base_dfs, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wide = pd.concat(wide_dfs, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    for d in (df_base, df_wide):
        for c in config.FEATURE_COLS:
            if c in d.columns:
                d[c] = d[c].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    df_base.to_parquet(config.PROCESSED_DIR / "market_bos_baseline.parquet", index=False)
    df_wide.to_parquet(config.PROCESSED_DIR / "market_bos_wide.parquet", index=False)

    res = train_and_distill_market_bos(df_wide, df_base)
    res["per_coin_baseline_market"] = sorted(per_coin_base, key=lambda x: x["profit_factor"], reverse=True)

    pine_path = export_final_market_pine_v6(res)
    res["pine_file"] = str(pine_path)

    with open(config.REPORTS_DIR / "market_bos_results.json", "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, ensure_ascii=False)

    print("\n=== KET QUA HUONG 1 (MARKET ON BOS) ===", flush=True)
    print("3 Nam Goc (Market BOS):", res["full_3y_baseline_market"], flush=True)
    print("WF 12T  Base:", res["wf_12m"]["base"], flush=True)
    print("WF 12T  Pine Score:", res["wf_12m"]["pine_score"], flush=True)
    print("WF 12T  LightGBM ML:", res["wf_12m"]["ml"], flush=True)
    print("Vault 6T Base:", res["blind_vault_6m"]["base"], flush=True)
    print("Vault 6T Pine Score:", res["blind_vault_6m"]["pine_score"], flush=True)
    print("Vault 6T LightGBM ML:", res["blind_vault_6m"]["ml"], flush=True)
    print(f"Da xuat Pine v6 cuoi cung: {pine_path}", flush=True)


if __name__ == "__main__":
    main()

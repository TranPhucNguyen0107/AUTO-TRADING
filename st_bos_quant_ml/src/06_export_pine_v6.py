"""
Giai đoạn 6B: Tự động chưng cất các phát hiện Top SHAP (RSI, BTC 1H momentum, Dist EMA200 1H, ADX, HTF)
thành bộ luật tường minh (KHÔNG đụng BE/Trailing), kiểm định trên 12T Walk-Forward & 6T Blind Vault,
lưu model LightGBM ra models/lgbm_st_bos_final.txt, và xuất file Pine Script v6 hoàn chỉnh
(reports/Strategy_v6_Optimized.pine) sẵn sàng dán trực tiếp vào TradingView.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import compute_performance_metrics

MODELS_DIR = ROOT / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def save_final_lgbm_model(df_wide: pd.DataFrame) -> Path:
    """Huấn luyện & lưu file trọng số LightGBM cuối cùng trên toàn bộ dữ liệu 3 năm."""
    feature_cols = [c for c in config.FEATURE_COLS if c in df_wide.columns]
    X = df_wide[feature_cols].to_numpy(dtype=np.float32)
    y = df_wide["y"].to_numpy(dtype=np.int32)
    model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
    model.fit(X, y)
    out_path = MODELS_DIR / "lgbm_st_bos_final.txt"
    model.booster_.save_model(str(out_path))
    return out_path


def search_best_shap_pine_rules(df_train: pd.DataFrame, df_wf: pd.DataFrame, df_vault: pd.DataFrame) -> dict:
    """
    Tìm bộ luật đơn giản từ Top 5 đặc trưng SHAP (chỉ tinh chỉnh ngưỡng trên Vùng 1 + Vùng 2,
    KHÔNG chạm vào Vùng 3 Blind Vault).
    """
    candidates = []

    # Không gian tìm kiếm hẹp, có ý nghĩa Price Action rõ ràng (chống Overfit)
    rsi_long_max_grid = [65.0, 70.0, 75.0, 100.0]     # Tránh Long khi RSI quá nóng
    rsi_short_min_grid = [35.0, 30.0, 25.0, 0.0]      # Tránh Short khi RSI quá bán
    dist_ema_max_grid = [6.0, 10.0, 15.0, 999.0]      # Tránh vào quá xa EMA200 1H (x ATR)
    adx_min_grid = [20.0, 25.0, 28.0]                 # Xu hướng đủ khỏe
    btc_1h_sync_grid = [False, True]                  # Đồng pha động lượng BTC 1H cùng chiều lệnh

    def _apply_mask(df: pd.DataFrame, rsi_l: float, rsi_s: float, dist_m: float, adx_m: float, btc_1h: bool) -> pd.Series:
        m = (
            (df["bos_count_in_trend"] <= 1)
            & (df["htf_aligned"] >= 0.5)
            & (df["btc_htf_aligned"] >= 0.5)
            & (df["adx_14"] >= adx_m)
            & (df["dist_ema200_h1_atr"] <= dist_m)
        )
        rsi_ok = np.where(df["side"] == 1, df["rsi_14"] <= rsi_l, df["rsi_14"] >= rsi_s)
        m = m & rsi_ok
        if btc_1h:
            btc_ok = np.where(df["side"] == 1, df["btc_ret_1h"] >= 0.0, df["btc_ret_1h"] <= 0.0)
            m = m & btc_ok
        return m

    for rsi_l, rsi_s in zip(rsi_long_max_grid, rsi_short_min_grid):
        for dist_m in dist_ema_max_grid:
            for adx_m in adx_min_grid:
                for btc_1h in btc_1h_sync_grid:
                    tr_sub = df_train[_apply_mask(df_train, rsi_l, rsi_s, dist_m, adx_m, btc_1h)]
                    wf_sub = df_wf[_apply_mask(df_wf, rsi_l, rsi_s, dist_m, adx_m, btc_1h)]
                    if len(wf_sub) < 180 or len(tr_sub) < 250:
                        continue
                    m_tr = compute_performance_metrics(tr_sub)
                    m_wf = compute_performance_metrics(wf_sub)
                    # Điểm tổng hợp ưu tiên ổn định cả Train lẫn Walk-Forward 12T
                    score = (
                        0.4 * m_tr["expectancy_r"]
                        + 0.6 * m_wf["expectancy_r"]
                    ) * np.sqrt(m_wf["total_trades"])
                    candidates.append({
                        "params": {
                            "rsiLongMax": rsi_l,
                            "rsiShortMin": rsi_s,
                            "maxDistEmaH1Atr": dist_m,
                            "adxMin": adx_m,
                            "useBtc1hMom": btc_1h,
                        },
                        "train": m_tr,
                        "wf_12m": m_wf,
                        "score": float(score),
                    })

    candidates.sort(key=lambda x: x["score"], reverse=True)
    best = candidates[0]
    p = best["params"]
    vault_sub = df_vault[_apply_mask(df_vault, p["rsiLongMax"], p["rsiShortMin"], p["maxDistEmaH1Atr"], p["adxMin"], p["useBtc1hMom"])]
    best["blind_vault_6m"] = compute_performance_metrics(vault_sub)
    return best


def generate_full_pine_v6(best: dict) -> Path:
    """Ghép bộ luật tối ưu vào thẳng Strategy.txt để tạo file Pine Script v6 hoàn chỉnh."""
    orig_path = ROOT.parent / "Strategy.txt"
    orig_code = orig_path.read_text(encoding="utf-8")
    p = best["params"]

    # 1. Đổi tên strategy
    code = orig_code.replace(
        'title                   = "Supertrend + BOS Pro [v6]"',
        'title                   = "Supertrend + BOS Pro [v6 ML-Optimized]"',
    ).replace(
        'shorttitle              = "ST+BOS Pro"',
        'shorttitle              = "ST+BOS ML"',
    )

    # 2. Cập nhật adxMin mặc định theo kết quả tối ưu
    code = code.replace(
        'adxMin        = input.float(20.0, "ADX tối thiểu", minval = 5.0, step = 1.0, group = grpFlt)',
        f'adxMin        = input.float({p["adxMin"]:.1f}, "ADX tối thiểu (ML Optimized)", minval = 5.0, step = 1.0, group = grpFlt)',
    )

    # 3. Thêm nhóm input 4B (ML Distilled Filters) ngay sau maxSlAtr
    ml_inputs = f"""
grpML           = "4B. Bộ lọc Chưng cất ML/SHAP (3 Năm Top 20 Bitget)"
useMlRsiCap     = input.bool({"true" if p["rsiLongMax"] < 99 else "false"}, "Chặn đuổi sóng RSI quá nóng (SHAP #1)", group = grpML)
mlRsiLen        = input.int(14, "RSI Length", minval = 5, group = grpML)
mlRsiLongMax    = input.float({p["rsiLongMax"]:.1f}, "RSI tối đa khi LONG", minval = 40.0, maxval = 100.0, step = 1.0, group = grpML)
mlRsiShortMin   = input.float({p["rsiShortMin"]:.1f}, "RSI tối thiểu khi SHORT", minval = 0.0, maxval = 60.0, step = 1.0, group = grpML)
useMlDistEma    = input.bool({"true" if p["maxDistEmaH1Atr"] < 500 else "false"}, "Chặn giá quá xa EMA200 1H (SHAP #3)", group = grpML)
mlMaxDistEmaAtr = input.float({p["maxDistEmaH1Atr"]:.1f}, "Khoảng cách tối đa tới EMA200 1H (x ATR)", minval = 1.0, step = 0.5, group = grpML)
useMlBtcSync    = input.bool(true, "Đồng pha xu hướng 1H của BTC (SHAP #2)", group = grpML)
useMlBtc1hMom   = input.bool({"true" if p["useBtc1hMom"] else "false"}, "Đồng pha động lượng 1H của BTC (BTC Close > Close[4])", group = grpML)
mlBtcSymbol     = input.symbol("BITGET:BTCUSDT.P", "Mã BTC tham chiếu (Futures)", group = grpML)
"""
    code = code.replace(
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n',
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n' + ml_inputs,
    )

    # 4. Thêm tính toán chỉ báo ML (Non-Repainting 100%) ngay sau adxOk
    ml_calc = """
// === BỘ LỌC ML/SHAP CHƯNG CẤT (0% LOOKAHEAD) ===
mlRsiVal     = ta.rsi(close, mlRsiLen)
mlRsiLongOk  = not useMlRsiCap or (mlRsiVal <= mlRsiLongMax)
mlRsiShortOk = not useMlRsiCap or (mlRsiVal >= mlRsiShortMin)

mlDistEmaLong  = not na(htfEma) and atrVal > 0 ? ((close - htfEma) / atrVal) : 0.0
mlDistEmaShort = not na(htfEma) and atrVal > 0 ? ((htfEma - close) / atrVal) : 0.0
mlDistLongOk   = not useMlDistEma or (mlDistEmaLong <= mlMaxDistEmaAtr)
mlDistShortOk  = not useMlDistEma or (mlDistEmaShort <= mlMaxDistEmaAtr)

[btcHtfC, btcHtfEma] = request.security(mlBtcSymbol, htfTf, [close[1], ta.ema(close, htfEmaLen)[1]], gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_on)
btc15mRet1h          = request.security(mlBtcSymbol, timeframe.period, close - close[4], gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_off)
mlBtcLongOk          = (not useMlBtcSync or (btcHtfC > btcHtfEma)) and (not useMlBtc1hMom or (btc15mRet1h >= 0))
mlBtcShortOk         = (not useMlBtcSync or (btcHtfC < btcHtfEma)) and (not useMlBtc1hMom or (btc15mRet1h <= 0))

mlLongOk  = mlRsiLongOk and mlDistLongOk and mlBtcLongOk
mlShortOk = mlRsiShortOk and mlDistShortOk and mlBtcShortOk
"""
    code = code.replace(
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n',
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n' + ml_calc,
    )

    # 5. Ghép mlLongOk / mlShortOk vào longSignal & shortSignal
    code = code.replace(
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk',
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk and mlLongOk',
    ).replace(
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk',
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk and mlShortOk',
    )

    header = (
        f"// =============================================================================\n"
        f"// GENERATED BY ST+BOS QUANT ML (3 YEARS x TOP 20 BITGET FUTURES 15M)\n"
        f"// Date: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"// Walk-Forward 12M OOS : {best['wf_12m']['total_trades']} trades | WR={best['wf_12m']['win_rate']}% | PF={best['wf_12m']['profit_factor']} | DD={best['wf_12m']['max_drawdown_pct']}%\n"
        f"// Blind Vault 6M OOS   : {best['blind_vault_6m']['total_trades']} trades | WR={best['blind_vault_6m']['win_rate']}% | PF={best['blind_vault_6m']['profit_factor']} | DD={best['blind_vault_6m']['max_drawdown_pct']}%\n"
        f"// =============================================================================\n"
    )
    out_path = config.REPORTS_DIR / "Strategy_v6_Optimized.pine"
    out_path.write_text(header + code, encoding="utf-8")
    return out_path


def main() -> None:
    df_wide = pd.read_parquet(config.PROCESSED_DIR / "ml_trades_dataset.parquet").sort_values("confirm_time")
    df_oos = pd.read_parquet(config.PROCESSED_DIR / "oos_predictions.parquet").sort_values("confirm_time")

    wf_start_ms = int(df_oos["confirm_time"].min())
    df_train = df_wide[df_wide["confirm_time"] < wf_start_ms]
    df_wf = df_oos[df_oos["zone"] == "WalkForward_12M"]
    df_vault = df_oos[df_oos["zone"] == "BlindVault_6M"]

    model_path = save_final_lgbm_model(df_wide)
    print(f"Da luu model LightGBM tai: {model_path}", flush=True)

    best = search_best_shap_pine_rules(df_train, df_wf, df_vault)
    with open(config.REPORTS_DIR / "pine_optimized_summary.json", "w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)

    pine_path = generate_full_pine_v6(best)
    print(f"Da xuat file Pine Script v6 hoan chinh tai: {pine_path}", flush=True)
    print("Tham so toi uu:", json.dumps(best["params"], ensure_ascii=False), flush=True)
    print(f"  Walk-Forward 12M : {best['wf_12m']['total_trades']} lenh | WR={best['wf_12m']['win_rate']}% | PF={best['wf_12m']['profit_factor']} | DD={best['wf_12m']['max_drawdown_pct']}%", flush=True)
    print(f"  Blind Vault 6M   : {best['blind_vault_6m']['total_trades']} lenh | WR={best['blind_vault_6m']['win_rate']}% | PF={best['blind_vault_6m']['profit_factor']} | DD={best['blind_vault_6m']['max_drawdown_pct']}%", flush=True)


if __name__ == "__main__":
    main()

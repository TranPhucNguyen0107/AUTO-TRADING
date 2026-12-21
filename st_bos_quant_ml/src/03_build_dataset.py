"""
Giai đoạn 3: Chạy Backtest 3 năm trên toàn bộ Top 20 coin Bitget Futures theo 2 kịch bản:
  - Kịch bản A (Baseline Pro): Khớp 100% cấu hình mặc định Strategy.txt
  - Kịch bản B (Wide Pool): Tắt HTF/ADX/SL Cap, maxBosPerTrend = 3 -> thu 5,000-15,000 lệnh mẫu + 28 đặc trưng + MAE/MFE
Lưu ra data/processed/baseline_trades.parquet & data/processed/ml_trades_dataset.parquet.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import compute_performance_metrics, run_backtest_single
from src.indicators import enrich_indicators


def build_btc_context() -> pd.DataFrame:
    btc_path = config.RAW_DIR / "BTC_USDT_15m.parquet"
    if not btc_path.exists():
        raise FileNotFoundError(f"Thiếu file {btc_path} để tính bối cảnh BTC.")
    df_btc = pd.read_parquet(btc_path)
    df_btc = enrich_indicators(df_btc, config.DEFAULT_STRATEGY_PARAMS)
    cl = df_btc["close"].astype(float)
    df_btc["btc_ret_1h"] = cl.pct_change(4).fillna(0.0) * 100.0
    df_btc["btc_ret_4h"] = cl.pct_change(16).fillna(0.0) * 100.0
    df_btc["btc_htf_bull"] = np.where(
        df_btc["htf_close"] > df_btc["htf_ema"], 1.0,
        np.where(df_btc["htf_close"] < df_btc["htf_ema"], -1.0, 0.0),
    )
    return df_btc[["timestamp", "btc_ret_1h", "btc_ret_4h", "btc_htf_bull"]].sort_values("timestamp")


def _process_one_coin(args: tuple[str, str, str, pd.DataFrame]) -> dict:
    symbol, group, parquet_str, btc_ctx = args
    df_raw = pd.read_parquet(parquet_str)
    if len(df_raw) < 500:
        return {"symbol": symbol, "group": group, "error": "Too few bars"}

    # Tính chỉ báo 1 lần dùng chung cho cả Baseline Pro và Wide Pool (tăng tốc gấp đôi)
    df_ind = enrich_indicators(df_raw, config.DEFAULT_STRATEGY_PARAMS)

    base_trades, base_sum = run_backtest_single(
        df_raw,
        config.DEFAULT_STRATEGY_PARAMS,
        symbol=symbol,
        coin_group=group,
        btc_context=btc_ctx,
        precomputed_df=df_ind,
    )
    wide_trades, wide_sum = run_backtest_single(
        df_raw,
        config.WIDE_POOL_PARAMS,
        symbol=symbol,
        coin_group=group,
        btc_context=btc_ctx,
        precomputed_df=df_ind,
    )
    return {
        "symbol": symbol,
        "group": group,
        "base_trades": base_trades,
        "base_sum": base_sum,
        "wide_trades": wide_trades,
        "wide_sum": wide_sum,
    }


def main() -> None:
    print("=== GIAI DOAN 3: TAO DATASET 3 NAM (TOP 20 BITGET) & 28 DAC TRUNG ===", flush=True)
    uni_path = config.REPORTS_DIR / "universe_top20.json"
    if uni_path.exists():
        with open(uni_path, "r", encoding="utf-8") as f:
            universe = json.load(f)
    else:
        universe = [{"symbol": s, "group": config.get_coin_group(s)} for s in config.DEFAULT_TOP20_SYMBOLS]

    btc_ctx = build_btc_context()

    tasks = []
    for meta in universe:
        sym = meta["symbol"]
        fname = sym.split(":")[0].replace("/", "_") + "_15m.parquet"
        p = config.RAW_DIR / fname
        if p.exists():
            tasks.append((sym, meta.get("group", config.get_coin_group(sym)), str(p), btc_ctx))

    print(f"Tim thay {len(tasks)}/{len(universe)} coin co du lieu .parquet. Dang chay Backtest song song...", flush=True)

    base_dfs = []
    wide_dfs = []
    per_coin_base = []
    per_coin_wide = []

    with ProcessPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(_process_one_coin, t) for t in tasks]
        for fut in as_completed(futures):
            res = fut.result()
            if "error" in res:
                print(f"  [SKIP] {res['symbol']}: {res['error']}", flush=True)
                continue
            if not res["base_trades"].empty:
                base_dfs.append(res["base_trades"])
            if not res["wide_trades"].empty:
                wide_dfs.append(res["wide_trades"])
            per_coin_base.append(res["base_sum"])
            per_coin_wide.append(res["wide_sum"])
            bs = res["base_sum"]
            ws = res["wide_sum"]
            print(
                f"  {res['symbol']:16s} | Base: {bs['total_trades']:4d} tr, WR={bs['win_rate']:5.1f}%, PF={bs['profit_factor']:.2f} "
                f"| Wide: {ws['total_trades']:4d} tr, WR={ws['win_rate']:5.1f}%, PF={ws['profit_factor']:.2f}",
                flush=True,
            )

    df_base_all = pd.concat(base_dfs, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wide_all = pd.concat(wide_dfs, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)

    # Làm sạch NaN / inf trên toàn bộ cột Feature
    for df_x in (df_base_all, df_wide_all):
        for col in config.FEATURE_COLS:
            if col in df_x.columns:
                df_x[col] = df_x[col].replace([np.inf, -np.inf], np.nan).fillna(0.0).astype(np.float32)

    df_base_all.to_parquet(config.PROCESSED_DIR / "baseline_trades.parquet", index=False)
    df_wide_all.to_parquet(config.PROCESSED_DIR / "ml_trades_dataset.parquet", index=False)

    base_agg = compute_performance_metrics(df_base_all)
    wide_agg = compute_performance_metrics(df_wide_all)

    # Tổng hợp lý do hủy Limit trên Baseline
    cancel_agg = {"Limit_Expired": 0, "Limit_ST_Flip": 0, "Limit_Missed_TP": 0}
    for s in per_coin_base:
        for k in cancel_agg:
            cancel_agg[k] += int(s.get("cancel_stats", {}).get(k, 0))

    summary = {
        "coins_processed": len(per_coin_base),
        "baseline_aggregate": base_agg,
        "wide_pool_aggregate": wide_agg,
        "baseline_cancel_stats": cancel_agg,
        "per_coin_baseline": sorted(per_coin_base, key=lambda x: x["profit_factor"], reverse=True),
        "per_coin_wide": sorted(per_coin_wide, key=lambda x: x["profit_factor"], reverse=True),
        "nan_check_wide": int(df_wide_all[config.FEATURE_COLS].isna().sum().sum()),
    }
    with open(config.REPORTS_DIR / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print("\n=== TONG KET GIAI DOAN 3 ===", flush=True)
    print(f"Baseline Pro : {base_agg['total_trades']} lenh | WR={base_agg['win_rate']}% | PF={base_agg['profit_factor']} | DD={base_agg['max_drawdown_pct']}% | ExpR={base_agg['expectancy_r']}", flush=True)
    print(f"Wide Pool ML : {wide_agg['total_trades']} lenh | WR={wide_agg['win_rate']}% | PF={wide_agg['profit_factor']} | DD={wide_agg['max_drawdown_pct']}% | ExpR={wide_agg['expectancy_r']}", flush=True)
    print(f"NaN tren 28 feature: {summary['nan_check_wide']}", flush=True)


if __name__ == "__main__":
    main()

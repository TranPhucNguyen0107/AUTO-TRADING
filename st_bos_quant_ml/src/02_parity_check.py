"""
Giai đoạn 2: Kiểm định Parity 1:1 giữa Python Engine và file CSV xuất từ TradingView
(Strategy Tester -> List of Trades -> Export CSV -> lưu tại data/tv_trades.csv).
Nếu chưa có file CSV, script sẽ tự chạy báo cáo Baseline trên BTCUSDT 15m (3 năm).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import run_backtest_single


def run_btc_baseline() -> tuple[pd.DataFrame, dict]:
    btc_path = config.RAW_DIR / "BTC_USDT_15m.parquet"
    if not btc_path.exists():
        raise FileNotFoundError(f"Chưa có dữ liệu {btc_path}. Hãy chạy 01_download_data.py trước.")
    df = pd.read_parquet(btc_path)
    trades, summary = run_backtest_single(df, config.DEFAULT_STRATEGY_PARAMS, symbol="BTC/USDT:USDT", coin_group="Major")
    return trades, summary


def compare_with_tradingview(py_trades: pd.DataFrame, tv_csv_path: Path) -> dict:
    tv = pd.read_csv(tv_csv_path)
    # Chuẩn hóa cột TradingView List of Trades (chỉ lấy dòng Entry hoặc Exit)
    type_col = next((c for c in tv.columns if "type" in c.lower()), None)
    price_col = next((c for c in tv.columns if "price" in c.lower()), None)
    time_col = next((c for c in tv.columns if "date" in c.lower() or "time" in c.lower()), None)

    if not (type_col and price_col and time_col):
        return {"status": "INVALID_CSV", "message": f"Không nhận diện được cột trong {tv_csv_path}"}

    tv_entries = tv[tv[type_col].astype(str).str.contains("Entry", case=False, na=False)].copy()
    tv_entries["ts"] = pd.to_datetime(tv_entries[time_col], utc=True, errors="coerce")
    tv_entries = tv_entries.dropna(subset=["ts"]).sort_values("ts")

    if tv_entries.empty or py_trades.empty:
        return {"status": "EMPTY", "tv_count": len(tv_entries), "py_count": len(py_trades)}

    py_copy = py_trades.copy()
    py_copy["ts"] = pd.to_datetime(py_copy["entry_time"], unit="ms", utc=True)
    # Cắt về đúng khoảng thời gian TradingView
    t_min, t_max = tv_entries["ts"].min(), tv_entries["ts"].max()
    py_sub = py_copy[(py_copy["ts"] >= t_min) & (py_copy["ts"] <= t_max)].sort_values("ts")

    merged = pd.merge_asof(
        tv_entries[["ts", price_col]].rename(columns={price_col: "tv_price"}),
        py_sub[["ts", "entry_price"]].rename(columns={"entry_price": "py_price"}),
        on="ts",
        direction="nearest",
        tolerance=pd.Timedelta("30min"),
    )
    matched = merged.dropna(subset=["py_price"])
    match_ratio = len(matched) / max(len(tv_entries), 1) * 100.0
    price_diff_pct = (
        (matched["tv_price"].astype(float) - matched["py_price"].astype(float)).abs()
        / matched["tv_price"].astype(float)
        * 100.0
    ).mean() if not matched.empty else 100.0

    merged.to_csv(config.REPORTS_DIR / "parity_diff.csv", index=False)
    return {
        "status": "PASS" if (match_ratio >= 95.0 and price_diff_pct < 0.05) else "REVIEW",
        "tv_trades": int(len(tv_entries)),
        "py_trades_in_span": int(len(py_sub)),
        "matched_trades": int(len(matched)),
        "match_ratio_pct": round(float(match_ratio), 2),
        "avg_entry_diff_pct": round(float(price_diff_pct), 4),
    }


def main() -> None:
    print("=== GIAI DOAN 2: KIEM DINH ENGINE & BASELINE BTCUSDT 15M (3 NAM) ===", flush=True)
    trades, summary = run_btc_baseline()
    print(json.dumps(summary, indent=2, ensure_ascii=False), flush=True)

    tv_csv = config.DATA_DIR / "tv_trades.csv"
    parity = {"status": "SKIPPED_NO_TV_CSV", "note": "Chua co data/tv_trades.csv; se tu dong so khop khi ban xuat CSV tu TradingView."}
    if tv_csv.exists():
        parity = compare_with_tradingview(trades, tv_csv)
        print("Ket qua Parity TradingView:", json.dumps(parity, indent=2, ensure_ascii=False), flush=True)

    with open(config.REPORTS_DIR / "parity_report.json", "w", encoding="utf-8") as f:
        json.dump({"btc_baseline": summary, "parity": parity}, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()

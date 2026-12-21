"""
Tổng hợp dữ liệu từ 2 thư mục:
  - data/raw 2 (2018 - 2022)
  - data/raw   (2023 - 2026)
1. Ghép nối không trùng lặp thành bộ dữ liệu liên tục 2018 -> 2026 (lưu .parquet tại data/merged_2018_2026/).
2. Chạy Backtest đầy đủ trên cả giai đoạn 2018 -> 2026 cho:
   - Bản V1 Gốc (Strategy.txt — 15m, HTF 1H)
   - Bản V2 Nâng cấp (30m, HTF 4H, BTC HTF, RSI Cap, Opp Wick, ADX<28, Partial TP)
3. Xuất trọn bộ file CSV + Markdown + JSON (dưới thư mục gemini_export/) định dạng chuẩn
   để người dùng gửi thẳng cho Gemini đọc và thống kê / phân tích lệnh backtest.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.v2_engine import (
    build_btc_regime_context,
    compute_v2_metrics,
    enrich_indicators_v2,
    resample_ohlcv,
    run_backtest_v2,
)

RAW1_DIR = config.DATA_DIR / "raw"
RAW2_DIR = config.DATA_DIR / "raw 2"
MERGED_DIR = config.DATA_DIR / "merged_2018_2026"
EXPORT_DIR = ROOT / "gemini_export"

MERGED_DIR.mkdir(parents=True, exist_ok=True)
EXPORT_DIR.mkdir(parents=True, exist_ok=True)


def merge_raw_folders() -> list[dict]:
    files1 = {p.name: p for p in RAW1_DIR.glob("*_15m.parquet")}
    files2 = {p.name: p for p in RAW2_DIR.glob("*_15m.parquet")}
    all_names = sorted(set(files1.keys()) | set(files2.keys()))

    merged_info = []
    for fname in all_names:
        parts = []
        has_r2 = fname in files2
        has_r1 = fname in files1
        if has_r2:
            parts.append(pd.read_parquet(files2[fname]))
        if has_r1:
            parts.append(pd.read_parquet(files1[fname]))

        df = pd.concat(parts, ignore_index=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
        df["timestamp"] = df["timestamp"].astype("int64")
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = df[c].astype("float32")

        out_p = MERGED_DIR / fname
        df.to_parquet(out_p, index=False)

        sym = fname.replace("_15m.parquet", "").replace("_", "/") + ":USDT"
        t0 = datetime.fromtimestamp(int(df["timestamp"].iloc[0]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        t1 = datetime.fromtimestamp(int(df["timestamp"].iloc[-1]) / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        merged_info.append({
            "symbol": sym,
            "file": fname,
            "bars_15m": int(len(df)),
            "start_utc": t0,
            "end_utc": t1,
            "has_raw2_2018_2022": has_r2,
            "has_raw_2023_2026": has_r1,
        })
    return merged_info


def _format_trades_for_gemini(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    out["confirm_utc"] = pd.to_datetime(out["confirm_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    out["entry_utc"] = pd.to_datetime(out["entry_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    out["exit_utc"] = pd.to_datetime(out["exit_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
    out["year"] = pd.to_datetime(out["entry_time"], unit="ms", utc=True).dt.year
    out["quarter"] = pd.to_datetime(out["entry_time"], unit="ms", utc=True).dt.to_period("Q").astype(str)
    out["side_str"] = np.where(out["side"] == 1, "LONG", "SHORT")
    out["result"] = np.where(out["y"] == 1, "WIN", "LOSS")

    cols = [
        "entry_utc", "exit_utc", "year", "quarter", "symbol", "coin_group", "side_str", "result",
        "entry_price", "sl_price", "tp_price", "exit_price", "r_mult", "pnl", "mae_r", "mfe_r",
        "bars_held", "exit_reason", "rsi_14", "adx_14", "sl_dist_atr", "opp_wick_ratio",
        "btc_htf_aligned", "btc_chop_4h", "btc_ret_1h", "bos_count_in_trend",
    ]
    keep = [c for c in cols if c in out.columns]
    out = out[keep].copy()
    for c in out.select_dtypes(include=["float32", "float64"]).columns:
        out[c] = out[c].round(4)
    return out.sort_values("entry_utc").reset_index(drop=True)


def main() -> None:
    print("=== TONG HOP 2 FOLDER (raw 2 + raw) -> CHAY BACKTEST 2018-2026 & XUAT CHO GEMINI ===", flush=True)
    merged_info = merge_raw_folders()
    print(f"Da ghep xong {len(merged_info)} coin vao {MERGED_DIR}", flush=True)

    # Chỉ chạy backtest trên những coin có dữ liệu ở CẢ 2 giai đoạn (hoặc tất cả coin trong merged)
    df_btc = pd.read_parquet(MERGED_DIR / "BTC_USDT_15m.parquet")
    btc_ctx_15m = build_btc_regime_context(df_btc, base_tf_min=15, htf_minutes=60)
    btc_ctx_30m = build_btc_regime_context(df_btc, base_tf_min=30, htf_minutes=240)

    v1_params = {
        "entryMode": "Pullback Retest",
        "useHtfFilter": True,
        "useBtcHtfFilter": False,
        "useRsiCap": False,
        "useOppWickFilter": False,
        "adxMode": "min20",
        "useSlCap": True,
        "slBufferAtr": 0.1,
        "maxBosPerTrend": 1,
        "exitMode": "fixed_2.0",
    }
    v2_params = {
        "entryMode": "Pullback Retest",
        "useHtfFilter": True,
        "useBtcHtfFilter": True,
        "useRsiCap": True,
        "rsiLongMax": 68.0,
        "rsiShortMin": 32.0,
        "useOppWickFilter": True,
        "maxOppWickRatio": 0.45,
        "adxMode": "max28",
        "useSlCap": True,
        "slBufferAtr": 0.1,
        "maxBosPerTrend": 1,
        "exitMode": "partial_tp",
    }

    v1_list, v2_list = [], []
    # Ưu tiên chạy trên các coin có lịch sử 2018-2026 (hoặc toàn bộ 35 coin)
    for info in merged_info:
        p = MERGED_DIR / info["file"]
        sym = info["symbol"]
        grp = config.get_coin_group(sym)
        df_15m = pd.read_parquet(p)

        ind_15m = enrich_indicators_v2(df_15m, htf_minutes=60, swing_len=5)
        tr1, _ = run_backtest_v2(ind_15m, v1_params, sym, grp, btc_ctx_15m)
        if not tr1.empty:
            v1_list.append(tr1)

        df_30m = resample_ohlcv(df_15m, 30)
        ind_30m = enrich_indicators_v2(df_30m, htf_minutes=240, swing_len=5)
        tr2, _ = run_backtest_v2(ind_30m, v2_params, sym, grp, btc_ctx_30m)
        if not tr2.empty:
            v2_list.append(tr2)

        print(f"  Backtest {sym:18s} ({info['start_utc']} -> {info['end_utc']}) | V1={len(tr1):4d} | V2={len(tr2):4d}", flush=True)

    df_v1 = pd.concat(v1_list, ignore_index=True)
    df_v2 = pd.concat(v2_list, ignore_index=True)

    v1_csv_df = _format_trades_for_gemini(df_v1)
    v2_csv_df = _format_trades_for_gemini(df_v2)

    v1_csv_path = EXPORT_DIR / "02_trades_v1_15m_2018_2026.csv"
    v2_csv_path = EXPORT_DIR / "01_trades_v2_30m_2018_2026.csv"
    v1_csv_df.to_csv(v1_csv_path, index=False, encoding="utf-8")
    v2_csv_df.to_csv(v2_csv_path, index=False, encoding="utf-8")

    # Thống kê theo từng năm (2018 -> 2026)
    yearly_rows = []
    for yr in sorted(set(v1_csv_df["year"].unique()) | set(v2_csv_df["year"].unique())):
        m1 = compute_v2_metrics(df_v1[pd.to_datetime(df_v1["entry_time"], unit="ms", utc=True).dt.year == yr])
        m2 = compute_v2_metrics(df_v2[pd.to_datetime(df_v2["entry_time"], unit="ms", utc=True).dt.year == yr])
        yearly_rows.append({
            "year": int(yr),
            "v1_trades": m1["total_trades"], "v1_wr_pct": m1["win_rate"], "v1_pf": m1["profit_factor"], "v1_total_r": m1["total_r"],
            "v2_trades": m2["total_trades"], "v2_wr_pct": m2["win_rate"], "v2_pf": m2["profit_factor"], "v2_total_r": m2["total_r"],
        })
    yearly_df = pd.DataFrame(yearly_rows)
    yearly_df.to_csv(EXPORT_DIR / "03_yearly_stats_2018_2026.csv", index=False, encoding="utf-8")

    # Thống kê theo từng coin trên giai đoạn 2018-2026
    coin_rows = []
    for info in merged_info:
        sym = info["symbol"]
        m1 = compute_v2_metrics(df_v1[df_v1["symbol"] == sym])
        m2 = compute_v2_metrics(df_v2[df_v2["symbol"] == sym])
        coin_rows.append({
            "symbol": sym,
            "start_utc": info["start_utc"],
            "end_utc": info["end_utc"],
            "v1_trades": m1["total_trades"], "v1_wr_pct": m1["win_rate"], "v1_pf": m1["profit_factor"], "v1_total_r": m1["total_r"],
            "v2_trades": m2["total_trades"], "v2_wr_pct": m2["win_rate"], "v2_pf": m2["profit_factor"], "v2_total_r": m2["total_r"],
        })
    coin_df = pd.DataFrame(coin_rows).sort_values("v2_pf", ascending=False)
    coin_df.to_csv(EXPORT_DIR / "04_coin_stats_2018_2026.csv", index=False, encoding="utf-8")

    # Lưu thêm metadata danh sách coin đã ghép
    pd.DataFrame(merged_info).to_csv(EXPORT_DIR / "05_merged_data_inventory.csv", index=False, encoding="utf-8")

    agg1 = compute_v2_metrics(df_v1)
    agg2 = compute_v2_metrics(df_v2)

    # Tạo file Markdown tổng hợp + Prompt mẫu để gửi thẳng cho Gemini
    md_lines = [
        "# GÓI DỮ LIỆU BACKTEST 2018 – 2026 (GHÉP TỪ `raw 2` + `raw`) CHO GEMINI",
        "",
        f"- **Ngày tạo:** {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **Tổng số coin đã ghép:** {len(merged_info)} coin",
        "- **Biểu phí áp dụng:** Bitget Futures Maker `0.02%` (Limit Entry & Limit TP) / Taker `0.05%` + `2 bps` slippage (SL Stop-Market).",
        "",
        "## 1. Tổng hợp kết quả toàn giai đoạn 2018 – 2026",
        f"- **Bản V1 Gốc (`Strategy.txt`, 15m HTF 1H):** `{agg1['total_trades']}` lệnh | Win Rate `{agg1['win_rate']}%` | PF `{agg1['profit_factor']}` | Tổng R `{agg1['total_r']:+.1f}R`",
        f"- **Bản V2 Nâng cấp (30m HTF 4H, BTC HTF, RSI Cap, Opp Wick < 0.45, ADX < 28, Partial TP 50% @ 1.5R + BE + Trail):** `{agg2['total_trades']}` lệnh | Win Rate `{agg2['win_rate']}%` | PF `{agg2['profit_factor']}` | Tổng R `{agg2['total_r']:+.1f}R`",
        "",
        "## 2. Thống kê từng năm (2018 – 2026)",
        "",
        "| Năm | V1 Lệnh | V1 WR% | V1 PF | V1 Tổng R | V2 Lệnh | V2 WR% | V2 PF | V2 Tổng R |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in yearly_rows:
        md_lines.append(
            f"| {r['year']} | {r['v1_trades']} | {r['v1_wr_pct']:.2f}% | {r['v1_pf']:.3f} | {r['v1_total_r']:+.1f}R "
            f"| {r['v2_trades']} | {r['v2_wr_pct']:.2f}% | {r['v2_pf']:.3f} | {r['v2_total_r']:+.1f}R |"
        )

    md_lines += [
        "",
        "## 3. Hướng dẫn gửi cho Gemini đọc và phân tích",
        "Tải toàn bộ 5 file trong thư mục `gemini_export/` lên Gemini (hoặc Google AI Studio), rồi dán câu lệnh gợi ý sau:",
        "```text",
        "Hãy đọc các file CSV nhật ký lệnh backtest (2018–2026) tôi vừa gửi lên:",
        "- 01_trades_v2_30m_2018_2026.csv (chiến thuật V2 nâng cấp 30m)",
        "- 02_trades_v1_15m_2018_2026.csv (chiến thuật V1 gốc 15m)",
        "- 03_yearly_stats_2018_2026.csv & 04_coin_stats_2018_2026.csv",
        "",
        "Hãy giúp tôi:",
        "1. Thống kê chi tiết tỷ lệ thắng, Profit Factor, chuỗi thua dài nhất (Max Losing Streak) theo từng năm 2018–2026 và theo từng coin.",
        "2. Tìm ra những điểm chung của các lệnh THUA nặng (dựa trên cột rsi_14, adx_14, btc_chop_4h, sl_dist_atr, opp_wick_ratio, mae_r, mfe_r).",
        "3. Đề xuất thêm bộ lọc hoặc danh sách coin tốt nhất qua đủ các chu kỳ Bull/Bear 2018–2026.",
        "```",
    ]
    (EXPORT_DIR / "00_GEMINI_PROMPT_AND_SUMMARY.md").write_text("\n".join(md_lines), encoding="utf-8")
    print(f"\nHOAN TAT! Toan bo file gui cho Gemini da luu tai: {EXPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()

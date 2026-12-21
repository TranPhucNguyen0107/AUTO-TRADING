"""
Tải bổ sung dữ liệu lịch sử 8 năm (2018-01-01 -> 2026-12-15, khung 15m) cho Top 21-40 coin Bitget:
  - 7 coin đã có 2023-2026 trong merged_2018_2026 nhưng thiếu 2018-2022:
    BCH, ETC, FET, ICP, INJ, OP, TRX
  - 5 coin Top 21-40 thanh khoản cao có lịch sử dài 2018-2026 (bổ sung cho đủ 20 coin Top 21-40 -> tổng 40 coin):
    ATOM, VET, SAND, MANA, CRV
  - 8 coin mới niêm yết từ 2023-2024 (đã có trọn lịch sử từ ngày lên sàn):
    ARB, PEPE, RENDER, SUI, TAO, TIA, WIF, WLD
Tự động gộp sạch vào data/merged_2018_2026/ và xuất reports/universe_top40_8y.json.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("dl01c", ROOT / "src" / "01c_download_2018_2022_raw2.py")
dl01c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl01c)

RAW_DIR = config.DATA_DIR / "raw"
RAW2_DIR = config.DATA_DIR / "raw 2"
MERGED_DIR = config.DATA_DIR / "merged_2018_2026"
for d in (RAW_DIR, RAW2_DIR, MERGED_DIR):
    d.mkdir(parents=True, exist_ok=True)

START_2018_MS = int(datetime(2018, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_2022_MS = int(datetime(2022, 12, 31, 23, 45, tzinfo=timezone.utc).timestamp() * 1000)
START_2023_MS = int(datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_2026_MS = int(datetime(2026, 12, 15, 23, 45, tzinfo=timezone.utc).timestamp() * 1000)

TOP21_40_BASES = [
    # 7 coin đã có 2023-2026, cần tải thêm 2018-2022
    "BCH", "ETC", "FET", "ICP", "INJ", "OP", "TRX",
    # 5 coin bổ sung đủ Top 21-40 (cần tải cả 2018-2022 và 2023-2026)
    "ATOM", "VET", "SAND", "MANA", "CRV",
    # 8 coin mới niêm yết từ 2023-2024 (đã có trọn dữ liệu trong merged_2018_2026)
    "ARB", "PEPE", "RENDER", "SUI", "TAO", "TIA", "WIF", "WLD",
]
NEED_2018_2022 = {"BCH", "ETC", "FET", "ICP", "INJ", "OP", "TRX", "ATOM", "VET", "SAND", "MANA", "CRV"}
NEED_2023_2026 = {"ATOM", "VET", "SAND", "MANA", "CRV"}


def _rows_to_df(rows: list[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].astype(np.int64)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(np.float32)
    return df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def download_one(base: str, bf_markets: dict, bs_markets: dict, bg_markets: dict) -> dict:
    fname = f"{base}_USDT_15m.parquet"
    sym_fut = f"{base}/USDT:USDT"
    sym_spot = f"{base}/USDT"

    parts: list[pd.DataFrame] = []
    merged_path = MERGED_DIR / fname
    if merged_path.exists():
        parts.append(pd.read_parquet(merged_path))

    # 1. Tải 2018-2022 nếu cần
    if base in NEED_2018_2022:
        raw2_path = RAW2_DIR / fname
        if raw2_path.exists() and len(pd.read_parquet(raw2_path)) > 5000:
            df_old = pd.read_parquet(raw2_path)
            parts.append(df_old)
        else:
            rows_fut = dl01c.fetch_range_forward("binance", "future", sym_fut, START_2018_MS, END_2022_MS, 1500, bf_markets)
            df_f = _rows_to_df(rows_fut)
            spot_end = (int(df_f["timestamp"].min()) - 15 * 60 * 1000) if len(df_f) > 0 else END_2022_MS
            rows_spot = []
            if spot_end > START_2018_MS:
                rows_spot = dl01c.fetch_range_forward("binance", "spot", sym_spot, START_2018_MS, spot_end, 1000, bs_markets)
            df_s = _rows_to_df(rows_spot)
            df_old = pd.concat([df_s, df_f], ignore_index=True).drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
            if len(df_old) > 0:
                df_old.to_parquet(raw2_path, index=False)
                parts.append(df_old)

    # 2. Tải 2023-2026 cho 5 coin mới bổ sung
    if base in NEED_2023_2026:
        raw_path = RAW_DIR / fname
        if raw_path.exists() and len(pd.read_parquet(raw_path)) > 50000:
            parts.append(pd.read_parquet(raw_path))
        else:
            # Ưu tiên Binance Futures (nhanh, limit 1500) rồi fallback Bitget Futures
            rows_2326 = dl01c.fetch_range_forward("binance", "future", sym_fut, START_2023_MS, END_2026_MS, 1500, bf_markets)
            if not rows_2326:
                rows_2326 = dl01c.fetch_range_forward("bitget", "swap", sym_fut, START_2023_MS, END_2026_MS, 200, bg_markets)
            df_new = _rows_to_df(rows_2326)
            if len(df_new) > 0:
                df_new.to_parquet(raw_path, index=False)
                parts.append(df_new)

    if not parts:
        return {"symbol": sym_fut, "bars": 0, "start": "-", "end": "-"}

    df_all = pd.concat(parts, ignore_index=True)
    df_all["timestamp"] = df_all["timestamp"].astype(np.int64)
    for c in ("open", "high", "low", "close", "volume"):
        df_all[c] = df_all[c].astype(np.float32)
    df_all = df_all.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df_all.to_parquet(merged_path, index=False)

    s_dt = pd.to_datetime(int(df_all["timestamp"].min()), unit="ms", utc=True).strftime("%Y-%m-%d")
    e_dt = pd.to_datetime(int(df_all["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d")
    print(f"  [OK] {base:6s} | {len(df_all):7,d} nen | {s_dt} -> {e_dt}", flush=True)
    return {"symbol": sym_fut, "bars": int(len(df_all)), "start": s_dt, "end": e_dt}


def main() -> None:
    print("=== TAI DU LIEU 8 NAM TOP 21-40 COIN BITGET (2018-2026, 15m) ===", flush=True)
    bf_markets = dl01c.make_ex("binance", "future").load_markets()
    bs_markets = dl01c.make_ex("binance", "spot").load_markets()
    bg_markets = dl01c.make_ex("bitget", "swap").load_markets()

    results = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(download_one, b, bf_markets, bs_markets, bg_markets): b for b in TOP21_40_BASES}
        for fut in as_completed(futs):
            b = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"  [ERR] {b}: {e}", flush=True)

    results.sort(key=lambda x: x["symbol"])
    (config.REPORTS_DIR / "universe_top21_40_8y.json").write_text(json.dumps(results, indent=2), encoding="utf-8")

    # Gộp thành danh sách chuẩn 40 coin (Top 1-20 + Top 21-40)
    u20 = json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))
    seen = {x["symbol"] for x in u20}
    u40 = list(u20) + [x for x in results if x["symbol"] not in seen and x["bars"] > 1000]
    (config.REPORTS_DIR / "universe_top40_8y.json").write_text(json.dumps(u40, indent=2), encoding="utf-8")
    print(f"=== HOAN TAT: {len(results)} coin Top 21-40 | Tong universe_top40_8y.json = {len(u40)} coin ===", flush=True)


if __name__ == "__main__":
    main()

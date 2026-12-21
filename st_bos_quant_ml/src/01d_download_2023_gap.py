"""
Tải bổ sung đoạn dữ liệu năm 2023 bị thiếu giữa `raw 2` (hết 2022-12-31) và `raw` (bắt đầu 2023-12-16):
  Khoảng tải: 2023-01-01 00:00 -> 2023-12-16 06:15 UTC
Lưu đoạn bổ sung vào `data/raw_2023_gap/`, sau đó tự động ghép liền mạch:
  `raw 2` (2018-2022) + `raw_2023_gap` (2023) + `raw` (2023-12 -> 2026-12)
vào `data/merged_2018_2026/` (0% trùng lặp, 0 NaN).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("dl01c", ROOT / "src" / "01c_download_2018_2022_raw2.py")
_dl = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dl)

make_ex = _dl.make_ex
fetch_range_forward = _dl.fetch_range_forward
to_df = _dl.to_df

RAW1_DIR = config.DATA_DIR / "raw"
RAW2_DIR = config.DATA_DIR / "raw 2"
GAP_DIR = config.DATA_DIR / "raw_2023_gap"
MERGED_DIR = config.DATA_DIR / "merged_2018_2026"

GAP_DIR.mkdir(parents=True, exist_ok=True)
MERGED_DIR.mkdir(parents=True, exist_ok=True)

START_MS = int(datetime(2023, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_MS = int(datetime(2023, 12, 16, 6, 15, tzinfo=timezone.utc).timestamp() * 1000)


def download_gap_one(fname: str, bnf_markets: dict, bns_markets: dict) -> dict:
    base = fname.replace("_USDT_15m.parquet", "")
    fut_sym = f"{base}/USDT:USDT"
    spot_sym = f"{base}/USDT"
    out_p = GAP_DIR / fname
    if out_p.exists():
        ex_df = pd.read_parquet(out_p)
        if len(ex_df) >= 33500:
            return {"file": fname, "bars_2023_gap": int(len(ex_df)), "source": "cached"}

    df = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    src = "none"

    if fut_sym in bnf_markets:
        rows = fetch_range_forward("binance", "future", fut_sym, START_MS, END_MS, limit=1500, cached_markets=bnf_markets)
        df = to_df(rows)
        if not df.empty:
            src = "binance_fut"

    if df.empty and spot_sym in bns_markets:
        rows = fetch_range_forward("binance", "spot", spot_sym, START_MS, END_MS, limit=1000, cached_markets=bns_markets)
        df = to_df(rows)
        if not df.empty:
            src = "binance_spot"

    if not df.empty:
        df = df[(df["timestamp"] >= START_MS) & (df["timestamp"] <= END_MS)].dropna().reset_index(drop=True)
        df.to_parquet(out_p, index=False)

    return {"file": fname, "bars_2023_gap": int(len(df)), "source": src}


def main() -> None:
    print("=== TAI BO SUNG DOAN THIEU 2023 (2023-01-01 -> 2023-12-16) ===", flush=True)
    all_files = sorted({p.name for p in RAW1_DIR.glob("*_15m.parquet")} | {p.name for p in RAW2_DIR.glob("*_15m.parquet")})
    bnf_markets = make_ex("binance", "future").load_markets()
    bns_markets = make_ex("binance", "spot").load_markets()

    gap_reports = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        fmap = {pool.submit(download_gap_one, fn, bnf_markets, bns_markets): fn for fn in all_files}
        for fut in as_completed(fmap):
            r = fut.result()
            gap_reports.append(r)
            print(f"  {r['file']:24s} | gap_2023={r['bars_2023_gap']:5d} nen | src={r['source']}", flush=True)

    print("\n=== GHEP LIEN MACH (raw 2 + raw_2023_gap + raw) -> data/merged_2018_2026 ===", flush=True)
    merged_summary = []
    for fn in all_files:
        parts = []
        for folder in (RAW2_DIR, GAP_DIR, RAW1_DIR):
            p = folder / fn
            if p.exists():
                parts.append(pd.read_parquet(p))
        df = pd.concat(parts, ignore_index=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
        df["timestamp"] = df["timestamp"].astype("int64")
        for c in ("open", "high", "low", "close", "volume"):
            df[c] = df[c].astype("float32")
        df.to_parquet(MERGED_DIR / fn, index=False)

        t0 = int(df["timestamp"].iloc[0])
        t1 = int(df["timestamp"].iloc[-1])
        exp = max(1, (t1 - t0) // (15 * 60 * 1000) + 1)
        miss_pct = round(max(0, exp - len(df)) / exp * 100.0, 4)
        s0 = datetime.fromtimestamp(t0 / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        s1 = datetime.fromtimestamp(t1 / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
        merged_summary.append({"file": fn, "bars": int(len(df)), "start": s0, "end": s1, "miss_pct": miss_pct})
        print(f"  {fn:24s} | {len(df):6d} nen | {s0} -> {s1} | miss={miss_pct:.3f}%", flush=True)

    with open(config.REPORTS_DIR / "merged_2018_2026_quality.json", "w", encoding="utf-8") as f:
        json.dump(merged_summary, f, indent=2, ensure_ascii=False)
    print(f"\nHOAN TAT! Da lap day du nam 2023 va ghep xong {len(merged_summary)} coin vao {MERGED_DIR}", flush=True)


if __name__ == "__main__":
    main()

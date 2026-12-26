"""
Download real 5m Futures Klines (OHLCV + taker_buy_base_volume + num_trades)
from Binance Vision (data.binance.vision) for 16 Bot Coins (2022-01 .. 2026-11).
Used strictly for 100% causal intra-M15 breakout absorption & velocity microstructure features.
"""
from __future__ import annotations

import io
import sys
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.stdout.reconfigure(encoding="utf-8")

OUT_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026\derivatives\klines_5m")
OUT_DIR.mkdir(parents=True, exist_ok=True)

COINS_16 = [
    ("BTC", "BTCUSDT"), ("ETH", "ETHUSDT"), ("SOL", "SOLUSDT"), ("BNB", "BNBUSDT"),
    ("XRP", "XRPUSDT"), ("ADA", "ADAUSDT"), ("DOGE", "DOGEUSDT"), ("LINK", "LINKUSDT"),
    ("DOT", "DOTUSDT"), ("UNI", "UNIUSDT"), ("AVAX", "AVAXUSDT"), ("BCH", "BCHUSDT"),
    ("LTC", "LTCUSDT"), ("NEAR", "NEARUSDT"), ("PEPE", "1000PEPEUSDT"), ("TRX", "TRXUSDT"),
]

MONTHS = [
    f"{yr}-{mo:02d}"
    for yr in range(2022, 2027)
    for mo in range(1, 13)
    if not (yr == 2026 and mo > 11)
]


def _fetch_month(bin_sym: str, ym: str) -> pd.DataFrame | None:
    url = f"https://data.binance.vision/data/futures/um/monthly/klines/{bin_sym}/5m/{bin_sym}-5m-{ym}.zip"
    try:
        r = requests.get(url, timeout=15)
        if r.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                df = pd.read_csv(f, header=None)
        # Drop header row if present
        if isinstance(df.iloc[0, 0], str) and not df.iloc[0, 0].isdigit():
            df = df.iloc[1:].reset_index(drop=True)
        out = pd.DataFrame({
            "ts": pd.to_numeric(df.iloc[:, 0], errors="coerce").astype("int64"),
            "open": pd.to_numeric(df.iloc[:, 1], errors="coerce").astype("float32"),
            "high": pd.to_numeric(df.iloc[:, 2], errors="coerce").astype("float32"),
            "low": pd.to_numeric(df.iloc[:, 3], errors="coerce").astype("float32"),
            "close": pd.to_numeric(df.iloc[:, 4], errors="coerce").astype("float32"),
            "vol": pd.to_numeric(df.iloc[:, 5], errors="coerce").astype("float32"),
            "trades": pd.to_numeric(df.iloc[:, 8], errors="coerce").astype("int32"),
            "taker_buy_vol": pd.to_numeric(df.iloc[:, 9], errors="coerce").astype("float32"),
        })
        return out
    except Exception:
        return None


def download_coin(base: str, bin_sym: str) -> str:
    out_pq = OUT_DIR / f"{base}_5m.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 1_000_000:
        return f"{base}: cached"
    parts = []
    with ThreadPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(_fetch_month, bin_sym, ym) for ym in MONTHS]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None and len(res) > 0:
                parts.append(res)
    if not parts:
        return f"{base}: NO DATA"
    full = pd.concat(parts, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    full.to_parquet(out_pq, index=False)
    return f"{base}: {len(full):,} bars ({len(parts)} months)"


def main():
    t0 = time.time()
    print(f"Downloading 5m klines (2022-2026) for {len(COINS_16)} Bot Coins...", flush=True)
    with ThreadPoolExecutor(max_workers=4) as ex:
        futs = {ex.submit(download_coin, b, s): b for b, s in COINS_16}
        for fut in as_completed(futs):
            print("  ", fut.result(), flush=True)
    print(f"Done in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()

"""
Tải dữ liệu lịch sử 8 năm (2018-01-01 -> 2026-12-15 01:45 UTC, khung 15m)
cho Top 41-80 Crypto trên Bitget Futures (loại trừ 40 coin đã có trong data/merged_2018_2026/),
lưu trực tiếp dạng .parquet (float32, không trùng lặp, không NaN) vào:
  data/merged_2018_2026/{BASE}_USDT_15m.parquet

Xuất kèm danh sách:
  - reports/universe_top41_80_8y.json
  - reports/universe_top80_8y.json
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("dl01c", ROOT / "src" / "01c_download_2018_2022_raw2.py")
dl01c = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dl01c)

MERGED_DIR = config.DATA_DIR / "merged_2018_2026"
MERGED_DIR.mkdir(parents=True, exist_ok=True)

TF_MS = 15 * 60 * 1000
START_MS = int(datetime(2018, 1, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
END_MS = int(datetime(2026, 12, 15, 1, 45, tzinfo=timezone.utc).timestamp() * 1000)
HISTORY_CUTOFF_STR = "2023-01"  # ưu tiên coin có lịch sử ít nhất từ <= 2022-12

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDE", "USDP", "PYUSD", "EUR", "GBP",
    "XAUT", "PAXG", "USDS", "FRAX", "SUSDE", "WBTC", "WETH", "STETH", "BETH",
    "BTCDOM", "EURC", "USD1", "RLUSD", "USDG", "CUSD", "AEUR", "USTC", "XAU", "XAG",
    "BFUSD", "RWUSD", "U", "USDD", "SUSD", "GUSD", "LUSD", "ANT",
    # Chặn nhầm các cặp cổ phiếu/ETF nếu có
    "SOXL", "SOXS", "NVDA", "TSLA", "AAPL", "MSFT", "GOOGL", "AMZN", "META", "MSTR",
    "COIN", "PLTR", "AMD", "NFLX", "BABA", "GME", "AMC", "CRCL", "HOOD", "QQQ", "SPY",
    "TQQQ", "SQQQ", "GLD", "SLV", "TLT", "INTC", "ORCL", "TSM", "AVGO", "MU", "MRVL",
    "SNDK", "SAMSUNG", "SKHY", "SKHYNIX", "KORU", "SPCX", "OPENAI", "ZHIPU", "NBIS",
}


def _rows_to_df(rows: list[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].astype(np.int64)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(np.float32)
    return df.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)


def _check_earliest(item: tuple[str, str, float, float], bs_markets: dict, bf_markets: dict) -> dict | None:
    base, bg_sym, qvol, bg_last = item
    spot_sym = f"{base}/USDT"
    fut_sym = f"{base}/USDT:USDT"
    for attempt in range(3):
        try:
            ex_s = dl01c.make_ex("binance", "spot")
            ex_s.set_markets(bs_markets)
            rows = ex_s.fetch_ohlcv(spot_sym, "1M", since=START_MS, limit=1)
            if not rows:
                return None
            # Kiểm tra Binance Futures còn đang giao dịch liên tục tới 2026-12 & cùng giá với Bitget (chống trùng ticker / delist)
            ex_f = dl01c.make_ex("binance", "future")
            ex_f.set_markets(bf_markets)
            rf = ex_f.fetch_ohlcv(fut_sym, "1d", limit=3)
            if not rf:
                return None
            last_dt = datetime.fromtimestamp(rf[-1][0] / 1000.0, tz=timezone.utc)
            bn_last = float(rf[-1][4])
            if last_dt < datetime(2026, 12, 14, tzinfo=timezone.utc):
                return None
            if bg_last > 0 and bn_last > 0 and abs(bn_last - bg_last) / bg_last > 0.15:
                return None
            dt = datetime.fromtimestamp(rows[0][0] / 1000.0, tz=timezone.utc)
            return {
                "symbol": bg_sym,
                "spot_symbol": spot_sym,
                "base": base,
                "quoteVolume24h": qvol,
                "earliest_utc": dt.strftime("%Y-%m-%d"),
                "earliest_ym": dt.strftime("%Y-%m"),
            }
        except Exception:
            time.sleep(0.5 * (attempt + 1))
    return None


def select_top41_80(bg_markets: dict, bs_markets: dict, bf_markets: dict, existing_bases: set[str]) -> list[dict]:
    bg_ex = dl01c.make_ex("bitget", "swap")
    bg_ex.set_markets(bg_markets)
    tickers = bg_ex.fetch_tickers(params={"productType": "USDT-FUTURES"})

    cands: list[tuple[str, str, float, float]] = []
    for sym, m in bg_markets.items():
        if not (m.get("swap") and m.get("linear") and m.get("quote") == "USDT" and m.get("active")):
            continue
        base = (m.get("base") or "").upper()
        if base in existing_bases or base in EXCLUDED_BASES:
            continue
        # Chỉ chọn pure crypto có mặt đồng thời trên cả Bitget Futures, Binance Spot và Binance Futures
        if (f"{base}/USDT" in bs_markets) and (f"{base}/USDT:USDT" in bf_markets):
            t = tickers.get(sym, {})
            qvol = float(t.get("quoteVolume") or 0.0)
            last_px = float(t.get("last") or 0.0)
            if qvol <= 0 and t.get("baseVolume") and last_px > 0:
                qvol = float(t["baseVolume"]) * last_px
            cands.append((base, sym, qvol, last_px))

    cands.sort(key=lambda x: x[2], reverse=True)
    print(f"Tim thay {len(cands)} cap pure crypto hop le tren Bitget + Binance Spot + Binance Futures.", flush=True)

    # Kiểm tra ngày niêm yết & tính liên tục của top 180 cặp volume cao nhất
    checked: list[dict] = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_check_earliest, item, bs_markets, bf_markets) for item in cands[:180]]
        for fut in as_completed(futs):
            res = fut.result()
            if res is not None:
                checked.append(res)

    checked.sort(key=lambda x: x["quoteVolume24h"], reverse=True)

    # Ưu tiên coin có lịch sử 2018-2022 (<= 2022-12) theo đúng thứ tự volume Bitget giảm dần
    long_hist = [x for x in checked if x["earliest_ym"] < HISTORY_CUTOFF_STR]
    print(f"So coin co lich su dai (<= 2022-12) trong top 180 vol: {len(long_hist)}", flush=True)

    selected = long_hist[:40]
    if len(selected) < 40:
        used = {x["base"] for x in selected}
        for x in checked:
            if x["base"] not in used:
                selected.append(x)
                used.add(x["base"])
            if len(selected) >= 40:
                break

    for x in selected:
        x.pop("earliest_ym", None)
    return selected


def download_one(meta: dict, bf_markets: dict, bs_markets: dict) -> dict:
    base = meta["base"]
    sym_fut = f"{base}/USDT:USDT"
    sym_spot = f"{base}/USDT"
    out_path = MERGED_DIR / f"{base}_USDT_15m.parquet"

    if out_path.exists():
        try:
            df_ex = pd.read_parquet(out_path)
            if len(df_ex) > 50000 and int(df_ex["timestamp"].max()) >= END_MS - 3600 * 1000:
                s_dt = pd.to_datetime(int(df_ex["timestamp"].min()), unit="ms", utc=True).strftime("%Y-%m-%d")
                e_dt = pd.to_datetime(int(df_ex["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d")
                print(f"  [SKIP] {base:8s} | {len(df_ex):7,d} nen | {s_dt} -> {e_dt}", flush=True)
                return {**meta, "bars": int(len(df_ex)), "start": s_dt, "end": e_dt, "status": "SKIP"}
        except Exception:
            pass

    t0 = time.time()
    # 1. Tải toàn bộ Binance Futures 15m từ 2018-01-01 -> END_MS
    rows_fut = dl01c.fetch_range_forward("binance", "future", sym_fut, START_MS, END_MS, 1500, bf_markets)
    df_f = _rows_to_df(rows_fut)

    # 2. Backfill giai đoạn sớm (trước khi Futures lên sàn) bằng Binance Spot 15m
    spot_end = (int(df_f["timestamp"].min()) - TF_MS) if len(df_f) > 0 else END_MS
    df_s = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    if spot_end > START_MS:
        rows_spot = dl01c.fetch_range_forward("binance", "spot", sym_spot, START_MS, spot_end, 1000, bs_markets)
        df_s = _rows_to_df(rows_spot)

    parts = [d for d in (df_s, df_f) if len(d) > 0]
    if not parts:
        print(f"  [MISS] {base:8s} | khong co du lieu", flush=True)
        return {**meta, "bars": 0, "start": "-", "end": "-", "status": "MISS"}

    df_all = pd.concat(parts, ignore_index=True)
    df_all["timestamp"] = df_all["timestamp"].astype(np.int64)
    for c in ("open", "high", "low", "close", "volume"):
        df_all[c] = df_all[c].astype(np.float32)
    df_all = df_all.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df_all.to_parquet(out_path, index=False)

    s_dt = pd.to_datetime(int(df_all["timestamp"].min()), unit="ms", utc=True).strftime("%Y-%m-%d")
    e_dt = pd.to_datetime(int(df_all["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d")
    elapsed = time.time() - t0
    print(f"  [OK]   {base:8s} | {len(df_all):7,d} nen | {s_dt} -> {e_dt} | {elapsed:5.1f}s (spot={len(df_s):,d}, fut={len(df_f):,d})", flush=True)
    return {**meta, "bars": int(len(df_all)), "start": s_dt, "end": e_dt, "status": "OK"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true", help="Chỉ chọn & in danh sách 40 coin, chưa tải nến")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    print("=== TAI DU LIEU 8 NAM TOP 41-80 CRYPTO BITGET (2018-01-01 -> 2026-12-15, 15m) ===", flush=True)
    u40_path = config.REPORTS_DIR / "universe_top40_8y.json"
    u40 = json.loads(u40_path.read_text(encoding="utf-8"))
    existing_bases = {x["symbol"].split(":")[0].split("/")[0].upper() for x in u40}
    print(f"Da loai tru {len(existing_bases)} coin hien co trong merged_2018_2026/.", flush=True)

    bg_markets = dl01c.make_ex("bitget", "swap").load_markets()
    bf_markets = dl01c.make_ex("binance", "future").load_markets()
    bs_markets = dl01c.make_ex("binance", "spot").load_markets()

    u41_80_path = config.REPORTS_DIR / "universe_top41_80_8y.json"
    selected = select_top41_80(bg_markets, bs_markets, bf_markets, existing_bases)
    u41_80_path.write_text(json.dumps(selected, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nDanh sach Top 41-80 ({len(selected)} coin):", flush=True)
    for idx, x in enumerate(selected, start=41):
        print(f"  {idx:2d}. {x['base']:10s} | start={x.get('earliest_utc', '-'):10s} | vol24h=${x.get('quoteVolume24h', 0):13,.0f}", flush=True)

    if args.dry_run:
        return

    print(f"\nBat dau tai {len(selected)} coin voi {args.workers} luong song song...", flush=True)
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futs = {pool.submit(download_one, m, bf_markets, bs_markets): m["base"] for m in selected}
        for fut in as_completed(futs):
            b = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"  [ERR]  {b:8s} | {e}", flush=True)
                results.append({"symbol": f"{b}/USDT:USDT", "base": b, "bars": 0, "status": f"ERR: {e}"})

    order = {x["base"]: i for i, x in enumerate(selected)}
    results.sort(key=lambda r: order.get(r.get("base", ""), 999))

    # Cập nhật metadata thực tế sau khi tải xong
    u41_80_clean = [
        {
            "symbol": r["symbol"],
            "spot_symbol": r.get("spot_symbol", f"{r['base']}/USDT"),
            "base": r["base"],
            "quoteVolume24h": r.get("quoteVolume24h", 0.0),
            "earliest_utc": r.get("start", r.get("earliest_utc", "-")),
            "bars": r.get("bars", 0),
            "start": r.get("start", "-"),
            "end": r.get("end", "-"),
        }
        for r in results
    ]
    u41_80_path.write_text(json.dumps(u41_80_clean, indent=2, ensure_ascii=False), encoding="utf-8")

    seen = {x["symbol"] for x in u40}
    u80 = list(u40) + [x for x in u41_80_clean if x["symbol"] not in seen and x["bars"] > 1000]
    u80_path = config.REPORTS_DIR / "universe_top80_8y.json"
    u80_path.write_text(json.dumps(u80, indent=2, ensure_ascii=False), encoding="utf-8")

    ok_cnt = sum(1 for r in results if r.get("status") in ("OK", "SKIP"))
    print(f"\n=== HOAN TAT: {ok_cnt}/{len(selected)} coin thanh cong | Tong universe_top80_8y.json = {len(u80)} coin ===", flush=True)


if __name__ == "__main__":
    main()

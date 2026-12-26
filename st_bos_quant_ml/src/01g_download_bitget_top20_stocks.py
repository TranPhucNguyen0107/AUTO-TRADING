"""
Tải dữ liệu lịch sử khung 15m từ 2026-08-01 00:00 UTC đến hiện tại cho
Top 20 Stock/RWA Perpetuals thanh khoản cao nhất trên Bitget Futures (USDT-FUTURES).

Lưu ý kỹ thuật:
  - Bitget Demo sandbox (PAPTRADING=1 / SUSDT-FUTURES) chỉ mở ~14 cặp RWA test và không trả nến lịch sử cho NVDA/TSLA...
  - Dữ liệu nến stock trên Bitget được lấy từ nguồn public Bitget USDT-FUTURES (khớp giá giao dịch).
  - Loại bỏ hàng hóa / kim loại quý / dầu khí / FX (XAU, XAG, XAUT, PAXG, CL, BZ, NATGAS...).
  - Lưu dạng .parquet (float32, 0 NaN, 0 trùng lặp) tại:
      data/stocks_bitget_2026_08/{BASE}_USDT_15m.parquet
  - Xuất metadata tại:
      reports/universe_top20_stocks_bitget.json
"""
from __future__ import annotations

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

OUT_DIR = config.DATA_DIR / "stocks_bitget_2026_08"
OUT_DIR.mkdir(parents=True, exist_ok=True)

START_MS = int(datetime(2026, 8, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)
TF_MS = 15 * 60 * 1000

EXCLUDED_NON_STOCK = {
    # Hàng hóa / Kim loại quý / Năng lượng / Forex / Stablecoin
    "XAU", "XAG", "XAUT", "PAXG", "CL", "BZ", "NATGAS", "USOIL", "UKOIL",
    "XPT", "XPD", "COPPER", "XCU", "NG", "XNG", "WTI", "BRENT",
    "EURUSD", "USDJPY", "GBPUSD", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD", "USDBRL",
    "USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDE", "USDP", "PYUSD", "EUR", "GBP",
    "RWATEST01",
}


def make_bitget() -> ccxt.bitget:
    return ccxt.bitget({
        "enableRateLimit": True,
        "timeout": 25000,
        "options": {"defaultType": "swap"},
    })


def select_top20_stocks(bg: ccxt.bitget, bg_markets: dict) -> list[dict]:
    tickers = bg.fetch_tickers(params={"productType": "USDT-FUTURES"})
    cands: list[dict] = []
    for sym, m in bg_markets.items():
        if not (m.get("swap") and m.get("linear") and m.get("quote") == "USDT" and m.get("active")):
            continue
        info = m.get("info", {})
        if str(info.get("isRwa", "")).upper() != "YES":
            continue
        base = (m.get("base") or "").upper()
        if base in EXCLUDED_NON_STOCK:
            continue
        open_ms = int(info.get("openTime") or 0)
        # Chỉ lấy các mã đã mở trước hoặc đúng 2026-08-01 để đủ nến từ tháng 8/2026
        if open_ms > START_MS + 7 * 86400 * 1000:
            continue
        t = tickers.get(sym, {})
        qvol = float(t.get("quoteVolume") or 0.0)
        last_px = float(t.get("last") or 0.0)
        if qvol <= 0 and t.get("baseVolume") and last_px > 0:
            qvol = float(t["baseVolume"]) * last_px
        cands.append({
            "symbol": sym,
            "bitget_id": info.get("symbol") or f"{base}USDT",
            "base": base,
            "quoteVolume24h": qvol,
            "last": last_px,
            "open_utc": datetime.fromtimestamp(open_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d") if open_ms else "-",
        })

    cands.sort(key=lambda x: x["quoteVolume24h"], reverse=True)
    return cands[:20]


def fetch_15m_backwards(bg_id: str, start_ms: int, end_ms: int) -> list[list]:
    """Dùng trực tiếp Bitget v2 history-candles đi lùi từ end_ms về start_ms."""
    ex = make_bitget()
    all_rows: list[list] = []
    cursor_end = end_ms
    prev_oldest = None

    while cursor_end > start_ms:
        data = None
        for attempt in range(5):
            try:
                resp = ex.publicMixGetV2MixMarketHistoryCandles({
                    "symbol": bg_id,
                    "productType": "USDT-FUTURES",
                    "granularity": "15m",
                    "endTime": str(cursor_end),
                    "limit": "200",
                })
                data = resp.get("data") or []
                break
            except Exception:
                time.sleep(0.5 * (attempt + 1))

        if not data:
            break

        # Bitget có thể trả ascending hoặc descending tùy version -> chuẩn hóa về int ts
        parsed = []
        for r in data:
            ts = int(r[0])
            if ts >= start_ms:
                parsed.append([ts, float(r[1]), float(r[2]), float(r[3]), float(r[4]), float(r[5])])
        oldest = min(int(r[0]) for r in data)
        if parsed:
            all_rows.extend(parsed)

        if oldest <= start_ms or (prev_oldest is not None and oldest >= prev_oldest):
            break
        prev_oldest = oldest
        cursor_end = oldest - 1

    return all_rows


def download_one(meta: dict, end_ms: int) -> dict:
    base = meta["base"]
    bg_id = meta["bitget_id"]
    out_path = OUT_DIR / f"{base}_USDT_15m.parquet"
    t0 = time.time()

    rows = fetch_15m_backwards(bg_id, START_MS, end_ms)
    if not rows:
        print(f"  [MISS] {base:10s} | khong tai duoc du lieu", flush=True)
        return {**meta, "bars": 0, "start": "-", "end": "-", "nan": 0, "dup": 0, "status": "MISS"}

    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].astype(np.int64)
    for c in ("open", "high", "low", "close", "volume"):
        df[c] = df[c].astype(np.float32)
    df = df.dropna().drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    # Chỉ giữ nến đã đóng
    df = df[df["timestamp"] + TF_MS <= end_ms].reset_index(drop=True)
    df.to_parquet(out_path, index=False)

    s_dt = pd.to_datetime(int(df["timestamp"].min()), unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
    e_dt = pd.to_datetime(int(df["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d %H:%M")
    elapsed = time.time() - t0
    print(f"  [OK]   {base:10s} | {len(df):6,d} nen | {s_dt} -> {e_dt} | {elapsed:4.1f}s", flush=True)
    return {
        **meta,
        "bars": int(len(df)),
        "start": s_dt,
        "end": e_dt,
        "nan": int(df.isna().sum().sum()),
        "dup": int(df["timestamp"].duplicated().sum()),
        "status": "OK",
    }


def main() -> None:
    print("=== TAI TOP 20 STOCK/RWA PERPETUALS BITGET FUTURES (15m, TU 2026-08-01) ===", flush=True)
    bg = make_bitget()
    bg_markets = bg.load_markets()
    try:
        end_ms = int(bg.fetch_time())
    except Exception:
        end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    end_str = datetime.fromtimestamp(end_ms / 1000.0, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    print(f"Khoang thoi gian: 2026-08-01 00:00 UTC -> {end_str}", flush=True)

    top20 = select_top20_stocks(bg, bg_markets)
    print(f"\nDanh sach Top 20 Stock/RWA ({len(top20)} ma):", flush=True)
    for i, x in enumerate(top20, 1):
        print(f"  {i:2d}. {x['base']:10s} | open={x['open_utc']:10s} | vol24h=${x['quoteVolume24h']:14,.0f}", flush=True)

    print("\nBat dau tai voi 4 luong song song...", flush=True)
    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = {pool.submit(download_one, m, end_ms): m["base"] for m in top20}
        for fut in as_completed(futs):
            b = futs[fut]
            try:
                results.append(fut.result())
            except Exception as e:
                print(f"  [ERR]  {b:10s} | {e}", flush=True)
                results.append({"base": b, "symbol": f"{b}/USDT:USDT", "bars": 0, "status": f"ERR: {e}"})

    order = {x["base"]: i for i, x in enumerate(top20)}
    results.sort(key=lambda r: order.get(r.get("base", ""), 999))

    out_json = config.REPORTS_DIR / "universe_top20_stocks_bitget.json"
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    ok = sum(1 for r in results if r.get("status") == "OK")
    tot_bars = sum(r.get("bars", 0) for r in results)
    sz_mb = sum(f.stat().st_size for f in OUT_DIR.glob("*.parquet")) / (1024 * 1024)
    print(f"\n=== HOAN TAT: {ok}/{len(top20)} ma thanh cong | Tong {tot_bars:,d} nen | {sz_mb:.2f} MB ===", flush=True)


if __name__ == "__main__":
    main()

"""
Tải dữ liệu lịch sử giai đoạn 2018-01-01 -> 2022-12-31 (khung 15m) cho Top 20 đồng Crypto
trên Bitget Futures có tồn tại lịch sử trong giai đoạn 2018-2022, lưu vào thư mục:
  data/raw 2

Nguồn ghép nối không trùng lặp (ưu tiên Futures, tự động nối Spot cho giai đoạn 2018-2019):
  1. Bitget Futures (swap) cho đoạn cuối 2022 nếu có
  2. Binance Futures (future) cho đoạn 2019/2020 -> 2022
  3. Binance Spot (spot) cho đoạn 2018-01 -> thời điểm Binance Futures mở cặp đó
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import ccxt
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("dl01", ROOT / "src" / "01_download_data.py")
_dl01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dl01)
CRYPTO_3Y_POOL = _dl01.CRYPTO_3Y_POOL
safe_symbol_filename = _dl01.safe_symbol_filename

RAW2_DIR = config.DATA_DIR / "raw 2"
RAW2_DIR.mkdir(parents=True, exist_ok=True)

TF_MS = 15 * 60 * 1000
START_DT = datetime(2018, 1, 1, 0, 0, tzinfo=timezone.utc)
END_DT = datetime(2022, 12, 31, 23, 45, tzinfo=timezone.utc)
START_MS = int(START_DT.timestamp() * 1000)
END_MS = int(END_DT.timestamp() * 1000)


def make_ex(ex_id: str, market_type: str) -> ccxt.Exchange:
    cls = getattr(ccxt, ex_id)
    return cls({
        "enableRateLimit": True,
        "timeout": 25000,
        "options": {"defaultType": market_type},
    })


def fetch_range_forward(
    ex_id: str,
    market_type: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    limit: int,
    cached_markets: dict | None = None,
) -> list[list]:
    """Tải nến 15m tiến dần từ start_ms đến end_ms (rất nhanh với Binance limit=1500/1000)."""
    ex = make_ex(ex_id, market_type)
    if cached_markets is not None:
        ex.set_markets(cached_markets)
    else:
        ex.load_markets()
    if symbol not in ex.markets:
        return []

    rows: list[list] = []
    cursor = start_ms
    retries = 0
    while cursor <= end_ms:
        try:
            batch = ex.fetch_ohlcv(symbol, timeframe="15m", since=cursor, limit=limit)
            retries = 0
        except Exception as exc:
            retries += 1
            if retries > 6:
                print(f"  [WARN] {ex_id}({market_type}) {symbol} dung tai {cursor}: {exc}", flush=True)
                break
            time.sleep(min(1.5 * retries, 8.0))
            continue

        if not batch:
            break
        batch = [r for r in batch if start_ms <= r[0] <= end_ms]
        if not batch:
            # Kiểm tra xem batch đầu tiên có vượt quá end_ms không
            break

        rows.extend(batch)
        last_ts = max(r[0] for r in batch)
        next_cursor = last_ts + TF_MS
        if next_cursor <= cursor:
            break
        cursor = next_cursor
        if last_ts >= end_ms:
            break
    return rows


def fetch_bitget_tail(symbol: str, start_ms: int, end_ms: int, cached_markets: dict | None = None) -> list[list]:
    """Tải đoạn dữ liệu có trên Bitget Futures trong [start_ms, end_ms] (lùi từ end_ms)."""
    ex = make_ex("bitget", "swap")
    if cached_markets is not None:
        ex.set_markets(cached_markets)
    else:
        ex.load_markets()
    if symbol not in ex.markets:
        return []

    rows: list[list] = []
    cursor_end = end_ms + TF_MS
    retries = 0
    while cursor_end > start_ms:
        try:
            batch = ex.fetch_ohlcv(symbol, timeframe="15m", since=None, limit=200, params={"until": cursor_end})
            retries = 0
        except Exception:
            retries += 1
            if retries > 5:
                break
            time.sleep(min(1.5 * retries, 8.0))
            continue
        if not batch:
            break
        batch = [r for r in batch if r[0] < cursor_end and r[0] >= start_ms]
        if not batch:
            break
        rows.extend(batch)
        oldest = min(r[0] for r in batch)
        if oldest >= cursor_end:
            break
        cursor_end = oldest
        if len(batch) < 40:
            break
    return rows


def to_df(rows: list[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].astype("int64")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype("float32")
    return df


def select_top20_bitget_with_2018_2022_history(
    bg_markets: dict,
    bnf_markets: dict,
    bns_markets: dict,
) -> list[dict]:
    """Lấy Top 20 coin Crypto trên Bitget Futures (theo Volume 24h) có dữ liệu trước 2023-01-01."""
    bg = make_ex("bitget", "swap")
    bg.set_markets(bg_markets)
    tickers = bg.fetch_tickers(params={"productType": "USDT-FUTURES"})

    bnf = make_ex("binance", "future")
    bnf.set_markets(bnf_markets)
    bns = make_ex("binance", "spot")
    bns.set_markets(bns_markets)

    candidates = []
    for sym, m in bg_markets.items():
        if not (m.get("swap") and m.get("linear") and m.get("quote") == "USDT" and m.get("active")):
            continue
        base = (m.get("base") or "").upper()
        if base not in CRYPTO_3Y_POOL:
            continue
        t = tickers.get(sym, {})
        qvol = float(t.get("quoteVolume") or 0.0)
        if qvol <= 0 and t.get("baseVolume") and t.get("last"):
            qvol = float(t["baseVolume"]) * float(t["last"])
        candidates.append({
            "symbol": sym,
            "spot_symbol": sym.split(":")[0],
            "base": base,
            "quoteVolume24h": qvol,
            "group": config.get_coin_group(sym),
        })

    candidates.sort(key=lambda x: x["quoteVolume24h"], reverse=True)

    selected = []
    for c in candidates:
        sym = c["symbol"]
        sp = c["spot_symbol"]
        has_hist = False
        earliest_ms = None

        if sp in bns_markets:
            try:
                b1 = bns.fetch_ohlcv(sp, "15m", since=START_MS, limit=1)
                if b1 and b1[0][0] <= END_MS:
                    has_hist = True
                    earliest_ms = b1[0][0]
            except Exception:
                pass
        if not has_hist and sym in bnf_markets:
            try:
                b2 = bnf.fetch_ohlcv(sym, "15m", since=START_MS, limit=1)
                if b2 and b2[0][0] <= END_MS:
                    has_hist = True
                    earliest_ms = b2[0][0]
            except Exception:
                pass

        if has_hist:
            c["earliest_utc"] = datetime.fromtimestamp(earliest_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
            selected.append(c)
        if len(selected) >= 20:
            break

    return selected


def download_coin_2018_2022(
    meta: dict,
    bg_markets: dict,
    bnf_markets: dict,
    bns_markets: dict,
    force: bool = False,
) -> dict:
    sym = meta["symbol"]
    sp = meta["spot_symbol"]
    fname = f"{safe_symbol_filename(sym)}_15m.parquet"
    out_path = RAW2_DIR / fname

    if out_path.exists() and not force:
        df_ex = pd.read_parquet(out_path)
        if len(df_ex) > 10000:
            return _report(sym, meta["group"], df_ex, source="cached")

    # 1. Bitget Futures phần cuối 2022 (nếu có)
    df_bg = to_df(fetch_bitget_tail(sym, START_MS, END_MS, cached_markets=bg_markets))
    sources = []
    parts = []
    if not df_bg.empty:
        sources.append("bitget_fut")
        parts.append(df_bg)
        bg_first = int(df_bg["timestamp"].iloc[0])
    else:
        bg_first = END_MS + TF_MS

    # 2. Binance Futures từ START_MS đến trước bg_first
    bnf_end = min(END_MS, bg_first - TF_MS)
    if sym in bnf_markets and bnf_end >= START_MS:
        df_bnf = to_df(fetch_range_forward("binance", "future", sym, START_MS, bnf_end, limit=1500, cached_markets=bnf_markets))
        if not df_bnf.empty:
            sources.append("binance_fut")
            parts.append(df_bnf)
            bnf_first = int(df_bnf["timestamp"].iloc[0])
        else:
            bnf_first = bnf_end + TF_MS
    else:
        bnf_first = bnf_end + TF_MS

    # 3. Binance Spot cho đoạn đầu 2018 -> trước bnf_first (vì Futures chưa ra đời ở 2018)
    bns_end = min(END_MS, bnf_first - TF_MS)
    if sp in bns_markets and bns_end >= START_MS:
        df_bns = to_df(fetch_range_forward("binance", "spot", sp, START_MS, bns_end, limit=1000, cached_markets=bns_markets))
        if not df_bns.empty:
            sources.append("binance_spot")
            parts.append(df_bns)

    if parts:
        # Ưu tiên giữ theo thứ tự: bitget_fut -> binance_fut -> binance_spot khi trùng timestamp
        df = pd.concat(list(reversed(parts)), ignore_index=True)
        df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp")
        df = df[(df["timestamp"] >= START_MS) & (df["timestamp"] <= END_MS)].dropna().reset_index(drop=True)
        df.to_parquet(out_path, index=False)
    else:
        df = pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])

    return _report(sym, meta["group"], df, source="+".join(sources) if sources else "none")


def _report(sym: str, group: str, df: pd.DataFrame, source: str) -> dict:
    if df.empty:
        return {"symbol": sym, "group": group, "source": source, "bars": 0, "start_utc": None, "end_utc": None, "coverage_days": 0.0, "missing_pct": 100.0, "status": "EMPTY"}
    t0, t1 = int(df["timestamp"].iloc[0]), int(df["timestamp"].iloc[-1])
    exp = max(1, int((t1 - t0) // TF_MS) + 1)
    miss_pct = round(max(0, exp - len(df)) / exp * 100.0, 4)
    days = round((t1 - t0) / (86400 * 1000), 1)
    return {
        "symbol": sym,
        "file": f"{safe_symbol_filename(sym)}_15m.parquet",
        "group": group,
        "source": source,
        "bars": int(len(df)),
        "start_utc": datetime.fromtimestamp(t0 / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "end_utc": datetime.fromtimestamp(t1 / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "coverage_days": days,
        "missing_pct": miss_pct,
        "status": "PASS" if miss_pct < 0.5 else "PARTIAL",
    }


def main() -> None:
    check_only = "--check-only" in sys.argv
    force = "--force" in sys.argv
    print("=== TAI DU LIEU 2018-2022 (15M) TOP 20 COIN BITGET -> data/raw 2 ===", flush=True)
    print(f"Thu muc luu : {RAW2_DIR}", flush=True)
    print(f"Khoang thoi gian: {START_DT.strftime('%Y-%m-%d %H:%M')} -> {END_DT.strftime('%Y-%m-%d %H:%M')} UTC", flush=True)

    bg_markets = make_ex("bitget", "swap").load_markets()
    bnf_markets = make_ex("binance", "future").load_markets()
    bns_markets = make_ex("binance", "spot").load_markets()

    universe = select_top20_bitget_with_2018_2022_history(bg_markets, bnf_markets, bns_markets)
    print(f"Top 20 coin Bitget co lich su 2018-2022 ({len(universe)} coin):", flush=True)
    for idx, c in enumerate(universe, 1):
        print(f"  {idx:2d}. {c['symbol']:18s} | earliest={c['earliest_utc']} | vol24h=${c['quoteVolume24h']:,.0f}", flush=True)

    with open(config.REPORTS_DIR / "universe_top20_2018_2022.json", "w", encoding="utf-8") as f:
        json.dump(universe, f, indent=2, ensure_ascii=False)

    if check_only:
        return

    results = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        fmap = {
            pool.submit(download_coin_2018_2022, meta, bg_markets, bnf_markets, bns_markets, force): meta["symbol"]
            for meta in universe
        }
        for fut in as_completed(fmap):
            sym = fmap[fut]
            try:
                rep = fut.result()
            except Exception as exc:
                rep = {"symbol": sym, "status": f"ERROR: {exc}", "bars": 0, "missing_pct": 100.0}
            results.append(rep)
            print(
                f"  [{rep.get('status'):7s}] {sym:18s} | bars={rep.get('bars', 0):6d} | "
                f"{rep.get('start_utc')} -> {rep.get('end_utc')} | miss={rep.get('missing_pct', 0):.3f}% | src={rep.get('source')}",
                flush=True,
            )

    order = {u["symbol"]: idx for idx, u in enumerate(universe)}
    results.sort(key=lambda r: order.get(r["symbol"], 999))
    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "folder": str(RAW2_DIR),
        "start_utc": START_DT.strftime("%Y-%m-%d %H:%M"),
        "end_utc": END_DT.strftime("%Y-%m-%d %H:%M"),
        "total_coins": len(results),
        "passed_coins": sum(1 for r in results if r.get("status") == "PASS"),
        "coins": results,
    }
    with open(config.REPORTS_DIR / "data_quality_raw2_2018_2022.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nHoan tat tai du lieu 2018-2022 vao data/raw 2: {summary['passed_coins']}/{summary['total_coins']} coin PASS.", flush=True)


if __name__ == "__main__":
    main()

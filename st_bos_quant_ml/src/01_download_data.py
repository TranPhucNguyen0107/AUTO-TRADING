"""
Giai đoạn 1: Tự động lấy Top 20 USDT-M Perpetual trên Bitget Futures
và tải 36 tháng (3 năm) dữ liệu nến 15m dạng .parquet (float32).
Có hỗ trợ tải song song, retry rate-limit, kiểm tra chất lượng dữ liệu,
và tự động backfill phần lịch sử đầu từ Binance Futures nếu Bitget bị giới hạn độ sâu lịch sử.
"""
from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

import ccxt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

EXCLUDED_BASES = {
    "USDC", "FDUSD", "TUSD", "DAI", "BUSD", "USDE", "USDP", "PYUSD", "EUR", "GBP", "XAUT", "PAXG"
}
TF_MS = 15 * 60 * 1000  # 15m in ms


def safe_symbol_filename(symbol: str) -> str:
    return symbol.split(":")[0].replace("/", "_")


def create_exchange(exchange_id: str) -> ccxt.Exchange:
    cls = getattr(ccxt, exchange_id)
    opts = {"defaultType": "swap"}
    if exchange_id == "binance":
        opts["defaultType"] = "future"
    return cls({
        "enableRateLimit": True,
        "timeout": 25000,
        "options": opts,
    })


# Rổ 50+ đồng Crypto Futures thanh khoản lớn có đủ lịch sử 3 năm trên Bitget/Binance
# (Lọc bỏ cổ phiếu/ETF/vàng TradFi như SOXL, NVDA, TQQQ, QQQ, XAU, XAG và coin mới < 3 năm)
CRYPTO_3Y_POOL = {
    "BTC", "ETH", "SOL", "XRP", "DOGE", "BNB", "ADA", "SUI", "LINK", "AVAX",
    "LTC", "DOT", "NEAR", "UNI", "ARB", "OP", "APT", "ATOM", "ETC", "BCH",
    "TRX", "AAVE", "FIL", "ICP", "INJ", "SEI", "TIA", "TON", "HBAR", "XLM",
    "ALGO", "VET", "STX", "IMX", "GRT", "MKR", "RUNE", "FTM", "S", "PEPE",
    "1000PEPE", "SHIB", "1000SHIB", "WIF", "BONK", "1000BONK", "ORDI", "ZEC",
    "CRV", "LDO", "PENDLE", "WLD", "GALA", "SAND", "MANA", "AXS", "APE", "CHZ",
    "DYDX", "ENS", "JTO", "PYTH", "RENDER", "FET", "TAO", "KAS", "FLOKI",
}


def fetch_top20_bitget_symbols(
    top_n: int = config.TOP_N_COINS,
    bg_markets: dict | None = None,
    bn_markets: dict | None = None,
) -> list[dict]:
    """Lấy Top N cặp CRYPTO USDT-M Perpetual theo khối lượng 24h trên Bitget Futures (đủ lịch sử 3 năm)."""
    ex = create_exchange("bitget")
    markets = bg_markets if bg_markets is not None else ex.load_markets()
    tickers = ex.fetch_tickers(params={"productType": "USDT-FUTURES"})

    candidates = []
    for sym, m in markets.items():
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
            "base": base,
            "quoteVolume24h": qvol,
            "last": float(t.get("last") or 0.0),
            "group": config.get_coin_group(sym),
            "tick_size": float(m.get("precision", {}).get("price") or 0.0),
        })

    candidates.sort(key=lambda x: x["quoteVolume24h"], reverse=True)
    top = candidates[:top_n]

    # Đảm bảo BTC/USDT:USDT luôn có mặt để làm đặc trưng bối cảnh BTC
    if not any(c["symbol"] == "BTC/USDT:USDT" for c in top):
        btc = next((c for c in candidates if c["symbol"] == "BTC/USDT:USDT"), None)
        if btc:
            top = [btc] + top[: top_n - 1]

    return top


def _fetch_ohlcv_backwards(
    exchange_id: str,
    symbol: str,
    start_ms: int,
    end_ms: int,
    limit: int = 200,
    cached_markets: dict | None = None,
) -> list[list]:
    """Tải nến 15m lùi dần từ end_ms về start_ms (tương thích tốt với Bitget history-candles & Binance)."""
    ex = create_exchange(exchange_id)
    if cached_markets is not None:
        ex.set_markets(cached_markets)
    else:
        ex.load_markets()
    if symbol not in ex.markets:
        return []

    all_rows: list[list] = []
    cursor_end = end_ms
    retries = 0
    max_retries = 6

    while cursor_end > start_ms:
        try:
            if exchange_id == "bitget":
                # Bitget v2 history-candles nhận until/endTime (ms) và trả về tối đa 200 nến trước cursor_end
                batch = ex.fetch_ohlcv(
                    symbol,
                    timeframe=config.TIMEFRAME,
                    since=None,
                    limit=limit,
                    params={"until": cursor_end},
                )
            else:
                # Binance Futures hỗ trợ limit=1500
                since_val = max(start_ms, cursor_end - limit * TF_MS)
                batch = ex.fetch_ohlcv(
                    symbol,
                    timeframe=config.TIMEFRAME,
                    since=since_val,
                    limit=limit,
                )
            retries = 0
        except Exception as exc:
            retries += 1
            if retries > max_retries:
                print(f"  [WARN] {exchange_id} {symbol} dừng sớm tại {cursor_end}: {exc}", flush=True)
                break
            time.sleep(min(1.5 * retries, 8.0))
            continue

        if not batch:
            break

        # Lọc đúng khoảng và chống lặp vô hạn
        batch = [row for row in batch if row[0] < cursor_end]
        if not batch:
            break

        all_rows.extend(batch)
        oldest_ts = min(r[0] for r in batch)
        if oldest_ts >= cursor_end:
            break
        cursor_end = oldest_ts

        # Nếu batch trả về quá ít so với limit -> đã chạm đáy lịch sử niêm yết
        if len(batch) < max(10, limit // 5):
            break

    return all_rows


def _rows_to_df(rows: list[list]) -> pd.DataFrame:
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    df["timestamp"] = df["timestamp"].astype("int64")
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = df[col].astype("float32")
    return df


def download_symbol(
    meta: dict,
    start_ms: int,
    end_ms: int,
    force: bool = False,
    bg_markets: dict | None = None,
    bn_markets: dict | None = None,
) -> dict:
    symbol = meta["symbol"]
    fname = safe_symbol_filename(symbol)
    out_path = config.RAW_DIR / f"{fname}_15m.parquet"

    if out_path.exists() and not force:
        df_existing = pd.read_parquet(out_path)
        if len(df_existing) > 85000:
            return _quality_report(symbol, meta["group"], df_existing, start_ms, end_ms, source="cached")

    # 1. Tải ưu tiên từ Bitget Futures
    bitget_rows = _fetch_ohlcv_backwards("bitget", symbol, start_ms, end_ms, limit=200, cached_markets=bg_markets)
    df_bg = _rows_to_df(bitget_rows)
    source = "bitget"

    # 2. Nếu Bitget thiếu lịch sử đầu của 3 năm (> 7 ngày thiếu ở đầu), tự động backfill phần đầu từ Binance Futures
    need_backfill = df_bg.empty or (int(df_bg["timestamp"].iloc[0]) - start_ms > 7 * 86400 * 1000)
    if need_backfill:
        bf_end = int(df_bg["timestamp"].iloc[0]) if not df_bg.empty else end_ms
        bin_rows = _fetch_ohlcv_backwards("binance", symbol, start_ms, bf_end, limit=1500, cached_markets=bn_markets)
        df_bn = _rows_to_df(bin_rows)
        if not df_bn.empty:
            if df_bg.empty:
                df = df_bn
                source = "binance_fallback"
            else:
                df = pd.concat([df_bn, df_bg], ignore_index=True)
                df = df.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
                source = "bitget+binance_backfill"
        else:
            df = df_bg
    else:
        df = df_bg

    # Cắt đúng khung start_ms..end_ms và loại NaN
    if not df.empty:
        df = df[(df["timestamp"] >= start_ms) & (df["timestamp"] <= end_ms)].copy()
        df = df.dropna(subset=["open", "high", "low", "close", "volume"]).reset_index(drop=True)
        df.to_parquet(out_path, index=False)

    return _quality_report(symbol, meta["group"], df, start_ms, end_ms, source=source)


def _quality_report(symbol: str, group: str, df: pd.DataFrame, start_ms: int, end_ms: int, source: str) -> dict:
    if df.empty:
        return {
            "symbol": symbol,
            "file": f"{safe_symbol_filename(symbol)}_15m.parquet",
            "group": group,
            "source": source,
            "bars": 0,
            "start_utc": None,
            "end_utc": None,
            "coverage_days": 0.0,
            "missing_pct": 100.0,
            "nan_count": 0,
            "dup_count": 0,
            "status": "FAILED",
        }

    ts = df["timestamp"].values
    t0, t1 = int(ts[0]), int(ts[-1])
    expected_in_span = max(1, int((t1 - t0) // TF_MS) + 1)
    missing_in_span = max(0, expected_in_span - len(df))
    missing_pct = round(missing_in_span / expected_in_span * 100.0, 4)
    coverage_days = round((t1 - t0) / (86400 * 1000), 1)

    return {
        "symbol": symbol,
        "file": f"{safe_symbol_filename(symbol)}_15m.parquet",
        "group": group,
        "source": source,
        "bars": int(len(df)),
        "start_utc": datetime.fromtimestamp(t0 / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "end_utc": datetime.fromtimestamp(t1 / 1000, tz=timezone.utc).strftime("%Y-%m-%d %H:%M"),
        "coverage_days": coverage_days,
        "missing_pct": missing_pct,
        "nan_count": int(df.isna().sum().sum()),
        "dup_count": int(df["timestamp"].duplicated().sum()),
        "status": "PASS" if (missing_pct < 0.5 and len(df) >= 20000) else "PARTIAL",
    }


def main(force: bool = False) -> None:
    print(f"=== GIAI DOAN 1: TAI DU LIEU 3 NAM 15M - TOP {config.TOP_N_COINS} BITGET FUTURES ===", flush=True)

    bg_ex = create_exchange("bitget")
    bn_ex = create_exchange("binance")
    bg_markets = None
    bn_markets = None

    # Lấy giờ chuẩn từ server sàn Bitget để tránh lệch đồng hồ máy
    try:
        server_ms = bg_ex.fetch_time()
        now_utc = datetime.fromtimestamp(server_ms / 1000, tz=timezone.utc).replace(second=0, microsecond=0)
    except Exception:
        now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    minute_floor = (now_utc.minute // 15) * 15
    end_dt = now_utc.replace(minute=minute_floor)
    start_dt = end_dt - timedelta(days=365 * 3)  # Đúng 3 năm (1095 ngày)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    print(f"Khoang thoi gian: {start_dt.strftime('%Y-%m-%d %H:%M')} -> {end_dt.strftime('%Y-%m-%d %H:%M')} UTC", flush=True)

    try:
        bn_markets = bn_ex.load_markets()
    except Exception:
        bn_markets = None

    try:
        bg_markets = bg_ex.load_markets()
        universe = fetch_top20_bitget_symbols(config.TOP_N_COINS, bg_markets=bg_markets, bn_markets=bn_markets)
        print(f"Da lay thanh cong Top {len(universe)} cap CRYPTO tren Bitget Futures theo Volume 24h.", flush=True)
    except Exception as exc:
        print(f"[WARN] Khong lay duoc danh sach dong tu Bitget ({exc}), dung danh sach mac dinh.", flush=True)
        universe = [
            {"symbol": s, "base": s.split("/")[0], "quoteVolume24h": 0.0, "last": 0.0, "group": config.get_coin_group(s), "tick_size": 0.0}
            for s in config.DEFAULT_TOP20_SYMBOLS
        ]

    with open(config.REPORTS_DIR / "universe_top20.json", "w", encoding="utf-8") as f:
        json.dump(universe, f, indent=2, ensure_ascii=False)

    results = []
    # Tải song song 5 luồng để tăng tốc nhưng vẫn tôn trọng rate limit
    with ThreadPoolExecutor(max_workers=5) as pool:
        future_map = {
            pool.submit(download_symbol, meta, start_ms, end_ms, force, bg_markets, bn_markets): meta["symbol"]
            for meta in universe
        }
        for fut in as_completed(future_map):
            sym = future_map[fut]
            try:
                rep = fut.result()
            except Exception as exc:
                rep = {"symbol": sym, "status": f"ERROR: {exc}", "bars": 0, "missing_pct": 100.0}
            results.append(rep)
            print(
                f"  [{rep.get('status'):7s}] {sym:18s} | bars={rep.get('bars', 0):7d} | "
                f"days={rep.get('coverage_days', 0):6.1f} | miss={rep.get('missing_pct', 0):.3f}% | "
                f"src={rep.get('source', '-')}",
                flush=True,
            )

    # Sắp xếp lại theo đúng thứ tự Top 20
    order = {u["symbol"]: idx for idx, u in enumerate(universe)}
    results.sort(key=lambda r: order.get(r["symbol"], 999))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "timeframe": config.TIMEFRAME,
        "years": 3,
        "start_utc": start_dt.strftime("%Y-%m-%d %H:%M"),
        "end_utc": end_dt.strftime("%Y-%m-%d %H:%M"),
        "total_coins": len(results),
        "passed_coins": sum(1 for r in results if r.get("status") == "PASS"),
        "coins": results,
    }
    with open(config.REPORTS_DIR / "data_quality.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nHoan tat tai du lieu: {summary['passed_coins']}/{summary['total_coins']} coin dat chuan PASS.", flush=True)


if __name__ == "__main__":
    force_flag = "--force" in sys.argv
    main(force=force_flag)

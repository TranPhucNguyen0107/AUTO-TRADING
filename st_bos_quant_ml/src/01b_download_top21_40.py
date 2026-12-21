"""
Tải dữ liệu 3 năm (36 tháng) khung 15m cho nhóm Top 21-40 Crypto trên Bitget Futures
(loại trừ 20 coin đã tải trong reports/universe_top20.json), lưu vào data/raw/{symbol}_15m.parquet.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("dl01", ROOT / "src" / "01_download_data.py")
_dl01 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_dl01)
CRYPTO_3Y_POOL = _dl01.CRYPTO_3Y_POOL
create_exchange = _dl01.create_exchange
download_symbol = _dl01.download_symbol


def fetch_top21_40_bitget(existing_symbols: set[str], bg_markets: dict) -> list[dict]:
    ex = create_exchange("bitget")
    ex.set_markets(bg_markets)
    tickers = ex.fetch_tickers(params={"productType": "USDT-FUTURES"})

    candidates = []
    for sym, m in bg_markets.items():
        if not (m.get("swap") and m.get("linear") and m.get("quote") == "USDT" and m.get("active")):
            continue
        if sym in existing_symbols:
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
    return candidates[:20]


def main() -> None:
    print("=== TAI DU LIEU 3 NAM 15M: TOP 21-40 CRYPTO BITGET FUTURES ===", flush=True)
    top20_path = config.REPORTS_DIR / "universe_top20.json"
    top20 = json.loads(top20_path.read_text(encoding="utf-8")) if top20_path.exists() else []
    existing_syms = {u["symbol"] for u in top20}

    bg_ex = create_exchange("bitget")
    bn_ex = create_exchange("binance")

    try:
        server_ms = bg_ex.fetch_time()
        now_utc = datetime.fromtimestamp(server_ms / 1000, tz=timezone.utc).replace(second=0, microsecond=0)
    except Exception:
        now_utc = datetime.now(timezone.utc).replace(second=0, microsecond=0)

    minute_floor = (now_utc.minute // 15) * 15
    end_dt = now_utc.replace(minute=minute_floor)
    start_dt = end_dt - timedelta(days=365 * 3)
    start_ms = int(start_dt.timestamp() * 1000)
    end_ms = int(end_dt.timestamp() * 1000)
    print(f"Khoang thoi gian: {start_dt.strftime('%Y-%m-%d %H:%M')} -> {end_dt.strftime('%Y-%m-%d %H:%M')} UTC", flush=True)

    bg_markets = bg_ex.load_markets()
    try:
        bn_markets = bn_ex.load_markets()
    except Exception:
        bn_markets = None

    top21_40 = fetch_top21_40_bitget(existing_syms, bg_markets)
    print(f"Da chon Top 21-40 ({len(top21_40)} coin): {[u['base'] for u in top21_40]}", flush=True)

    with open(config.REPORTS_DIR / "universe_top21_40.json", "w", encoding="utf-8") as f:
        json.dump(top21_40, f, indent=2, ensure_ascii=False)
    with open(config.REPORTS_DIR / "universe_top40.json", "w", encoding="utf-8") as f:
        json.dump(top20 + top21_40, f, indent=2, ensure_ascii=False)

    results = []
    with ThreadPoolExecutor(max_workers=5) as pool:
        fmap = {
            pool.submit(download_symbol, meta, start_ms, end_ms, False, bg_markets, bn_markets): meta["symbol"]
            for meta in top21_40
        }
        for fut in as_completed(fmap):
            sym = fmap[fut]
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

    order = {u["symbol"]: idx for idx, u in enumerate(top21_40)}
    results.sort(key=lambda r: order.get(r["symbol"], 999))

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "range": "Top 21-40",
        "timeframe": config.TIMEFRAME,
        "years": 3,
        "start_utc": start_dt.strftime("%Y-%m-%d %H:%M"),
        "end_utc": end_dt.strftime("%Y-%m-%d %H:%M"),
        "total_coins": len(results),
        "passed_coins": sum(1 for r in results if r.get("status") == "PASS"),
        "coins": results,
    }
    with open(config.REPORTS_DIR / "data_quality_21_40.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"\nHoan tat tai Top 21-40: {summary['passed_coins']}/{summary['total_coins']} coin dat chuan PASS.", flush=True)


if __name__ == "__main__":
    main()

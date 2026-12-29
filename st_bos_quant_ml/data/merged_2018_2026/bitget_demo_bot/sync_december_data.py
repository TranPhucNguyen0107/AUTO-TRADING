"""
Sync latest real 15m OHLCV candles from Bitget Futures public API for the 8 active coins,
update the 8 local *_USDT_15m.parquet files up to NOW, rebuild preview_month_history.json
(deduplicated against live bot_state.json history so there are ZERO duplicate trades),
and refresh preview_8y_stats.json + preview_8y_stats_lm.json up to today!
"""
from __future__ import annotations

import json
import os
import sys
import time
from datetime import datetime, timezone, timedelta
from pathlib import Path

import ccxt
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

BOT_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026\bitget_demo_bot")
DATA_DIR = BOT_DIR.parent
sys.path.insert(0, str(BOT_DIR))

from config import load_strategy_config
from backtest_engine import DEFAULT_COINS_16, run_interactive_backtest, _run_single_coin, _PARQUET_CACHE, _IND_CACHE

VN_TZ = timezone(timedelta(hours=7))


def fetch_bitget_15m_since(ex: ccxt.bitget, sym: str, since_ms: int, end_ms: int) -> pd.DataFrame:
    rows = []
    cur = since_ms
    while cur < end_ms:
        batch = ex.fetch_ohlcv(sym, timeframe="15m", since=cur, limit=200)
        if not batch:
            break
        rows.extend(batch)
        last_ts = int(batch[-1][0])
        if last_ts <= cur:
            break
        cur = last_ts + 900_000
        if len(batch) < 200:
            break
        time.sleep(0.08)
    if not rows:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(rows, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df["timestamp"] = df["timestamp"].astype("int64")
    # Drop still-open current candle
    now_bar_open = (end_ms // 900_000) * 900_000
    df = df[df["timestamp"] < now_bar_open]
    return df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)


def atomic_write_json(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".sync.tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def main():
    t0 = time.time()
    print("=== SYNC LATEST BITGET 15m DATA + BACKFILL DECEMBER K6-E5 TRADES (8 COINS) ===", flush=True)
    ex = ccxt.bitget({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    now_ms = int(time.time() * 1000)

    # 1. Fetch & append new 15m candles into the 8 local parquet files
    for sym in DEFAULT_COINS_16:
        base = sym.split("/")[0]
        pq = DATA_DIR / f"{base}_USDT_15m.parquet"
        old = pd.read_parquet(pq)
        old.rename(columns={c: c.lower() for c in old.columns}, inplace=True)
        if pd.api.types.is_datetime64_any_dtype(old["timestamp"]):
            old["timestamp"] = old["timestamp"].astype("int64") // 10**6
        old_max = int(old["timestamp"].max())
        new_df = fetch_bitget_15m_since(ex, sym, old_max + 900_000, now_ms)
        if len(new_df) > 0:
            merged = pd.concat([old[["timestamp", "open", "high", "low", "close", "volume"]], new_df], ignore_index=True)
            merged = merged.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
            merged.to_parquet(pq, index=False)
            new_max_str = pd.to_datetime(int(merged["timestamp"].max()), unit="ms", utc=True).strftime("%Y-%m-%d %H:%M UTC")
            print(f"  [CANDLES] {base:<5}: +{len(new_df):4d} bars -> latest {new_max_str}", flush=True)
        else:
            old_max_str = pd.to_datetime(old_max, unit="ms", utc=True).strftime("%Y-%m-%d %H:%M UTC")
            print(f"  [CANDLES] {base:<5}: up-to-date ({old_max_str})", flush=True)

    # Clear backtest_engine RAM caches so it reads freshly updated parquets
    _PARQUET_CACHE.clear()
    _IND_CACHE.clear()

    # 2. Run exact K6-E5 backtest with current strategy_settings.json to get all December trades
    cfg = load_strategy_config()
    dec_start_ms = int(datetime(2026, 12, 1, 0, 0, tzinfo=timezone.utc).timestamp() * 1000)

    # Load existing live history from bot_state.json for exact deduplication
    bs_path = BOT_DIR / "bot_state.json"
    live_hist = []
    if bs_path.exists():
        bs = json.loads(bs_path.read_text(encoding="utf-8"))
        live_hist = [h for h in bs.get("history", []) if h.get("symbol") in DEFAULT_COINS_16]

    def _parse_vn_ts(s: str) -> int:
        try:
            dt = datetime.strptime(str(s)[:16], "%Y-%m-%d %H:%M").replace(tzinfo=VN_TZ)
            return int(dt.timestamp() * 1000)
        except Exception:
            return 0

    live_keys = [
        (str(h.get("symbol")), str(h.get("side", "")).lower(), _parse_vn_ts(h.get("closed_at", "")))
        for h in live_hist
    ]

    def _is_dup_with_live(sym: str, side: str, exit_ms: int) -> bool:
        for l_sym, l_side, l_ts in live_keys:
            if l_sym == sym and l_side == side and abs(l_ts - exit_ms) <= 3 * 3_600_000:
                return True
        return False

    dec_preview = []
    tot_dec_all = 0
    for sym in DEFAULT_COINS_16:
        trades = _run_single_coin(sym, cfg)
        for tr in trades:
            ex_ts = int(tr["exit_ts"])
            if ex_ts < dec_start_ms:
                continue
            tot_dec_all += 1
            if _is_dup_with_live(sym, tr["side"], ex_ts):
                continue
            r_val = round(float(tr["r"]), 2)
            # Classify exit reason cleanly
            if r_val <= -0.5:
                reason = "SL gốc (K6-E5)"
            elif r_val < 0.5:
                reason = "Hòa vốn BE / TD 4h"
            else:
                reason = "Trailing Khóa Kép 2H"
            closed_vn = datetime.fromtimestamp(ex_ts / 1000.0, tz=VN_TZ).strftime("%Y-%m-%d %H:%M")
            dec_preview.append({
                "symbol": sym,
                "side": tr["side"],
                "entry_price": round(float(tr.get("entry_price", 0.0)), 6),
                "exit_price": round(float(tr.get("exit_price", 0.0)), 6),
                "r_multiple": r_val,
                "gross_r": round(float(tr.get("gross_r", r_val)), 2),
                "fee_r": round(float(tr.get("fee_r", 0.0)), 2),
                "reason": reason,
                "closed_at": closed_vn,
                "is_preview": True,
            })

    dec_preview.sort(key=lambda x: x["closed_at"])
    pm_path = BOT_DIR / "preview_month_history.json"
    atomic_write_json(pm_path, dec_preview)
    tot_r_prev = sum(x["r_multiple"] for x in dec_preview)
    print(
        f"\n[DECEMBER BACKFILL] Total K6-E5 Dec trades={tot_dec_all} | Live already recorded={len(live_hist)} | "
        f"Added to preview_month_history.json={len(dec_preview)} (Net {tot_r_prev:+.2f}R)",
        flush=True,
    )
    if dec_preview:
        print(f"  Range: {dec_preview[0]['closed_at']} -> {dec_preview[-1]['closed_at']}", flush=True)

    # 3. Also refresh preview_8y_stats.json (BASE) and preview_8y_stats_lm.json (ML) up to today!
    from dataclasses import replace
    cfg_off = replace(cfg, use_lm_filter=False)
    res_off = run_interactive_backtest(cfg_off, DEFAULT_COINS_16)
    atomic_write_json(BOT_DIR / "preview_8y_stats.json", res_off)
    print(f"[8Y BASE UPDATED] trades={res_off['total_trades']} | R={res_off['total_r']:+.2f}R | PF={res_off['profit_factor']:.2f}", flush=True)

    cfg_on = replace(cfg, use_lm_filter=True)
    res_on = run_interactive_backtest(cfg_on, DEFAULT_COINS_16)
    atomic_write_json(BOT_DIR / "preview_8y_stats_lm.json", res_on)
    print(f"[8Y ML   UPDATED] trades={res_on['total_trades']} | R={res_on['total_r']:+.2f}R | PF={res_on['profit_factor']:.2f}", flush=True)
    print(f"\n[DONE] Completed full December & 8Y sync in {time.time()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()

"""
Cào tự động dữ liệu Alpha Mục 1 (Miễn phí 100%, không cần API key, lịch sử 2018-2026):
  1. Deribit BTC & ETH DVOL (Implied Volatility Index 1h, 2021-2026) -> chế độ Market Maker / Options
  2. Coinbase BTC-USD 1h (2018-2026) -> tính Coinbase Premium Index (BTC-USD Coinbase vs BTC-USDT Binance)
  3. Bybit BTCUSDT & ETHUSDT Funding History (2020-2026) -> Cross-Exchange Funding Spread (Binance vs Bybit)
  4. Cross-Market Macro (NDX/QQQ, DXY, VIX, US10Y, Gold 2018-2026) -> Risk-On / Risk-Off regime

Lưu gọn vào: derivatives/external_alpha_v5/
"""
from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
OUT_DIR = DATA_DIR / "derivatives" / "external_alpha_v5"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def make_session(pool: int = 32) -> requests.Session:
    s = requests.Session()
    ad = HTTPAdapter(pool_connections=pool, pool_maxsize=pool, max_retries=3)
    s.mount("https://", ad)
    s.headers.update({"User-Agent": "Mozilla/5.0 QuantResearch/5.0"})
    return s


# -----------------------------------------------------------------------------
# 1. Deribit BTC & ETH DVOL (Implied Volatility Index, 1h resolution, 2021-2026)
# -----------------------------------------------------------------------------
def download_deribit_dvol(session: requests.Session, currency: str = "BTC") -> pd.DataFrame:
    out_pq = OUT_DIR / f"deribit_dvol_{currency}_1h.parquet"
    url = "https://www.deribit.com/api/v2/public/get_volatility_index_data"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    start_ms = int(datetime(2021, 3, 1, tzinfo=timezone.utc).timestamp() * 1000)

    rows = []
    cur_end = end_ms
    # Deribit returns up to 1000 hourly bars per call (~41 days), walk backwards
    for _ in range(120):
        cur_start = max(start_ms, cur_end - 950 * 3_600_000)
        try:
            r = session.get(
                url,
                params={"currency": currency, "start_timestamp": cur_start, "end_timestamp": cur_end, "resolution": "3600"},
                timeout=15,
            )
            if r.status_code != 200:
                break
            js = r.json()
            data = (js.get("result") or {}).get("data") or []
            if not data:
                break
            rows.extend(data)
            earliest = int(data[0][0])
            if earliest <= start_ms or earliest >= cur_end:
                break
            cur_end = earliest - 1
        except Exception:
            break

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close"])
    df["ts"] = df["ts"].astype(np.int64)
    df[f"dvol_{currency.lower()}"] = df["close"].astype(np.float64)
    df = df[["ts", f"dvol_{currency.lower()}"]].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    print(f"  [DERIBIT DVOL {currency}] {len(df):,} hourly rows ({pd.to_datetime(df['ts'].iloc[0], unit='ms', utc=True).strftime('%Y-%m-%d')} .. {pd.to_datetime(df['ts'].iloc[-1], unit='ms', utc=True).strftime('%Y-%m-%d')})", flush=True)
    return df


# -----------------------------------------------------------------------------
# 2. Coinbase BTC-USD 1h Candles (2018-2026) -> Coinbase Premium Index
# -----------------------------------------------------------------------------
def _fetch_cb_chunk(session: requests.Session, t0: datetime, t1: datetime) -> list:
    url = "https://api.exchange.coinbase.com/products/BTC-USD/candles"
    try:
        r = session.get(
            url,
            params={"start": t0.isoformat(), "end": t1.isoformat(), "granularity": 3600},
            timeout=12,
        )
        if r.status_code == 200:
            d = r.json()
            if isinstance(d, list):
                return d
    except Exception:
        pass
    return []


def download_coinbase_btc_1h(session: requests.Session) -> pd.DataFrame:
    out_pq = OUT_DIR / "coinbase_btc_usd_1h.parquet"
    start_dt = datetime(2018, 1, 1, tzinfo=timezone.utc)
    end_dt = datetime.now(timezone.utc)
    # 300 hours per chunk = 12.5 days -> ~260 chunks across 8 years
    chunks = []
    cur = start_dt
    while cur < end_dt:
        nxt = min(end_dt, cur + timedelta(hours=295))
        chunks.append((cur, nxt))
        cur = nxt

    rows = []
    # Moderate concurrency (6 workers) to respect Coinbase public rate limits
    with concurrent.futures.ThreadPoolExecutor(max_workers=6) as ex:
        futs = [ex.submit(_fetch_cb_chunk, session, a, b) for a, b in chunks]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res:
                rows.extend(res)

    if not rows:
        return pd.DataFrame()
    # Coinbase format: [time_sec, low, high, open, close, volume]
    df = pd.DataFrame(rows, columns=["ts_s", "low", "high", "open", "close", "volume"])
    df["ts"] = (df["ts_s"].astype(np.int64) * 1000) + 3_600_000  # bar close time ms (causal!)
    df["cb_btc_close"] = df["close"].astype(np.float64)
    df["cb_btc_vol"] = df["volume"].astype(np.float64)
    df = df[["ts", "cb_btc_close", "cb_btc_vol"]].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    print(f"  [COINBASE BTC-USD 1H] {len(df):,} rows ({pd.to_datetime(df['ts'].iloc[0], unit='ms', utc=True).strftime('%Y-%m-%d')} .. {pd.to_datetime(df['ts'].iloc[-1], unit='ms', utc=True).strftime('%Y-%m-%d')})", flush=True)
    return df


# -----------------------------------------------------------------------------
# 3. Bybit BTCUSDT & ETHUSDT Funding History (2020-2026) -> Cross-Exchange Spread
# -----------------------------------------------------------------------------
def download_bybit_funding(session: requests.Session, symbol: str = "BTCUSDT") -> pd.DataFrame:
    out_pq = OUT_DIR / f"bybit_funding_{symbol}.parquet"
    url = "https://api.bybit.com/v5/market/funding/history"
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)
    min_ms = int(datetime(2020, 3, 1, tzinfo=timezone.utc).timestamp() * 1000)
    rows = []
    cur_end = end_ms
    for _ in range(80):
        try:
            r = session.get(
                url,
                params={"category": "linear", "symbol": symbol, "endTime": cur_end, "limit": 200},
                timeout=12,
            )
            if r.status_code != 200:
                break
            lst = ((r.json().get("result") or {}).get("list")) or []
            if not lst:
                break
            rows.extend(lst)
            oldest = min(int(x["fundingRateTimestamp"]) for x in lst)
            if oldest <= min_ms or oldest >= cur_end:
                break
            cur_end = oldest - 1
        except Exception:
            break

    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["ts"] = df["fundingRateTimestamp"].astype(np.int64)
    col = f"bybit_fr_{symbol[:3].lower()}"
    df[col] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df = df[["ts", col]].dropna().drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    print(f"  [BYBIT FUNDING {symbol}] {len(df):,} rows ({pd.to_datetime(df['ts'].iloc[0], unit='ms', utc=True).strftime('%Y-%m-%d')} .. {pd.to_datetime(df['ts'].iloc[-1], unit='ms', utc=True).strftime('%Y-%m-%d')})", flush=True)
    return df


# -----------------------------------------------------------------------------
# 4. Cross-Market Macro (NDX/QQQ, DXY, VIX, US10Y, Gold) via Yahoo Finance Daily
# -----------------------------------------------------------------------------
def download_yahoo_daily(session: requests.Session, ticker: str, col_prefix: str) -> pd.DataFrame:
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
    p1 = int(datetime(2017, 11, 1, tzinfo=timezone.utc).timestamp())
    p2 = int(datetime.now(timezone.utc).timestamp())
    try:
        r = session.get(url, params={"period1": p1, "period2": p2, "interval": "1d"}, timeout=15)
        if r.status_code != 200:
            return pd.DataFrame()
        res = (r.json().get("chart") or {}).get("result") or []
        if not res:
            return pd.DataFrame()
        ts_list = res[0].get("timestamp") or []
        cl_list = ((res[0].get("indicators") or {}).get("quote") or [{}])[0].get("close") or []
        df = pd.DataFrame({"ts_s": ts_list, "close": cl_list}).dropna()
        # Shift +21 hours (to 21:00 UTC US market close) so daily close is 100% causal for subsequent crypto bars!
        dt_day = pd.to_datetime(df["ts_s"].astype(np.int64), unit="s", utc=True).dt.normalize() + pd.Timedelta(hours=21)
        df["ts"] = (dt_day.astype("int64") // 10**6).astype(np.int64)
        df[f"{col_prefix}_close"] = df["close"].astype(np.float64)
        df = df[["ts", f"{col_prefix}_close"]].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
        df[f"{col_prefix}_ret1d"] = df[f"{col_prefix}_close"].pct_change(1).clip(-0.3, 0.3)
        df[f"{col_prefix}_ret5d"] = df[f"{col_prefix}_close"].pct_change(5).clip(-0.5, 0.5)
        print(f"  [MACRO {col_prefix.upper():5s} ({ticker})] {len(df):,} daily bars", flush=True)
        return df
    except Exception as exc:
        print(f"  [MACRO {col_prefix} ERR] {exc}", flush=True)
        return pd.DataFrame()


def main():
    t0 = time.time()
    print("=== CÀO DỮ LIỆU ALPHA MỤC 1 (COINBASE + DERIBIT DVOL + BYBIT + MACRO 2018-2026) ===", flush=True)
    sess = make_session(pool=32)

    dvol_btc = download_deribit_dvol(sess, "BTC")
    dvol_eth = download_deribit_dvol(sess, "ETH")
    cb_btc = download_coinbase_btc_1h(sess)
    byb_btc = download_bybit_funding(sess, "BTCUSDT")
    byb_eth = download_bybit_funding(sess, "ETHUSDT")

    macro_map = {
        "ndx": "^IXIC",
        "dxy": "DX-Y.NYB",
        "vix": "^VIX",
        "us10y": "^TNX",
        "gold": "GC=F",
    }
    macro_dfs = []
    for k, tk in macro_map.items():
        d = download_yahoo_daily(sess, tk, k)
        if len(d) > 0:
            macro_dfs.append(d)

    if macro_dfs:
        mdf = macro_dfs[0]
        for nxt in macro_dfs[1:]:
            mdf = pd.merge_asof(mdf.sort_values("ts"), nxt.sort_values("ts"), on="ts", direction="backward")
        mdf.to_parquet(OUT_DIR / "macro_cross_market_daily.parquet", index=False)

    sess.close()
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "dvol_btc_rows": len(dvol_btc),
        "dvol_eth_rows": len(dvol_eth),
        "coinbase_btc_1h_rows": len(cb_btc),
        "bybit_btc_fr_rows": len(byb_btc),
        "bybit_eth_fr_rows": len(byb_eth),
        "macro_rows": len(macro_dfs[0]) if macro_dfs else 0,
    }
    (OUT_DIR / "v5_alpha_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE MỤC 1 DATA] {summary}", flush=True)


if __name__ == "__main__":
    main()

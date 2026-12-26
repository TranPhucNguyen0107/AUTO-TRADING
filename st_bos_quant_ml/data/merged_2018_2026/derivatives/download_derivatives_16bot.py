import concurrent.futures
import io
import json
import os
import sys
import time
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

OUT_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026\derivatives")
OUT_DIR.mkdir(parents=True, exist_ok=True)
FUNDING_DIR = OUT_DIR / "funding"
METRICS_DIR = OUT_DIR / "metrics_5m"
MERGED_DIR = OUT_DIR / "merged_15m"
for d in (FUNDING_DIR, METRICS_DIR, MERGED_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Map local coin name -> Binance USDT-M Futures symbol
BOT_16_MAP = {
    "BTC": "BTCUSDT",
    "ETH": "ETHUSDT",
    "SOL": "SOLUSDT",
    "BNB": "BNBUSDT",
    "XRP": "XRPUSDT",
    "ADA": "ADAUSDT",
    "DOGE": "DOGEUSDT",
    "LINK": "LINKUSDT",
    "DOT": "DOTUSDT",
    "UNI": "UNIUSDT",
    "AVAX": "AVAXUSDT",
    "BCH": "BCHUSDT",
    "LTC": "LTCUSDT",
    "NEAR": "NEARUSDT",
    "PEPE": "1000PEPEUSDT",
    "TRX": "TRXUSDT",
}

VISION_BASE = "https://data.binance.vision/data/futures/um"
FAPI_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"


def make_session(pool_size: int = 32) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "QuantML-Downloader/1.0"})
    return s


def download_funding_for_coin(sym_local: str, sym_bin: str, session: requests.Session) -> dict:
    out_pq = FUNDING_DIR / f"{sym_local}_funding.parquet"
    start_ms = int(datetime(2019, 9, 1, tzinfo=timezone.utc).timestamp() * 1000)
    end_ms = int(datetime.now(timezone.utc).timestamp() * 1000)

    rows = []
    cur = start_ms
    while cur < end_ms:
        try:
            r = session.get(
                FAPI_FUNDING,
                params={"symbol": sym_bin, "startTime": cur, "limit": 1000},
                timeout=15,
            )
            if r.status_code != 200:
                break
            data = r.json()
            if not isinstance(data, list) or len(data) == 0:
                break
            rows.extend(data)
            last_t = int(data[-1]["fundingTime"])
            if last_t <= cur:
                break
            cur = last_t + 1
            if len(data) < 1000:
                break
        except Exception:
            break

    if not rows:
        return {"symbol": sym_local, "funding_rows": 0}

    df = pd.DataFrame(rows)
    df["ts"] = df["fundingTime"].astype(np.int64)
    df["funding_rate"] = pd.to_numeric(df["fundingRate"], errors="coerce")
    df = df[["ts", "funding_rate"]].dropna().drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    t0 = pd.to_datetime(df["ts"].iloc[0], unit="ms", utc=True).strftime("%Y-%m-%d")
    t1 = pd.to_datetime(df["ts"].iloc[-1], unit="ms", utc=True).strftime("%Y-%m-%d")
    return {"symbol": sym_local, "funding_rows": len(df), "start": t0, "end": t1}


def fetch_one_metric_day(session: requests.Session, sym_bin: str, d_str: str):
    url = f"{VISION_BASE}/daily/metrics/{sym_bin}/{sym_bin}-metrics-{d_str}.zip"
    try:
        r = session.get(url, timeout=12)
        if r.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                return pd.read_csv(f)
    except Exception:
        return None


def download_metrics_for_coin(sym_local: str, sym_bin: str, start_d: date, end_d: date, max_workers: int = 24) -> dict:
    out_pq = METRICS_DIR / f"{sym_local}_metrics_5m.parquet"
    # Build date list
    dates = []
    cur = start_d
    while cur <= end_d:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    session = make_session(pool_size=max_workers + 8)
    dfs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_one_metric_day, session, sym_bin, ds) for ds in dates]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None and len(res) > 0:
                dfs.append(res)
    session.close()

    if not dfs:
        return {"symbol": sym_local, "metrics_rows": 0}

    df = pd.concat(dfs, ignore_index=True)
    df["ts"] = (pd.to_datetime(df["create_time"], utc=True).astype("int64") // 10**6).astype(np.int64)
    keep_cols = [
        "ts",
        "sum_open_interest",
        "sum_open_interest_value",
        "count_toptrader_long_short_ratio",
        "sum_toptrader_long_short_ratio",
        "count_long_short_ratio",
        "sum_taker_long_short_vol_ratio",
    ]
    for c in keep_cols[1:]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = np.nan
    df = df[keep_cols].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    t0 = pd.to_datetime(df["ts"].iloc[0], unit="ms", utc=True).strftime("%Y-%m-%d")
    t1 = pd.to_datetime(df["ts"].iloc[-1], unit="ms", utc=True).strftime("%Y-%m-%d")
    return {"symbol": sym_local, "metrics_rows": len(df), "start": t0, "end": t1}


def merge_to_15m(sym_local: str) -> dict:
    f_pq = FUNDING_DIR / f"{sym_local}_funding.parquet"
    m_pq = METRICS_DIR / f"{sym_local}_metrics_5m.parquet"
    out_pq = MERGED_DIR / f"{sym_local}_derivatives_15m.parquet"

    if not m_pq.exists() and not f_pq.exists():
        return {"symbol": sym_local, "merged_rows": 0}

    df_m = pd.read_parquet(m_pq) if m_pq.exists() else pd.DataFrame(columns=["ts"])
    df_f = pd.read_parquet(f_pq) if f_pq.exists() else pd.DataFrame(columns=["ts", "funding_rate"])

    if len(df_m) > 0:
        df_m["dt"] = pd.to_datetime(df_m["ts"], unit="ms", utc=True)
        df_15 = (
            df_m.set_index("dt")
            .drop(columns=["ts"])
            .resample("15min", label="left", closed="left")
            .last()
            .dropna(how="all")
            .reset_index()
        )
        df_15["ts"] = (df_15["dt"].astype("int64") // 10**6).astype(np.int64)
        df_15 = df_15.drop(columns=["dt"]).sort_values("ts").reset_index(drop=True)
    else:
        df_15 = pd.DataFrame(columns=["ts"])

    if len(df_15) > 0 and len(df_f) > 0:
        df_15 = pd.merge_asof(
            df_15.sort_values("ts"),
            df_f.sort_values("ts"),
            on="ts",
            direction="backward",
        )
    elif len(df_f) > 0:
        df_15 = df_f.copy()

    df_15.to_parquet(out_pq, index=False)
    return {"symbol": sym_local, "merged_rows": len(df_15)}


def main():
    t_start = time.time()
    # Real wall-clock end date (yesterday UTC)
    today_utc = datetime.now(timezone.utc).date()
    end_d = today_utc - timedelta(days=1)
    start_d = date(2021, 12, 1)

    print(f"[INFO] Downloading Derivatives (Funding 2019..{end_d} & Metrics 5m {start_d}..{end_d}) for 16 Bot coins...", flush=True)

    # Step 1: Funding Rate for all 16 coins
    sess = make_session(pool_size=20)
    funding_stats = []
    for sym_l, sym_b in BOT_16_MAP.items():
        st = download_funding_for_coin(sym_l, sym_b, sess)
        funding_stats.append(st)
        print(f"  [FUNDING] {sym_l:5s} ({sym_b:12s}): {st.get('funding_rows', 0):6d} rows ({st.get('start','-')} .. {st.get('end','-')})", flush=True)
    sess.close()

    # Step 2: Metrics 5m (OI + Top Trader L/S + Global L/S + Taker Buy/Sell Vol Ratio)
    metrics_stats = []
    merged_stats = []
    for sym_l, sym_b in BOT_16_MAP.items():
        t0 = time.time()
        # PEPE listed in May 2023 on Binance Futures
        sd = date(2023, 5, 1) if sym_l == "PEPE" else start_d
        st = download_metrics_for_coin(sym_l, sym_b, sd, end_d, max_workers=24)
        metrics_stats.append(st)
        mg = merge_to_15m(sym_l)
        merged_stats.append(mg)
        dt_s = time.time() - t0
        print(f"  [METRICS] {sym_l:5s}: {st.get('metrics_rows', 0):7d} 5m rows -> {mg.get('merged_rows', 0):6d} 15m rows ({st.get('start','-')} .. {st.get('end','-')}) [{dt_s:.1f}s]", flush=True)

    summary = {
        "elapsed_sec": round(time.time() - t_start, 1),
        "out_dir": str(OUT_DIR),
        "funding": funding_stats,
        "metrics": metrics_stats,
        "merged_15m": merged_stats,
    }
    (OUT_DIR / "download_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=True), encoding="utf-8")
    print(f"[DONE] Completed in {summary['elapsed_sec']}s. Summary saved to {OUT_DIR / 'download_summary.json'}", flush=True)


if __name__ == "__main__":
    main()

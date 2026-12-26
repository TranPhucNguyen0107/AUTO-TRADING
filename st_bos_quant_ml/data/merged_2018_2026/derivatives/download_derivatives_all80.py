import concurrent.futures
import glob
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

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
OUT_DIR = DATA_DIR / "derivatives"
FUNDING_DIR = OUT_DIR / "funding"
METRICS_DIR = OUT_DIR / "metrics_5m"
MERGED_DIR = OUT_DIR / "merged_15m"
for d in (OUT_DIR, FUNDING_DIR, METRICS_DIR, MERGED_DIR):
    d.mkdir(parents=True, exist_ok=True)

VISION_BASE = "https://data.binance.vision/data/futures/um"
FAPI_FUNDING = "https://fapi.binance.com/fapi/v1/fundingRate"
FAPI_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"


def make_session(pool_size: int = 64) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "QuantML-Downloader-80/1.0"})
    return s


def get_binance_um_symbols(session: requests.Session) -> dict[str, dict]:
    """Return map: symbol -> {'onboardDate': int_ms, 'status': str}."""
    r = session.get(FAPI_INFO, timeout=20)
    r.raise_for_status()
    info = r.json()
    out = {}
    for s in info.get("symbols", []):
        if s.get("quoteAsset") == "USDT" and s.get("contractType") == "PERPETUAL":
            out[s["symbol"]] = {
                "onboardDate": int(s.get("onboardDate", 0)),
                "status": s.get("status", ""),
            }
    return out


def resolve_binance_symbol(coin: str, um_map: dict[str, dict]) -> tuple[str | None, int]:
    candidates = [
        f"{coin}USDT",
        f"1000{coin}USDT",
        f"10000{coin}USDT",
    ]
    # Special historical renames
    if coin == "RENDER":
        candidates.extend(["RENDERUSDT", "RNDRUSDT"])
    if coin == "POL":
        candidates.extend(["POLUSDT", "MATICUSDT"])
    for c in candidates:
        if c in um_map:
            return c, um_map[c]["onboardDate"]
    return None, 0


def download_funding_for_coin(sym_local: str, sym_bin: str, session: requests.Session) -> dict:
    out_pq = FUNDING_DIR / f"{sym_local}_funding.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 2000:
        df_ex = pd.read_parquet(out_pq)
        if len(df_ex) > 50:
            return {"symbol": sym_local, "funding_rows": len(df_ex), "skipped": True}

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
    return {"symbol": sym_local, "funding_rows": len(df)}


def fetch_one_metric_day(session: requests.Session, sym_bin: str, d_str: str):
    url = f"{VISION_BASE}/daily/metrics/{sym_bin}/{sym_bin}-metrics-{d_str}.zip"
    try:
        r = session.get(url, timeout=10)
        if r.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                return pd.read_csv(f)
    except Exception:
        return None


def download_metrics_for_coin(
    sym_local: str,
    sym_bin: str,
    start_d: date,
    end_d: date,
    session: requests.Session,
    max_workers: int = 32,
) -> dict:
    out_pq = METRICS_DIR / f"{sym_local}_metrics_5m.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 10000:
        df_ex = pd.read_parquet(out_pq)
        if len(df_ex) > 1000:
            return {"symbol": sym_local, "metrics_rows": len(df_ex), "skipped": True}

    dates = []
    cur = start_d
    while cur <= end_d:
        dates.append(cur.strftime("%Y-%m-%d"))
        cur += timedelta(days=1)

    dfs = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        futs = [ex.submit(fetch_one_metric_day, session, sym_bin, ds) for ds in dates]
        for fut in concurrent.futures.as_completed(futs):
            res = fut.result()
            if res is not None and len(res) > 0:
                dfs.append(res)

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
        df[c] = pd.to_numeric(df[c], errors="coerce") if c in df.columns else np.nan
    df = df[keep_cols].drop_duplicates("ts").sort_values("ts").reset_index(drop=True)
    df.to_parquet(out_pq, index=False)
    return {"symbol": sym_local, "metrics_rows": len(df)}


def merge_to_15m(sym_local: str) -> dict:
    f_pq = FUNDING_DIR / f"{sym_local}_funding.parquet"
    m_pq = METRICS_DIR / f"{sym_local}_metrics_5m.parquet"
    out_pq = MERGED_DIR / f"{sym_local}_derivatives_15m.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 10000:
        return {"symbol": sym_local, "merged_rows": len(pd.read_parquet(out_pq)), "skipped": True}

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
    t0 = time.time()
    files = sorted(glob.glob(str(DATA_DIR / "*_USDT_15m.parquet")))
    coins = [os.path.basename(f).replace("_USDT_15m.parquet", "") for f in files]

    sess = make_session(pool_size=64)
    um_map = get_binance_um_symbols(sess)
    print(f"[INFO] Found {len(coins)} local coins | {len(um_map)} Binance UM Perpetuals.", flush=True)

    today_utc = datetime.now(timezone.utc).date()
    end_d = today_utc - timedelta(days=1)
    min_metrics_d = date(2021, 12, 1)

    resolved = []
    missing_um = []
    for c in coins:
        sym_b, ob_ms = resolve_binance_symbol(c, um_map)
        if sym_b is None:
            missing_um.append(c)
        else:
            ob_d = datetime.fromtimestamp(ob_ms / 1000.0, tz=timezone.utc).date() if ob_ms > 0 else min_metrics_d
            sd = max(min_metrics_d, ob_d)
            resolved.append((c, sym_b, sd))

    print(f"[INFO] Resolved {len(resolved)}/{len(coins)} coins on Binance UM. Not on Binance UM: {missing_um}", flush=True)

    # Step 1: Funding (parallel across coins, fast)
    f_stats = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as ex:
        futs = {ex.submit(download_funding_for_coin, c, sb, sess): c for c, sb, _ in resolved}
        for fut in concurrent.futures.as_completed(futs):
            st = fut.result()
            f_stats.append(st)
    ok_f = sum(1 for s in f_stats if s.get("funding_rows", 0) > 0)
    print(f"[FUNDING DONE] {ok_f}/{len(resolved)} coins have funding ({time.time()-t0:.1f}s)", flush=True)

    # Step 2: Metrics 5m + Merge 15m
    m_stats = []
    mg_stats = []
    done_cnt = 0
    for c, sb, sd in resolved:
        done_cnt += 1
        out_pq = MERGED_DIR / f"{c}_derivatives_15m.parquet"
        if out_pq.exists() and out_pq.stat().st_size > 10000:
            mg = {"symbol": c, "merged_rows": len(pd.read_parquet(out_pq)), "skipped": True}
            mg_stats.append(mg)
            continue
        tc = time.time()
        mst = download_metrics_for_coin(c, sb, sd, end_d, sess, max_workers=36)
        m_stats.append(mst)
        mg = merge_to_15m(c)
        mg_stats.append(mg)
        print(
            f"  [{done_cnt:2d}/{len(resolved)}] {c:8s} ({sb:14s}) | start={sd} | "
            f"5m={mst.get('metrics_rows',0):7d} -> 15m={mg.get('merged_rows',0):6d} ({time.time()-tc:.1f}s)",
            flush=True,
        )

    sess.close()
    summary = {
        "elapsed_sec": round(time.time() - t0, 1),
        "total_local_coins": len(coins),
        "resolved_um": len(resolved),
        "missing_um": missing_um,
        "merged_ok": sum(1 for s in mg_stats if s.get("merged_rows", 0) > 0),
    }
    (OUT_DIR / "download_all80_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[ALL DONE] {summary}", flush=True)


if __name__ == "__main__":
    main()

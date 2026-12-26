"""
Tải dữ liệu Microflow 15m (2021-12 .. 2026-12) cho 80 coin từ Binance Vision Monthly Klines:
  1. Futures UM 15m: close, volume, taker_buy_base_vol, count (trades) -> tính Futures CVD & Delta Ratio
  2. Spot 15m: close, volume, taker_buy_base_vol -> tính Spot-Perp Basis (Premium bps), Spot CVD & Spot/Fut Vol Share
Lưu gọn vào derivatives/microflow_15m/{COIN}_microflow_15m.parquet
"""
from __future__ import annotations

import concurrent.futures
import glob
import io
import json
import os
import sys
import time
import zipfile
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
OUT_DIR = DATA_DIR / "derivatives" / "microflow_15m"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FAPI_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"
SPOT_INFO = "https://api.binance.com/api/v3/exchangeInfo"
FUT_BASE = "https://data.binance.vision/data/futures/um/monthly/klines"
SPOT_BASE = "https://data.binance.vision/data/spot/monthly/klines"


def make_session(pool_size: int = 64) -> requests.Session:
    s = requests.Session()
    adapter = HTTPAdapter(pool_connections=pool_size, pool_maxsize=pool_size, max_retries=2)
    s.mount("https://", adapter)
    s.headers.update({"User-Agent": "QuantML-Microflow-80/1.0"})
    return s


def month_list(start_ym: tuple[int, int], end_ym: tuple[int, int]) -> list[str]:
    y, m = start_ym
    ey, em = end_ym
    res = []
    while (y, m) <= (ey, em):
        res.append(f"{y:04d}-{m:02d}")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return res


def fetch_kline_month(session: requests.Session, base_url: str, sym: str, ym: str) -> pd.DataFrame | None:
    url = f"{base_url}/{sym}/15m/{sym}-15m-{ym}.zip"
    try:
        r = session.get(url, timeout=12)
        if r.status_code != 200:
            return None
        with zipfile.ZipFile(io.BytesIO(r.content)) as zf:
            name = zf.namelist()[0]
            with zf.open(name) as f:
                df = pd.read_csv(f, header=None)
        # Check if header row present
        if not str(df.iloc[0, 0]).isdigit():
            df = df.iloc[1:].reset_index(drop=True)
        # Binance kline cols: 0=open_time, 4=close, 5=vol, 8=trades, 9=taker_buy_base_vol
        out = pd.DataFrame({
            "ts": pd.to_numeric(df.iloc[:, 0], errors="coerce"),
            "close": pd.to_numeric(df.iloc[:, 4], errors="coerce"),
            "vol": pd.to_numeric(df.iloc[:, 5], errors="coerce"),
            "trades": pd.to_numeric(df.iloc[:, 8], errors="coerce"),
            "taker_buy_vol": pd.to_numeric(df.iloc[:, 9], errors="coerce"),
        }).dropna(subset=["ts", "close"])
        # Normalize microsecond timestamps (Spot 2025+ sometimes uses 16-digit microseconds!)
        ts_arr = out["ts"].to_numpy(dtype=np.int64)
        ts_arr = np.where(ts_arr > 10**14, ts_arr // 1000, ts_arr)
        out["ts"] = ts_arr
        return out
    except Exception:
        return None


def download_one_coin(
    coin: str,
    fut_sym: str | None,
    spot_sym: str | None,
    months: list[str],
    session: requests.Session,
    workers: int = 24,
) -> dict:
    out_pq = OUT_DIR / f"{coin}_microflow_15m.parquet"
    if out_pq.exists() and out_pq.stat().st_size > 20_000:
        return {"coin": coin, "rows": len(pd.read_parquet(out_pq)), "skipped": True}

    fut_dfs, spot_dfs = [], []
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        f_futs = [ex.submit(fetch_kline_month, session, FUT_BASE, fut_sym, ym) for ym in months] if fut_sym else []
        s_futs = [ex.submit(fetch_kline_month, session, SPOT_BASE, spot_sym, ym) for ym in months] if spot_sym else []
        for f in concurrent.futures.as_completed(f_futs):
            d = f.result()
            if d is not None and len(d) > 0:
                fut_dfs.append(d)
        for f in concurrent.futures.as_completed(s_futs):
            d = f.result()
            if d is not None and len(d) > 0:
                spot_dfs.append(d)

    if not fut_dfs and not spot_dfs:
        return {"coin": coin, "rows": 0}

    df_f = pd.concat(fut_dfs, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True) if fut_dfs else pd.DataFrame(columns=["ts"])
    if len(df_f) > 0:
        df_f = df_f.rename(columns={
            "close": "fut_close", "vol": "fut_vol", "trades": "fut_trades", "taker_buy_vol": "fut_taker_buy_vol"
        })
        # Adjust 1000x futures price to match spot scale for basis calculation
        if fut_sym and fut_sym.startswith("1000"):
            df_f["fut_close_adj"] = df_f["fut_close"] / 1000.0
            df_f["fut_vol_adj"] = df_f["fut_vol"] * 1000.0
        else:
            df_f["fut_close_adj"] = df_f["fut_close"]
            df_f["fut_vol_adj"] = df_f["fut_vol"]

    df_s = pd.concat(spot_dfs, ignore_index=True).drop_duplicates("ts").sort_values("ts").reset_index(drop=True) if spot_dfs else pd.DataFrame(columns=["ts"])
    if len(df_s) > 0:
        df_s = df_s.rename(columns={
            "close": "spot_close", "vol": "spot_vol", "trades": "spot_trades", "taker_buy_vol": "spot_taker_buy_vol"
        })

    if len(df_f) > 0 and len(df_s) > 0:
        df = pd.merge(df_f, df_s, on="ts", how="outer").sort_values("ts").reset_index(drop=True)
    elif len(df_f) > 0:
        df = df_f
        for c in ["spot_close", "spot_vol", "spot_trades", "spot_taker_buy_vol"]:
            df[c] = np.nan
    else:
        df = df_s
        for c in ["fut_close", "fut_close_adj", "fut_vol", "fut_vol_adj", "fut_trades", "fut_taker_buy_vol"]:
            df[c] = np.nan

    # Derived microflow features (strictly bar-level, zero lookahead)
    fv = df["fut_vol"].to_numpy(dtype=np.float64)
    ftb = df["fut_taker_buy_vol"].to_numpy(dtype=np.float64)
    df["fut_delta_ratio"] = np.where(fv > 1e-12, (2.0 * ftb - fv) / fv, np.nan).astype(np.float32)

    sv = df["spot_vol"].to_numpy(dtype=np.float64)
    stb = df["spot_taker_buy_vol"].to_numpy(dtype=np.float64)
    df["spot_delta_ratio"] = np.where(sv > 1e-12, (2.0 * stb - sv) / sv, np.nan).astype(np.float32)

    fc = df["fut_close_adj"].to_numpy(dtype=np.float64)
    sc = df["spot_close"].to_numpy(dtype=np.float64)
    df["basis_bps"] = np.where((sc > 1e-12) & (fc > 1e-12), (fc / sc - 1.0) * 10000.0, np.nan).astype(np.float32)

    fva = df["fut_vol_adj"].to_numpy(dtype=np.float64)
    tot_v = np.nan_to_num(sv, nan=0.0) + np.nan_to_num(fva, nan=0.0)
    df["spot_vol_share"] = np.where((tot_v > 1e-12) & (~np.isnan(sv)) & (~np.isnan(fva)), sv / tot_v, np.nan).astype(np.float32)

    keep = ["ts", "fut_delta_ratio", "spot_delta_ratio", "basis_bps", "spot_vol_share", "fut_trades"]
    df[keep].to_parquet(out_pq, index=False)
    return {"coin": coin, "rows": len(df), "has_spot": int(len(df_s) > 0), "has_fut": int(len(df_f) > 0)}


def main():
    t0 = time.time()
    files = sorted(glob.glob(str(DATA_DIR / "*_USDT_15m.parquet")))
    coins = [os.path.basename(f).replace("_USDT_15m.parquet", "") for f in files]

    sess = make_session(pool_size=64)
    um_syms = {s["symbol"] for s in sess.get(FAPI_INFO, timeout=20).json().get("symbols", []) if s.get("quoteAsset") == "USDT"}
    sp_syms = {s["symbol"] for s in sess.get(SPOT_INFO, timeout=20).json().get("symbols", []) if s.get("quoteAsset") == "USDT"}

    today = datetime.now(timezone.utc).date()
    # Last completed month
    end_y, end_m = (today.year, today.month - 1) if today.month > 1 else (today.year - 1, 12)
    months = month_list((2021, 12), (end_y, end_m))
    print(f"[INFO] Downloading Microflow (Futures CVD + Spot Basis) for {len(coins)} coins across {len(months)} months ({months[0]}..{months[-1]})...", flush=True)

    stats = []
    for idx, c in enumerate(coins, 1):
        fut_sym = next((x for x in [f"{c}USDT", f"1000{c}USDT", f"10000{c}USDT"] if x in um_syms), None)
        spot_sym = f"{c}USDT" if f"{c}USDT" in sp_syms else None
        tc = time.time()
        st = download_one_coin(c, fut_sym, spot_sym, months, sess, workers=24)
        stats.append(st)
        if not st.get("skipped"):
            print(f"  [{idx:2d}/{len(coins)}] {c:8s} (F={fut_sym}, S={spot_sym}) -> {st['rows']:6d} rows ({time.time()-tc:.1f}s)", flush=True)

    sess.close()
    ok = sum(1 for s in stats if s.get("rows", 0) > 0)
    summary = {"elapsed_sec": round(time.time() - t0, 1), "total": len(coins), "ok": ok}
    (OUT_DIR.parent / "microflow_80_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[DONE MICROFLOW] {summary}", flush=True)


if __name__ == "__main__":
    main()

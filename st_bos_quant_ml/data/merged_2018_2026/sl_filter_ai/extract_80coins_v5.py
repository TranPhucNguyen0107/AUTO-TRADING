"""
LM v5 Extractor — Gắn dữ liệu Alpha Mục 1 (Coinbase Premium, Deribit DVOL, Bybit Cross-Exchange Spread,
Cross-Market Macro NDX/DXY/VIX/US10Y/Gold) vào trades_80coins_v4.parquet (100% Causal, Zero-Lookahead).
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
EXT_DIR = DATA_DIR / "derivatives" / "external_alpha_v5"
DERIV_DIR = DATA_DIR / "derivatives"
OUT_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V4 = OUT_DIR / "trades_80coins_v4.parquet"


def main():
    t0 = time.time()
    print("=== LM v5 EXTRACTOR: GẮN COINBASE PREMIUM + DERIBIT DVOL + BYBIT SPREAD + MACRO ===", flush=True)
    df = pd.read_parquet(PARQUET_V4).sort_values("entry_ts").reset_index(drop=True)
    sgn = np.where(df["is_long"].to_numpy() == 1, 1.0, -1.0)
    ent_df = pd.DataFrame({"ts": df["entry_ts"].to_numpy(dtype=np.int64)})

    # 1. Coinbase Premium Index (Coinbase BTC-USD 1h vs Binance BTC-USDT 15m)
    cb_p = EXT_DIR / "coinbase_btc_usd_1h.parquet"
    if cb_p.exists():
        cb = pd.read_parquet(cb_p).sort_values("ts").reset_index(drop=True)
        btc = pd.read_parquet(DATA_DIR / "BTC_USDT_15m.parquet", columns=["timestamp", "close"]).sort_values("timestamp")
        btc["ts"] = btc["timestamp"].to_numpy(dtype=np.int64) + 900_000
        cb = pd.merge_asof(cb, btc[["ts", "close"]].rename(columns={"close": "bin_btc_close"}), on="ts", direction="backward", tolerance=3_600_000)
        cb["cb_prem_bps"] = np.where(cb["bin_btc_close"] > 0, (cb["cb_btc_close"] / cb["bin_btc_close"] - 1.0) * 10000.0, np.nan)
        cb["cb_prem_bps"] = cb["cb_prem_bps"].clip(-150.0, 150.0)
        mu7 = cb["cb_prem_bps"].rolling(168, min_periods=24).mean()
        sd7 = cb["cb_prem_bps"].rolling(168, min_periods=24).std().replace(0, np.nan)
        cb["cb_prem_z7d"] = ((cb["cb_prem_bps"] - mu7) / sd7).clip(-6.0, 6.0)
        cb["cb_prem_chg_4h"] = (cb["cb_prem_bps"] - cb["cb_prem_bps"].shift(4)).clip(-100.0, 100.0)
        v_ma = cb["cb_btc_vol"].rolling(48, min_periods=12).mean().replace(0, np.nan)
        cb["cb_vol_ratio"] = (cb["cb_btc_vol"] / v_ma).clip(0.0, 10.0)

        m_cb = pd.merge_asof(ent_df, cb[["ts", "cb_prem_bps", "cb_prem_z7d", "cb_prem_chg_4h", "cb_vol_ratio"]], on="ts", direction="backward", tolerance=4 * 3_600_000)
        df["cb_prem_bps_dir"] = m_cb["cb_prem_bps"].to_numpy(dtype=np.float64) * sgn
        df["cb_prem_z7d_dir"] = m_cb["cb_prem_z7d"].to_numpy(dtype=np.float64) * sgn
        df["cb_prem_chg_4h_dir"] = m_cb["cb_prem_chg_4h"].to_numpy(dtype=np.float64) * sgn
        df["cb_vol_ratio"] = m_cb["cb_vol_ratio"].to_numpy(dtype=np.float64)
        print(f"  [COINBASE PREMIUM] OOS coverage: {(~df[df['year']>=2024]['cb_prem_bps_dir'].isna()).mean()*100:.1f}%", flush=True)

    # 2. Deribit BTC & ETH DVOL (Implied Volatility Index 1h)
    db_p = EXT_DIR / "deribit_dvol_BTC_1h.parquet"
    de_p = EXT_DIR / "deribit_dvol_ETH_1h.parquet"
    if db_p.exists():
        db = pd.read_parquet(db_p).sort_values("ts").reset_index(drop=True)
        # Shift +3600s so hourly close is strictly causal
        db["ts"] = db["ts"].to_numpy(dtype=np.int64) + 3_600_000
        mu30 = db["dvol_btc"].rolling(720, min_periods=72).mean()
        sd30 = db["dvol_btc"].rolling(720, min_periods=72).std().replace(0, np.nan)
        db["dvol_btc_z30d"] = ((db["dvol_btc"] - mu30) / sd30).clip(-6.0, 6.0)
        db["dvol_btc_chg_4h"] = (db["dvol_btc"] - db["dvol_btc"].shift(4)).clip(-30.0, 30.0)
        db["dvol_btc_chg_24h"] = (db["dvol_btc"] - db["dvol_btc"].shift(24)).clip(-40.0, 40.0)
        if de_p.exists():
            de = pd.read_parquet(de_p).sort_values("ts").reset_index(drop=True)
            de["ts"] = de["ts"].to_numpy(dtype=np.int64) + 3_600_000
            db = pd.merge_asof(db, de, on="ts", direction="backward", tolerance=4 * 3_600_000)
            db["dvol_eth_btc_ratio"] = (db["dvol_eth"] / db["dvol_btc"].replace(0, np.nan)).clip(0.5, 2.5)
        else:
            db["dvol_eth"] = np.nan
            db["dvol_eth_btc_ratio"] = np.nan

        cols_dv = ["ts", "dvol_btc", "dvol_eth", "dvol_eth_btc_ratio", "dvol_btc_z30d", "dvol_btc_chg_4h", "dvol_btc_chg_24h"]
        m_dv = pd.merge_asof(ent_df, db[cols_dv], on="ts", direction="backward", tolerance=6 * 3_600_000)
        for c in cols_dv[1:]:
            df[c] = m_dv[c].to_numpy(dtype=np.float64)
        print(f"  [DERIBIT DVOL] OOS coverage: {(~df[df['year']>=2024]['dvol_btc'].isna()).mean()*100:.1f}%", flush=True)

    # 3. Cross-Exchange Funding Spread (Binance vs Bybit BTC/ETH)
    bb_p = EXT_DIR / "bybit_funding_BTCUSDT.parquet"
    be_p = EXT_DIR / "bybit_funding_ETHUSDT.parquet"
    bf_btc_p = DERIV_DIR / "funding" / "BTC_funding.parquet"
    bf_eth_p = DERIV_DIR / "funding" / "ETH_funding.parquet"
    if bb_p.exists() and bf_btc_p.exists():
        bb = pd.read_parquet(bb_p).sort_values("ts")
        bfb = pd.read_parquet(bf_btc_p).sort_values("ts").rename(columns={"funding_rate": "bin_fr_btc"})
        xb = pd.merge_asof(bb, bfb, on="ts", direction="backward", tolerance=8 * 3_600_000)
        xb["xex_fr_spread_btc"] = ((xb["bin_fr_btc"] - xb["bybit_fr_btc"]) * 10000.0).clip(-50.0, 50.0)
        m_xb = pd.merge_asof(ent_df, xb[["ts", "bybit_fr_btc", "xex_fr_spread_btc"]], on="ts", direction="backward", tolerance=12 * 3_600_000)
        df["bybit_fr_btc_dir"] = m_xb["bybit_fr_btc"].to_numpy(dtype=np.float64) * 10000.0 * sgn
        df["xex_fr_spread_btc_dir"] = m_xb["xex_fr_spread_btc"].to_numpy(dtype=np.float64) * sgn
        print(f"  [BYBIT CROSS-EXCHANGE] OOS coverage: {(~df[df['year']>=2024]['xex_fr_spread_btc_dir'].isna()).mean()*100:.1f}%", flush=True)

    if be_p.exists() and bf_eth_p.exists():
        be = pd.read_parquet(be_p).sort_values("ts")
        bfe = pd.read_parquet(bf_eth_p).sort_values("ts").rename(columns={"funding_rate": "bin_fr_eth"})
        xe = pd.merge_asof(be, bfe, on="ts", direction="backward", tolerance=8 * 3_600_000)
        xe["xex_fr_spread_eth"] = ((xe["bin_fr_eth"] - xe["bybit_fr_eth"]) * 10000.0).clip(-50.0, 50.0)
        m_xe = pd.merge_asof(ent_df, xe[["ts", "xex_fr_spread_eth"]], on="ts", direction="backward", tolerance=12 * 3_600_000)
        df["xex_fr_spread_eth_dir"] = m_xe["xex_fr_spread_eth"].to_numpy(dtype=np.float64) * sgn

    # 4. Cross-Market Macro (NDX, DXY, VIX, US10Y, Gold)
    mac_p = EXT_DIR / "macro_cross_market_daily.parquet"
    if mac_p.exists():
        mac = pd.read_parquet(mac_p).sort_values("ts")
        m_mac = pd.merge_asof(ent_df, mac, on="ts", direction="backward", tolerance=5 * 86_400_000)
        if "ndx_ret1d" in m_mac.columns:
            df["ndx_ret1d_dir"] = m_mac["ndx_ret1d"].to_numpy(dtype=np.float64) * sgn
            df["ndx_ret5d_dir"] = m_mac["ndx_ret5d"].to_numpy(dtype=np.float64) * sgn
        if "dxy_ret1d" in m_mac.columns:
            df["dxy_ret1d_dir"] = m_mac["dxy_ret1d"].to_numpy(dtype=np.float64) * sgn
            df["dxy_ret5d_dir"] = m_mac["dxy_ret5d"].to_numpy(dtype=np.float64) * sgn
        if "vix_close" in m_mac.columns:
            df["vix_close"] = m_mac["vix_close"].to_numpy(dtype=np.float64)
            df["vix_ret1d"] = m_mac["vix_ret1d"].to_numpy(dtype=np.float64)
        if "us10y_ret5d" in m_mac.columns:
            df["us10y_ret5d"] = m_mac["us10y_ret5d"].to_numpy(dtype=np.float64)
        if "gold_ret5d" in m_mac.columns:
            df["gold_ret5d_dir"] = m_mac["gold_ret5d"].to_numpy(dtype=np.float64) * sgn
        df["is_us_session"] = ((df["hour_utc"] >= 13) & (df["hour_utc"] <= 20) & (df["dow_utc"] <= 4)).astype(np.float64)
        print(f"  [CROSS-MARKET MACRO] OOS coverage: {(~df[df['year']>=2024]['vix_close'].isna()).mean()*100:.1f}%", flush=True)

    out_pq = OUT_DIR / "trades_80coins_v5.parquet"
    df.to_parquet(out_pq, index=False)
    print(f"\n[DONE LM v5 EXTRACT] {len(df):,} trades ({df.shape[1]} cols) -> {out_pq} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()

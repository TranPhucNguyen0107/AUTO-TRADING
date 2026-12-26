"""
LM v4 Extractor — Bổ sung toàn bộ 5 đòn bẩy lên trên tập lệnh 80 coin (31,893 lệnh):
  1. Microflow CVD & Spot-Perp Basis (từ derivatives/microflow_15m)
  2. Cross-Sectional Percentile Ranking giữa 80 coin tại cùng cây nến 15m
  3. Chuỗi 32 nến chuẩn hóa (8 channels x 32 bars) cho mạng 1D-CNN (seq_32bars_v4.npy)
  4. Post-Entry Survival Snapshots tại nến +2, +4, +8 sau Entry cho AI Early-Cut SL Monitor
100% Zero-Lookahead (strictly causal).
"""
from __future__ import annotations

import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
DERIV_DIR = DATA_DIR / "derivatives" / "merged_15m"
MICRO_DIR = DATA_DIR / "derivatives" / "microflow_15m"
OUT_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V3 = OUT_DIR / "trades_80coins_v3.parquet"


def _build_btc_15m_ret() -> pd.DataFrame:
    bdf = pd.read_parquet(DATA_DIR / "BTC_USDT_15m.parquet", columns=["timestamp", "close"])
    bdf = bdf.sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    cl = bdf["close"].to_numpy(dtype=np.float64)
    ret = np.zeros(len(cl), dtype=np.float32)
    ret[1:] = np.clip(cl[1:] / np.maximum(cl[:-1], 1e-12) - 1.0, -0.15, 0.15)
    return pd.DataFrame({"timestamp": bdf["timestamp"].to_numpy(dtype=np.int64), "btc_ret_15m": ret, "btc_close": cl})


def _coin_cs_slice(coin: str) -> pd.DataFrame:
    """Load lightweight 15m derivatives + microflow for cross-sectional ranking across 80 coins."""
    dp = DERIV_DIR / f"{coin}_derivatives_15m.parquet"
    mp = MICRO_DIR / f"{coin}_microflow_15m.parquet"
    if not dp.exists() and not mp.exists():
        return pd.DataFrame()

    df_d = pd.DataFrame(columns=["ts"])
    if dp.exists():
        d = pd.read_parquet(dp).sort_values("ts").drop_duplicates("ts")
        if len(d) > 20:
            oi = d["sum_open_interest_value"].astype(np.float64).replace(0, np.nan) if "sum_open_interest_value" in d.columns else pd.Series(np.nan, index=d.index)
            df_d = pd.DataFrame({
                "ts": d["ts"].to_numpy(dtype=np.int64),
                "cs_oi_1h": oi.pct_change(4, fill_method=None).clip(-0.5, 0.5).astype(np.float32),
                "cs_oi_4h": oi.pct_change(16, fill_method=None).clip(-0.8, 0.8).astype(np.float32),
                "cs_funding": d["funding_rate"].astype(np.float32) if "funding_rate" in d.columns else np.nan,
                "cs_ls_glob": np.log(d["count_long_short_ratio"].astype(np.float64).clip(0.05, 20.0)).astype(np.float32) if "count_long_short_ratio" in d.columns else np.nan,
                "cs_smart_div": (
                    np.log(d["sum_toptrader_long_short_ratio"].astype(np.float64).clip(0.05, 20.0))
                    - np.log(d["count_long_short_ratio"].astype(np.float64).clip(0.05, 20.0))
                ).astype(np.float32) if ("sum_toptrader_long_short_ratio" in d.columns and "count_long_short_ratio" in d.columns) else np.nan,
                "cs_taker": np.log(d["sum_taker_long_short_vol_ratio"].astype(np.float64).clip(0.05, 20.0)).astype(np.float32) if "sum_taker_long_short_vol_ratio" in d.columns else np.nan,
            })

    df_m = pd.DataFrame(columns=["ts"])
    if mp.exists():
        m = pd.read_parquet(mp).sort_values("ts").drop_duplicates("ts")
        if len(m) > 20:
            # microflow ts is bar open_time; shift +900_000 so it aligns with bar close_time (like derivatives)
            df_m = pd.DataFrame({
                "ts": m["ts"].to_numpy(dtype=np.int64) + 900_000,
                "cs_basis": m["basis_bps"].astype(np.float32),
                "cs_fcvd_4h": m["fut_delta_ratio"].rolling(16, min_periods=4).mean().astype(np.float32),
            })

    if len(df_d) > 0 and len(df_m) > 0:
        out = pd.merge(df_d, df_m, on="ts", how="outer")
    elif len(df_d) > 0:
        out = df_d
        out["cs_basis"] = np.nan
        out["cs_fcvd_4h"] = np.nan
    else:
        out = df_m
        for c in ["cs_oi_1h", "cs_oi_4h", "cs_funding", "cs_ls_glob", "cs_smart_div", "cs_taker"]:
            out[c] = np.nan
    out["coin"] = coin
    return out


def compute_cross_sectional_ranks(trade_ts_needed: np.ndarray) -> pd.DataFrame:
    """
    Compute exact cross-sectional percentile ranks (0..1) across all 80 coins ONLY at timestamps
    where trades occur (massive speed & memory optimization!).
    """
    t0 = time.time()
    files = sorted(glob.glob(str(DATA_DIR / "*_USDT_15m.parquet")))
    coins = [os.path.basename(f).replace("_USDT_15m.parquet", "") for f in files]
    ts_set = set(int(x) for x in trade_ts_needed)

    parts = []
    with ProcessPoolExecutor(max_workers=10) as ex:
        for res in ex.map(_coin_cs_slice, coins):
            if len(res) > 0:
                sub = res[res["ts"].isin(ts_set)]
                if len(sub) > 0:
                    parts.append(sub)

    if not parts:
        return pd.DataFrame()
    big = pd.concat(parts, ignore_index=True)
    rank_cols = ["cs_oi_1h", "cs_oi_4h", "cs_funding", "cs_ls_glob", "cs_smart_div", "cs_taker", "cs_basis", "cs_fcvd_4h"]
    for c in rank_cols:
        big[f"rk_{c}"] = big.groupby("ts")[c].rank(pct=True)
    keep = ["ts", "coin"] + [f"rk_{c}" for c in rank_cols]
    print(f"  [CROSS-SECTIONAL RANK] Computed 80-coin ranks for {len(big):,} (ts, coin) pairs in {time.time()-t0:.1f}s", flush=True)
    return big[keep]


def process_coin_v4(args: tuple[str, pd.DataFrame, pd.DataFrame]) -> tuple[np.ndarray, pd.DataFrame, np.ndarray]:
    """
    For one coin's trades:
      - Align microflow CVD & Spot-Perp Basis features
      - Extract 32-bar x 8-channel normalized sequence tensor (for 1D-CNN)
      - Extract Post-Entry survival snapshots at +2, +4, +8 bars (for AI Early-Cut SL)
    """
    coin, coin_trades, btc_df = args
    sys.path.insert(0, str(DATA_DIR / "bitget_demo_bot"))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_atr, pine_sma, pine_supertrend

    ohlcv = pd.read_parquet(DATA_DIR / f"{coin}_USDT_15m.parquet").sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts = ohlcv["timestamp"].to_numpy(dtype=np.int64)
    op = ohlcv["open"].to_numpy(dtype=np.float64)
    hi = ohlcv["high"].to_numpy(dtype=np.float64)
    lo = ohlcv["low"].to_numpy(dtype=np.float64)
    cl = ohlcv["close"].to_numpy(dtype=np.float64)
    vol = ohlcv["volume"].to_numpy(dtype=np.float64)
    n = len(cl)

    atr14 = pine_atr(hi, lo, cl, 14)
    vol_ma = pine_sma(vol, 20)
    _, st_dir, _ = pine_supertrend(hi, lo, cl, 3.0, 21)

    # Align BTC 15m returns onto coin's 15m bars
    b_al = pd.merge_asof(pd.DataFrame({"timestamp": ts}), btc_df, on="timestamp", direction="backward", tolerance=900_000)
    btc_ret15 = b_al["btc_ret_15m"].fillna(0.0).to_numpy(dtype=np.float64)
    btc_cl = b_al["btc_close"].ffill().to_numpy(dtype=np.float64)

    # Load Derivatives OI 15m change
    oi_15m_chg = np.zeros(n, dtype=np.float64)
    oi_val = np.full(n, np.nan, dtype=np.float64)
    dp = DERIV_DIR / f"{coin}_derivatives_15m.parquet"
    if dp.exists():
        ddf = pd.read_parquet(dp, columns=["ts", "sum_open_interest_value"]).sort_values("ts").drop_duplicates("ts")
        if len(ddf) > 10:
            # derivatives ts is bar close; align to ts + 900_000
            m_oi = pd.merge_asof(pd.DataFrame({"ts": ts + 900_000}), ddf, on="ts", direction="backward", tolerance=3_600_000)
            oi_s = m_oi["sum_open_interest_value"].astype(np.float64).replace(0, np.nan)
            oi_val = oi_s.to_numpy()
            oi_15m_chg = oi_s.pct_change(1, fill_method=None).clip(-0.15, 0.15).fillna(0.0).to_numpy()

    # Load Microflow 15m (Futures CVD + Spot Basis)
    f_delta = np.full(n, np.nan, dtype=np.float64)
    s_delta = np.full(n, np.nan, dtype=np.float64)
    basis = np.full(n, np.nan, dtype=np.float64)
    s_share = np.full(n, np.nan, dtype=np.float64)
    f_trades = np.full(n, np.nan, dtype=np.float64)

    mp = MICRO_DIR / f"{coin}_microflow_15m.parquet"
    if mp.exists():
        mdf = pd.read_parquet(mp).sort_values("ts").drop_duplicates("ts")
        if len(mdf) > 10:
            mm = pd.merge_asof(pd.DataFrame({"ts": ts}), mdf, on="ts", direction="backward", tolerance=900_000)
            f_delta = mm["fut_delta_ratio"].to_numpy(dtype=np.float64)
            s_delta = mm["spot_delta_ratio"].to_numpy(dtype=np.float64)
            basis = mm["basis_bps"].to_numpy(dtype=np.float64)
            s_share = mm["spot_vol_share"].to_numpy(dtype=np.float64)
            f_trades = mm["fut_trades"].to_numpy(dtype=np.float64)

    # Pre-compute causal rolling microflow indicators
    fd_s = pd.Series(f_delta)
    sd_s = pd.Series(s_delta)
    bs_s = pd.Series(basis)
    ft_s = pd.Series(f_trades)

    fcvd_1h = fd_s.rolling(4, min_periods=2).mean().to_numpy()
    fcvd_4h = fd_s.rolling(16, min_periods=4).mean().to_numpy()
    fcvd_12h = fd_s.rolling(48, min_periods=12).mean().to_numpy()
    scvd_4h = sd_s.rolling(16, min_periods=4).mean().to_numpy()
    basis_mu7 = bs_s.rolling(672, min_periods=48).mean().to_numpy()
    basis_sd7 = bs_s.rolling(672, min_periods=48).std().replace(0, np.nan).to_numpy()
    basis_z7 = np.clip((basis - basis_mu7) / np.where(np.isnan(basis_sd7), np.nan, basis_sd7), -6.0, 6.0)
    basis_chg_1h = (bs_s - bs_s.shift(4)).clip(-100.0, 100.0).to_numpy()
    trades_ma20 = ft_s.rolling(20, min_periods=5).mean().to_numpy()
    trades_ratio = np.where((~np.isnan(trades_ma20)) & (trades_ma20 > 1e-9), f_trades / trades_ma20, np.nan)

    # Map entry_ts -> bar index in ohlcv (entry_ts = ts[i + 1], signal bar = i)
    ts_map = {int(t): idx for idx, t in enumerate(ts)}
    orig_idxs = coin_trades.index.to_numpy(dtype=np.int64)
    m_cnt = len(orig_idxs)
    seqs = np.zeros((m_cnt, 8, 32), dtype=np.float32)
    extra_rows = []

    bar_rng = np.maximum(hi - lo, 1e-9)
    fd_zero = np.nan_to_num(f_delta, nan=0.0)

    for loc_i, (_, tr) in enumerate(coin_trades.iterrows()):
        ent_ts = int(tr["entry_ts"])
        ex_ts = int(tr["exit_ts"])
        is_long = int(tr["is_long"]) == 1
        sgn = 1.0 if is_long else -1.0
        sl_pct = float(tr["sl_pct"])
        fee_r = float(tr["fee_r"])

        ent_bar = ts_map.get(ent_ts, -1)
        sig_bar = ent_bar - 1

        row_d: dict[str, float] = {
            "has_micro": 0.0,
            "fut_delta_entry_dir": np.nan,
            "fut_cvd_1h_dir": np.nan,
            "fut_cvd_4h_dir": np.nan,
            "fut_cvd_12h_dir": np.nan,
            "spot_delta_entry_dir": np.nan,
            "spot_cvd_4h_dir": np.nan,
            "cvd_spot_fut_div_dir": np.nan,
            "basis_bps_dir": np.nan,
            "basis_z7d_dir": np.nan,
            "basis_chg_1h_dir": np.nan,
            "spot_vol_share": np.nan,
            "fut_trades_ratio": np.nan,
        }
        for k in (2, 4, 8):
            row_d[f"pe{k}_alive"] = 0.0
            row_d[f"pe{k}_cur_r"] = np.nan
            row_d[f"pe{k}_max_r"] = np.nan
            row_d[f"pe{k}_min_r"] = np.nan
            row_d[f"pe{k}_btc_ret_dir"] = np.nan
            row_d[f"pe{k}_oi_chg"] = np.nan
            row_d[f"pe{k}_delta_dir"] = np.nan
            row_d[f"pe{k}_st_aligned"] = np.nan

        if sig_bar >= 35 and ent_bar < n:
            ep = float(op[ent_bar])
            ru = max(ep * (sl_pct / 100.0), 1e-9)
            # 1. Microflow features at signal bar
            if not np.isnan(f_delta[sig_bar]):
                row_d["has_micro"] = 1.0
                row_d["fut_delta_entry_dir"] = float(f_delta[sig_bar] * sgn)
                row_d["fut_cvd_1h_dir"] = float(fcvd_1h[sig_bar] * sgn) if not np.isnan(fcvd_1h[sig_bar]) else np.nan
                row_d["fut_cvd_4h_dir"] = float(fcvd_4h[sig_bar] * sgn) if not np.isnan(fcvd_4h[sig_bar]) else np.nan
                row_d["fut_cvd_12h_dir"] = float(fcvd_12h[sig_bar] * sgn) if not np.isnan(fcvd_12h[sig_bar]) else np.nan
                row_d["fut_trades_ratio"] = float(np.clip(trades_ratio[sig_bar], 0.0, 20.0)) if not np.isnan(trades_ratio[sig_bar]) else np.nan
            if not np.isnan(s_delta[sig_bar]):
                row_d["spot_delta_entry_dir"] = float(s_delta[sig_bar] * sgn)
                row_d["spot_cvd_4h_dir"] = float(scvd_4h[sig_bar] * sgn) if not np.isnan(scvd_4h[sig_bar]) else np.nan
                if not np.isnan(scvd_4h[sig_bar]) and not np.isnan(fcvd_4h[sig_bar]):
                    row_d["cvd_spot_fut_div_dir"] = float((scvd_4h[sig_bar] - fcvd_4h[sig_bar]) * sgn)
            if not np.isnan(basis[sig_bar]):
                row_d["basis_bps_dir"] = float(np.clip(basis[sig_bar] * sgn, -150.0, 150.0))
                row_d["basis_z7d_dir"] = float(basis_z7[sig_bar] * sgn) if not np.isnan(basis_z7[sig_bar]) else np.nan
                row_d["basis_chg_1h_dir"] = float(basis_chg_1h[sig_bar] * sgn) if not np.isnan(basis_chg_1h[sig_bar]) else np.nan
            if not np.isnan(s_share[sig_bar]):
                row_d["spot_vol_share"] = float(s_share[sig_bar])

            # 2. 32-bar normalized sequence ending at sig_bar (inclusive)
            s0 = sig_bar - 31
            s1 = sig_bar + 1
            a_ref = max(float(atr14[sig_bar]), 1e-9)
            v_ref = max(float(vol_ma[sig_bar]), 1e-9)
            c_ref = float(cl[sig_bar])

            seqs[loc_i, 0, :] = np.clip(sgn * (cl[s0:s1] - c_ref) / ru, -6.0, 6.0)
            seqs[loc_i, 1, :] = ((hi[s0:s1] - np.maximum(op[s0:s1], cl[s0:s1])) / bar_rng[s0:s1]) if is_long else ((np.minimum(op[s0:s1], cl[s0:s1]) - lo[s0:s1]) / bar_rng[s0:s1])
            seqs[loc_i, 2, :] = ((np.minimum(op[s0:s1], cl[s0:s1]) - lo[s0:s1]) / bar_rng[s0:s1]) if is_long else ((hi[s0:s1] - np.maximum(op[s0:s1], cl[s0:s1])) / bar_rng[s0:s1])
            seqs[loc_i, 3, :] = np.clip(sgn * (cl[s0:s1] - op[s0:s1]) / a_ref, -5.0, 5.0)
            seqs[loc_i, 4, :] = np.clip(np.log1p(vol[s0:s1] / v_ref), 0.0, 4.0)
            seqs[loc_i, 5, :] = np.clip(fd_zero[s0:s1] * sgn, -1.0, 1.0)
            seqs[loc_i, 6, :] = np.clip(oi_15m_chg[s0:s1] * 20.0, -3.0, 3.0)
            seqs[loc_i, 7, :] = np.clip(btc_ret15[s0:s1] * sgn * 50.0, -5.0, 5.0)

            # 3. Post-entry survival snapshots at +2, +4, +8 bars (strictly causal if trade still open!)
            for k in (2, 4, 8):
                b_end = ent_bar + k - 1
                if b_end < n and (ts[b_end] + 900_000) < ex_ts:
                    row_d[f"pe{k}_alive"] = 1.0
                    cur_px = float(cl[b_end])
                    gross_cur_r = sgn * (cur_px - ep) / ru
                    row_d[f"pe{k}_cur_r"] = float(gross_cur_r - fee_r)
                    if is_long:
                        row_d[f"pe{k}_max_r"] = float((np.max(hi[ent_bar:b_end + 1]) - ep) / ru)
                        row_d[f"pe{k}_min_r"] = float((np.min(lo[ent_bar:b_end + 1]) - ep) / ru)
                    else:
                        row_d[f"pe{k}_max_r"] = float((ep - np.min(lo[ent_bar:b_end + 1])) / ru)
                        row_d[f"pe{k}_min_r"] = float((ep - np.max(hi[ent_bar:b_end + 1])) / ru)
                    if btc_cl[sig_bar] > 1e-9:
                        row_d[f"pe{k}_btc_ret_dir"] = float(sgn * (btc_cl[b_end] / btc_cl[sig_bar] - 1.0))
                    if not np.isnan(oi_val[sig_bar]) and not np.isnan(oi_val[b_end]) and oi_val[sig_bar] > 1e-9:
                        row_d[f"pe{k}_oi_chg"] = float(np.clip(oi_val[b_end] / oi_val[sig_bar] - 1.0, -0.5, 0.5))
                    row_d[f"pe{k}_delta_dir"] = float(np.mean(fd_zero[ent_bar:b_end + 1]) * sgn)
                    row_d[f"pe{k}_st_aligned"] = 1.0 if ((is_long and st_dir[b_end] < 0) or ((not is_long) and st_dir[b_end] > 0)) else 0.0

        extra_rows.append(row_d)

    return orig_idxs, pd.DataFrame(extra_rows), seqs


def main():
    t0 = time.time()
    print("=== LM v4 EXTRACTOR: MICROFLOW (CVD/BASIS) + CROSS-SECTIONAL RANK + 32-BAR SEQ + POST-ENTRY ===", flush=True)
    df = pd.read_parquet(PARQUET_V3).reset_index(drop=True)
    btc_df = _build_btc_15m_ret()

    # 1. Cross-sectional ranks across all 80 coins at trade bar close timestamps (= entry_ts)
    cs_ranks = compute_cross_sectional_ranks(df["entry_ts"].unique())

    # 2. Per-coin microflow, 32-bar sequences, post-entry snapshots
    n = len(df)
    all_seqs = np.zeros((n, 8, 32), dtype=np.float32)
    extra_parts = []
    idx_parts = []

    groups = [(sym.split("/")[0], grp, btc_df) for sym, grp in df.groupby("symbol", sort=False)]
    with ProcessPoolExecutor(max_workers=10) as ex:
        futs = [ex.submit(process_coin_v4, g) for g in groups]
        for fut in as_completed(futs):
            oidx, edf, seq = fut.result()
            all_seqs[oidx] = seq
            edf.index = oidx
            extra_parts.append(edf)
            idx_parts.append(oidx)

    extra_df = pd.concat(extra_parts).sort_index()
    df_v4 = pd.concat([df, extra_df], axis=1)

    # Merge directional cross-sectional ranks
    if len(cs_ranks) > 0:
        df_v4["_coin"] = df_v4["symbol"].str.split("/").str[0]
        df_v4 = df_v4.merge(cs_ranks, left_on=["entry_ts", "_coin"], right_on=["ts", "coin"], how="left")
        df_v4 = df_v4.drop(columns=["_coin", "ts", "coin"], errors="ignore")
        # Convert directional ranks so higher = more aligned/bullish for this trade's side
        is_short = df_v4["is_long"] == 0
        for col in ["rk_cs_funding", "rk_cs_ls_glob", "rk_cs_smart_div", "rk_cs_taker", "rk_cs_basis", "rk_cs_fcvd_4h"]:
            if col in df_v4.columns:
                df_v4.loc[is_short, col] = 1.0 - df_v4.loc[is_short, col]

    out_pq = OUT_DIR / "trades_80coins_v4.parquet"
    out_seq = OUT_DIR / "seq_32bars_v4.npy"
    df_v4.to_parquet(out_pq, index=False)
    np.save(out_seq, all_seqs)

    oos = df_v4[df_v4["year"] >= 2024]
    print(f"\n[DONE LM v4 EXTRACT] {len(df_v4):,} trades ({df_v4.shape[1]} cols) -> {out_pq} ({time.time()-t0:.1f}s)")
    print(f"  Seq tensor: {all_seqs.shape} -> {out_seq}")
    print(f"  OOS Microflow coverage: {oos['has_micro'].mean()*100:.1f}% | Spot Basis coverage: {(~oos['basis_bps_dir'].isna()).mean()*100:.1f}% | CS-Rank coverage: {(~oos['rk_cs_oi_1h'].isna()).mean()*100:.1f}%")
    print(f"  Post-Entry alive rates OOS: +2bars={oos['pe2_alive'].mean()*100:.1f}% | +4bars={oos['pe4_alive'].mean()*100:.1f}% | +8bars={oos['pe8_alive'].mean()*100:.1f}%")


if __name__ == "__main__":
    main()

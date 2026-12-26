"""
Production Trainer — ML Surgical Sniper S9b (Pure 0x/1x Fixed 1.0R · 1m + 5m + Spot-vs-Perp + Altcoin Breadth + TD_018).

Kiến trúc 2 tầng chống lọc nhầm siêu sóng (100% dữ liệu thật, Strict Expanding Walk-Forward OOS 2020-2026):
  - Dữ liệu đầy đủ:
      * 15m 8 năm + Tường cấu trúc 4H/1D/1W + 5m Taker/Absorption
      * Spot-vs-Perp 15m (17f): Spot CVD vs Futures CVD 1h/4h/24h, Spot Volume Share Z24h/Chg4h, Basis 4h/Z24h/Chg1h, Trades Ratio
      * Altcoin Market Breadth (15f): 80-coin breadth 1h/4h, Alt beat BTC 1h/4h, ETH/BTC, SOL/BTC, BTC.D proxy, Coin excess 4h, Herd 15m
      * 1m Intra-Bar BOS Microstructure (14f): break_minute, hold_ratio, last3 ret/vol/taker, last1 taker, 1m CVD slope/div, climax vol, whale last3, pre15 taker
  - Tầng 1 (S1_FUNDING_PURE — Bẫy Funding quá nóng, âm R 5/5 năm):
      funding_bps_dir > 1.8  OR  (funding_bps_dir > 1.2 & sl_pct > 1.3%)  OR  (funding_z30d_dir > 1.5 & sl_pct > 1.3%)
  - Tầng 2 (Fat-Tail-Safe AI Consensus + Bắt buộc Cờ Đỏ thực tế xác nhận):
      has_deriv == 1 AND score <= thr_q20 AND p_sup < p70 AND >= 1 Red Flag!

Xuất ra:
  * sl_nham_gatekeeper_v4_champion.pkl  (Production model train 2018-2025 + Val 2026)
  * lm_v4_wf_mults.parquet              (Strict Expanding OOS 2020-2026 0.0/1.0 cho thống kê 8 năm)
  * ml_sniper_s9b_report.json
"""
from __future__ import annotations

import json
import pickle
import sys
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
DERIV_DIR = DATA_DIR / "derivatives"
MF_DIR = DERIV_DIR / "microflow_15m"
KLINES_1M_DIR = DERIV_DIR / "klines_1m"
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"

CHAMPION_PKL = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
WF_MULTS_OUT = SL_AI_DIR / "lm_v4_wf_mults.parquet"
REPORT_OUT = SL_AI_DIR / "ml_sniper_s9b_report.json"

sys.path.insert(0, str(SL_AI_DIR))
from train_ml_v4_final import ML_V4_FINAL_COLS, load_top40
from train_ml_pa_a_20 import _extract_coin_pa_a, BOT_16
from train_ml_sniper_s6 import (
    CONSENSUS_Q,
    SUP_GUARD_Q,
    compute_funding_hard_trap,
    compute_red_flag_mask,
    fit_sniper_s6_bundle,
    predict_sniper_s6,
)

M1_COLS = [
    "m1_break_minute", "m1_hold_ratio", "m1_last3_ret_ratio",
    "m1_last3_vol_share", "m1_last3_taker_dir", "m1_last1_taker_dir",
    "m1_cvd_slope_dir", "m1_cvd_end_div", "m1_max_vol_min",
    "m1_climax_vol_ratio", "m1_green_mins_ratio", "m1_whale_last3",
    "m1_pre15_taker_dir", "m1_vol_accel_ratio",
]

SP_COLS = [
    "mf_spot_vol_share", "mf_spot_vol_share_z24h", "mf_spot_vol_share_chg4h",
    "mf_spot_cvd_1h_dir", "mf_spot_cvd_4h_dir", "mf_spot_cvd_24h_dir",
    "mf_fut_cvd_1h_dir", "mf_fut_cvd_4h_dir", "mf_fut_cvd_24h_dir",
    "mf_perp_spot_div_15m_dir", "mf_perp_spot_div_1h_dir",
    "mf_perp_spot_div_4h_dir", "mf_perp_spot_div_24h_dir",
    "mf_basis_4h_mean_dir", "mf_basis_z24h_dir", "mf_basis_chg_1h_dir",
    "mf_fut_trades_ratio",
]

BR_COLS = [
    "br_mkt_green_1h_dir", "br_mkt_green_4h_dir", "br_mkt_med_ret_1h_dir", "br_mkt_med_ret_4h_dir",
    "br_alt_beat_btc_1h_dir", "br_alt_beat_btc_4h_dir", "br_btc_dom_4h_dir", "br_mkt_vol_surge",
    "br_eth_btc_1h_dir", "br_eth_btc_4h_dir", "br_eth_btc_24h_dir",
    "br_sol_btc_4h_dir", "br_sol_btc_24h_dir", "br_coin_excess_4h_dir", "br_herd_same_15m",
]


def _extract_coin_spot_perp(args: tuple[str, pd.DataFrame]) -> pd.DataFrame:
    base, g = args
    mf_pq = MF_DIR / f"{base}_microflow_15m.parquet"
    if not mf_pq.exists():
        return pd.DataFrame(np.nan, index=g.index, columns=SP_COLS)

    dmf = pd.read_parquet(mf_pq).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    ts = dmf["ts"].to_numpy(dtype=np.int64)
    fdr = pd.Series(dmf["fut_delta_ratio"].to_numpy(dtype=np.float64))
    sdr = pd.Series(dmf["spot_delta_ratio"].to_numpy(dtype=np.float64))
    bas = pd.Series(dmf["basis_bps"].to_numpy(dtype=np.float64))
    svs = pd.Series(dmf["spot_vol_share"].to_numpy(dtype=np.float64))
    ftr = pd.Series(dmf["fut_trades"].to_numpy(dtype=np.float64))

    svs_ma24 = svs.rolling(96, min_periods=12).mean()
    svs_sd24 = svs.rolling(96, min_periods=12).std().replace(0, np.nan)
    svs_z24 = ((svs - svs_ma24) / svs_sd24).clip(-5.0, 5.0).to_numpy()
    svs_chg4 = (svs - svs.rolling(16, min_periods=4).mean()).to_numpy()
    svs_a = svs.to_numpy()

    s_cvd1 = sdr.rolling(4, min_periods=2).mean().to_numpy()
    s_cvd4 = sdr.rolling(16, min_periods=4).mean().to_numpy()
    s_cvd24 = sdr.rolling(96, min_periods=16).mean().to_numpy()
    f_cvd1 = fdr.rolling(4, min_periods=2).mean().to_numpy()
    f_cvd4 = fdr.rolling(16, min_periods=4).mean().to_numpy()
    f_cvd24 = fdr.rolling(96, min_periods=16).mean().to_numpy()
    fdr_a, sdr_a = fdr.to_numpy(), sdr.to_numpy()

    bas_4h = bas.rolling(16, min_periods=4).mean().to_numpy()
    bas_ma24 = bas.rolling(96, min_periods=12).mean()
    bas_sd24 = bas.rolling(96, min_periods=12).std().replace(0, np.nan)
    bas_z24 = ((bas - bas_ma24) / bas_sd24).clip(-6.0, 6.0).to_numpy()
    bas_chg1 = (bas - bas.shift(4)).clip(-50.0, 50.0).to_numpy()
    ftr_rat = (ftr / ftr.rolling(96, min_periods=12).mean().replace(0, np.nan)).clip(0.05, 15.0).to_numpy()

    rows = []
    for idx, tr in g.iterrows():
        sig_ms = int(tr["entry_ts"]) - 900_000
        sgn = 1.0 if str(tr["side"]) == "long" else -1.0
        k = int(np.searchsorted(ts, sig_ms))
        if k < len(ts) and ts[k] == sig_ms:
            sc1, sc4, sc24 = s_cvd1[k] * sgn, s_cvd4[k] * sgn, s_cvd24[k] * sgn
            fc1, fc4, fc24 = f_cvd1[k] * sgn, f_cvd4[k] * sgn, f_cvd24[k] * sgn
            rows.append({
                "idx": idx,
                "mf_spot_vol_share": svs_a[k],
                "mf_spot_vol_share_z24h": svs_z24[k],
                "mf_spot_vol_share_chg4h": svs_chg4[k],
                "mf_spot_cvd_1h_dir": sc1, "mf_spot_cvd_4h_dir": sc4, "mf_spot_cvd_24h_dir": sc24,
                "mf_fut_cvd_1h_dir": fc1, "mf_fut_cvd_4h_dir": fc4, "mf_fut_cvd_24h_dir": fc24,
                "mf_perp_spot_div_15m_dir": (fdr_a[k] - sdr_a[k]) * sgn,
                "mf_perp_spot_div_1h_dir": fc1 - sc1,
                "mf_perp_spot_div_4h_dir": fc4 - sc4,
                "mf_perp_spot_div_24h_dir": fc24 - sc24,
                "mf_basis_4h_mean_dir": bas_4h[k] * sgn,
                "mf_basis_z24h_dir": bas_z24[k] * sgn,
                "mf_basis_chg_1h_dir": bas_chg1[k] * sgn,
                "mf_fut_trades_ratio": ftr_rat[k],
            })
        else:
            rows.append({"idx": idx, **{c: np.nan for c in SP_COLS}})
    return pd.DataFrame(rows).set_index("idx")


def _extract_coin_1m(args: tuple[str, pd.DataFrame]) -> pd.DataFrame:
    base, g = args
    pq1 = KLINES_1M_DIR / f"{base}_1m.parquet"
    if not pq1.exists():
        return pd.DataFrame(np.nan, index=g.index, columns=M1_COLS)

    d1 = pd.read_parquet(pq1).sort_values("ts").drop_duplicates("ts").reset_index(drop=True)
    ts = d1["ts"].to_numpy(dtype=np.int64)
    op = d1["open"].to_numpy(dtype=np.float64)
    hi = d1["high"].to_numpy(dtype=np.float64)
    lo = d1["low"].to_numpy(dtype=np.float64)
    cl = d1["close"].to_numpy(dtype=np.float64)
    vl = d1["vol"].to_numpy(dtype=np.float64)
    tb = d1["taker_buy_vol"].to_numpy(dtype=np.float64)
    tr = d1["trades"].to_numpy(dtype=np.float64)

    rows = []
    for idx, tr_row in g.iterrows():
        sig_open_ms = int(tr_row["entry_ts"]) - 900_000
        is_long = str(tr_row["side"]) == "long"
        sgn = 1.0 if is_long else -1.0

        k0 = int(np.searchsorted(ts, sig_open_ms))
        if k0 + 14 >= len(ts) or ts[k0] != sig_open_ms or ts[k0 + 14] != sig_open_ms + 840_000:
            rows.append({"idx": idx, **{c: np.nan for c in M1_COLS}})
            continue

        o15, h15, l15, c15 = op[k0 : k0 + 15], hi[k0 : k0 + 15], lo[k0 : k0 + 15], cl[k0 : k0 + 15]
        v15, tb15 = vl[k0 : k0 + 15], tb[k0 : k0 + 15]
        tr15 = np.maximum(tr[k0 : k0 + 15], 1.0)
        vt = max(float(v15.sum()), 1e-9)
        rng15 = max(float(h15.max() - l15.min()), 1e-9)

        if is_long:
            lvl_75 = float(l15.min()) + 0.75 * rng15
            above = c15 >= lvl_75
            green_m = c15 >= o15
        else:
            lvl_75 = float(h15.max()) - 0.75 * rng15
            above = c15 <= lvl_75
            green_m = c15 <= o15

        hits = np.where(above)[0]
        brk_min = float(hits[0]) if len(hits) > 0 else 14.0
        hold_rat = float(np.mean(above[int(brk_min):])) if int(brk_min) < 15 else 0.0
        last3_ret = float(((c15[14] - o15[12]) / rng15) * sgn)
        v_last3 = float(v15[12:15].sum())
        v_first7, v_last7 = float(v15[:7].sum()), float(v15[8:15].sum())
        vol_accel = float(np.clip(v_last7 / max(v_first7, 1e-9), 0.1, 10.0))

        delta15 = (2.0 * tb15 - v15) * sgn
        last3_tk = float(np.clip(delta15[12:15].sum() / max(v_last3, 1e-9), -1.0, 1.0))
        last1_tk = float(np.clip(delta15[14] / max(v15[14], 1e-9), -1.0, 1.0))
        cvd = np.cumsum(delta15)
        cvd_slope = float(np.clip((delta15[8:15].sum() - delta15[:7].sum()) / vt, -2.0, 2.0))
        cvd_end_div = float(np.clip((float(cvd.max()) - float(cvd[14])) / vt, 0.0, 2.0))

        vpt_last3 = v_last3 / max(float(tr15[12:15].sum()), 1.0)
        vpt_first12 = float(v15[:12].sum()) / max(float(tr15[:12].sum()), 1.0)
        whale_l3 = float(np.clip(vpt_last3 / max(vpt_first12, 1e-9), 0.1, 8.0))

        pre_tk = np.nan
        if k0 >= 15 and ts[k0 - 15] == sig_open_ms - 900_000:
            vp, tbp = vl[k0 - 15 : k0], tb[k0 - 15 : k0]
            pre_tk = float(np.clip((2.0 * float(tbp.sum()) / max(float(vp.sum()), 1e-9) - 1.0) * sgn, -1.0, 1.0))

        rows.append({
            "idx": idx,
            "m1_break_minute": brk_min,
            "m1_hold_ratio": hold_rat,
            "m1_last3_ret_ratio": float(np.clip(last3_ret, -1.5, 1.5)),
            "m1_last3_vol_share": v_last3 / vt,
            "m1_last3_taker_dir": last3_tk,
            "m1_last1_taker_dir": last1_tk,
            "m1_cvd_slope_dir": cvd_slope,
            "m1_cvd_end_div": cvd_end_div,
            "m1_max_vol_min": float(np.argmax(v15)),
            "m1_climax_vol_ratio": float(np.clip(float(v15.max()) / max(vt / 15.0, 1e-9), 1.0, 15.0)),
            "m1_green_mins_ratio": float(np.mean(green_m)),
            "m1_whale_last3": whale_l3,
            "m1_pre15_taker_dir": pre_tk,
            "m1_vol_accel_ratio": vol_accel,
        })
    return pd.DataFrame(rows).set_index("idx")


def _build_breadth_panel(symbols: list[str]) -> tuple[pd.DataFrame, pd.DataFrame]:
    ret1_dict, ret4_dict, ret24_dict, vs_dict = {}, {}, {}, {}
    for sym in symbols:
        base = sym.split("/")[0]
        pq = DATA_DIR / f"{base}_USDT_15m.parquet"
        if not pq.exists():
            continue
        d = pd.read_parquet(pq, columns=["timestamp", "close", "volume"]).sort_values("timestamp").drop_duplicates("timestamp")
        s_cl = pd.Series(d["close"].to_numpy(dtype=np.float64), index=d["timestamp"].to_numpy(dtype=np.int64))
        s_vl = pd.Series(d["volume"].to_numpy(dtype=np.float64), index=d["timestamp"].to_numpy(dtype=np.int64))
        ret1_dict[base] = (s_cl / s_cl.shift(4) - 1.0) * 100.0
        ret4_dict[base] = (s_cl / s_cl.shift(16) - 1.0) * 100.0
        if base in ("BTC", "ETH", "SOL"):
            ret24_dict[base] = (s_cl / s_cl.shift(96) - 1.0) * 100.0
        v_ma = s_vl.rolling(96, min_periods=16).mean().replace(0, np.nan)
        vs_dict[base] = (s_vl / v_ma).clip(0.05, 10.0)

    r1_df, r4_df, vs_df = pd.DataFrame(ret1_dict), pd.DataFrame(ret4_dict), pd.DataFrame(vs_dict)
    btc_r1, btc_r4 = r1_df["BTC"], r4_df["BTC"]
    alt_cols = [c for c in r4_df.columns if c != "BTC"]

    panel = pd.DataFrame(index=r4_df.index)
    panel["mkt_pct_green_1h"] = (r1_df > 0).mean(axis=1)
    panel["mkt_pct_green_4h"] = (r4_df > 0).mean(axis=1)
    panel["mkt_med_ret_1h"] = r1_df.median(axis=1)
    panel["mkt_med_ret_4h"] = r4_df.median(axis=1)
    panel["alt_beat_btc_1h"] = r1_df[alt_cols].gt(btc_r1, axis=0).mean(axis=1)
    panel["alt_beat_btc_4h"] = r4_df[alt_cols].gt(btc_r4, axis=0).mean(axis=1)
    panel["btc_dom_proxy_4h"] = btc_r4 - panel["mkt_med_ret_4h"]
    panel["mkt_vol_surge"] = vs_df.median(axis=1)
    if "ETH" in r1_df.columns:
        panel["eth_btc_1h"] = r1_df["ETH"] - btc_r1
        panel["eth_btc_4h"] = r4_df["ETH"] - btc_r4
        panel["eth_btc_24h"] = ret24_dict["ETH"] - ret24_dict["BTC"]
    if "SOL" in r4_df.columns:
        panel["sol_btc_4h"] = r4_df["SOL"] - btc_r4
        panel["sol_btc_24h"] = ret24_dict["SOL"] - ret24_dict["BTC"]
    return panel, r4_df


def main():
    t0 = time.time()
    print("=" * 106)
    print(" PRODUCTION TRAINER: ML SURGICAL SNIPER S9b (1m + 5m + Spot-vs-Perp + Altcoin Breadth + TD_018)")
    print("=" * 106, flush=True)

    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    top40 = set(load_top40(df))

    groups = [(sym.split("/")[0], grp) for sym, grp in df.groupby("symbol", sort=False)]
    parts_pa, parts_sp, parts_1m = [], [], []
    with ThreadPoolExecutor(max_workers=6) as ex:
        for p1 in ex.map(_extract_coin_pa_a, groups):
            if len(p1):
                parts_pa.append(p1)
        for p2 in ex.map(_extract_coin_spot_perp, groups):
            if len(p2):
                parts_sp.append(p2)
        for p3 in ex.map(_extract_coin_1m, groups):
            if len(p3):
                parts_1m.append(p3)
    for fdf in (pd.concat(parts_pa).sort_index(), pd.concat(parts_sp).sort_index(), pd.concat(parts_1m).sort_index()):
        for col in fdf.columns:
            df[col] = fdf[col]

    panel, r4_df = _build_breadth_panel(sorted(df["symbol"].unique().tolist()))
    sig_ts_arr = df["entry_ts"].to_numpy(dtype=np.int64) - 900_000
    sgn_arr = np.where(df["is_long"].to_numpy() == 1, 1.0, -1.0)
    is_long_b = df["is_long"].to_numpy() == 1
    p_al = panel.reindex(sig_ts_arr)

    df["br_mkt_green_1h_dir"] = np.where(is_long_b, p_al["mkt_pct_green_1h"].to_numpy(), 1.0 - p_al["mkt_pct_green_1h"].to_numpy())
    df["br_mkt_green_4h_dir"] = np.where(is_long_b, p_al["mkt_pct_green_4h"].to_numpy(), 1.0 - p_al["mkt_pct_green_4h"].to_numpy())
    df["br_mkt_med_ret_1h_dir"] = p_al["mkt_med_ret_1h"].to_numpy() * sgn_arr
    df["br_mkt_med_ret_4h_dir"] = p_al["mkt_med_ret_4h"].to_numpy() * sgn_arr
    df["br_alt_beat_btc_1h_dir"] = np.where(is_long_b, p_al["alt_beat_btc_1h"].to_numpy(), 1.0 - p_al["alt_beat_btc_1h"].to_numpy())
    df["br_alt_beat_btc_4h_dir"] = np.where(is_long_b, p_al["alt_beat_btc_4h"].to_numpy(), 1.0 - p_al["alt_beat_btc_4h"].to_numpy())
    df["br_btc_dom_4h_dir"] = p_al["btc_dom_proxy_4h"].to_numpy() * sgn_arr
    df["br_mkt_vol_surge"] = p_al["mkt_vol_surge"].to_numpy()
    df["br_eth_btc_1h_dir"] = p_al["eth_btc_1h"].to_numpy() * sgn_arr
    df["br_eth_btc_4h_dir"] = p_al["eth_btc_4h"].to_numpy() * sgn_arr
    df["br_eth_btc_24h_dir"] = p_al["eth_btc_24h"].to_numpy() * sgn_arr
    df["br_sol_btc_4h_dir"] = p_al["sol_btc_4h"].to_numpy() * sgn_arr
    df["br_sol_btc_24h_dir"] = p_al["sol_btc_24h"].to_numpy() * sgn_arr
    med4 = p_al["mkt_med_ret_4h"].to_numpy()
    coin_r4 = np.full(len(df), np.nan)
    for base, grp in df.groupby(df["symbol"].str.split("/").str[0], sort=False):
        if base in r4_df.columns:
            idx_g = grp.index.to_numpy()
            coin_r4[idx_g] = r4_df[base].reindex(sig_ts_arr[idx_g]).to_numpy()
    df["br_coin_excess_4h_dir"] = (coin_r4 - med4) * sgn_arr

    ts = df["entry_ts"].to_numpy(dtype=np.int64)
    sec_in_8h = (ts // 1000) % 28800
    df["mins_to_funding_8h"] = np.minimum(sec_in_8h / 60.0, (28800 - sec_in_8h) / 60.0)
    fr = df["funding_bps_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    oi4 = df["oi_chg_4h"].fillna(0.0).to_numpy(dtype=np.float64)
    lsg = df["ls_global_dir"].fillna(0.0).to_numpy(dtype=np.float64)
    df["funding_x_oi_squeeze"] = np.clip(fr * oi4 * 10.0, -50.0, 50.0)
    df["crowded_ls_squeeze"] = np.clip(fr * lsg, -50.0, 50.0)

    herd_1h = np.zeros(len(df), dtype=np.float64)
    herd_15m = np.zeros(len(df), dtype=np.float64)
    sides_arr = df["is_long"].to_numpy()
    j1 = j2 = 0
    for i in range(len(df)):
        while ts[i] - ts[j1] > 3_600_000:
            j1 += 1
        while ts[i] - ts[j2] > 0:
            j2 += 1
        if i > j1:
            herd_1h[i] = float(np.sum(sides_arr[j1:i] == sides_arr[i]))
        k_end = i
        while k_end + 1 < len(df) and ts[k_end + 1] == ts[i]:
            k_end += 1
        herd_15m[i] = float(np.sum(sides_arr[j2 : k_end + 1] == sides_arr[i]) - 1)
    df["herd_same_dir_1h"] = herd_1h
    df["br_herd_same_15m"] = herd_15m
    df["is_doa_trap"] = ((df["exit_type"] == "sl") & (df["max_r"] < 0.45)).astype(np.int32)
    df["has_deriv"] = (df["funding_bps_dir"].notna() | df["taker_ratio_dir"].notna()).astype(np.int32)

    base_crypto = [c for c in ML_V4_FINAL_COLS if c not in ("hours_to_macro", "is_macro_win_2h") and c in df.columns]
    pa_a_new = [
        "dist_wall_4h_r", "dist_pdhl_r", "dist_weekly_hl_r", "wall_squeeze_r",
        "pos_in_weekly_range", "near_wall_1r",
        "m5_last_taker_dir", "m5_taker_accel", "m5_last_bar_fade",
        "m5_vol_frontload", "m5_absorption_score", "m5_whale_size_ratio",
        "mf_fut_delta_dir", "mf_spot_delta_dir", "mf_basis_dir",
        "mins_to_funding_8h", "funding_x_oi_squeeze", "crowded_ls_squeeze", "herd_same_dir_1h",
    ]
    all_cols = list(dict.fromkeys(base_crypto + pa_a_new + SP_COLS + BR_COLS + M1_COLS))

    f_hard_all = compute_funding_hard_trap(df)
    red_flag_all = compute_red_flag_mask(df)

    # 1. Strict Expanding Walk-Forward OOS 2020..2026 -> lm_v4_wf_mults.parquet
    n = len(df)
    keep_oos = np.ones(n, dtype=bool)
    aucs = {}
    for yr in [2020, 2021, 2022, 2023, 2024, 2025, 2026]:
        tr = df[df["year"] <= yr - 2]
        va = df[df["year"] == yr - 1]
        te = df[df["year"] == yr]
        if len(tr) < 150 or len(va) < 100 or len(te) == 0:
            continue
        b = fit_sniper_s6_bundle(tr, va, all_cols, top40)
        tp = predict_sniper_s6(b, te)
        ti = te.index.to_numpy()
        te_has_d = te["has_deriv"].to_numpy() == 1
        blk_l1 = f_hard_all[ti]
        blk_l2 = te_has_d & (tp["utility"] <= b["thr_block_util"]) & (tp["p_sup"] < b["sup_guard_thr"]) & red_flag_all[ti]
        keep_oos[ti] = ~(blk_l1 | blk_l2)
        auc_d = roc_auc_score(te["is_doa_trap"].to_numpy(), tp["p_doa"])
        aucs[str(yr)] = round(float(auc_d), 4)
        blk_r = df.loc[ti[~keep_oos[ti]], "net_r"].sum() if (~keep_oos[ti]).any() else 0.0
        print(f"  WF {yr}: N={len(te):4d} | Kept={keep_oos[ti].mean()*100:5.1f}% | BlkSum={blk_r:+7.1f}R | AUC_DOA={auc_d:.4f}", flush=True)

    # 2. Final Production Model (Train 2018-2025 + Val 2026)
    tr_p = df[df["year"] <= 2025]
    va_p = df[df["year"] == 2026]
    prod = fit_sniper_s6_bundle(tr_p, va_p, all_cols, top40)
    prod["version"] = "ML_SNIPER_S9B_Pure01"
    vp = predict_sniper_s6(prod, va_p)
    prod_auc_doa = float(roc_auc_score(va_p["is_doa_trap"].to_numpy(), vp["p_doa"]))

    with open(CHAMPION_PKL, "wb") as f:
        pickle.dump(prod, f)

    wf_df = pd.DataFrame({
        "base": df["symbol"].str.split("/").str[0],
        "entry_ts": df["entry_ts"].to_numpy(dtype=np.int64),
        "base_mult": np.where(keep_oos, 1.0, 0.0).astype(np.float64),
        "is_boost": np.zeros(n, dtype=np.int8),
    })
    wf_df = wf_df[df["year"].to_numpy() >= 2020].reset_index(drop=True)
    wf_df.to_parquet(WF_MULTS_OUT, index=False)

    REPORT_OUT.write_text(json.dumps({
        "version": prod["version"],
        "consensus_q": CONSENSUS_Q,
        "sup_guard_q": SUP_GUARD_Q,
        "td_floor_rr_ml": prod["td_floor_rr_ml"],
        "td_min_close_rr_ml": prod["td_min_close_rr_ml"],
        "n_features": len(prod["feature_cols"]),
        "feature_cols": prod["feature_cols"],
        "thr_block_util": round(prod["thr_block_util"], 4),
        "sup_guard_thr": round(prod["sup_guard_thr"], 4),
        "prod_val26_auc_doa": round(prod_auc_doa, 4),
        "wf_auc_doa": aucs,
        "elapsed_sec": round(time.time() - t0, 1),
    }, indent=2), encoding="utf-8")

    print(f"\nSAVED Production Sniper S9b -> {CHAMPION_PKL}")
    print(f"Val26 AUC_DOA={prod_auc_doa:.4f} | thr={prod['thr_block_util']:+.4f} | sup_thr={prod['sup_guard_thr']:.4f} | {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

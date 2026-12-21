"""
Kiểm định 8 năm (2018–2026, 20 coin M15) cho 16 phương án Trailing Stop sau +2.0R
nhằm TĂNG CẢ WIN RATE LẪN TỔNG R so với Code F gốc (ST(10, 3.0) @ 2.0R).
Giữ nguyên 100% tín hiệu vào lệnh gốc — CHƯA SỬA CODE PINE SCRIPT.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.indicators import compute_atr, compute_pivots, compute_supertrend, tv_ema
from src.v2_engine import resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0
BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}

METHODS = [
    ("T00_Base",          "0. Gốc: ST M15(10,3.0) sau +2.0R (BE 0.0R)"),
    ("T01_ST1H_F02",      "1. ST 1H(10,3.0) sau +2.0R + Khóa sàn +0.2R"),
    ("T02_ST1H_F05",      "2. ST 1H(10,3.0) sau +2.0R + Khóa sàn +0.5R"),
    ("T03_ST1H_F10",      "3. ST 1H(10,3.0) sau +2.0R + Khóa sàn +1.0R"),
    ("T04_ST4_F02",       "4. ST M15(10,4.0) sau +2.0R + Khóa sàn +0.2R"),
    ("T05_ST4_F05",       "5. ST M15(10,4.0) sau +2.0R + Khóa sàn +0.5R"),
    ("T06_ST4_F10",       "6. ST M15(10,4.0) sau +2.0R + Khóa sàn +1.0R"),
    ("T07_ST5_F05",       "7. ST M15(10,5.0) sau +2.0R + Khóa sàn +0.5R"),
    ("T08_P20_ST1H",      "8. Chốt 20% @ +2.0R + Gồng 80% ST 1H (BE 0.0R)"),
    ("T09_P25_ST1H",      "9. Chốt 25% @ +2.0R + Gồng 75% ST 1H (BE 0.0R)"),
    ("T10_P25_ST4",       "10. Chốt 25% @ +2.0R + Gồng 75% ST M15(10,4.0)"),
    ("T11_Hybrid_1H_M15", "11. Lai 2 tầng: ST 1H (2-5R) -> siết ST M15 (>5R) + Sàn +0.3R"),
    ("T12_ST1H25_F03",    "12. ST 1H(10,2.5) sau +2.0R + Khóa sàn +0.3R"),
    ("T13_ST30m_F03",     "13. ST 30m(10,3.0) sau +2.0R + Khóa sàn +0.3R"),
    ("T14_Early16_ST1H",  "14. Khóa +0.2R sớm @ +1.6R -> bật ST 1H @ +2.0R"),
    ("T15_Giveback60",    "15. Khóa 60% đỉnh lãi (MFE*0.6, sàn +0.5R) sau +2.0R"),
    ("T16_Donch20_F03",   "16. Turtle Donchian 20 nến sau +2.0R + Khóa sàn +0.3R"),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def _merge_htf_st(df: pd.DataFrame, tf_min: int, factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    dft = resample_ohlcv(df, tf_min)
    st, dr, atr = compute_supertrend(
        dft["high"].to_numpy(dtype=np.float64),
        dft["low"].to_numpy(dtype=np.float64),
        dft["close"].to_numpy(dtype=np.float64),
        10, factor,
    )
    s = pd.DataFrame({
        "timestamp": dft["timestamp"].to_numpy(dtype=np.int64),
        "st": pd.Series(st).shift(1).to_numpy(dtype=np.float64),
        "dr": pd.Series(dr.astype(np.float64)).shift(1).to_numpy(dtype=np.float64),
        "atr": pd.Series(atr).shift(1).to_numpy(dtype=np.float64),
    }).sort_values("timestamp")
    m = pd.merge_asof(df[["timestamp"]], s, on="timestamp", direction="backward")
    return (
        m["st"].to_numpy(dtype=np.float64),
        m["dr"].fillna(0).to_numpy(dtype=np.int8),
        m["atr"].fillna(0).to_numpy(dtype=np.float64),
    )


def run_coin_all(args: tuple[str, str]) -> dict[str, list[tuple]]:
    sym, p_str = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {m[0]: [] for m in METHODS}

    # 4H EMA200 (shift 1)
    df_4h = resample_ohlcv(df, 240)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    s4 = pd.DataFrame({
        "timestamp": df_4h["timestamp"].to_numpy(dtype=np.int64),
        "h4_c": pd.Series(c4).shift(1).to_numpy(dtype=np.float64),
        "h4_e": pd.Series(tv_ema(c4, 200)).shift(1).to_numpy(dtype=np.float64),
    }).sort_values("timestamp")
    m4 = pd.merge_asof(df[["timestamp"]], s4, on="timestamp", direction="backward")
    h4_c = m4["h4_c"].to_numpy(dtype=np.float64)
    h4_e = m4["h4_e"].to_numpy(dtype=np.float64)

    # HTF Supertrends (shift 1 — non-repainting)
    h1_st30, h1_dr30, h1_atr30 = _merge_htf_st(df, 60, 3.0)
    h1_st25, h1_dr25, h1_atr25 = _merge_htf_st(df, 60, 2.5)
    m30_st30, m30_dr30, m30_atr30 = _merge_htf_st(df, 30, 3.0)

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)

    st3_val, st3_dir, atr10 = compute_supertrend(hi, lo, cl, 10, 3.0)
    st4_val, st4_dir, _ = compute_supertrend(hi, lo, cl, 10, 4.0)
    st5_val, st5_dir, _ = compute_supertrend(hi, lo, cl, 10, 5.0)
    atr14 = compute_atr(hi, lo, cl, 14)
    atr50 = compute_atr(hi, lo, cl, 50)
    ema200 = tv_ema(cl, 200)
    ph, pl = compute_pivots(hi, lo, 5)

    # Donchian 20 (lowest low / highest high of past 20 bars)
    don_lo20 = pd.Series(lo).rolling(20, min_periods=20).min().to_numpy(dtype=np.float64)
    don_hi20 = pd.Series(hi).rolling(20, min_periods=20).max().to_numpy(dtype=np.float64)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    # Precompute tín hiệu vào lệnh gốc
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_sl = np.zeros(n, dtype=np.float64)
    sig_rk = np.zeros(n, dtype=np.float64)

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True

    for i in range(10, n):
        if not np.isnan(ph[i]):
            last_sh, sh_broken = ph[i], False
        if not np.isnan(pl[i]):
            last_sl, sl_broken = pl[i], False
        bull_bos = (not np.isnan(last_sh)) and (not sh_broken) and (cl[i] > last_sh)
        bear_bos = (not np.isnan(last_sl)) and (not sl_broken) and (cl[i] < last_sl)
        if bull_bos:
            sh_broken = True
        if bear_bos:
            sl_broken = True
        if not (bull_bos or bear_bos):
            continue
        if np.isnan(atr10[i]) or atr10[i] <= 0 or np.isnan(st3_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(m15_vol[i]):
            continue

        l_ok = bull_bos and (st3_dir[i] < 0) and (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i])
        s_ok = bear_bos and (st3_dir[i] > 0) and (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i])
        if not (l_ok or s_ok):
            continue

        br = max(hi[i] - lo[i], 1e-12)
        body_r = abs(cl[i] - op[i]) / br
        if not (vol_r20[i] >= 1.20 and body_r >= 0.45 and m15_vol[i] <= 1.15):
            continue

        side = 1 if l_ok else -1
        sl_p = (st3_val[i] - atr10[i] * 0.10) if side == 1 else (st3_val[i] + atr10[i] * 0.10)
        rk = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
        sl_pct = (rk / cl[i] * 100.0) if cl[i] > 0 else 99.0
        if rk > 1e-9 and sl_pct <= 2.20:
            sig_dir[i] = side
            sig_sl[i] = sl_p
            sig_rk[i] = rk

    out: dict[str, list[tuple]] = {}
    for mid, _ in METHODS:
        tr_list = []
        pend_dir = 0
        pend_sl = 0.0
        pend_rk = 0.0

        pos_side = 0
        pos_entry = 0.0
        pos_entry_ts = 0
        pos_sl = 0.0
        pos_rk = 0.0
        pos_trail_on = False
        pos_mfe_r = 0.0
        pos_rem = 1.0
        pos_realized_r = 0.0
        pos_part_done = False

        # Config per method
        part_frac = 0.20 if mid == "T08_P20_ST1H" else (0.25 if mid in ("T09_P25_ST1H", "T10_P25_ST4") else 0.0)
        floor_map = {
            "T00_Base": 0.0,
            "T01_ST1H_F02": 0.2,
            "T02_ST1H_F05": 0.5,
            "T03_ST1H_F10": 1.0,
            "T04_ST4_F02": 0.2,
            "T05_ST4_F05": 0.5,
            "T06_ST4_F10": 1.0,
            "T07_ST5_F05": 0.5,
            "T08_P20_ST1H": 0.0,
            "T09_P25_ST1H": 0.0,
            "T10_P25_ST4": 0.0,
            "T11_Hybrid_1H_M15": 0.3,
            "T12_ST1H25_F03": 0.3,
            "T13_ST30m_F03": 0.3,
            "T14_Early16_ST1H": 0.2,
            "T15_Giveback60": 0.5,
            "T16_Donch20_F03": 0.3,
        }
        floor_r = floor_map[mid]

        for i in range(10, n):
            filled = False
            if pos_side == 0 and pend_dir != 0:
                pos_entry = _slip(op[i], pend_dir, True)
                pos_side = pend_dir
                pos_entry_ts = int(ts[i])
                pos_sl = pend_sl
                pos_rk = pend_rk
                pos_trail_on = False
                pos_mfe_r = 0.0
                pos_rem = 1.0
                pos_realized_r = 0.0
                pos_part_done = False
                pend_dir = 0
                filled = True

            if pos_side != 0:
                fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_rk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

                hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit_sl:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    rem_r = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                    tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), pos_realized_r + pos_rem * rem_r))
                    pos_side = 0
                else:
                    # T14: Khóa sớm +0.2R tại +1.6R
                    if mid == "T14_Early16_ST1H" and pos_mfe_r >= 1.6:
                        f_px = (pos_entry + pos_rk * 0.2) if pos_side == 1 else (pos_entry - pos_rk * 0.2)
                        pos_sl = max(pos_sl, f_px) if pos_side == 1 else min(pos_sl, f_px)

                    # Chốt 1 phần nhỏ tại +2.0R (T08, T09, T10)
                    if part_frac > 0.0 and not pos_part_done:
                        p_px = (pos_entry + pos_rk * 2.0) if pos_side == 1 else (pos_entry - pos_rk * 2.0)
                        hit_p = (hi[i] >= p_px) if pos_side == 1 else (lo[i] <= p_px)
                        if hit_p:
                            p_net_r = (((p_px - pos_entry) if pos_side == 1 else (pos_entry - p_px)) - (pos_entry + p_px) * COMMISSION) / pos_rk
                            pos_realized_r += part_frac * p_net_r
                            pos_rem -= part_frac
                            pos_part_done = True

                    # Kích hoạt Trailing & Khóa sàn lãi dương tại +2.0R
                    if not pos_trail_on and pos_mfe_r >= 2.0:
                        lock_px = (pos_entry + pos_rk * floor_r) if pos_side == 1 else (pos_entry - pos_rk * floor_r)
                        pos_sl = max(pos_sl, lock_px) if pos_side == 1 else min(pos_sl, lock_px)
                        pos_trail_on = True

                    if pos_trail_on:
                        cand = np.nan
                        if mid == "T00_Base":
                            if pos_side == 1 and st3_dir[i] < 0:
                                cand = st3_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st3_dir[i] > 0:
                                cand = st3_val[i] + atr10[i] * 0.10

                        elif mid in ("T01_ST1H_F02", "T02_ST1H_F05", "T03_ST1H_F10", "T08_P20_ST1H", "T09_P25_ST1H", "T14_Early16_ST1H"):
                            if pos_side == 1 and h1_dr30[i] < 0 and not np.isnan(h1_st30[i]):
                                cand = h1_st30[i] - h1_atr30[i] * 0.10
                            elif pos_side == -1 and h1_dr30[i] > 0 and not np.isnan(h1_st30[i]):
                                cand = h1_st30[i] + h1_atr30[i] * 0.10

                        elif mid in ("T04_ST4_F02", "T05_ST4_F05", "T06_ST4_F10", "T10_P25_ST4"):
                            if pos_side == 1 and st4_dir[i] < 0:
                                cand = st4_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st4_dir[i] > 0:
                                cand = st4_val[i] + atr10[i] * 0.10

                        elif mid == "T07_ST5_F05":
                            if pos_side == 1 and st5_dir[i] < 0:
                                cand = st5_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st5_dir[i] > 0:
                                cand = st5_val[i] + atr10[i] * 0.10

                        elif mid == "T11_Hybrid_1H_M15":
                            if pos_mfe_r >= 5.0:
                                if pos_side == 1 and st3_dir[i] < 0:
                                    cand = st3_val[i] - atr10[i] * 0.10
                                elif pos_side == -1 and st3_dir[i] > 0:
                                    cand = st3_val[i] + atr10[i] * 0.10
                            else:
                                if pos_side == 1 and h1_dr30[i] < 0 and not np.isnan(h1_st30[i]):
                                    cand = h1_st30[i] - h1_atr30[i] * 0.10
                                elif pos_side == -1 and h1_dr30[i] > 0 and not np.isnan(h1_st30[i]):
                                    cand = h1_st30[i] + h1_atr30[i] * 0.10

                        elif mid == "T12_ST1H25_F03":
                            if pos_side == 1 and h1_dr25[i] < 0 and not np.isnan(h1_st25[i]):
                                cand = h1_st25[i] - h1_atr25[i] * 0.10
                            elif pos_side == -1 and h1_dr25[i] > 0 and not np.isnan(h1_st25[i]):
                                cand = h1_st25[i] + h1_atr25[i] * 0.10

                        elif mid == "T13_ST30m_F03":
                            if pos_side == 1 and m30_dr30[i] < 0 and not np.isnan(m30_st30[i]):
                                cand = m30_st30[i] - m30_atr30[i] * 0.10
                            elif pos_side == -1 and m30_dr30[i] > 0 and not np.isnan(m30_st30[i]):
                                cand = m30_st30[i] + m30_atr30[i] * 0.10

                        elif mid == "T15_Giveback60":
                            lock_g = max(0.5, pos_mfe_r * 0.60)
                            cand = (pos_entry + pos_rk * lock_g) if pos_side == 1 else (pos_entry - pos_rk * lock_g)

                        elif mid == "T16_Donch20_F03":
                            if pos_side == 1 and not np.isnan(don_lo20[i]):
                                cand = don_lo20[i] - atr10[i] * 0.10
                            elif pos_side == -1 and not np.isnan(don_hi20[i]):
                                cand = don_hi20[i] + atr10[i] * 0.10

                        if not np.isnan(cand):
                            if pos_side == 1:
                                pos_sl = max(pos_sl, min(cand, cl[i]))
                            else:
                                pos_sl = min(pos_sl, max(cand, cl[i]))

            if pos_side == 0 and pend_dir == 0 and sig_dir[i] != 0:
                pend_dir = int(sig_dir[i])
                pend_sl = float(sig_sl[i])
                pend_rk = float(sig_rk[i])

        out[mid] = tr_list
    return out


def sim_wallet(df: pd.DataFrame) -> tuple[float, float, float]:
    cand = df.sort_values(["entry_time", "symbol"])
    eq, pk, max_dd = 10000.0, 10000.0, 0.0
    open_pos = []

    def _settle(t_now: int):
        nonlocal eq, pk, max_dd, open_pos
        closing = [p for p in open_pos if p[2] <= t_now]
        if not closing:
            return
        closing.sort(key=lambda x: (x[2], x[0]))
        open_pos = [p for p in open_pos if p[2] > t_now]
        for p in closing:
            eq += p[3]
            if eq > pk:
                pk = eq
            dd = (pk - eq) / pk * 100.0
            if dd > max_dd:
                max_dd = dd

    for sym, side, t_in, t_out, r_mult in zip(cand["symbol"], cand["side"], cand["entry_time"], cand["exit_time"], cand["r_mult"]):
        _settle(t_in)
        if len(open_pos) >= 3 or any(p[0] == sym for p in open_pos) or sum(1 for p in open_pos if p[1] == side) >= 2:
            continue
        open_pos.append((sym, side, t_out, eq * 0.005 * r_mult))
    _settle(10**18)
    years = max((cand["exit_time"].max() - cand["entry_time"].min()) / (365.25 * 86400 * 1000), 0.1)
    cagr = ((max(eq, 1.0) / 10000.0) ** (1.0 / years) - 1.0) * 100.0
    return round(eq, 0), round(cagr, 1), round(max_dd, 1)


def main() -> None:
    print("=== KIEM DINH 8 NAM (2018-2026): 16 PHUONG AN TRAILING TANG CA WR LAN TONG R ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    agg: dict[str, list[tuple]] = {m[0]: [] for m in METHODS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_all, t) for t in tasks]):
            res = fut.result()
            for mid, rows in res.items():
                agg[mid].extend(rows)

    for mid, name in METHODS:
        df = pd.DataFrame(agg[mid], columns=["symbol", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        r = df["r_mult"].to_numpy(dtype=np.float64)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        wr = float((r > 0).mean() * 100.0)
        avg_win = float(r[r > 0].mean()) if (r > 0).any() else 0.0
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        bull_r = float(df.loc[df["year"].isin(BULL_YEARS), "r_mult"].sum())
        bear_r = float(df.loc[df["year"].isin(BEAR_YEARS), "r_mult"].sum())
        side_r = float(df.loc[df["year"].isin(SIDE_YEARS), "r_mult"].sum())
        eq, cagr, dd = sim_wallet(df)
        print(
            f"{name:62s} | {len(df):5d} tr | WR {wr:4.1f}% | AvgW +{avg_win:4.2f}R "
            f"| PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9 | B:{bull_r:+4.0f} Be:{bear_r:+4.0f} S:{side_r:+4.0f} | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

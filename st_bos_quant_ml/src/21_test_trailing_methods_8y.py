"""
Kiểm định 8 năm (2018–2026, 20 coin M15) cho 11 phương án Trailing Stop khác nhau,
đối chiếu trực diện với Cơ chế F gốc (BE/Trail ST(10, 3.0) @ 2.0R).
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
    ("TS00_Base_ST3",      "0. Gốc: ST(10, 3.0) sau +2.0R"),
    ("TS01_ST4",           "1. Supertrend rộng hơn: ST(10, 4.0) sau +2.0R"),
    ("TS02_ST2",           "2. Supertrend chặt hơn: ST(10, 2.0) sau +2.0R"),
    ("TS03_Chan30",        "3. Chandelier 3.0 ATR(14) sau +2.0R"),
    ("TS04_Chan40",        "4. Chandelier rộng 4.0 ATR(14) sau +2.0R"),
    ("TS05_ChanDyn",       "5. Chandelier động: 3.5 ATR (2-5R) -> siết 2.0 ATR (>5R)"),
    ("TS06_SwingPivot",    "6. Trailing theo Đáy/Đỉnh cấu trúc (Pivot 5-5) sau +2.0R"),
    ("TS07_EMA21",         "7. Trailing theo EMA 21 (±0.3 ATR) sau +2.0R"),
    ("TS08_EMA50",         "8. Trailing theo EMA 50 (±0.3 ATR) sau +2.0R"),
    ("TS09_ST_1H",         "9. Gồng lãi theo Supertrend khung 1H sau +2.0R"),
    ("TS10_ST3_RLock",     "10. Gốc ST(10,3.0) + Sàn khóa R (3R->1.5R, 5R->3.5R, 8R->6R)"),
    ("TS11_ST4_Start25",   "11. Supertrend rộng ST(10, 4.0) bật muộn sau +2.5R"),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_trails(args: tuple[str, str]) -> dict[str, list[tuple]]:
    sym, p_str = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {m[0]: [] for m in METHODS}

    # 4H EMA200 (shift 1)
    df_4h = resample_ohlcv(df, 240)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    df_4h["h4_c"] = c4
    df_4h["h4_e"] = tv_ema(c4, 200)
    s4 = df_4h[["timestamp", "h4_c", "h4_e"]].copy()
    s4["h4_c"] = s4["h4_c"].shift(1)
    s4["h4_e"] = s4["h4_e"].shift(1)
    m4 = pd.merge_asof(df[["timestamp"]], s4.sort_values("timestamp"), on="timestamp", direction="backward")
    h4_c = m4["h4_c"].to_numpy(dtype=np.float64)
    h4_e = m4["h4_e"].to_numpy(dtype=np.float64)

    # 1H Supertrend (shift 1) cho TS09
    df_1h = resample_ohlcv(df, 60)
    h1_st, h1_dir, h1_atr = compute_supertrend(
        df_1h["high"].to_numpy(dtype=np.float64),
        df_1h["low"].to_numpy(dtype=np.float64),
        df_1h["close"].to_numpy(dtype=np.float64),
        10, 3.0,
    )
    df_1h["h1_st"] = h1_st
    df_1h["h1_dir"] = h1_dir.astype(np.float64)
    df_1h["h1_atr"] = h1_atr
    s1 = df_1h[["timestamp", "h1_st", "h1_dir", "h1_atr"]].copy()
    for col in ("h1_st", "h1_dir", "h1_atr"):
        s1[col] = s1[col].shift(1)
    m1 = pd.merge_asof(df[["timestamp"]], s1.sort_values("timestamp"), on="timestamp", direction="backward")
    h1_st_arr = m1["h1_st"].to_numpy(dtype=np.float64)
    h1_dir_arr = m1["h1_dir"].fillna(0).to_numpy(dtype=np.int8)
    h1_atr_arr = m1["h1_atr"].fillna(0).to_numpy(dtype=np.float64)

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)

    st3_val, st3_dir, atr10 = compute_supertrend(hi, lo, cl, 10, 3.0)
    st4_val, st4_dir, _ = compute_supertrend(hi, lo, cl, 10, 4.0)
    st2_val, st2_dir, _ = compute_supertrend(hi, lo, cl, 10, 2.0)

    atr14 = compute_atr(hi, lo, cl, 14)
    atr50 = compute_atr(hi, lo, cl, 50)
    ema21 = tv_ema(cl, 21)
    ema50 = tv_ema(cl, 50)
    ema200 = tv_ema(cl, 200)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    # Precompute tín hiệu vào lệnh gốc + last confirmed pivot low/high
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_sl = np.zeros(n, dtype=np.float64)
    sig_rk = np.zeros(n, dtype=np.float64)
    cur_piv_hi = np.full(n, np.nan, dtype=np.float64)
    cur_piv_lo = np.full(n, np.nan, dtype=np.float64)

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True

    for i in range(10, n):
        if not np.isnan(ph[i]):
            last_sh, sh_broken = ph[i], False
        if not np.isnan(pl[i]):
            last_sl, sl_broken = pl[i], False
        cur_piv_hi[i] = last_sh
        cur_piv_lo[i] = last_sl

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
        trig_rr = 2.5 if mid == "TS11_ST4_Start25" else 2.0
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
        pos_ext = 0.0  # highest high (Long) or lowest low (Short) since entry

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
                pos_ext = hi[i] if pos_side == 1 else lo[i]
                pend_dir = 0
                filled = True

            if pos_side != 0:
                # Cập nhật đỉnh/đáy cực trị & MFE
                if pos_side == 1:
                    if hi[i] > pos_ext:
                        pos_ext = hi[i]
                    fav = (hi[i] - pos_entry) / pos_rk
                else:
                    if lo[i] < pos_ext:
                        pos_ext = lo[i]
                    fav = (pos_entry - lo[i]) / pos_rk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

                # Kiểm tra chạm SL
                hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit_sl:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                    tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0
                else:
                    # Kích hoạt BE & Trailing cuối nến i
                    if not pos_trail_on and pos_mfe_r >= trig_rr:
                        pos_sl = max(pos_sl, pos_entry) if pos_side == 1 else min(pos_sl, pos_entry)
                        pos_trail_on = True

                    if pos_trail_on:
                        cand = np.nan
                        if mid == "TS00_Base_ST3":
                            if pos_side == 1 and st3_dir[i] < 0 and not np.isnan(st3_val[i]):
                                cand = st3_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st3_dir[i] > 0 and not np.isnan(st3_val[i]):
                                cand = st3_val[i] + atr10[i] * 0.10

                        elif mid in ("TS01_ST4", "TS11_ST4_Start25"):
                            if pos_side == 1 and st4_dir[i] < 0 and not np.isnan(st4_val[i]):
                                cand = st4_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st4_dir[i] > 0 and not np.isnan(st4_val[i]):
                                cand = st4_val[i] + atr10[i] * 0.10

                        elif mid == "TS02_ST2":
                            if pos_side == 1 and st2_dir[i] < 0 and not np.isnan(st2_val[i]):
                                cand = st2_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st2_dir[i] > 0 and not np.isnan(st2_val[i]):
                                cand = st2_val[i] + atr10[i] * 0.10

                        elif mid == "TS03_Chan30":
                            if not np.isnan(atr14[i]):
                                cand = (pos_ext - 3.0 * atr14[i]) if pos_side == 1 else (pos_ext + 3.0 * atr14[i])

                        elif mid == "TS04_Chan40":
                            if not np.isnan(atr14[i]):
                                cand = (pos_ext - 4.0 * atr14[i]) if pos_side == 1 else (pos_ext + 4.0 * atr14[i])

                        elif mid == "TS05_ChanDyn":
                            if not np.isnan(atr14[i]):
                                mult = 2.0 if pos_mfe_r >= 5.0 else 3.5
                                cand = (pos_ext - mult * atr14[i]) if pos_side == 1 else (pos_ext + mult * atr14[i])

                        elif mid == "TS06_SwingPivot":
                            if pos_side == 1 and not np.isnan(cur_piv_lo[i]):
                                cand = cur_piv_lo[i] - atr10[i] * 0.10
                            elif pos_side == -1 and not np.isnan(cur_piv_hi[i]):
                                cand = cur_piv_hi[i] + atr10[i] * 0.10

                        elif mid == "TS07_EMA21":
                            if not np.isnan(ema21[i]) and not np.isnan(atr10[i]):
                                cand = (ema21[i] - 0.3 * atr10[i]) if pos_side == 1 else (ema21[i] + 0.3 * atr10[i])

                        elif mid == "TS08_EMA50":
                            if not np.isnan(ema50[i]) and not np.isnan(atr10[i]):
                                cand = (ema50[i] - 0.3 * atr10[i]) if pos_side == 1 else (ema50[i] + 0.3 * atr10[i])

                        elif mid == "TS09_ST_1H":
                            if pos_side == 1 and h1_dir_arr[i] < 0 and not np.isnan(h1_st_arr[i]):
                                cand = h1_st_arr[i] - h1_atr_arr[i] * 0.10
                            elif pos_side == -1 and h1_dir_arr[i] > 0 and not np.isnan(h1_st_arr[i]):
                                cand = h1_st_arr[i] + h1_atr_arr[i] * 0.10

                        elif mid == "TS10_ST3_RLock":
                            if pos_side == 1 and st3_dir[i] < 0 and not np.isnan(st3_val[i]):
                                cand = st3_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st3_dir[i] > 0 and not np.isnan(st3_val[i]):
                                cand = st3_val[i] + atr10[i] * 0.10
                            # Sàn khóa R
                            floor_r = 6.0 if pos_mfe_r >= 8.0 else (3.5 if pos_mfe_r >= 5.0 else (1.5 if pos_mfe_r >= 3.0 else 0.0))
                            floor_px = (pos_entry + pos_rk * floor_r) if pos_side == 1 else (pos_entry - pos_rk * floor_r)
                            if np.isnan(cand):
                                cand = floor_px
                            else:
                                cand = max(cand, floor_px) if pos_side == 1 else min(cand, floor_px)

                        if not np.isnan(cand):
                            if pos_side == 1:
                                # Không bao giờ đặt SL cao hơn giá đóng cửa hiện tại (tránh tự đóng vô lý nếu dùng EMA)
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
    print("=== KIEM DINH 8 NAM (2018-2026): 12 PHUONG PHAP TRAILING STOP ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    agg: dict[str, list[tuple]] = {m[0]: [] for m in METHODS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_trails, t) for t in tasks]):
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
            f"{name:60s} | {len(df):5d} tr | WR {wr:4.1f}% | AvgW +{avg_win:4.2f}R "
            f"| PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9 | B:{bull_r:+4.0f} Be:{bear_r:+4.0f} S:{side_r:+4.0f} | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

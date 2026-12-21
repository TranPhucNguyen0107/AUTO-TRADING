"""
Kiểm định 8 năm (2018–2026) trên trọn bộ 40 COIN (Top 1–20 + Top 21–40 Out-of-Sample):
Đối chiếu trực diện 4 cấu hình Trailing Stop:
  1. Trail ST M15(10,3.0) @ 1.2R (BE 0.0R) — Bản cũ
  2. Trail ST M15(10,3.0) @ 2.0R (BE 0.0R) — Bản gốc 2.0R
  3. Trail ST 30m(10,3.0) @ 2.0R + Sàn +0.3R (#13)
  4. Trail ST 1H(10,2.5)  @ 2.0R + Sàn +0.3R (#12)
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

MODES = [
    ("M15_12R",  "1. Bản cũ: Trail ST M15(3.0) @ 1.2R (BE 0.0R)"),
    ("M15_20R",  "2. Bản gốc: Trail ST M15(3.0) @ 2.0R (BE 0.0R)"),
    ("M30_F03",  "3. Cân bằng #13: Trail ST 30m(3.0) @ 2.0R + Sàn +0.3R"),
    ("H1_25_F03","4. Bản #12: Trail ST 1H(2.5) @ 2.0R + Sàn +0.3R"),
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


def run_coin(args: tuple[str, str, str]) -> dict[str, list[tuple]]:
    sym, p_str, grp = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {m[0]: [] for m in MODES}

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

    m30_st, m30_dr, m30_atr = _merge_htf_st(df, 30, 3.0)
    h1_st, h1_dr, h1_atr = _merge_htf_st(df, 60, 2.5)

    ts = df["timestamp"].to_numpy(dtype=np.int64)
    op = df["open"].to_numpy(dtype=np.float64)
    hi = df["high"].to_numpy(dtype=np.float64)
    lo = df["low"].to_numpy(dtype=np.float64)
    cl = df["close"].to_numpy(dtype=np.float64)
    vol = df["volume"].to_numpy(dtype=np.float64)

    st_val, st_dir, atr10 = compute_supertrend(hi, lo, cl, 10, 3.0)
    atr14 = compute_atr(hi, lo, cl, 14)
    atr50 = compute_atr(hi, lo, cl, 50)
    ema200 = tv_ema(cl, 200)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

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
        if np.isnan(atr10[i]) or atr10[i] <= 0 or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(m15_vol[i]):
            continue
        l_ok = bull_bos and (st_dir[i] < 0) and (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i])
        s_ok = bear_bos and (st_dir[i] > 0) and (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i])
        if not (l_ok or s_ok):
            continue
        br = max(hi[i] - lo[i], 1e-12)
        body_r = abs(cl[i] - op[i]) / br
        if not (vol_r20[i] >= 1.20 and body_r >= 0.45 and m15_vol[i] <= 1.15):
            continue
        side = 1 if l_ok else -1
        sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
        rk = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
        if rk > 1e-9 and (rk / cl[i] * 100.0) <= 2.20:
            sig_dir[i] = side
            sig_sl[i] = sl_p
            sig_rk[i] = rk

    out: dict[str, list[tuple]] = {}
    for mid, _ in MODES:
        trig_rr = 1.2 if mid == "M15_12R" else 2.0
        floor_r = 0.3 if mid in ("M30_F03", "H1_25_F03") else 0.0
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
                    r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                    tr_list.append((sym, grp, pos_side, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0
                else:
                    if not pos_trail_on and pos_mfe_r >= trig_rr:
                        lock_px = (pos_entry + pos_rk * floor_r) if pos_side == 1 else (pos_entry - pos_rk * floor_r)
                        pos_sl = max(pos_sl, lock_px) if pos_side == 1 else min(pos_sl, lock_px)
                        pos_trail_on = True

                    if pos_trail_on:
                        cand = np.nan
                        if mid in ("M15_12R", "M15_20R"):
                            if pos_side == 1 and st_dir[i] < 0:
                                cand = st_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st_dir[i] > 0:
                                cand = st_val[i] + atr10[i] * 0.10
                        elif mid == "M30_F03":
                            if pos_side == 1 and m30_dr[i] < 0 and not np.isnan(m30_st[i]):
                                cand = m30_st[i] - m30_atr[i] * 0.10
                            elif pos_side == -1 and m30_dr[i] > 0 and not np.isnan(m30_st[i]):
                                cand = m30_st[i] + m30_atr[i] * 0.10
                        elif mid == "H1_25_F03":
                            if pos_side == 1 and h1_dr[i] < 0 and not np.isnan(h1_st[i]):
                                cand = h1_st[i] - h1_atr[i] * 0.10
                            elif pos_side == -1 and h1_dr[i] > 0 and not np.isnan(h1_st[i]):
                                cand = h1_st[i] + h1_atr[i] * 0.10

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


def summarize(df: pd.DataFrame, label: str) -> None:
    r = df["r_mult"].to_numpy(dtype=np.float64)
    gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
    pf = gw / gl if gl > 0 else 99.0
    wr = float((r > 0).mean() * 100.0)
    tot_r = float(r.sum())
    pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
    tot_y = df["year"].nunique()
    pos_c = sum(1 for _, g in df.groupby("symbol") if g["r_mult"].sum() > 0)
    tot_c = df["symbol"].nunique()
    bull_r = float(df.loc[df["year"].isin(BULL_YEARS), "r_mult"].sum())
    bear_r = float(df.loc[df["year"].isin(BEAR_YEARS), "r_mult"].sum())
    side_r = float(df.loc[df["year"].isin(SIDE_YEARS), "r_mult"].sum())
    eq, cagr, dd = sim_wallet(df)
    print(
        f"  {label:52s} | {len(df):5d} tr | WR {wr:4.1f}% | PF {pf:.3f} | {tot_r:+7.1f}R | "
        f"{pos_y}/{tot_y}Y | {pos_c:2d}/{tot_c:2d}C | B:{bull_r:+5.0f} Be:{bear_r:+5.0f} S:{side_r:+4.0f} | "
        f"Vi ${eq:8,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
        flush=True,
    )


def main() -> None:
    print("=== KIEM DINH 8 NAM (2018-2026) TREN TRON BO 40 COIN BITGET ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    agg: dict[str, list[tuple]] = {m[0]: [] for m in MODES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin, t) for t in tasks]):
            res = fut.result()
            for mid, rows in res.items():
                agg[mid].extend(rows)

    dfs = {}
    for mid, _ in MODES:
        df = pd.DataFrame(agg[mid], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[mid] = df

    for title, mask_fn in [
        ("A. TOP 1-20 COIN (20 coin goc)", lambda d: d["grp"] == "TOP1_20"),
        ("B. TOP 21-40 COIN (20 coin MOI - 100% Out-of-Sample!)", lambda d: d["grp"] == "TOP21_40"),
        ("C. TOAN BO 40 COIN (2018-2026)", lambda d: pd.Series(True, index=d.index)),
    ]:
        print(f"\n--- {title} ---", flush=True)
        for mid, name in MODES:
            summarize(dfs[mid].loc[mask_fn(dfs[mid])], name)

    print("\n--- D. TONG R TUNG NAM TREN CA 40 COIN (2018 -> 2026) ---", flush=True)
    years = sorted(dfs["M15_12R"]["year"].unique())
    print("  Nam  | M15@1.2R | M15@2.0R | 30m(3.0) | 1H(2.5)#12", flush=True)
    for y in years:
        vals = [dfs[m[0]].loc[dfs[m[0]]["year"] == y, "r_mult"].sum() for m in MODES]
        print(f"  {y} | {vals[0]:+8.1f} | {vals[1]:+8.1f} | {vals[2]:+8.1f} | {vals[3]:+10.1f}", flush=True)


if __name__ == "__main__":
    main()

"""
Kiểm định 8 năm (2018–2026, 20 coin M15) cho 7 phương án giải quyết trực tiếp:
  - Vấn đề #3: Từng lãi khá rồi quay đầu SL (MFE 0.8R – 1.5R)
  - Vấn đề #4: Suýt chạm BE 2.0R rồi quay đầu SL (MFE 1.5R – 2.0R)
Đối chiếu trực diện với Cơ chế F gốc (BE/Trail @ 2.0R) — CHƯA SỬA CODE PINE SCRIPT.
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
TRAIL_RR = 2.0
BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}

# Config keys:
#   steps: list of (trigger_r, new_sl_r)  # e.g. [(1.2, -0.5)] means when MFE>=1.2R, move SL to Entry - 0.5R
#   partial: None or (trigger_r, frac, new_sl_r_or_None)
SOLUTIONS = [
    ("PA0_Base",        "0. Code F gốc hiện tại (BE/Trail @ 2.0R)",                         {"steps": [], "partial": None}),
    ("PA1_HalfAt12",    "1. Đạt +1.2R kéo SL lên -0.5R | Trail @ 2.0R",                     {"steps": [(1.2, -0.5)], "partial": None}),
    ("PA2_NearBE15",    "2. Đạt +1.5R kéo SL lên -0.3R | Trail @ 2.0R",                     {"steps": [(1.5, -0.3)], "partial": None}),
    ("PA3_SplitBE15",   "3. Tách BE & Trail: BE @ 1.5R | Trail ST @ 2.0R",                  {"steps": [(1.5, 0.0)], "partial": None}),
    ("PA4_Ladder2Step", "4. Bậc thang mềm: +1.0R->-0.5R | +1.5R->-0.2R | Trail @ 2.0R",     {"steps": [(1.0, -0.5), (1.5, -0.2)], "partial": None}),
    ("PA5_LadderFull",  "5. Bậc thang cứng: +1.0R->-0.5R | +1.5R->BE | Trail @ 2.0R",       {"steps": [(1.0, -0.5), (1.5, 0.0)], "partial": None}),
    ("PA6_Part50_15",   "6. Chốt 50% @ +1.5R (giữ SL gốc) | Trail 50% @ 2.0R",              {"steps": [], "partial": (1.5, 0.50, None)}),
    ("PA7_Part50_12",   "7. Chốt 50% @ +1.2R + kéo SL -0.5R | Trail 50% @ 2.0R",            {"steps": [], "partial": (1.2, 0.50, -0.5)}),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_solutions(args: tuple[str, str]) -> dict[str, list[tuple]]:
    sym, p_str = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {s[0]: [] for s in SOLUTIONS}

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

    # Precompute tín hiệu BOS lõi F (giống hệt bản gốc)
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
        sl_pct = (rk / cl[i] * 100.0) if cl[i] > 0 else 99.0
        if rk > 1e-9 and sl_pct <= 2.20:
            sig_dir[i] = side
            sig_sl[i] = sl_p
            sig_rk[i] = rk

    out: dict[str, list[tuple]] = {}
    for sid, _, cfg in SOLUTIONS:
        steps: list[tuple[float, float]] = cfg["steps"]
        partial = cfg["partial"]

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
                # Theo dõi MFE
                fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_rk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

                # Kiểm tra chạm SL trước (bảo thủ)
                hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit_sl:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    rem_r = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                    tot_r = pos_realized_r + pos_rem * rem_r
                    tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), tot_r, pos_mfe_r))
                    pos_side = 0
                else:
                    # Nếu chưa chạm SL: kiểm tra Partial TP (Limit order không trượt giá)
                    if partial is not None and not pos_part_done:
                        p_trig, p_frac, p_sl_r = partial
                        p_px = (pos_entry + pos_rk * p_trig) if pos_side == 1 else (pos_entry - pos_rk * p_trig)
                        hit_p = (hi[i] >= p_px) if pos_side == 1 else (lo[i] <= p_px)
                        if hit_p:
                            p_net_r = (((p_px - pos_entry) if pos_side == 1 else (pos_entry - p_px)) - (pos_entry + p_px) * COMMISSION) / pos_rk
                            pos_realized_r += p_frac * p_net_r
                            pos_rem -= p_frac
                            pos_part_done = True
                            if p_sl_r is not None:
                                new_sl = (pos_entry + pos_rk * p_sl_r) if pos_side == 1 else (pos_entry - pos_rk * p_sl_r)
                                pos_sl = max(pos_sl, new_sl) if pos_side == 1 else min(pos_sl, new_sl)

                    # Cập nhật các nấc bảo vệ SL cuối nến i
                    for trig_r, new_sl_r in steps:
                        if pos_mfe_r >= trig_r:
                            cand_sl = (pos_entry + pos_rk * new_sl_r) if pos_side == 1 else (pos_entry - pos_rk * new_sl_r)
                            pos_sl = max(pos_sl, cand_sl) if pos_side == 1 else min(pos_sl, cand_sl)

                    # Kích hoạt BE & Trailing ST @ 2.0R
                    if not pos_trail_on and pos_mfe_r >= TRAIL_RR:
                        pos_sl = max(pos_sl, pos_entry) if pos_side == 1 else min(pos_sl, pos_entry)
                        pos_trail_on = True
                    if pos_trail_on and not np.isnan(st_val[i]):
                        if pos_side == 1 and st_dir[i] < 0:
                            pos_sl = max(pos_sl, st_val[i] - atr10[i] * 0.10)
                        elif pos_side == -1 and st_dir[i] > 0:
                            pos_sl = min(pos_sl, st_val[i] + atr10[i] * 0.10)

            if pos_side == 0 and pend_dir == 0 and sig_dir[i] != 0:
                pend_dir = int(sig_dir[i])
                pend_sl = float(sig_sl[i])
                pend_rk = float(sig_rk[i])

        out[sid] = tr_list
    return out


def sim_wallet(df: pd.DataFrame) -> tuple[float, float, float]:
    cand = df.sort_values("entry_time")
    eq, pk, max_dd = 10000.0, 10000.0, 0.0
    open_pos = []

    def _settle(t_now: int):
        nonlocal eq, pk, max_dd, open_pos
        closing = [p for p in open_pos if p[2] <= t_now]
        if not closing:
            return
        closing.sort(key=lambda x: x[2])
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
    print("=== KIEM DINH 8 NAM (2018-2026): 7 PHUONG AN XU LY MFE 0.8-1.5R (#3) & 1.5-2.0R (#4) ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    agg: dict[str, list[tuple]] = {s[0]: [] for s in SOLUTIONS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_solutions, t) for t in tasks]):
            res = fut.result()
            for sid, rows in res.items():
                agg[sid].extend(rows)

    for sid, name, _ in SOLUTIONS:
        df = pd.DataFrame(agg[sid], columns=["symbol", "side", "entry_time", "exit_time", "r_mult", "mfe_r"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        r = df["r_mult"].to_numpy(dtype=np.float64)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        wr = float((r > 0).mean() * 100.0)
        full_sl = int((r <= -0.80).sum())
        half_sl = int(((r > -0.80) & (r <= -0.20)).sum())
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        bull_r = float(df.loc[df["year"].isin(BULL_YEARS), "r_mult"].sum())
        bear_r = float(df.loc[df["year"].isin(BEAR_YEARS), "r_mult"].sum())
        side_r = float(df.loc[df["year"].isin(SIDE_YEARS), "r_mult"].sum())
        eq, cagr, dd = sim_wallet(df)
        print(
            f"{name:62s} | {len(df):5d} tr | WR {wr:4.1f}% | FullSL:{full_sl:4d} HalfSL:{half_sl:4d} "
            f"| PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9 | B:{bull_r:+4.0f} Be:{bear_r:+4.0f} S:{side_r:+4.0f} | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

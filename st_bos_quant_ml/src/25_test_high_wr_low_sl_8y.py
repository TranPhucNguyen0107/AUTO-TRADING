"""
Kiểm định 8 năm (2018–2026) trên Top 1–20 Coin (và kiểm chứng chéo trên cả 40 Coin)
cho 14 phương án cải tiến Bản mới nhằm đạt MỤC TIÊU KÉP:
  - WR CAO HƠN Bản cũ (> 38.8%)
  - SL THẤP HƠN Bản cũ (< 52.5%)
  - Tổng R, PF & Ví chung VẪN VƯỢT TRỘI như Bản mới (~1,400R – 1,800R+, 9/9 năm dương)
CHƯA SỬA CODE PINE SCRIPT.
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

# (id, label, cfg)
METHODS = [
    ("B0_OLD",  "0A. Bản cũ (M15 @1.2R, BE 0.0R) [Mốc WR/SL]",         {"tf": "15", "trig": 1.2, "early": None, "part": None}),
    ("B0_NEW",  "0B. Bản mới (1H 2.5 @2.0R +0.3R) [Mốc Tổng R]",       {"tf": "60", "trig": 2.0, "floor": 0.3, "early": None, "part": None}),
    # Nhóm 1: Khóa sàn lãi dương sớm + Gồng ST 1H(2.5)
    ("M01",     "1. Khóa +0.2R @ 1.2R -> Trail ST 1H(2.5) @ 2.0R",     {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.2, 0.2)]}),
    ("M02",     "2. Khóa +0.2R @ 1.3R -> Trail ST 1H(2.5) @ 2.0R",     {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.3, 0.2)]}),
    ("M03",     "3. Khóa +0.2R @ 1.4R -> Trail ST 1H(2.5) @ 2.0R",     {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.4, 0.2)]}),
    ("M04",     "4. Khóa +0.2R @ 1.5R -> Trail ST 1H(2.5) @ 2.0R",     {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.5, 0.2)]}),
    ("M05",     "5. Khóa +0.15R @ 1.2R -> Bật ST 1H(2.5) sớm @ 1.5R",  {"tf": "60", "trig": 1.5, "floor": 0.2, "early": [(1.2, 0.15)]}),
    # Nhóm 2: Bậc thang & Mini-Partial + Gồng ST 1H(2.5)
    ("M06",     "6. Bậc thang: 1.0R->-0.5R | 1.4R->+0.2R | ST 1H@2R",  {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.0, -0.5), (1.4, 0.2)]}),
    ("M07",     "7. Chốt 25% @ 1.2R + BE 0R -> 75% gồng ST 1H @ 2.0R", {"tf": "60", "trig": 2.0, "floor": 0.0, "part": (1.2, 0.25, 0.0)}),
    ("M08",     "8. Chốt 20% @ 1.3R + BE 0R -> 80% gồng ST 1H @ 2.0R", {"tf": "60", "trig": 2.0, "floor": 0.0, "part": (1.3, 0.20, 0.0)}),
    ("M09",     "9. Chốt 20% @ 1.2R + SL -0.3R -> 80% gồng ST 1H@2R",  {"tf": "60", "trig": 2.0, "floor": 0.0, "part": (1.2, 0.20, -0.3)}),
    # Nhóm 3: Kết hợp lọc đầu vào chống Fakeout / SL rộng
    ("M10",     "10. M02 (Khóa @1.3R + ST 1H) + Lệnh Stop phá nến BOS",{"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.3, 0.2)], "stop_bars": 3}),
    ("M11",     "11. M02 (Khóa @1.3R + ST 1H) + Trần SL <= 1.8%",      {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.3, 0.2)], "max_sl": 1.8}),
    ("M12",     "12. M02 (Khóa @1.3R + ST 1H) + Chặn râu ngược <=30%", {"tf": "60", "trig": 2.0, "floor": 0.3, "early": [(1.3, 0.2)], "max_wick": 0.30}),
    # Nhóm 4: Áp dụng tương tự với ST 30m(3.0) (Vô địch 40 coin OOS)
    ("M13",     "13. Khóa +0.2R @ 1.3R -> Trail ST 30m(3.0) @ 2.0R",   {"tf": "30", "trig": 2.0, "floor": 0.3, "early": [(1.3, 0.2)]}),
    ("M14",     "14. Chốt 20% @ 1.2R + BE 0R -> 80% gồng ST 30m@2R",   {"tf": "30", "trig": 2.0, "floor": 0.0, "part": (1.2, 0.20, 0.0)}),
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
    sig_wick = np.zeros(n, dtype=np.float64)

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
        sig_dir[i] = side
        sig_wick[i] = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br

    out: dict[str, list[tuple]] = {}
    for mid, _, cfg in METHODS:
        tf = cfg["tf"]
        trig_rr = float(cfg["trig"])
        floor_r = float(cfg.get("floor", 0.0))
        early_steps = cfg.get("early") or []
        part_cfg = cfg.get("part")
        stop_bars = int(cfg.get("stop_bars", 0))
        max_sl = float(cfg.get("max_sl", 2.20))
        max_wick = float(cfg.get("max_wick", 1.0))

        tr_list = []
        pend_type = 0  # 0=none, 1=mkt, 2=stop
        pend_dir = 0
        pend_bar = -1
        pend_trig = 0.0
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
            if pos_side == 0 and pend_type != 0:
                if pend_type == 1:
                    pos_entry = _slip(op[i], pend_dir, True)
                    filled = True
                elif pend_type == 2:
                    if pend_dir == 1 and hi[i] >= pend_trig:
                        pos_entry = _slip(max(op[i], pend_trig), 1, True)
                        filled = True
                    elif pend_dir == -1 and lo[i] <= pend_trig:
                        pos_entry = _slip(min(op[i], pend_trig), -1, True)
                        filled = True
                if filled:
                    pos_side = pend_dir
                    pos_entry_ts = int(ts[i])
                    pos_sl = pend_sl
                    pos_rk = pend_rk
                    pos_trail_on = False
                    pos_mfe_r = 0.0
                    pos_rem = 1.0
                    pos_realized_r = 0.0
                    pos_part_done = False
                    pend_type = 0
                    pend_dir = 0

            if pos_side != 0:
                fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_rk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

                hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit_sl:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    rem_r = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                    tr_list.append((sym, grp, pos_side, pos_entry_ts, int(ts[i]), pos_realized_r + pos_rem * rem_r))
                    pos_side = 0
                else:
                    # Mini-Partial TP (Limit fill)
                    if part_cfg is not None and not pos_part_done:
                        p_trig, p_frac, p_sl_r = part_cfg
                        p_px = (pos_entry + pos_rk * p_trig) if pos_side == 1 else (pos_entry - pos_rk * p_trig)
                        hit_p = (hi[i] >= p_px) if pos_side == 1 else (lo[i] <= p_px)
                        if hit_p:
                            p_net_r = (((p_px - pos_entry) if pos_side == 1 else (pos_entry - p_px)) - (pos_entry + p_px) * COMMISSION) / pos_rk
                            pos_realized_r += p_frac * p_net_r
                            pos_rem -= p_frac
                            pos_part_done = True
                            new_sl = (pos_entry + pos_rk * p_sl_r) if pos_side == 1 else (pos_entry - pos_rk * p_sl_r)
                            pos_sl = max(pos_sl, new_sl) if pos_side == 1 else min(pos_sl, new_sl)

                    # Early protection steps
                    for trig_e, sl_e in early_steps:
                        if pos_mfe_r >= trig_e:
                            cand_e = (pos_entry + pos_rk * sl_e) if pos_side == 1 else (pos_entry - pos_rk * sl_e)
                            pos_sl = max(pos_sl, cand_e) if pos_side == 1 else min(pos_sl, cand_e)

                    # Main Trailing activation
                    if not pos_trail_on and pos_mfe_r >= trig_rr:
                        lock_px = (pos_entry + pos_rk * floor_r) if pos_side == 1 else (pos_entry - pos_rk * floor_r)
                        pos_sl = max(pos_sl, lock_px) if pos_side == 1 else min(pos_sl, lock_px)
                        pos_trail_on = True

                    if pos_trail_on:
                        cand = np.nan
                        if tf == "15":
                            if pos_side == 1 and st_dir[i] < 0:
                                cand = st_val[i] - atr10[i] * 0.10
                            elif pos_side == -1 and st_dir[i] > 0:
                                cand = st_val[i] + atr10[i] * 0.10
                        elif tf == "30":
                            if pos_side == 1 and m30_dr[i] < 0 and not np.isnan(m30_st[i]):
                                cand = m30_st[i] - m30_atr[i] * 0.10
                            elif pos_side == -1 and m30_dr[i] > 0 and not np.isnan(m30_st[i]):
                                cand = m30_st[i] + m30_atr[i] * 0.10
                        elif tf == "60":
                            if pos_side == 1 and h1_dr[i] < 0 and not np.isnan(h1_st[i]):
                                cand = h1_st[i] - h1_atr[i] * 0.10
                            elif pos_side == -1 and h1_dr[i] > 0 and not np.isnan(h1_st[i]):
                                cand = h1_st[i] + h1_atr[i] * 0.10

                        if not np.isnan(cand):
                            if pos_side == 1:
                                pos_sl = max(pos_sl, min(cand, cl[i]))
                            else:
                                pos_sl = min(pos_sl, max(cand, cl[i]))

            # Hủy Stop order quá hạn
            if pos_side == 0 and pend_type == 2:
                if (i - pend_bar >= stop_bars) or (pend_dir == 1 and st_dir[i] > 0) or (pend_dir == -1 and st_dir[i] < 0):
                    pend_type = 0
                    pend_dir = 0

            # Tín hiệu mới
            if pos_side == 0 and pend_type == 0 and sig_dir[i] != 0:
                if sig_wick[i] > max_wick:
                    continue
                side = int(sig_dir[i])
                sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
                ent_ref = (hi[i] if side == 1 else lo[i]) if stop_bars > 0 else cl[i]
                rk = (ent_ref - sl_p) if side == 1 else (sl_p - ent_ref)
                if rk > 1e-9 and (rk / ent_ref * 100.0) <= max_sl:
                    pend_type = 2 if stop_bars > 0 else 1
                    pend_dir = side
                    pend_bar = i
                    pend_trig = ent_ref
                    pend_sl = sl_p
                    pend_rk = rk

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


def print_block(dfs: dict[str, pd.DataFrame], title: str, mask_fn) -> None:
    print(f"\n=== {title} ===", flush=True)
    for mid, name, _ in METHODS:
        df = dfs[mid]
        df = df.loc[mask_fn(df)]
        r = df["r_mult"].to_numpy(dtype=np.float64)
        n = len(r)
        wr = float((r > 0.0).mean() * 100.0)
        be = float(((r <= 0.0) & (r > -0.25)).mean() * 100.0)
        sl = float((r <= -0.25).mean() * 100.0)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        eq, cagr, dd = sim_wallet(df)
        star = " ★" if (wr > 38.8 and sl < 52.5 and tot_r > 1300) else ""
        print(
            f"  {name:56s} | {n:5d} tr | WR {wr:5.1f}% | BE {be:4.1f}% | SL {sl:5.1f}% | "
            f"PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9Y | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%){star}",
            flush=True,
        )


def main() -> None:
    print("=== KIEM DINH 8 NAM: 14 PHUONG AN TANG WR (>38.8%) & GIAM SL (<52.5%) CHO BAN MOI ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    agg: dict[str, list[tuple]] = {m[0]: [] for m in METHODS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin, t) for t in tasks]):
            res = fut.result()
            for mid, rows in res.items():
                agg[mid].extend(rows)

    dfs = {}
    for mid, _, _ in METHODS:
        df = pd.DataFrame(agg[mid], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[mid] = df

    print_block(dfs, "A. TOP 1-20 COIN (2018-2026)", lambda d: d["grp"] == "TOP1_20")
    print_block(dfs, "B. TOAN BO 40 COIN (GOM CA 20 COIN MOI OOS)", lambda d: pd.Series(True, index=d.index))


if __name__ == "__main__":
    main()

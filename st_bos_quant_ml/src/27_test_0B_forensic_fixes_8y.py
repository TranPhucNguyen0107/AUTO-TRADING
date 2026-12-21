"""
Kiểm định 8 năm (2018–2026) trên Top 1–20, Top 21–40 (Out-of-Sample) và Toàn bộ 40 Coin
cho 10 phương án khắc phục trực tiếp các "ổ SL lớn nhất" vừa mổ xẻ từ Bản mới 0B:
  - Ổ SL #1: Khoảng cách SL 1.8% – 2.2% (2,534 SL, PF 1.013)
  - Ổ SL #2: Cuối tuần Thứ 7 / Chủ Nhật (2,796 SL, PF 1.054)
  - Ổ SL #3: Phiên Khuya 18:00–23:59 UTC (1,535 SL, PF 1.040)
  - Ổ SL #4: Râu ngược > 45% (PF 1.029) & RSI cực nóng > 78 (PF 0.742)
  - Ổ SL #5: Quá xa EMA 200 M15 (> 5 ATR)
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
from src.indicators import compute_atr, compute_pivots, compute_rsi, compute_supertrend, tv_ema
from src.v2_engine import resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0

FIXES = [
    ("F00_Base",   "0. Bản mới 0B gốc (SL<=2.2%, 24/7, 1H@2.0R +0.3R)",        {}),
    ("F01_SL18",   "1. Hạ trần SL <= 1.8% (bỏ ổ SL 1.8-2.2%)",                 {"max_sl": 1.8}),
    ("F02_NoWknd", "2. Bỏ giao dịch Cuối tuần (chỉ đánh T2-T6)",               {"no_wknd": True}),
    ("F03_NoLate", "3. Bỏ phiên Khuya 18-23 UTC (đánh 00-17 UTC)",             {"no_late": True}),
    ("F04_WickRsi","4. Râu ngược <= 45% + Chặn RSI cực nóng (>78)",            {"max_wick": 0.45, "max_rsi": 78.0}),
    ("F05_Dist5",  "5. Không đuổi xa EMA 200 M15 (<= 5 ATR)",                  {"max_dist": 5.0}),
    ("F06_SL_Wknd","6. Combo: SL <= 1.8% + Bỏ Cuối tuần (T2-T6)",              {"max_sl": 1.8, "no_wknd": True}),
    ("F07_SL_Late","7. Combo: SL <= 1.8% + Bỏ phiên Khuya (00-17 UTC)",        {"max_sl": 1.8, "no_late": True}),
    ("F08_Wk_Late","8. Combo: Bỏ Cuối tuần + Bỏ phiên Khuya",                  {"no_wknd": True, "no_late": True}),
    ("F09_AllClean","9. Combo Toàn diện (SL<=1.8 + T2-T6 + 00-17U + Râu/RSI)", {"max_sl": 1.8, "no_wknd": True, "no_late": True, "max_wick": 0.45, "max_rsi": 78.0}),
    ("F10_All_E14","10. Combo F09 + Khóa sàn sớm +0.2R @ 1.4R (Tăng WR)",      {"max_sl": 1.8, "no_wknd": True, "no_late": True, "max_wick": 0.45, "max_rsi": 78.0, "early14": True}),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_fixes(args: tuple[str, str, str]) -> dict[str, list[tuple]]:
    sym, p_str, grp = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {f[0]: [] for f in FIXES}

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

    # 1H ST(10, 2.5) (shift 1)
    df_1h = resample_ohlcv(df, 60)
    h1_st, h1_dr, h1_atr = compute_supertrend(
        df_1h["high"].to_numpy(dtype=np.float64),
        df_1h["low"].to_numpy(dtype=np.float64),
        df_1h["close"].to_numpy(dtype=np.float64),
        10, 2.5,
    )
    s1 = pd.DataFrame({
        "timestamp": df_1h["timestamp"].to_numpy(dtype=np.int64),
        "h1_st": pd.Series(h1_st).shift(1).to_numpy(dtype=np.float64),
        "h1_dr": pd.Series(h1_dr.astype(np.float64)).shift(1).to_numpy(dtype=np.float64),
        "h1_atr": pd.Series(h1_atr).shift(1).to_numpy(dtype=np.float64),
    }).sort_values("timestamp")
    m1 = pd.merge_asof(df[["timestamp"]], s1, on="timestamp", direction="backward")
    h1_st_a = m1["h1_st"].to_numpy(dtype=np.float64)
    h1_dr_a = m1["h1_dr"].fillna(0).to_numpy(dtype=np.int8)
    h1_atr_a = m1["h1_atr"].fillna(0).to_numpy(dtype=np.float64)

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
    rsi14 = compute_rsi(cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    dt_idx = pd.to_datetime(ts, unit="ms", utc=True)
    hours = dt_idx.hour.to_numpy(dtype=np.int8)
    dows = dt_idx.dayofweek.to_numpy(dtype=np.int8)

    # Precompute tín hiệu BOS lõi F cùng metadata lọc
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_sl = np.zeros(n, dtype=np.float64)
    sig_rk = np.zeros(n, dtype=np.float64)
    sig_slpct = np.zeros(n, dtype=np.float64)
    sig_wick = np.zeros(n, dtype=np.float64)
    sig_rsid = np.zeros(n, dtype=np.float64)
    sig_dist = np.zeros(n, dtype=np.float64)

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
            sig_slpct[i] = sl_pct
            sig_wick[i] = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br
            sig_rsid[i] = rsi14[i] if side == 1 else (100.0 - rsi14[i])
            sig_dist[i] = abs(cl[i] - ema200[i]) / max(atr14[i], 1e-12) if not np.isnan(atr14[i]) else 0.0

    out: dict[str, list[tuple]] = {}
    for fid, _, cfg in FIXES:
        max_sl = float(cfg.get("max_sl", 2.20))
        no_wknd = bool(cfg.get("no_wknd", False))
        no_late = bool(cfg.get("no_late", False))
        max_wick = float(cfg.get("max_wick", 1.0))
        max_rsi = float(cfg.get("max_rsi", 101.0))
        max_dist = float(cfg.get("max_dist", 999.0))
        early14 = bool(cfg.get("early14", False))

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
                    if early14 and pos_mfe_r >= 1.4:
                        e_px = (pos_entry + pos_rk * 0.2) if pos_side == 1 else (pos_entry - pos_rk * 0.2)
                        pos_sl = max(pos_sl, e_px) if pos_side == 1 else min(pos_sl, e_px)
                    if not pos_trail_on and pos_mfe_r >= 2.0:
                        lock_px = (pos_entry + pos_rk * 0.3) if pos_side == 1 else (pos_entry - pos_rk * 0.3)
                        pos_sl = max(pos_sl, lock_px) if pos_side == 1 else min(pos_sl, lock_px)
                        pos_trail_on = True
                    if pos_trail_on:
                        cand = np.nan
                        if pos_side == 1 and h1_dr_a[i] < 0 and not np.isnan(h1_st_a[i]):
                            cand = h1_st_a[i] - h1_atr_a[i] * 0.10
                        elif pos_side == -1 and h1_dr_a[i] > 0 and not np.isnan(h1_st_a[i]):
                            cand = h1_st_a[i] + h1_atr_a[i] * 0.10
                        if not np.isnan(cand):
                            pos_sl = max(pos_sl, min(cand, cl[i])) if pos_side == 1 else min(pos_sl, max(cand, cl[i]))

            if pos_side == 0 and pend_dir == 0 and sig_dir[i] != 0:
                if sig_slpct[i] > max_sl:
                    continue
                if no_wknd and dows[i] >= 5:
                    continue
                if no_late and hours[i] >= 18:
                    continue
                if sig_wick[i] > max_wick:
                    continue
                if sig_rsid[i] > max_rsi:
                    continue
                if sig_dist[i] > max_dist:
                    continue
                pend_dir = int(sig_dir[i])
                pend_sl = float(sig_sl[i])
                pend_rk = float(sig_rk[i])

        out[fid] = tr_list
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


def show_table(dfs: dict[str, pd.DataFrame], title: str, mask_fn) -> None:
    print(f"\n=== {title} ===", flush=True)
    for fid, name, _ in FIXES:
        df = dfs[fid]
        df = df.loc[mask_fn(df)]
        r = df["r_mult"].to_numpy(dtype=np.float64)
        n = len(r)
        wr = float((r > 0.0).mean() * 100.0)
        sl_cnt = int((r <= -0.25).sum())
        sl_pct = float((r <= -0.25).mean() * 100.0)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        pos_c = sum(1 for _, g in df.groupby("symbol") if g["r_mult"].sum() > 0)
        tot_c = df["symbol"].nunique()
        eq, cagr, dd = sim_wallet(df)
        print(
            f"  {name:56s} | {n:5d} tr | SL:{sl_cnt:4d} ({sl_pct:4.1f}%) | WR {wr:4.1f}% | "
            f"PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9Y {pos_c:2d}/{tot_c:2d}C | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


def main() -> None:
    print("=== KIEM DINH 8 NAM (2018-2026): 10 PHUONG AN DON O SL CHO BAN MOI 0B ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    agg: dict[str, list[tuple]] = {f[0]: [] for f in FIXES}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_fixes, t) for t in tasks]):
            res = fut.result()
            for fid, rows in res.items():
                agg[fid].extend(rows)

    dfs = {}
    for fid, _, _ in FIXES:
        df = pd.DataFrame(agg[fid], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[fid] = df

    show_table(dfs, "A. TOP 1-20 COIN (2018-2026)", lambda d: d["grp"] == "TOP1_20")
    show_table(dfs, "B. TOP 21-40 COIN (20 COIN MOI - 100% OUT-OF-SAMPLE!)", lambda d: d["grp"] == "TOP21_40")
    show_table(dfs, "C. TOAN BO 40 COIN (2018-2026)", lambda d: pd.Series(True, index=d.index))


if __name__ == "__main__":
    main()

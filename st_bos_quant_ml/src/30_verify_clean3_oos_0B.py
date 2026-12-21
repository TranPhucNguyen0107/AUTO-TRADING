"""
Kiểm chứng Backtest tuần tự đầy đủ 8 năm (2018–2026 · Top 1–20, Top 21–40 OOS, 40 Coin)
so sánh PA 0 gốc vs PA 0 + Bộ 3 luật cắt ổ ÂM TIỀN 100% OOS (R3 + R4 + R8):
  - R3: Bỏ phiên khuya Cuối tuần (T7/CN từ 18:00-23:59 UTC)
  - R4: Trần SL chiều LONG <= 1.8% (giữ SHORT <= 2.2%)
  - R8: Chặn RSI(14) cực nóng (LONG > 78, SHORT < 22)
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


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin(args: tuple[str, str, str]) -> dict[str, list[tuple]]:
    sym, p_str, grp = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {"BASE": [], "CLEAN3": []}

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

    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_sl = np.zeros(n, dtype=np.float64)
    sig_rk = np.zeros(n, dtype=np.float64)
    sig_bad3 = np.zeros(n, dtype=np.int8)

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
        if not (vol_r20[i] >= 1.20 and abs(cl[i] - op[i]) / br >= 0.45 and m15_vol[i] <= 1.15):
            continue
        side = 1 if l_ok else -1
        sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
        rk = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
        sl_pct = (rk / cl[i] * 100.0) if cl[i] > 0 else 99.0
        if rk > 1e-9 and sl_pct <= 2.20:
            sig_dir[i] = side
            sig_sl[i] = sl_p
            sig_rk[i] = rk
            r3 = (dows[i] >= 5) and (hours[i] >= 18)
            r4 = (side == 1) and (sl_pct > 1.80)
            r8 = (rsi14[i] > 78.0) if side == 1 else (rsi14[i] < 22.0)
            sig_bad3[i] = 1 if (r3 or r4 or r8) else 0

    out = {}
    for key, use_clean in [("BASE", False), ("CLEAN3", True)]:
        tr_list = []
        pend_dir, pend_sl, pend_rk = 0, 0.0, 0.0
        pos_side, pos_entry, pos_entry_ts, pos_sl, pos_rk = 0, 0.0, 0, 0.0, 0.0
        pos_trail_on, pos_mfe_r = False, 0.0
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
                if use_clean and sig_bad3[i] == 1:
                    continue
                pend_dir = int(sig_dir[i])
                pend_sl = float(sig_sl[i])
                pend_rk = float(sig_rk[i])
        out[key] = tr_list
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
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40") for sym in u40]

    agg = {"BASE": [], "CLEAN3": []}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin, t) for t in tasks]):
            res = fut.result()
            agg["BASE"].extend(res["BASE"])
            agg["CLEAN3"].extend(res["CLEAN3"])

    dfs = {}
    for k in ("BASE", "CLEAN3"):
        df = pd.DataFrame(agg[k], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[k] = df

    for title, mfn in [
        ("A. TOP 1-20 COIN", lambda d: d["grp"] == "TOP1_20"),
        ("B. TOP 21-40 COIN (100% OOS)", lambda d: d["grp"] == "TOP21_40"),
        ("C. TOAN BO 40 COIN", lambda d: pd.Series(True, index=d.index)),
    ]:
        print(f"\n=== {title} ===", flush=True)
        for k, lbl in [("BASE", "PA 0 goc"), ("CLEAN3", "PA 0 + Clean3 (R3+R4+R8)")]:
            d = dfs[k].loc[mfn(dfs[k])]
            r = d["r_mult"].to_numpy()
            sl_c = int((r <= -0.25).sum())
            sl_p = float((r <= -0.25).mean() * 100.0)
            wr = float((r > 0.0).mean() * 100.0)
            pf = float(r[r > 0].sum() / abs(r[r <= 0].sum()))
            py = sum(1 for _, g in d.groupby("year") if g["r_mult"].sum() > 0)
            pc = sum(1 for _, g in d.groupby("symbol") if g["r_mult"].sum() > 0)
            eq, cagr, dd = sim_wallet(d)
            print(
                f"  {lbl:28s} | {len(d):5d} tr | SL:{sl_c:5d} ({sl_p:4.1f}%) | WR {wr:4.1f}% | PF {pf:.3f} | "
                f"{r.sum():+7.1f}R | {py}/9Y {pc:2d}/{d['symbol'].nunique():2d}C | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
                flush=True,
            )


if __name__ == "__main__":
    main()

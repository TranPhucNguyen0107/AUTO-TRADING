"""
Quét tối ưu mức kích hoạt kéo BE & Trailing Supertrend (beTriggerRR) từ 0.5R đến 2.5R (bước nhảy 0.1)
cho Cơ chế F trên toàn bộ 8 năm (2018–2026, 20 coin Bitget M15).
Tính trước chỉ báo 1 lần mỗi coin để quét cả 21 mức chỉ mất ~25 giây.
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
BE_GRID = [round(0.5 + 0.1 * k, 1) for k in range(21)]  # 0.5 .. 2.5
BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def scan_one_coin(args: tuple[str, str]) -> dict[float, list[tuple]]:
    sym, p_str = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {b: [] for b in BE_GRID}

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

    # Precompute tín hiệu BOS + điều kiện Cơ chế F (không phụ thuộc be_rr)
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_sl = np.zeros(n, dtype=np.float64)
    sig_risk = np.zeros(n, dtype=np.float64)

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True

    for i in range(1, n):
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

        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        l_ok = bull_bos and st_bull and (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i])
        s_ok = bear_bos and st_bear and (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i])
        if not (l_ok or s_ok):
            continue

        br = max(hi[i] - lo[i], 1e-12)
        body_r = abs(cl[i] - op[i]) / br
        if not (vol_r20[i] >= 1.20 and body_r >= 0.45 and m15_vol[i] <= 1.15):
            continue

        side = 1 if l_ok else -1
        sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
        sl_dist = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
        sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0 else 99.0
        if sl_dist > 1e-9 and sl_pct <= 2.20:
            sig_dir[i] = side
            sig_sl[i] = sl_p
            sig_risk[i] = sl_dist

    # Chạy mô phỏng nhanh qua 21 mức beTriggerRR
    out: dict[float, list[tuple]] = {}
    for be_rr in BE_GRID:
        tr_list = []
        pend_dir = 0
        pend_sl = 0.0
        pend_risk = 0.0
        pos_side = 0
        pos_entry = 0.0
        pos_entry_ts = 0
        pos_sl = 0.0
        pos_risk = 0.0
        pos_be_done = False

        for i in range(1, n):
            filled = False
            if pos_side == 0 and pend_dir != 0:
                pos_side = pend_dir
                pos_entry = _slip(op[i], pend_dir, True)
                pos_entry_ts = int(ts[i])
                pos_sl = pend_sl
                pos_risk = pend_risk
                pos_be_done = False
                pend_dir = 0
                filled = True

            if pos_side == 1:
                if lo[i] <= pos_sl:
                    ex_p = _slip(min(op[i], pos_sl) if not filled else pos_sl, 1, False)
                    r_mult = ((ex_p - pos_entry) - (pos_entry + ex_p) * COMMISSION) / pos_risk
                    tr_list.append((sym, 1, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0
            elif pos_side == -1:
                if hi[i] >= pos_sl:
                    ex_p = _slip(max(op[i], pos_sl) if not filled else pos_sl, -1, False)
                    r_mult = ((pos_entry - ex_p) - (pos_entry + ex_p) * COMMISSION) / pos_risk
                    tr_list.append((sym, -1, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0

            if pos_side == 1:
                if not pos_be_done and hi[i] >= pos_entry + pos_risk * be_rr:
                    pos_sl = max(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] < 0 and not np.isnan(st_val[i]):
                    pos_sl = max(pos_sl, st_val[i] - atr10[i] * 0.10)
            elif pos_side == -1:
                if not pos_be_done and lo[i] <= pos_entry - pos_risk * be_rr:
                    pos_sl = min(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] > 0 and not np.isnan(st_val[i]):
                    pos_sl = min(pos_sl, st_val[i] + atr10[i] * 0.10)

            if pos_side == 0 and pend_dir == 0 and sig_dir[i] != 0:
                pend_dir = int(sig_dir[i])
                pend_sl = float(sig_sl[i])
                pend_risk = float(sig_risk[i])

        out[be_rr] = tr_list
    return out


def sim_wallet_fast(df: pd.DataFrame, risk_pct: float = 0.5, max_open: int = 3, max_same: int = 2) -> tuple[float, float, float]:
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
        if len(open_pos) >= max_open:
            continue
        if any(p[0] == sym for p in open_pos):
            continue
        if sum(1 for p in open_pos if p[1] == side) >= max_same:
            continue
        open_pos.append((sym, side, t_out, eq * (risk_pct / 100.0) * r_mult))
    _settle(10**18)
    years = max((cand["exit_time"].max() - cand["entry_time"].min()) / (365.25 * 86400 * 1000), 0.1)
    cagr = ((max(eq, 1.0) / 10000.0) ** (1.0 / years) - 1.0) * 100.0
    return round(eq, 0), round(cagr, 1), round(max_dd, 1)


def main() -> None:
    print("=== QUET TOI UU MUC KEO BE & TRAILING ST (0.5R -> 2.5R, BUOC 0.1) — 8 NAM ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    agg: dict[float, list[tuple]] = {b: [] for b in BE_GRID}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(scan_one_coin, t) for t in tasks]):
            res = fut.result()
            for b, rows in res.items():
                agg[b].extend(rows)

    print(f"{'BE_R':>5s} | {'Lenh':>6s} | {'WR%':>5s} | {'PF':>6s} | {'Tong R':>8s} | {'Nam+':>4s} | {'Bull R':>7s} | {'Bear R':>7s} | {'Side R':>7s} | {'Vi $10k (0.5%)':>14s} | {'CAGR':>6s} | {'MaxDD':>5s}", flush=True)
    print("-" * 108, flush=True)

    summary_rows = []
    for b in BE_GRID:
        df = pd.DataFrame(agg[b], columns=["symbol", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        r = df["r_mult"].to_numpy(dtype=np.float64)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        wr = float((r > 0).mean() * 100.0)
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        bull_r = float(df.loc[df["year"].isin(BULL_YEARS), "r_mult"].sum())
        bear_r = float(df.loc[df["year"].isin(BEAR_YEARS), "r_mult"].sum())
        side_r = float(df.loc[df["year"].isin(SIDE_YEARS), "r_mult"].sum())
        eq, cagr, dd = sim_wallet_fast(df)

        summary_rows.append({
            "be_rr": b, "trades": len(df), "wr": round(wr, 1), "pf": round(pf, 3),
            "total_r": round(tot_r, 1), "pos_years": pos_y,
            "bull_r": round(bull_r, 1), "bear_r": round(bear_r, 1), "side_r": round(side_r, 1),
            "wallet_final": eq, "cagr": cagr, "max_dd": dd,
        })
        print(
            f"{b:5.1f} | {len(df):6d} | {wr:5.1f} | {pf:6.3f} | {tot_r:+8.1f} | {pos_y:2d}/9 | {bull_r:+7.1f} | {bear_r:+7.1f} | {side_r:+7.1f} | ${eq:13,.0f} | {cagr:+5.1f}% | {dd:4.1f}%",
            flush=True,
        )

    best_r = max(summary_rows, key=lambda x: x["total_r"])
    best_w = max(summary_rows, key=lambda x: x["wallet_final"])
    with open(config.REPORTS_DIR / "be_trigger_scan_8y.json", "w", encoding="utf-8") as f:
        json.dump(summary_rows, f, indent=2, ensure_ascii=False)
    print(f"\n==> CAO NHAT THEO TONG R : BE = {best_r['be_rr']}R -> {best_r['total_r']:+.1f}R | PF={best_r['pf']} | {best_r['pos_years']}/9 nam | Vi=${best_r['wallet_final']:,.0f} (DD {best_r['max_dd']}%)", flush=True)
    print(f"==> CAO NHAT THEO VI $10K: BE = {best_w['be_rr']}R -> Vi=${best_w['wallet_final']:,.0f} (CAGR {best_w['cagr']:+.1f}%/y, DD {best_w['max_dd']}%) | {best_w['total_r']:+.1f}R", flush=True)


if __name__ == "__main__":
    main()

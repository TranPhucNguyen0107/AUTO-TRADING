"""
Kiểm định 8 năm (2018–2026, 20 coin M15) cho 7 phương án giải quyết trực tiếp:
  - Vấn đề #1: Phá giả / Vào sai ngay lập tức (MFE < 0.3R)
  - Vấn đề #2: Giật nhiễu quay đầu sớm (MFE 0.3R – 0.8R)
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
BE_RR = 2.0
BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}

SOLUTIONS = [
    ("PA0_Base",       "0. Code F gốc hiện tại (BE 2.0R, SL<=2.2%)",                  {}),
    ("PA1_CleanWick",  "1. Chặn râu ngược <= 25% (nến phá BOS đóng sát đỉnh/đáy)",    {"max_opp_wick": 0.25}),
    ("PA2_2BarConf",   "2. Xác nhận 2 nến (nến sau phải giữ trên/dưới mức BOS)",      {"two_bar_confirm": True}),
    ("PA3_StopEntry",  "3. Vào lệnh Stop phá đỉnh/đáy nến BOS (né Fakeout tức thì)",  {"stop_entry_bars": 3}),
    ("PA4_TimeStop8",  "4. Time-Stop: Sau 8 nến vẫn âm & MFE<0.3R -> cắt sớm",        {"time_stop_bars": 8}),
    ("PA5_H1Bridge",   "5. Thêm cầu nối khung 1H (Đồng pha Supertrend 1H)",           {"use_h1_st": True}),
    ("PA6_WickSL16",   "6. Chặn râu ngược <= 25% + Trần SL <= 1.6%",                  {"max_opp_wick": 0.25, "max_sl_pct": 1.6}),
    ("PA7_StopBuf25",  "7. Lệnh Stop phá nến BOS + Nới đệm SL 0.25 ATR",              {"stop_entry_bars": 3, "sl_buf": 0.25}),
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

    # 1H Supertrend (shift 1) cho PA5
    df_1h = resample_ohlcv(df, 60)
    _, h1_dir, _ = compute_supertrend(
        df_1h["high"].to_numpy(dtype=np.float64),
        df_1h["low"].to_numpy(dtype=np.float64),
        df_1h["close"].to_numpy(dtype=np.float64),
        10, 3.0,
    )
    df_1h["h1_dir"] = h1_dir.astype(np.float64)
    s1 = df_1h[["timestamp", "h1_dir"]].copy()
    s1["h1_dir"] = s1["h1_dir"].shift(1)
    m1 = pd.merge_asof(df[["timestamp"]], s1.sort_values("timestamp"), on="timestamp", direction="backward")
    h1_st_dir = m1["h1_dir"].fillna(0).to_numpy(dtype=np.int8)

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

    # Precompute tín hiệu BOS lõi F
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_lvl = np.zeros(n, dtype=np.float64)
    sig_opp_w = np.zeros(n, dtype=np.float64)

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
        sig_lvl[i] = last_sh if side == 1 else last_sl
        sig_opp_w[i] = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br

    out: dict[str, list[tuple]] = {}
    for sid, _, cfg in SOLUTIONS:
        max_opp_w = float(cfg.get("max_opp_wick", 1.0))
        max_sl_pct = float(cfg.get("max_sl_pct", 2.20))
        sl_buf = float(cfg.get("sl_buf", 0.10))
        two_bar = bool(cfg.get("two_bar_confirm", False))
        stop_bars = int(cfg.get("stop_entry_bars", 0))
        time_stop = int(cfg.get("time_stop_bars", 0))
        use_h1_st = bool(cfg.get("use_h1_st", False))

        tr_list = []
        # Pending states
        pend_type = 0  # 0=None, 1=Market, 2=StopOrder, 3=Wait2Bar
        pend_dir = 0
        pend_bar = -1
        pend_trigger = 0.0
        pend_sl = 0.0
        pend_risk = 0.0
        pend_bos_lvl = 0.0

        pos_side = 0
        pos_entry = 0.0
        pos_entry_bar = -1
        pos_entry_ts = 0
        pos_sl = 0.0
        pos_risk = 0.0
        pos_be_done = False
        pos_mfe_r = 0.0
        pos_close_next = False

        for i in range(10, n):
            # 1. Đóng lệnh sớm do Time-Stop tại open[i]
            if pos_side != 0 and pos_close_next:
                ex_p = _slip(op[i], pos_side, False)
                r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_risk
                tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), r_mult, pos_mfe_r))
                pos_side = 0
                pos_close_next = False

            # 2. Khớp lệnh chờ
            filled = False
            if pos_side == 0 and pend_type in (1, 2):
                if pend_type == 1:  # Market
                    pos_entry = _slip(op[i], pend_dir, True)
                    filled = True
                elif pend_type == 2:  # Stop Order (Buy Stop @ high[bos], Sell Stop @ low[bos])
                    if pend_dir == 1 and hi[i] >= pend_trigger:
                        pos_entry = _slip(max(op[i], pend_trigger), 1, True)
                        filled = True
                    elif pend_dir == -1 and lo[i] <= pend_trigger:
                        pos_entry = _slip(min(op[i], pend_trigger), -1, True)
                        filled = True
                if filled:
                    pos_side = pend_dir
                    pos_entry_bar = i
                    pos_entry_ts = int(ts[i])
                    pos_sl = pend_sl
                    pos_risk = pend_risk
                    pos_be_done = False
                    pos_mfe_r = 0.0
                    pos_close_next = False
                    pend_type = 0
                    pend_dir = 0

            # 3. Theo dõi MFE & Kiểm tra chạm SL trong nến i
            if pos_side != 0:
                fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_risk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav
                hit = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_risk
                    tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), r_mult, pos_mfe_r))
                    pos_side = 0

            # 4. Cuối nến i: Xử lý chờ xác nhận 2 nến (PA2) hoặc hủy Stop Order quá hạn (PA3)
            if pos_side == 0 and pend_type == 3:
                # Kiểm tra nến xác nhận thứ 2 có giữ vững trên/dưới mức BOS & đúng chiều ST không
                ok2 = (pend_dir == 1 and cl[i] > pend_bos_lvl and st_dir[i] < 0) or (pend_dir == -1 and cl[i] < pend_bos_lvl and st_dir[i] > 0)
                if ok2:
                    sl_p = (st_val[i] - atr10[i] * sl_buf) if pend_dir == 1 else (st_val[i] + atr10[i] * sl_buf)
                    rk = (cl[i] - sl_p) if pend_dir == 1 else (sl_p - cl[i])
                    if rk > 1e-9 and (rk / cl[i] * 100.0) <= max_sl_pct:
                        pend_type = 1
                        pend_sl = sl_p
                        pend_risk = rk
                    else:
                        pend_type = 0
                        pend_dir = 0
                else:
                    pend_type = 0
                    pend_dir = 0
            elif pos_side == 0 and pend_type == 2:
                if (i - pend_bar >= stop_bars) or (pend_dir == 1 and st_dir[i] > 0) or (pend_dir == -1 and st_dir[i] < 0):
                    pend_type = 0
                    pend_dir = 0

            # 5. Quản lý vị thế cuối nến i (BE/Trail ST @ 2.0R + Time-Stop PA4)
            if pos_side == 1:
                if not pos_be_done and hi[i] >= pos_entry + pos_risk * BE_RR:
                    pos_sl = max(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] < 0 and not np.isnan(st_val[i]):
                    pos_sl = max(pos_sl, st_val[i] - atr10[i] * sl_buf)
                if time_stop > 0 and (not pos_be_done) and (i - pos_entry_bar >= time_stop) and (pos_mfe_r < 0.30) and (cl[i] < pos_entry):
                    pos_close_next = True
            elif pos_side == -1:
                if not pos_be_done and lo[i] <= pos_entry - pos_risk * BE_RR:
                    pos_sl = min(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] > 0 and not np.isnan(st_val[i]):
                    pos_sl = min(pos_sl, st_val[i] + atr10[i] * sl_buf)
                if time_stop > 0 and (not pos_be_done) and (i - pos_entry_bar >= time_stop) and (pos_mfe_r < 0.30) and (cl[i] > pos_entry):
                    pos_close_next = True

            # 6. Tín hiệu mới
            if pos_side == 0 and pend_type == 0 and sig_dir[i] != 0:
                side = int(sig_dir[i])
                if sig_opp_w[i] > max_opp_w:
                    continue
                if use_h1_st and not ((side == 1 and h1_st_dir[i] < 0) or (side == -1 and h1_st_dir[i] > 0)):
                    continue

                if two_bar:
                    pend_type = 3
                    pend_dir = side
                    pend_bos_lvl = float(sig_lvl[i])
                    continue

                sl_p = (st_val[i] - atr10[i] * sl_buf) if side == 1 else (st_val[i] + atr10[i] * sl_buf)
                ent_ref = (hi[i] if side == 1 else lo[i]) if stop_bars > 0 else cl[i]
                rk = (ent_ref - sl_p) if side == 1 else (sl_p - ent_ref)
                sl_pct = (rk / ent_ref * 100.0) if ent_ref > 0 else 99.0
                if rk > 1e-9 and sl_pct <= max_sl_pct:
                    pend_type = 2 if stop_bars > 0 else 1
                    pend_dir = side
                    pend_bar = i
                    pend_trigger = ent_ref
                    pend_sl = sl_p
                    pend_risk = rk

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
    print("=== KIEM DINH 8 NAM (2018-2026): 7 PHUONG AN CHONG FAKEOUT (<0.3R) & CHOP (0.3-0.8R) ===", flush=True)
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
        sl_mask = r <= -0.25
        sl_pct = float(sl_mask.mean() * 100.0)
        fake_cnt = int((sl_mask & (df["mfe_r"] < 0.30)).sum())
        chop_cnt = int((sl_mask & (df["mfe_r"] >= 0.30) & (df["mfe_r"] < 0.80)).sum())
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        bull_r = float(df.loc[df["year"].isin(BULL_YEARS), "r_mult"].sum())
        bear_r = float(df.loc[df["year"].isin(BEAR_YEARS), "r_mult"].sum())
        side_r = float(df.loc[df["year"].isin(SIDE_YEARS), "r_mult"].sum())
        eq, cagr, dd = sim_wallet(df)
        print(
            f"{name:58s} | {len(df):5d} tr | WR {wr:4.1f}% | SL {sl_pct:4.1f}% (Fake:{fake_cnt:4d}, Chop:{chop_cnt:4d}) "
            f"| PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9 | B:{bull_r:+4.0f} Be:{bear_r:+4.0f} S:{side_r:+4.0f} | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

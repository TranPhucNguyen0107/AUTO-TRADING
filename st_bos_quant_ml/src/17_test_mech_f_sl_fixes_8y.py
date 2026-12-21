"""
Kiểm định 8 năm (2018–2026, 20 coin M15) các phương án khắc phục mẫu lệnh SL giống 2 lệnh
trong ảnh của người dùng (SL 2.11% & 2.18%, nến xả dài Vol Climax 3.41x, Sideway quanh EMA200):
CHỈ CHẠY BACKTEST ĐỐI CHIẾU — CHƯA SỬA CODE PINE SCRIPT.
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
from src.indicators import compute_adx, compute_atr, compute_pivots, compute_supertrend, tv_ema
from src.v2_engine import resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0
BE_RR = 2.0
BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}

# Danh sách 9 phương án đối chiếu (0 = Baseline hiện tại)
VARIANTS = [
    ("PA0_Base",       "0. Bản F hiện tại (BE 2.0R, SL<=2.2%)",                 {}),
    ("PA1_MaxSL18",    "1. Siết trần SL <= 1.8% (chặn cả 2 lệnh 2.11%/2.18%)",   {"max_sl_pct": 1.8}),
    ("PA1b_MaxSL15",   "1b. Siết trần SL <= 1.5% (chặt hơn)",                    {"max_sl_pct": 1.5}),
    ("PA2_NoClimax",   "2. Chặn nến xả kiệt sức (Nến<=2.0 ATR & Vol<=3.0x)",     {"max_candle_atr": 2.0, "max_vol_ratio": 3.0}),
    ("PA3_NoDeepBOS",  "3. Chặn đuổi BOS quá sâu (Phá quá BOS <= 0.8 ATR)",      {"max_bos_brk_atr": 0.8}),
    ("PA4_EmaSlope",   "4. Yêu cầu EMA200 M15 đang dốc thuận chiều (10 nến)",    {"use_ema_slope": True}),
    ("PA5_Adx20",      "5. Thêm lọc ADX(14) >= 20 (né Sideway quanh EMA200)",    {"min_adx": 20.0}),
    ("PA6_ExitFlip",   "6. Đóng sớm nếu Supertrend đảo màu (trước khi chạm SL)", {"exit_on_flip": True}),
    ("PA7_LimitMid",   "7. Chờ hồi 50% thân nến phá BOS (Limit Retest 0.5)",     {"limit_retest_ratio": 0.5}),
    ("PA8_ComboTop",   "8. Tổ hợp: SL<=1.8% + Chặn Climax + EMA200 dốc",         {"max_sl_pct": 1.8, "max_candle_atr": 2.0, "max_vol_ratio": 3.0, "use_ema_slope": True}),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_variants(args: tuple[str, str]) -> dict[str, list[tuple]]:
    sym, p_str = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return {v[0]: [] for v in VARIANTS}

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
    adx = compute_adx(hi, lo, cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    # Precompute tín hiệu BOS lõi F (rộng nhất) kèm các đặc trưng để lọc nhanh từng phương án
    n = len(df)
    bos_dir = np.zeros(n, dtype=np.int8)
    bos_lvl = np.zeros(n, dtype=np.float64)
    bos_sl = np.zeros(n, dtype=np.float64)
    bos_sl_pct = np.zeros(n, dtype=np.float64)
    bos_c_atr = np.zeros(n, dtype=np.float64)
    bos_brk_atr = np.zeros(n, dtype=np.float64)
    bos_vol_r = np.zeros(n, dtype=np.float64)
    bos_ema_slope_ok = np.zeros(n, dtype=np.bool_)
    bos_adx = np.zeros(n, dtype=np.float64)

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
        sl_dist = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
        sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0 else 99.0
        if sl_dist <= 1e-9 or sl_pct > 2.20:
            continue

        lvl = last_sh if side == 1 else last_sl
        bos_dir[i] = side
        bos_lvl[i] = lvl
        bos_sl[i] = sl_p
        bos_sl_pct[i] = sl_pct
        bos_c_atr[i] = br / atr10[i]
        bos_brk_atr[i] = ((cl[i] - lvl) if side == 1 else (lvl - cl[i])) / atr10[i]
        bos_vol_r[i] = vol_r20[i]
        bos_ema_slope_ok[i] = (ema200[i] > ema200[i - 10]) if side == 1 else (ema200[i] < ema200[i - 10])
        bos_adx[i] = float(adx[i]) if not np.isnan(adx[i]) else 0.0

    out: dict[str, list[tuple]] = {}
    for vid, _, cfg in VARIANTS:
        max_sl = float(cfg.get("max_sl_pct", 2.20))
        max_c_atr = float(cfg.get("max_candle_atr", 999.0))
        max_vol_r = float(cfg.get("max_vol_ratio", 999.0))
        max_brk = float(cfg.get("max_bos_brk_atr", 999.0))
        req_slope = bool(cfg.get("use_ema_slope", False))
        min_adx = float(cfg.get("min_adx", 0.0))
        exit_flip = bool(cfg.get("exit_on_flip", False))
        lim_ratio = float(cfg.get("limit_retest_ratio", -1.0))  # <0 => Market

        tr_list = []
        pend_dir = 0
        pend_bar = -1
        pend_entry = 0.0
        pend_sl = 0.0
        pend_risk = 0.0

        pos_side = 0
        pos_entry = 0.0
        pos_entry_ts = 0
        pos_sl = 0.0
        pos_risk = 0.0
        pos_be_done = False
        pos_close_next = False

        for i in range(10, n):
            if pos_side != 0 and pos_close_next:
                ex_p = _slip(op[i], pos_side, False)
                fee_in = 0.0002 if lim_ratio >= 0 else COMMISSION
                r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry * fee_in + ex_p * COMMISSION)) / pos_risk
                tr_list.append((sym, pos_side, pos_entry_ts, int(ts[i]), r_mult))
                pos_side = 0
                pos_close_next = False

            filled = False
            if pos_side == 0 and pend_dir != 0:
                if lim_ratio < 0:
                    pos_entry = _slip(op[i], pend_dir, True)
                    filled = True
                else:
                    if pend_dir == 1 and lo[i] <= pend_entry:
                        pos_entry = min(op[i], pend_entry)
                        filled = True
                    elif pend_dir == -1 and hi[i] >= pend_entry:
                        pos_entry = max(op[i], pend_entry)
                        filled = True
                if filled:
                    pos_side = pend_dir
                    pos_entry_ts = int(ts[i])
                    pos_sl = pend_sl
                    pos_risk = pend_risk
                    pos_be_done = False
                    pos_close_next = False
                    pend_dir = 0

            if pos_side == 1:
                if lo[i] <= pos_sl:
                    ex_p = _slip(min(op[i], pos_sl) if not filled else pos_sl, 1, False)
                    fee_in = 0.0002 if lim_ratio >= 0 else COMMISSION
                    r_mult = ((ex_p - pos_entry) - (pos_entry * fee_in + ex_p * COMMISSION)) / pos_risk
                    tr_list.append((sym, 1, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0
            elif pos_side == -1:
                if hi[i] >= pos_sl:
                    ex_p = _slip(max(op[i], pos_sl) if not filled else pos_sl, -1, False)
                    fee_in = 0.0002 if lim_ratio >= 0 else COMMISSION
                    r_mult = ((pos_entry - ex_p) - (pos_entry * fee_in + ex_p * COMMISSION)) / pos_risk
                    tr_list.append((sym, -1, pos_entry_ts, int(ts[i]), r_mult))
                    pos_side = 0

            if lim_ratio >= 0 and pend_dir != 0 and pos_side == 0:
                if (i - pend_bar >= 6) or (pend_dir == 1 and st_dir[i] > 0) or (pend_dir == -1 and st_dir[i] < 0):
                    pend_dir = 0

            if pos_side == 1:
                if not pos_be_done and hi[i] >= pos_entry + pos_risk * BE_RR:
                    pos_sl = max(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] < 0 and not np.isnan(st_val[i]):
                    pos_sl = max(pos_sl, st_val[i] - atr10[i] * 0.10)
                if exit_flip and st_dir[i] > 0:
                    pos_close_next = True
            elif pos_side == -1:
                if not pos_be_done and lo[i] <= pos_entry - pos_risk * BE_RR:
                    pos_sl = min(pos_sl, pos_entry)
                    pos_be_done = True
                if pos_be_done and st_dir[i] > 0 and not np.isnan(st_val[i]):
                    pos_sl = min(pos_sl, st_val[i] + atr10[i] * 0.10)
                if exit_flip and st_dir[i] < 0:
                    pos_close_next = True

            if pos_side == 0 and pend_dir == 0 and bos_dir[i] != 0:
                if bos_sl_pct[i] > max_sl:
                    continue
                if bos_c_atr[i] > max_c_atr or bos_vol_r[i] > max_vol_r:
                    continue
                if bos_brk_atr[i] > max_brk:
                    continue
                if req_slope and not bos_ema_slope_ok[i]:
                    continue
                if bos_adx[i] < min_adx:
                    continue

                side = int(bos_dir[i])
                sl_p = float(bos_sl[i])
                if lim_ratio < 0:
                    p_ent = cl[i]
                else:
                    # Hồi về giữa thân nến phá BOS (0.5 = 50% từ open đến close)
                    p_ent = op[i] + (cl[i] - op[i]) * lim_ratio
                risk = (p_ent - sl_p) if side == 1 else (sl_p - p_ent)
                if risk > 1e-9:
                    pend_dir = side
                    pend_bar = i
                    pend_entry = p_ent
                    pend_sl = sl_p
                    pend_risk = risk

        out[vid] = tr_list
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
    print("=== KIEM DINH 8 NAM (2018-2026) CAC PHUONG AN TRANH MAU SL TRONG ANH ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    agg: dict[str, list[tuple]] = {v[0]: [] for v in VARIANTS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_variants, t) for t in tasks]):
            res = fut.result()
            for vid, rows in res.items():
                agg[vid].extend(rows)

    for vid, name, _ in VARIANTS:
        df = pd.DataFrame(agg[vid], columns=["symbol", "side", "entry_time", "exit_time", "r_mult"])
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
        eq, cagr, dd = sim_wallet(df)
        print(
            f"{name:54s} | {len(df):5d} tr | WR {wr:4.1f}% | PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9 nam "
            f"| B:{bull_r:+5.0f} Be:{bear_r:+5.0f} S:{side_r:+5.0f} | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


if __name__ == "__main__":
    main()

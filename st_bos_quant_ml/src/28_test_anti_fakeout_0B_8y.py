"""
Kiểm định 8 năm (2018–2026) trên Top 1–20, Top 21–40 (Out-of-Sample) và Toàn bộ 40 Coin
cho 10 phương án khắc phục trực tiếp nguyên nhân SL #1 của Bản mới PA 0 (0B):
  - Phá giả tức thì (MFE < 0.3R): 3,056 SL (36.0% tổng SL)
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

METHODS = [
    ("AF00_Base",       "0. PA 0 gốc (0B: 1H 2.5 @2.0R +0.3R)",                  {}),
    ("AF01_Stop2B",     "1. Lệnh Stop phá đỉnh/đáy nến BOS (hủy sau 2 nến)",     {"mode": "stop", "exp": 2}),
    ("AF02_Lim50",      "2. Lệnh Limit hồi 50% thân nến BOS (hủy sau 3 nến)",    {"mode": "lim50", "exp": 3}),
    ("AF03_LimBOS",     "3. Lệnh Limit Retest đúng mức BOS (hủy sau 4 nến)",     {"mode": "lim_bos", "exp": 4}),
    ("AF04_Margin25",   "4. Phá BOS dứt khoát (đóng vượt BOS >= 0.25 ATR14)",    {"min_margin_atr": 0.25}),
    ("AF05_Wick25",     "5. Nến BOS đóng sát cực trị (râu ngược <= 25%)",        {"max_wick": 0.25}),
    ("AF06_H1Align",    "6. Đồng pha Supertrend 1H(2.5) ngay lúc vào lệnh",      {"h1_align": True}),
    ("AF07_Vol15",      "7. Siết Volume phá BOS mạnh hơn (>= 1.5x MA20)",        {"min_vol": 1.50}),
    ("AF08_2Color",     "8. Xung lực 2 nến liên tiếp cùng màu phá BOS",          {"two_color": True}),
    ("AF09_2BarHold",   "9. Xác nhận nến 2 cùng màu giữ vững trên/dưới BOS",     {"mode": "hold2"}),
    ("AF10_Stop_NoWk",  "10. Combo: Lệnh Stop phá BOS (2 nến) + Bỏ Cuối tuần",   {"mode": "stop", "exp": 2, "no_wknd": True}),
]


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_af(args: tuple[str, str, str]) -> dict[str, list[tuple]]:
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
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)
    dows = pd.to_datetime(ts, unit="ms", utc=True).dayofweek.to_numpy(dtype=np.int8)

    # Precompute tín hiệu BOS lõi F
    n = len(df)
    sig_dir = np.zeros(n, dtype=np.int8)
    sig_bos = np.zeros(n, dtype=np.float64)
    sig_wick = np.zeros(n, dtype=np.float64)
    sig_margin = np.zeros(n, dtype=np.float64)
    sig_2col = np.zeros(n, dtype=np.int8)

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
        lvl = last_sh if side == 1 else last_sl
        sig_dir[i] = side
        sig_bos[i] = lvl
        sig_wick[i] = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br
        a14 = atr14[i] if (not np.isnan(atr14[i]) and atr14[i] > 0) else atr10[i]
        sig_margin[i] = ((cl[i] - lvl) if side == 1 else (lvl - cl[i])) / a14
        sig_2col[i] = 1 if ((side == 1 and cl[i] > op[i] and cl[i - 1] > op[i - 1]) or (side == -1 and cl[i] < op[i] and cl[i - 1] < op[i - 1])) else 0

    out: dict[str, list[tuple]] = {}
    for mid, _, cfg in METHODS:
        mode = cfg.get("mode", "mkt")
        exp_bars = int(cfg.get("exp", 0))
        min_margin = float(cfg.get("min_margin_atr", 0.0))
        max_wick = float(cfg.get("max_wick", 1.0))
        h1_align = bool(cfg.get("h1_align", False))
        min_vol = float(cfg.get("min_vol", 1.20))
        two_color = bool(cfg.get("two_color", False))
        no_wknd = bool(cfg.get("no_wknd", False))

        tr_list = []
        # pend_kind: 0=none, 1=mkt, 2=stop, 3=limit, 4=wait_hold2
        pend_kind = 0
        pend_dir = 0
        pend_bar = -1
        pend_px = 0.0
        pend_sl = 0.0
        pend_rk = 0.0
        pend_bos = 0.0

        pos_side = 0
        pos_entry = 0.0
        pos_entry_ts = 0
        pos_sl = 0.0
        pos_rk = 0.0
        pos_trail_on = False
        pos_mfe_r = 0.0
        pos_maker_in = False

        for i in range(10, n):
            filled = False
            if pos_side == 0 and pend_kind in (1, 2, 3):
                if pend_kind == 1:
                    pos_entry = _slip(op[i], pend_dir, True)
                    pos_maker_in = False
                    filled = True
                elif pend_kind == 2:  # Stop entry
                    if pend_dir == 1 and hi[i] >= pend_px:
                        pos_entry = _slip(max(op[i], pend_px), 1, True)
                        pos_maker_in = False
                        filled = True
                    elif pend_dir == -1 and lo[i] <= pend_px:
                        pos_entry = _slip(min(op[i], pend_px), -1, True)
                        pos_maker_in = False
                        filled = True
                elif pend_kind == 3:  # Limit entry (Maker fee 0.02%, no slippage)
                    if pend_dir == 1 and lo[i] <= pend_px:
                        pos_entry = min(op[i], pend_px)
                        pos_maker_in = True
                        filled = True
                    elif pend_dir == -1 and hi[i] >= pend_px:
                        pos_entry = max(op[i], pend_px)
                        pos_maker_in = True
                        filled = True

                if filled:
                    pos_side = pend_dir
                    pos_entry_ts = int(ts[i])
                    pos_sl = pend_sl
                    pos_rk = pend_rk
                    pos_trail_on = False
                    pos_mfe_r = 0.0
                    pend_kind = 0
                    pend_dir = 0

            if pos_side != 0:
                fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_rk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav

                hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
                if hit_sl:
                    raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                    ex_p = _slip(raw_ex, pos_side, False)
                    fee_in = 0.0002 if pos_maker_in else COMMISSION
                    fee_tot = pos_entry * fee_in + ex_p * COMMISSION
                    r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - fee_tot) / pos_rk
                    tr_list.append((sym, grp, pos_side, pos_entry_ts, int(ts[i]), r_mult, pos_mfe_r))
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

            # Xử lý chờ hold2 hoặc hết hạn Stop/Limit
            if pos_side == 0 and pend_kind == 4:
                ok2 = (pend_dir == 1 and cl[i] > pend_bos and cl[i] > op[i] and st_dir[i] < 0) or (
                    pend_dir == -1 and cl[i] < pend_bos and cl[i] < op[i] and st_dir[i] > 0
                )
                if ok2:
                    sl_p = (st_val[i] - atr10[i] * 0.10) if pend_dir == 1 else (st_val[i] + atr10[i] * 0.10)
                    rk = (cl[i] - sl_p) if pend_dir == 1 else (sl_p - cl[i])
                    if rk > 1e-9 and (rk / cl[i] * 100.0) <= 2.20:
                        pend_kind = 1
                        pend_sl = sl_p
                        pend_rk = rk
                    else:
                        pend_kind = 0
                        pend_dir = 0
                else:
                    pend_kind = 0
                    pend_dir = 0
            elif pos_side == 0 and pend_kind in (2, 3):
                if (i - pend_bar >= exp_bars) or (pend_dir == 1 and st_dir[i] > 0) or (pend_dir == -1 and st_dir[i] < 0):
                    pend_kind = 0
                    pend_dir = 0

            # Tín hiệu mới
            if pos_side == 0 and pend_kind == 0 and sig_dir[i] != 0:
                side = int(sig_dir[i])
                if sig_margin[i] < min_margin or sig_wick[i] > max_wick or vol_r20[i] < min_vol:
                    continue
                if two_color and sig_2col[i] == 0:
                    continue
                if no_wknd and dows[i] >= 5:
                    continue
                if h1_align and not ((side == 1 and h1_dr_a[i] < 0) or (side == -1 and h1_dr_a[i] > 0)):
                    continue

                if mode == "hold2":
                    pend_kind = 4
                    pend_dir = side
                    pend_bos = float(sig_bos[i])
                    continue

                sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
                if mode == "stop":
                    ent_ref = hi[i] if side == 1 else lo[i]
                    kind_new = 2
                elif mode == "lim50":
                    ent_ref = 0.5 * (op[i] + cl[i])
                    kind_new = 3
                elif mode == "lim_bos":
                    ent_ref = float(sig_bos[i])
                    kind_new = 3
                else:
                    ent_ref = cl[i]
                    kind_new = 1

                rk = (ent_ref - sl_p) if side == 1 else (sl_p - ent_ref)
                if rk > 1e-9 and (rk / ent_ref * 100.0) <= 2.20:
                    pend_kind = kind_new
                    pend_dir = side
                    pend_bar = i
                    pend_px = ent_ref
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


def show_block(dfs: dict[str, pd.DataFrame], title: str, mask_fn) -> None:
    print(f"\n=== {title} ===", flush=True)
    base_fake = None
    for mid, name, _ in METHODS:
        df = dfs[mid]
        df = df.loc[mask_fn(df)]
        r = df["r_mult"].to_numpy(dtype=np.float64)
        mfe = df["mfe_r"].to_numpy(dtype=np.float64)
        n = len(r)
        sl_mask = r <= -0.25
        fake_cnt = int((sl_mask & (mfe < 0.30)).sum())
        if base_fake is None:
            base_fake = fake_cnt
        fake_chg = (fake_cnt - base_fake) / max(base_fake, 1) * 100.0
        sl_pct = float(sl_mask.mean() * 100.0)
        wr = float((r > 0.0).mean() * 100.0)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        tot_r = float(r.sum())
        pos_y = sum(1 for _, g in df.groupby("year") if g["r_mult"].sum() > 0)
        eq, cagr, dd = sim_wallet(df)
        print(
            f"  {name:52s} | {n:5d} tr | Fake:{fake_cnt:4d} ({fake_chg:+5.1f}%) | SL {sl_pct:4.1f}% | WR {wr:4.1f}% "
            f"| PF {pf:.3f} | {tot_r:+7.1f}R | {pos_y}/9Y | Vi ${eq:7,.0f} ({cagr:+5.1f}%/y, DD {dd:4.1f}%)",
            flush=True,
        )


def main() -> None:
    print("=== BAO CAO 8 NAM: 10 PHUONG AN KHAC PHUC PHA GIA TUC THI (MFE < 0.3R) TREN PA 0 ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    agg: dict[str, list[tuple]] = {m[0]: [] for m in METHODS}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_af, t) for t in tasks]):
            res = fut.result()
            for mid, rows in res.items():
                agg[mid].extend(rows)

    dfs = {}
    for mid, _, _ in METHODS:
        df = pd.DataFrame(agg[mid], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult", "mfe_r"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[mid] = df

    show_block(dfs, "A. TOP 1-20 COIN (2018-2026)", lambda d: d["grp"] == "TOP1_20")
    show_block(dfs, "B. TOP 21-40 COIN (100% OUT-OF-SAMPLE!)", lambda d: d["grp"] == "TOP21_40")
    show_block(dfs, "C. TOAN BO 40 COIN (2018-2026)", lambda d: pd.Series(True, index=d.index))


if __name__ == "__main__":
    main()

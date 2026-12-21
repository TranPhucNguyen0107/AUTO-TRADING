"""
Mổ xẻ chuyên sâu toàn bộ lệnh SL của Bản mới 0B (Trail ST 1H(2.5) @ 2.0R + Sàn +0.3R)
trên trọn bộ 8 năm (2018–2026 · Top 1–20 và 40 Coin) để tìm ra chính xác:
  1. Hành vi trước khi SL (MFE)
  2. Những bối cảnh thị trường & đặc trưng lúc vào lệnh có tỷ lệ SL cao nhất / PF tệ nhất
  3. Độ lệch giữa Top 20 và 40 Coin (kiểm tra tính bền vững)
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
from src.indicators import compute_adx, compute_atr, compute_pivots, compute_rsi, compute_supertrend, tv_ema
from src.v2_engine import resample_ohlcv


def compute_choppiness(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, length: int = 14) -> np.ndarray:
    prev_c = np.roll(cl, 1)
    prev_c[0] = cl[0]
    tr = np.maximum(hi - lo, np.maximum(np.abs(hi - prev_c), np.abs(lo - prev_c)))
    s_tr = pd.Series(tr).rolling(length, min_periods=length).sum().to_numpy(dtype=np.float64)
    hh = pd.Series(hi).rolling(length, min_periods=length).max().to_numpy(dtype=np.float64)
    ll = pd.Series(lo).rolling(length, min_periods=length).min().to_numpy(dtype=np.float64)
    rng = np.maximum(hh - ll, 1e-12)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(s_tr > 0, 100.0 * np.log10(s_tr / rng) / np.log10(length), 50.0)

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_forensics(args: tuple[str, str, str]) -> list[dict]:
    sym, p_str, grp = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return []

    # 4H EMA200 & 4H CHOP(14) (shift 1)
    df_4h = resample_ohlcv(df, 240)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    chop4 = compute_choppiness(h4, l4, c4, 14)
    s4 = pd.DataFrame({
        "timestamp": df_4h["timestamp"].to_numpy(dtype=np.int64),
        "h4_c": pd.Series(c4).shift(1).to_numpy(dtype=np.float64),
        "h4_e": pd.Series(tv_ema(c4, 200)).shift(1).to_numpy(dtype=np.float64),
        "h4_chop": pd.Series(chop4).shift(1).to_numpy(dtype=np.float64),
    }).sort_values("timestamp")
    m4 = pd.merge_asof(df[["timestamp"]], s4, on="timestamp", direction="backward")
    h4_c = m4["h4_c"].to_numpy(dtype=np.float64)
    h4_e = m4["h4_e"].to_numpy(dtype=np.float64)
    h4_chop = m4["h4_chop"].to_numpy(dtype=np.float64)

    # 1H Supertrend(10, 2.5) (shift 1)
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
    adx14 = compute_adx(hi, lo, cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    dt_idx = pd.to_datetime(ts, unit="ms", utc=True)
    hours = dt_idx.hour.to_numpy(dtype=np.int8)
    dows = dt_idx.dayofweek.to_numpy(dtype=np.int8)  # 5=Sat, 6=Sun

    n = len(df)
    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True
    trades_in_trend = 0
    last_sl_bar = -9999

    pend_dir = 0
    pend_sl = 0.0
    pend_rk = 0.0
    pend_meta: dict = {}

    pos_side = 0
    pos_entry = 0.0
    pos_entry_ts = 0
    pos_sl = 0.0
    pos_rk = 0.0
    pos_trail_on = False
    pos_mfe_r = 0.0
    pos_meta: dict = {}

    records: list[dict] = []

    for i in range(10, n):
        if st_dir[i] != st_dir[i - 1]:
            trades_in_trend = 0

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

        # 1. Khớp lệnh chờ
        filled = False
        if pos_side == 0 and pend_dir != 0:
            pos_entry = _slip(op[i], pend_dir, True)
            pos_side = pend_dir
            pos_entry_ts = int(ts[i])
            pos_sl = pend_sl
            pos_rk = pend_rk
            pos_trail_on = False
            pos_mfe_r = 0.0
            pos_meta = pend_meta
            trades_in_trend += 1
            pend_dir = 0
            filled = True

        # 2. Quản lý lệnh đang mở
        if pos_side != 0:
            fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_rk
            if fav > pos_mfe_r:
                pos_mfe_r = fav

            hit_sl = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
            if hit_sl:
                raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                ex_p = _slip(raw_ex, pos_side, False)
                r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_rk
                if r_mult <= -0.25:
                    last_sl_bar = i
                rec = dict(pos_meta)
                rec["r_mult"] = float(r_mult)
                rec["mfe_r"] = float(pos_mfe_r)
                rec["is_sl"] = bool(r_mult <= -0.25)
                records.append(rec)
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

        # 3. Tín hiệu mới
        if pos_side == 0 and pend_dir == 0 and (bull_bos or bear_bos):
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
                opp_w = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br
                dist_e200 = abs(cl[i] - ema200[i]) / max(atr14[i], 1e-12) if not np.isnan(atr14[i]) else 0.0
                dist_4h = abs(h4_c[i] - h4_e[i]) / max(h4_e[i], 1e-12) * 100.0
                rsi_dir = rsi14[i] if side == 1 else (100.0 - rsi14[i])  # >70 = quá nóng cùng chiều
                h1_aligned = (side == 1 and h1_dr_a[i] < 0) or (side == -1 and h1_dr_a[i] > 0)
                ema_slope_ok = (cl[i] > ema200[i] and ema200[i] > ema200[i - 10]) if side == 1 else (cl[i] < ema200[i] and ema200[i] < ema200[i - 10])
                pend_dir = side
                pend_sl = sl_p
                pend_rk = rk
                pend_meta = {
                    "symbol": sym,
                    "grp": grp,
                    "side": side,
                    "sl_pct": sl_pct,
                    "opp_wick": opp_w,
                    "bar_atr": br / max(atr14[i], 1e-12) if not np.isnan(atr14[i]) else 1.0,
                    "vol_r": vol_r20[i],
                    "m15_vol": m15_vol[i],
                    "dist_e200": dist_e200,
                    "dist_4h": dist_4h,
                    "rsi_dir": rsi_dir,
                    "adx": adx14[i],
                    "h4_chop": h4_chop[i],
                    "h1_aligned": h1_aligned,
                    "ema_slope_ok": ema_slope_ok,
                    "bos_num": trades_in_trend + 1,
                    "bars_since_sl": i - last_sl_bar,
                    "hour": int(hours[i]),
                    "weekend": bool(dows[i] >= 5),
                }

    return records


def show_group(df: pd.DataFrame, col: str, bins, labels, title: str) -> None:
    print(f"\n--- {title} ---", flush=True)
    g = pd.cut(df[col], bins=bins, labels=labels, include_lowest=True) if bins is not None else df[col]
    for k, sub in df.groupby(g, observed=False):
        if len(sub) == 0:
            continue
        r = sub["r_mult"].to_numpy()
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        print(
            f"  {str(k):24s} | {len(sub):5d} tr | SL:{int(sub['is_sl'].sum()):4d} ({sub['is_sl'].mean()*100:5.1f}%) "
            f"| WR {(r>0).mean()*100:5.1f}% | PF {pf:.3f} | {r.sum():+8.1f}R",
            flush=True,
        )


def main() -> None:
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    all_rec: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_forensics, t) for t in tasks]):
            all_rec.extend(fut.result())

    df_all = pd.DataFrame(all_rec)
    df = df_all[df_all["grp"] == "TOP1_20"].copy()
    print(f"=== MO XE BAN MOI 0B (TOP 1-20: {len(df)} lenh | SL: {df['is_sl'].sum()} = {df['is_sl'].mean()*100:.2f}% | Tong R: {df['r_mult'].sum():+.1f}R) ===", flush=True)

    sl_df = df[df["is_sl"]]
    print("\n--- 1. PHAN BO MFE CUA 8,480 LENH SL (TOP 1-20) ---", flush=True)
    for lbl, m in [
        ("Pha gia tuc thi (MFE < 0.3R)", sl_df["mfe_r"] < 0.3),
        ("Giat nhieu som (0.3 - 0.8R)", (sl_df["mfe_r"] >= 0.3) & (sl_df["mfe_r"] < 0.8)),
        ("Tung lai kha (0.8 - 1.5R)", (sl_df["mfe_r"] >= 0.8) & (sl_df["mfe_r"] < 1.5)),
        ("Suyt cham 2.0R (1.5 - 2.0R)", sl_df["mfe_r"] >= 1.5),
    ]:
        print(f"  {lbl:32s} | {int(m.sum()):5d} SL ({m.mean()*100:5.1f}%)", flush=True)

    show_group(df, "side", None, None, "2. CHIEU LENH (1=LONG, -1=SHORT)")
    show_group(df, "sl_pct", [0, 0.5, 0.9, 1.4, 1.8, 2.25], ["<0.5%", "0.5-0.9%", "0.9-1.4%", "1.4-1.8%", "1.8-2.2%"], "3. KHOANG CACH SL %")
    show_group(df, "dist_e200", [0, 2, 5, 8, 12, 999], ["0-2 ATR", "2-5 ATR", "5-8 ATR", "8-12 ATR", ">12 ATR (Qua xa)"], "4. KHOANG CACH DEN EMA 200 M15")
    show_group(df, "dist_4h", [0, 2, 5, 10, 20, 999], ["0-2%", "2-5%", "5-10%", "10-20%", ">20% (Qua xa 4H)"], "5. KHOANG CACH DEN EMA 200 4H")
    show_group(df, "rsi_dir", [0, 55, 65, 72, 78, 100], ["<55", "55-65", "65-72", "72-78 (Nong)", ">78 (Cuc nong)"], "6. RSI(14) CUNG CHIEU LUC PHA BOS")
    show_group(df, "adx", [0, 18, 25, 35, 45, 100], ["<18 (Yeu)", "18-25", "25-35", "35-45", ">45 (Kiet suc)"], "7. ADX(14) M15")
    show_group(df, "h4_chop", [0, 40, 50, 58, 65, 100], ["<40 (Trend manh)", "40-50", "50-58", "58-65 (Sideway)", ">65 (Sieu Chop)"], "8. CHOPPINESS INDEX 4H")
    show_group(df, "h1_aligned", None, None, "9. DONG PHA SUPERTREND 1H LUC VAO LENH")
    show_group(df, "ema_slope_ok", None, None, "10. DO DOC EMA 200 M15 CUNG CHIEU")
    show_group(df, "bos_num", [0, 1, 2, 3, 99], ["BOS #1", "BOS #2", "BOS #3", "BOS #4+"], "11. THU TU BOS TRONG PHA SUPERTREND")
    show_group(df, "bars_since_sl", [0, 8, 20, 50, 999999], ["<=8 nen sau SL", "9-20 nen", "21-50 nen", ">50 nen"], "12. KHOANG CACH TU LAN SL TRUOC (COOLDOWN)")
    show_group(df, "opp_wick", [0, 0.15, 0.30, 0.45, 1.0], ["<15%", "15-30%", "30-45%", ">45%"], "13. RAU NGUOC CHIEU NEN BOS")
    show_group(df, "bar_atr", [0, 1.2, 2.0, 3.0, 99], ["<1.2 ATR", "1.2-2.0 ATR", "2.0-3.0 ATR", ">3.0 ATR (Climax)"], "14. CHIEU DAI NEN BOS / ATR14")
    show_group(df, "weekend", None, None, "15. CUOI TUAN (True=T7/CN, False=T2-T6)")
    show_group(df, "hour", [-1, 5, 11, 17, 23], ["00-05 UTC (A)", "06-11 UTC (Au)", "12-17 UTC (My)", "18-23 UTC (Khuya)"], "16. KHUNG GIO GIAO DICH UTC")


if __name__ == "__main__":
    main()

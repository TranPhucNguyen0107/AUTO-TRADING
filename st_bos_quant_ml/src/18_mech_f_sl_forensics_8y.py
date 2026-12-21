"""
Thống kê Pháp y 100% các lệnh SL của code hiện tại (Cơ chế F — BE/Trail @ 2.0R, SL <= 2.2%)
trên toàn bộ 8 năm (2018–2026, 20 coin Bitget M15).
Tìm chính xác:
  1. Phân rã 100% hành vi giá dẫn tới SL (Fakeout <0.3R | Nhiễu 0.3-0.8R | Lãi 0.8-1.5R quay đầu | Suýt BE 1.5-2.0R)
  2. Xếp hạng các bối cảnh lúc vào lệnh có Tỷ lệ SL (%) CAO NHẤT & Gây mất nhiều R nhất.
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
from src.v2_engine import compute_choppiness_index, resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0
BE_RR = 2.0


def build_btc_ctx(df_btc_15m: pd.DataFrame) -> pd.DataFrame:
    df_1h = resample_ohlcv(df_btc_15m, 60)
    c1 = df_1h["close"].to_numpy(dtype=np.float64)
    df_1h["b1_bull"] = np.where(c1 > tv_ema(c1, 200), 1, -1)
    s1 = df_1h[["timestamp", "b1_bull"]].copy()
    s1["b1_bull"] = s1["b1_bull"].shift(1)

    df_4h = resample_ohlcv(df_btc_15m, 240)
    h4, l4, c4 = df_4h["high"].to_numpy(np.float64), df_4h["low"].to_numpy(np.float64), df_4h["close"].to_numpy(np.float64)
    df_4h["b4_chop"] = compute_choppiness_index(h4, l4, c4, 14)
    s4 = df_4h[["timestamp", "b4_chop"]].copy()
    s4["b4_chop"] = s4["b4_chop"].shift(1)

    base = df_btc_15m[["timestamp"]].sort_values("timestamp")
    base = pd.merge_asof(base, s1.sort_values("timestamp"), on="timestamp", direction="backward")
    base = pd.merge_asof(base, s4.sort_values("timestamp"), on="timestamp", direction="backward")
    return base


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_forensics(args: tuple[str, str, pd.DataFrame]) -> pd.DataFrame:
    sym, p_str, btc_ctx = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return pd.DataFrame()

    mb = pd.merge_asof(df[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
    b1_bull = mb["b1_bull"].fillna(0).to_numpy(dtype=np.int8)
    b4_chop = mb["b4_chop"].fillna(50.0).to_numpy(dtype=np.float64)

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
    rsi = compute_rsi(cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_r20 = (vol_s / vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)
    hours_utc = ((ts // 3600000) % 24).astype(np.int32)

    n = len(df)
    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True
    trades_in_trend = 0

    pend_dir = 0
    pend_sl = 0.0
    pend_risk = 0.0
    pend_meta: dict = {}

    pos_side = 0
    pos_entry = 0.0
    pos_entry_bar = -1
    pos_entry_ts = 0
    pos_sl = 0.0
    pos_risk = 0.0
    pos_be_done = False
    pos_mfe_r = 0.0
    pos_meta: dict = {}

    rows = []

    for i in range(10, n):
        filled = False
        if pos_side == 0 and pend_dir != 0:
            pos_side = pend_dir
            pos_entry = _slip(op[i], pend_dir, True)
            pos_entry_bar = i
            pos_entry_ts = int(ts[i])
            pos_sl = pend_sl
            pos_risk = pend_risk
            pos_be_done = False
            pos_mfe_r = 0.0
            pos_meta = pend_meta
            trades_in_trend += 1
            pend_dir = 0
            filled = True

        if pos_side != 0:
            fav = ((hi[i] - pos_entry) if pos_side == 1 else (pos_entry - lo[i])) / pos_risk
            if fav > pos_mfe_r:
                pos_mfe_r = fav

            hit = (lo[i] <= pos_sl) if pos_side == 1 else (hi[i] >= pos_sl)
            if hit:
                raw_ex = (min(op[i], pos_sl) if pos_side == 1 else max(op[i], pos_sl)) if not filled else pos_sl
                ex_p = _slip(raw_ex, pos_side, False)
                r_mult = (((ex_p - pos_entry) if pos_side == 1 else (pos_entry - ex_p)) - (pos_entry + ex_p) * COMMISSION) / pos_risk
                outcome = "WIN" if r_mult > 0.0 else ("BE" if r_mult > -0.25 else "SL")

                stop_hunt = False
                if outcome == "SL":
                    end_k = min(n, i + 25)
                    tgt = (pos_entry + pos_risk * 2.0) if pos_side == 1 else (pos_entry - pos_risk * 2.0)
                    stop_hunt = bool(np.any(hi[i + 1 : end_k] >= tgt)) if pos_side == 1 else bool(np.any(lo[i + 1 : end_k] <= tgt))

                rows.append({
                    "symbol": sym,
                    "side": "LONG" if pos_side == 1 else "SHORT",
                    "entry_time": pos_entry_ts,
                    "bars_held": int(i - pos_entry_bar),
                    "r_mult": r_mult,
                    "outcome": outcome,
                    "mfe_r": pos_mfe_r,
                    "stop_hunt_24b": stop_hunt,
                    **pos_meta,
                })
                pos_side = 0

        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        if (st_bull and st_dir[i - 1] > 0) or (st_bear and st_dir[i - 1] < 0):
            trades_in_trend = 0

        if pos_side == 1:
            if not pos_be_done and hi[i] >= pos_entry + pos_risk * BE_RR:
                pos_sl = max(pos_sl, pos_entry)
                pos_be_done = True
            if pos_be_done and st_bull and not np.isnan(st_val[i]):
                pos_sl = max(pos_sl, st_val[i] - atr10[i] * 0.10)
        elif pos_side == -1:
            if not pos_be_done and lo[i] <= pos_entry - pos_risk * BE_RR:
                pos_sl = min(pos_sl, pos_entry)
                pos_be_done = True
            if pos_be_done and st_bear and not np.isnan(st_val[i]):
                pos_sl = min(pos_sl, st_val[i] + atr10[i] * 0.10)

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

        if pos_side == 0 and pend_dir == 0 and (bull_bos or bear_bos):
            if np.isnan(atr10[i]) or atr10[i] <= 0 or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(m15_vol[i]):
                continue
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
                opp_w = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br
                pend_dir = side
                pend_sl = sl_p
                pend_risk = sl_dist
                pend_meta = {
                    "sl_pct": sl_pct,
                    "bos_num": trades_in_trend + 1,
                    "vol_r": float(vol_r20[i]),
                    "opp_w": opp_w,
                    "adx": float(adx[i]) if not np.isnan(adx[i]) else 0.0,
                    "rsi": float(rsi[i]) if not np.isnan(rsi[i]) else 50.0,
                    "dist_ema_atr": abs(cl[i] - ema200[i]) / atr10[i],
                    "ema_slope_ok": (ema200[i] > ema200[i - 10]) if side == 1 else (ema200[i] < ema200[i - 10]),
                    "btc_aligned": (b1_bull[i] == side),
                    "btc_chop_4h": float(b4_chop[i]),
                    "hour_utc": int(hours_utc[i]),
                }

    return pd.DataFrame(rows)


def main() -> None:
    print("=== PHAP Y 100% LENH SL CUA CO CHE F (BE 2.0R) TREN 8 NAM (2018-2026) ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_ctx(df_btc)

    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), btc_ctx) for sym in u20]
    parts = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_forensics, t) for t in tasks]):
            r = fut.result()
            if not r.empty:
                parts.append(r)

    df = pd.concat(parts, ignore_index=True)
    sl_df = df[df["outcome"] == "SL"]
    n_all, n_sl = len(df), len(sl_df)
    print(f"TONG LENH 8 NAM: {n_all:,} | WIN: {(df['outcome']=='WIN').sum():,} ({(df['outcome']=='WIN').mean()*100:.2f}%) | BE: {(df['outcome']=='BE').sum():,} ({(df['outcome']=='BE').mean()*100:.2f}%) | SL THAT: {n_sl:,} ({n_sl/n_all*100:.2f}%)", flush=True)

    # 1. Phân rã 100% hành vi giá dẫn đến SL
    print("\n--- 1. PHAN RA 100% HANH VI GIA CUA TAT CA LENH SL ---", flush=True)
    behaviors = [
        ("A. Phá giả / Vào sai ngay lập tức (MFE < 0.3R)", sl_df["mfe_r"] < 0.30),
        ("B. Giật nhiễu quay đầu sớm (MFE 0.3R – 0.8R)", (sl_df["mfe_r"] >= 0.30) & (sl_df["mfe_r"] < 0.80)),
        ("C. Từng lãi khá rồi quay đầu SL (MFE 0.8R – 1.5R)", (sl_df["mfe_r"] >= 0.80) & (sl_df["mfe_r"] < 1.50)),
        ("D. Suýt chạm BE 2.0R rồi quay đầu SL (MFE 1.5R – 2.0R)", sl_df["mfe_r"] >= 1.50),
    ]
    for lbl, mask in behaviors:
        cnt = int(mask.sum())
        print(f"  {lbl:56s}: {cnt:5d} lenh ({cnt/n_sl*100:5.1f}% tong SL)", flush=True)
    sh = int(sl_df["stop_hunt_24b"].sum())
    fast3 = int((sl_df["bars_held"] <= 3).sum())
    fast10 = int((sl_df["bars_held"] <= 10).sum())
    print(f"  * Stop-Hunt (SL xong chay dung +2R trong 24 nen)         : {sh:5d} lenh ({sh/n_sl*100:5.1f}% tong SL)", flush=True)
    print(f"  * SL cuc nhanh trong <= 3 nen (45 phut)                 : {fast3:5d} lenh ({fast3/n_sl*100:5.1f}% tong SL)", flush=True)
    print(f"  * SL nhanh trong <= 10 nen (2.5 gio)                    : {fast10:5d} lenh ({fast10/n_sl*100:5.1f}% tong SL)", flush=True)

    # 2. Xếp hạng các bối cảnh lúc vào lệnh theo TỶ LỆ SL (%) CAO NHẤT
    print("\n--- 2. XEP HANG CAC BOI CANH CO TY LE SL (%) CAO NHAT ---", flush=True)
    conds = [
        ("SL rất rộng sát trần (1.8% – 2.2%)", df["sl_pct"] >= 1.8),
        ("SL vừa rộng (1.5% – 1.8%)", (df["sl_pct"] >= 1.5) & (df["sl_pct"] < 1.8)),
        ("SL trung bình (1.0% – 1.5%)", (df["sl_pct"] >= 1.0) & (df["sl_pct"] < 1.5)),
        ("SL gọn (< 1.0%)", df["sl_pct"] < 1.0),
        ("Vào lệnh NGƯỢC chiều BTC 1H", ~df["btc_aligned"]),
        ("Vào lệnh THUẬN chiều BTC 1H", df["btc_aligned"]),
        ("BTC 4H đang đi ngang gắt (CHOP > 55)", df["btc_chop_4h"] > 55.0),
        ("BTC 4H đang có xu hướng (CHOP <= 45)", df["btc_chop_4h"] <= 45.0),
        ("Vào sát đường EMA200 M15 (< 2 ATR — vùng giật)", df["dist_ema_atr"] < 2.0),
        ("Vào cách xa EMA200 M15 (> 8 ATR — cuối sóng)", df["dist_ema_atr"] > 8.0),
        ("EMA200 M15 đang đi ngang / ngược dốc", ~df["ema_slope_ok"]),
        ("RSI quá nóng (Long > 70 / Short < 30)", ((df["side"] == "LONG") & (df["rsi"] > 70)) | ((df["side"] == "SHORT") & (df["rsi"] < 30))),
        ("Volume Climax đột biến (> 3.0x MA20)", df["vol_r"] > 3.0),
        ("Nến phá BOS có râu ngược dài (> 30%)", df["opp_w"] > 0.30),
        ("BOS tiếp diễn lần #2+ trong cùng pha ST", df["bos_num"] >= 2),
        ("Thị trường M15 yếu (ADX < 20)", df["adx"] < 20.0),
        ("Chiều LONG", df["side"] == "LONG"),
        ("Chiều SHORT", df["side"] == "SHORT"),
        ("Phiên Á (00:00–07:59 UTC)", df["hour_utc"] < 8),
        ("Phiên Âu (08:00–13:59 UTC)", (df["hour_utc"] >= 8) & (df["hour_utc"] < 14)),
        ("Phiên Mỹ (14:00–23:59 UTC)", df["hour_utc"] >= 14),
    ]

    ranked = []
    for lbl, mask in conds:
        sub = df[mask]
        if sub.empty:
            continue
        sl_cnt = int((sub["outcome"] == "SL").sum())
        sl_rate = sl_cnt / len(sub) * 100.0
        wr = (sub["outcome"] == "WIN").mean() * 100.0
        r = sub["r_mult"].to_numpy(dtype=np.float64)
        gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        ranked.append((sl_rate, lbl, len(sub), sl_cnt, wr, pf, float(r.sum())))

    ranked.sort(key=lambda x: x[0], reverse=True)
    for sl_rate, lbl, tot, sl_cnt, wr, pf, tot_r in ranked:
        print(f"  SL {sl_rate:5.1f}% | {lbl:48s} | {sl_cnt:4d}/{tot:5d} lenh | WR {wr:4.1f}% | PF {pf:.3f} | {tot_r:+7.1f}R", flush=True)


if __name__ == "__main__":
    main()

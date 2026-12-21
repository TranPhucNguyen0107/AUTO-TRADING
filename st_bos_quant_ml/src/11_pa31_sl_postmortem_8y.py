"""
Phân tích chuyên sâu 8 năm (2018-2026) cho chiến thuật PA3.1 Bất Đối Xứng Chặt:
1. Backtest 1:1 kèm bộ cảm biến pháp y (Forensic Telemetry) cho mọi lệnh SL:
   - SL nhanh (1-3 nến = Fakeout/đu đỉnh) vs SL chậm
   - Phân rã MFE trước khi SL (Sai ngay <0.3R | Nhiễu 0.3-0.8R | Suýt BE 0.8-1.2R)
   - Stop-Hunt Check: Bị quét SL xong giá có quay lại chạm TP gốc trong 24 nến sau không?
   - Phân rã theo Chiều (LONG vs SHORT), BOS #1 vs #2+, Độ rộng SL%, Nến phá quá dài (ATR),
     Khoảng cách EMA200, RSI quá nóng, Nhánh lọc SHORT (Vol+CHOP vs Chỉ Vol vs Chỉ CHOP), Phiên giờ UTC.
2. Kiểm thử trực tiếp 8 phương án cải tiến trên cả 2 giai đoạn 2018-2023 & 2024-2026 (Tổng 8 năm).
3. Xuất báo cáo HTML: reports/pa31_8y_sl_postmortem.html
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
from src.indicators import (
    compute_adx,
    compute_atr,
    compute_pivots,
    compute_rsi,
    compute_supertrend,
    tv_ema,
)
from src.v2_engine import compute_choppiness_index, resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0


def build_btc_ctx(df_btc_15m: pd.DataFrame, tf_min: int = 15) -> pd.DataFrame:
    df_1h = resample_ohlcv(df_btc_15m, 60)
    c1 = df_1h["close"].to_numpy(dtype=np.float64)
    df_1h["btc1h_c"] = c1
    df_1h["btc1h_ema"] = tv_ema(c1, 200)
    s1 = df_1h[["timestamp", "btc1h_c", "btc1h_ema"]].copy()
    s1["btc1h_c"] = s1["btc1h_c"].shift(1)
    s1["btc1h_ema"] = s1["btc1h_ema"].shift(1)

    df_4h = resample_ohlcv(df_btc_15m, 240)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    a14 = compute_atr(h4, l4, c4, 14)
    a50 = compute_atr(h4, l4, c4, 50)
    chop = compute_choppiness_index(h4, l4, c4, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        vr = np.where(a50 > 0, a14 / a50, np.nan)
    df_4h["btc4h_vol"] = vr
    df_4h["btc4h_chop"] = chop
    s4 = df_4h[["timestamp", "btc4h_vol", "btc4h_chop"]].copy()
    s4["btc4h_vol"] = s4["btc4h_vol"].shift(1)
    s4["btc4h_chop"] = s4["btc4h_chop"].shift(1)

    base = resample_ohlcv(df_btc_15m, tf_min)[["timestamp"]].sort_values("timestamp")
    base = pd.merge_asof(base, s1.sort_values("timestamp"), on="timestamp", direction="backward")
    base = pd.merge_asof(base, s4.sort_values("timestamp"), on="timestamp", direction="backward")
    return base


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_forensic_coin(args: tuple[str, str, pd.DataFrame, dict]) -> pd.DataFrame:
    sym, p_str, btc_ctx, cfg = args
    tf_min = int(cfg.get("tf_min", 15))
    df_raw = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    df = resample_ohlcv(df_raw, tf_min) if tf_min != 15 else df_raw
    if len(df) < 500:
        return pd.DataFrame()

    m = pd.merge_asof(df[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
    b1_c = m["btc1h_c"].to_numpy(dtype=np.float64)
    b1_e = m["btc1h_ema"].to_numpy(dtype=np.float64)
    b4_v = m["btc4h_vol"].to_numpy(dtype=np.float64)
    b4_c = m["btc4h_chop"].to_numpy(dtype=np.float64)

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

    st_val, st_dir, atr10 = compute_supertrend(hi, lo, cl, 10, 3.0)
    atr14 = compute_atr(hi, lo, cl, 14)
    atr50 = compute_atr(hi, lo, cl, 50)
    ema200 = tv_ema(cl, 200)
    adx = compute_adx(hi, lo, cl, 14)
    rsi = compute_rsi(cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)
    hours_utc = ((ts // 3600000) % 24).astype(np.int32)

    # Configurable improvement switches
    entry_mode = cfg.get("entry_mode", "market")          # "market" | "limit"
    sl_buf = float(cfg.get("sl_buf", 0.10))
    max_trades_trend = int(cfg.get("max_trades_trend", 0))
    use_be = bool(cfg.get("use_be", True))
    be_rr = float(cfg.get("be_rr", 1.2))
    rr_ratio = float(cfg.get("rr_ratio", 2.0))
    min_sl_pct = float(cfg.get("min_sl_pct", 0.60))
    max_sl_pct = float(cfg.get("max_sl_pct", 99.0))
    short_strict_and = bool(cfg.get("short_strict_and", False))
    use_rsi_cap = bool(cfg.get("use_rsi_cap", False))
    max_candle_atr = float(cfg.get("max_candle_atr", 99.0))
    max_dist_ema_atr = float(cfg.get("max_dist_ema_atr", 999.0))
    record_forensics = bool(cfg.get("record_forensics", False))

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True
    trades_in_trend = 0

    pend_dir = 0
    pend_bar = -1
    pend_entry = 0.0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_risk = 0.0
    pend_qty = 0.0
    pend_meta: dict = {}

    pos_side = 0
    pos_entry = 0.0
    pos_entry_bar = -1
    pos_entry_ts = 0
    pos_init_sl = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk = 0.0
    pos_qty = 0.0
    pos_be_done = False
    pos_mfe_r = 0.0
    pos_meta: dict = {}

    equity = 10000.0
    trades = []
    n = len(df)

    def _close(bar_idx: int, ex_p: float, reason: str, fee_out: float) -> None:
        nonlocal equity, pos_side
        fee_in = 0.0002 if entry_mode == "limit" else COMMISSION
        gross = (ex_p - pos_entry) * pos_qty if pos_side == 1 else (pos_entry - ex_p) * pos_qty
        fee = pos_entry * pos_qty * fee_in + ex_p * pos_qty * fee_out
        net = gross - fee
        risk_usd = pos_risk * pos_qty
        r_mult = net / risk_usd if risk_usd > 0 else 0.0
        equity += net

        # Kiểm tra Stop-Hunt: nếu bị SL thật, xem trong 24 nến kế tiếp giá có quay lại chạm TP gốc không?
        stop_hunt = False
        if record_forensics and reason == "SL":
            end_k = min(n, bar_idx + 25)
            if pos_side == 1:
                stop_hunt = bool(np.any(hi[bar_idx + 1 : end_k] >= pos_tp))
            else:
                stop_hunt = bool(np.any(lo[bar_idx + 1 : end_k] <= pos_tp))

        rec = {
            "symbol": sym,
            "side": "LONG" if pos_side == 1 else "SHORT",
            "entry_time": pos_entry_ts,
            "exit_time": int(ts[bar_idx]),
            "bars_held": int(bar_idx - pos_entry_bar),
            "r_mult": r_mult,
            "pnl": net,
            "outcome": reason,
            "mfe_r": pos_mfe_r,
            "stop_hunt_24b": stop_hunt,
        }
        if record_forensics:
            rec.update(pos_meta)
        trades.append(rec)
        pos_side = 0

    for i in range(1, n):
        # 1. Khớp lệnh chờ
        filled = False
        if pos_side == 0 and pend_dir != 0:
            if entry_mode == "market":
                fill_p = _slip(op[i], pend_dir, is_entry=True)
                filled = True
            else:
                if pend_dir == 1 and lo[i] <= pend_entry:
                    fill_p = min(op[i], pend_entry)
                    filled = True
                elif pend_dir == -1 and hi[i] >= pend_entry:
                    fill_p = max(op[i], pend_entry)
                    filled = True
            if filled:
                pos_side = pend_dir
                pos_entry = fill_p
                pos_entry_bar = i
                pos_entry_ts = int(ts[i])
                pos_init_sl = pend_sl
                pos_sl = pend_sl
                pos_tp = pend_tp
                pos_risk = pend_risk
                pos_qty = pend_qty
                pos_be_done = False
                pos_mfe_r = 0.0
                pos_meta = pend_meta
                trades_in_trend += 1
                pend_dir = 0

        # 2. MFE & Kiểm tra SL/TP trong nến i
        if pos_side != 0:
            if pos_risk > 0:
                fav = (hi[i] - pos_entry) / pos_risk if pos_side == 1 else (pos_entry - lo[i]) / pos_risk
                if fav > pos_mfe_r:
                    pos_mfe_r = fav
            if pos_side == 1:
                if lo[i] <= pos_sl:
                    ex_p = _slip(min(op[i], pos_sl) if not filled else pos_sl, 1, is_entry=False)
                    _close(i, ex_p, "BE" if pos_be_done else "SL", COMMISSION)
                elif hi[i] >= pos_tp:
                    ex_p = max(op[i], pos_tp) if not filled else pos_tp
                    _close(i, ex_p, "TP", 0.0002 if entry_mode == "limit" else COMMISSION)
            else:
                if hi[i] >= pos_sl:
                    ex_p = _slip(max(op[i], pos_sl) if not filled else pos_sl, -1, is_entry=False)
                    _close(i, ex_p, "BE" if pos_be_done else "SL", COMMISSION)
                elif lo[i] <= pos_tp:
                    ex_p = min(op[i], pos_tp) if not filled else pos_tp
                    _close(i, ex_p, "TP", 0.0002 if entry_mode == "limit" else COMMISSION)

        # 3. Cuối nến i: BE cho nến i+1
        if pos_side == 1 and use_be and not pos_be_done and pos_risk > 0:
            if hi[i] >= pos_entry + pos_risk * be_rr:
                pos_sl = max(pos_sl, pos_entry)
                pos_be_done = True
        elif pos_side == -1 and use_be and not pos_be_done and pos_risk > 0:
            if lo[i] <= pos_entry - pos_risk * be_rr:
                pos_sl = min(pos_sl, pos_entry)
                pos_be_done = True

        # 4. ST flip & Pivot/BOS
        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        if (st_bull and st_dir[i - 1] > 0) or (st_bear and st_dir[i - 1] < 0):
            trades_in_trend = 0

        if entry_mode == "limit" and pend_dir != 0 and pos_side == 0:
            if (i - pend_bar >= 8) or (pend_dir == 1 and (st_bear or hi[i] >= pend_tp)) or (pend_dir == -1 and (st_bull or lo[i] <= pend_tp)):
                pend_dir = 0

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

        # 5. Xét tín hiệu mới
        quota_ok = (max_trades_trend == 0) or (trades_in_trend < max_trades_trend)
        if pos_side == 0 and pend_dir == 0 and quota_ok:
            if np.isnan(atr10[i]) or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(b1_e[i]) or np.isnan(b4_v[i]) or np.isnan(b4_c[i]) or np.isnan(m15_vol[i]) or np.isnan(adx[i]):
                continue

            b4_vol_ok = b4_v[i] >= 1.00
            b4_l_ok = b4_vol_ok and (b4_c[i] <= 50.0)
            b4_s_ok = (b4_vol_ok and (b4_c[i] <= 45.0)) if short_strict_and else (b4_vol_ok or (b4_c[i] <= 45.0))

            br = max(hi[i] - lo[i], 1e-12)
            opp_w_l = (hi[i] - max(op[i], cl[i])) / br
            opp_w_s = (min(op[i], cl[i]) - lo[i]) / br
            c_atr = br / atr10[i] if atr10[i] > 0 else 0.0
            d_ema = abs(cl[i] - ema200[i]) / atr10[i] if atr10[i] > 0 else 0.0

            l_sig = (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i]) and (b1_c[i] > b1_e[i]) and (m15_vol[i] >= 0.85) and b4_l_ok and (adx[i] >= 20.0) and (opp_w_l <= 0.40) and st_bull and bull_bos
            s_sig = (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i]) and (b1_c[i] < b1_e[i]) and (m15_vol[i] >= 0.85) and b4_s_ok and (adx[i] >= 20.0) and (opp_w_s <= 0.40) and st_bear and bear_bos

            if l_sig or s_sig:
                side = 1 if l_sig else -1
                rsi_v = float(rsi[i]) if not np.isnan(rsi[i]) else 50.0
                if use_rsi_cap and ((side == 1 and rsi_v > 70.0) or (side == -1 and rsi_v < 30.0)):
                    continue
                if c_atr > max_candle_atr or d_ema > max_dist_ema_atr:
                    continue

                planned = cl[i] if entry_mode == "market" else (last_sh if side == 1 else last_sl)
                sl_p = (st_val[i] - atr10[i] * sl_buf) if side == 1 else (st_val[i] + atr10[i] * sl_buf)
                sl_dist = (planned - sl_p) if side == 1 else (sl_p - planned)
                sl_pct = (sl_dist / planned * 100.0) if planned > 0 else 0.0
                if sl_dist > 1e-9 and (min_sl_pct <= sl_pct <= max_sl_pct) and equity > 0:
                    tp_p = (planned + sl_dist * rr_ratio) if side == 1 else (planned - sl_dist * rr_ratio)
                    qty = min((equity * 0.01) / sl_dist, (equity * 10.0) / planned)
                    if qty > 0:
                        pend_dir = side
                        pend_bar = i
                        pend_entry = planned
                        pend_sl = sl_p
                        pend_tp = tp_p
                        pend_risk = sl_dist
                        pend_qty = qty
                        if record_forensics:
                            s_tag = "Vol+CHOP" if (b4_vol_ok and b4_c[i] <= 45.0) else ("Chi_Vol" if b4_vol_ok else "Chi_CHOP")
                            pend_meta = {
                                "bos_num": trades_in_trend + 1,
                                "sl_pct": round(sl_pct, 3),
                                "candle_atr": round(c_atr, 2),
                                "dist_ema_atr": round(d_ema, 2),
                                "rsi_14": round(rsi_v, 1),
                                "adx_14": round(float(adx[i]), 1),
                                "opp_wick": round(opp_w_l if side == 1 else opp_w_s, 3),
                                "btc4h_vol": round(float(b4_v[i]), 2),
                                "btc4h_chop": round(float(b4_c[i]), 1),
                                "short_tag": s_tag if side == -1 else "LONG_AND",
                                "hour_utc": int(hours_utc[i]),
                            }

    return pd.DataFrame(trades)


def metrics(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"n": 0, "tp_pct": 0.0, "be_pct": 0.0, "sl_pct": 0.0, "pf": 0.0, "tot_r": 0.0}
    n = len(df)
    tp = (df["outcome"] == "TP").mean() * 100
    be = (df["outcome"] == "BE").mean() * 100
    sl = (df["outcome"] == "SL").mean() * 100
    pnl = df["pnl"].to_numpy(dtype=np.float64)
    gw = float(pnl[pnl > 0].sum())
    gl = float(np.abs(pnl[pnl <= 0].sum()))
    pf = gw / gl if gl > 0 else 99.0
    return {"n": n, "tp_pct": round(tp, 2), "be_pct": round(be, 2), "sl_pct": round(sl, 2), "pf": round(pf, 3), "tot_r": round(float(df["r_mult"].sum()), 1)}


def run_batch(coins: list[tuple[str, str]], btc_ctx: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    tasks = [(sym, p, btc_ctx, cfg) for sym, p in coins]
    parts = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_forensic_coin, t) for t in tasks]):
            r = fut.result()
            if not r.empty:
                parts.append(r)
    df = pd.concat(parts, ignore_index=True)
    df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
    return df


def main() -> None:
    print("=== PHAN TICH PHAP Y LY DO SL 8 NAM (2018-2026) & PHUONG AN CAI TIEN PA3.1 ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20_old = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    coins = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20_old]

    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_15m = build_btc_ctx(df_btc, 15)
    btc_30m = build_btc_ctx(df_btc, 30)

    # 1. Chạy bản PA3.1 Gốc với Forensic Telemetry đầy đủ
    df_base = run_batch(coins, btc_15m, {"record_forensics": True})
    sl_df = df_base[df_base["outcome"] == "SL"]
    n_sl = len(sl_df)

    # Phân rã nguyên nhân SL
    sl_fast = sl_df[sl_df["bars_held"] <= 3]
    sl_wrong_now = sl_df[sl_df["mfe_r"] < 0.30]
    sl_near_be = sl_df[(sl_df["mfe_r"] >= 0.80) & (sl_df["mfe_r"] < 1.20)]
    sl_stop_hunt = sl_df[sl_df["stop_hunt_24b"]]

    slices = [
        ("Chiều LONG", df_base[df_base["side"] == "LONG"]),
        ("Chiều SHORT (Tổng)", df_base[df_base["side"] == "SHORT"]),
        ("  ↳ SHORT: Vol>=1 VÀ CHOP<=45", df_base[df_base["short_tag"] == "Vol+CHOP"]),
        ("  ↳ SHORT: Chỉ Vol>=1 (CHOP>45)", df_base[df_base["short_tag"] == "Chi_Vol"]),
        ("  ↳ SHORT: Chỉ CHOP<=45 (Vol<1)", df_base[df_base["short_tag"] == "Chi_CHOP"]),
        ("BOS #1 (Nhịp đầu pha ST)", df_base[df_base["bos_num"] == 1]),
        ("BOS #2+ (Nhịp tiếp diễn)", df_base[df_base["bos_num"] >= 2]),
        ("SL Hẹp (0.6% – 1.2%)", df_base[df_base["sl_pct"] <= 1.2]),
        ("SL Vừa (1.2% – 2.5%)", df_base[(df_base["sl_pct"] > 1.2) & (df_base["sl_pct"] <= 2.5)]),
        ("SL Quá rộng (> 2.5% — Đu đỉnh/đáy)", df_base[df_base["sl_pct"] > 2.5]),
        ("Nến phá BOS quá dài (> 2.0 ATR)", df_base[df_base["candle_atr"] > 2.0]),
        ("Giá cách quá xa EMA200 (> 8 ATR)", df_base[df_base["dist_ema_atr"] > 8.0]),
        ("RSI quá nóng (L>70 / S<30)", df_base[((df_base["side"] == "LONG") & (df_base["rsi_14"] > 70)) | ((df_base["side"] == "SHORT") & (df_base["rsi_14"] < 30))]),
        ("Phiên Á (00:00–07:59 UTC)", df_base[df_base["hour_utc"] < 8]),
        ("Phiên Âu (08:00–13:59 UTC)", df_base[(df_base["hour_utc"] >= 8) & (df_base["hour_utc"] < 14)]),
        ("Phiên Mỹ (14:00–23:59 UTC)", df_base[df_base["hour_utc"] >= 14]),
    ]

    print(f"\nTONG SL THAT 8 NAM: {n_sl} / {len(df_base)} lenh ({n_sl/len(df_base)*100:.2f}%)", flush=True)
    print(f"  - SL nhanh trong <= 3 nen (45 phut): {len(sl_fast)} ({len(sl_fast)/n_sl*100:.1f}% tong SL)", flush=True)
    print(f"  - Vao sai ngay lap tuc (MFE < 0.3R): {len(sl_wrong_now)} ({len(sl_wrong_now)/n_sl*100:.1f}% tong SL)", flush=True)
    print(f"  - Suyt cham BE (MFE 0.8R..1.2R roi quay dau SL): {len(sl_near_be)} ({len(sl_near_be)/n_sl*100:.1f}% tong SL)", flush=True)
    print(f"  - Quet rau Stop-Hunt (SL xong chay dung TP trong 24 nen): {len(sl_stop_hunt)} ({len(sl_stop_hunt)/n_sl*100:.1f}% tong SL)", flush=True)

    print("\n--- PHAN RA HIEU SUAT 8 NAM THEO TUNG NHOM ---", flush=True)
    slice_rows = []
    for label, sub in slices:
        m_all = metrics(sub)
        m_1823 = metrics(sub[sub["year"] <= 2023])
        m_2426 = metrics(sub[sub["year"] >= 2024])
        slice_rows.append({"label": label, "all": m_all, "y18_23": m_1823, "y24_26": m_2426})
        print(f"  {label:38s} | 8Y: {m_all['n']:4d} tr, PF={m_all['pf']:.3f}, {m_all['tot_r']:+6.1f}R | 18-23: PF={m_1823['pf']:.3f} ({m_1823['tot_r']:+6.1f}R) | 24-26: PF={m_2426['pf']:.3f} ({m_2426['tot_r']:+6.1f}R)", flush=True)

    # 2. Kiểm thử 8 Phương án Cải tiến trên cả 8 năm (tách 2018-2023 vs 2024-2026)
    print("\n--- KIEM THU 8 PHUONG AN CAI TIEN TREN 8 NAM (2018-2026) ---", flush=True)
    experiments = [
        ("0. PA3.1 Gốc (M15 Market)", btc_15m, {}),
        ("1. Đổi sang Limit Retest (Maker 0.02%)", btc_15m, {"entry_mode": "limit"}),
        ("2. Hạ BE sớm hơn: 1.0R (thay vì 1.2R)", btc_15m, {"be_rr": 1.0}),
        ("3. Tắt BE (Thả chạy thẳng TP/SL)", btc_15m, {"use_be": False}),
        ("4. Nới SL Buffer = 0.25 ATR (chống quét râu)", btc_15m, {"sl_buf": 0.25}),
        ("5. Siết SHORT: Vol>=1 VÀ CHOP<=45 (bỏ OR)", btc_15m, {"short_strict_and": True}),
        ("6. Chặn đu đỉnh (RSI<70/>30 & SL<=2.5% & Nến<=2ATR)", btc_15m, {"use_rsi_cap": True, "max_sl_pct": 2.5, "max_candle_atr": 2.0}),
        ("7. Nâng khung lên M30 (Market PA3.1)", btc_30m, {"tf_min": 30}),
        ("8. Nâng khung lên M30 + Limit Retest (Maker 0.02%)", btc_30m, {"tf_min": 30, "entry_mode": "limit"}),
    ]

    exp_rows = []
    for name, bctx, cfg in experiments:
        df_e = df_base if not cfg else run_batch(coins, bctx, cfg)
        m_all = metrics(df_e)
        m_1823 = metrics(df_e[df_e["year"] <= 2023])
        m_2426 = metrics(df_e[df_e["year"] >= 2024])
        pos_yrs = sum(1 for _, g in df_e.groupby("year") if g["pnl"].sum() > 0)
        tot_yrs = df_e["year"].nunique()
        exp_rows.append({"name": name, "all": m_all, "y18_23": m_1823, "y24_26": m_2426, "pos_yrs": f"{pos_yrs}/{tot_yrs}"})
        print(
            f"  {name:52s} | 8Y: {m_all['n']:4d} tr, PF={m_all['pf']:.3f}, {m_all['tot_r']:+6.1f}R ({pos_yrs}/{tot_yrs} nam) "
            f"| 18-23: PF={m_1823['pf']:.3f} ({m_1823['tot_r']:+6.1f}R) | 24-26: PF={m_2426['pf']:.3f} ({m_2426['tot_r']:+6.1f}R)",
            flush=True,
        )

    # 3. Xuất báo cáo HTML chuyên sâu
    sl_html = "".join(
        f"<tr><td><b>{r['label']}</b></td><td>{r['all']['n']:,}</td><td>{r['all']['tp_pct']:.1f}%</td><td>{r['all']['sl_pct']:.1f}%</td>"
        f"<td><b>{r['all']['pf']:.3f}</b></td><td class=\"{'pos' if r['all']['tot_r']>=0 else 'neg'}\">{r['all']['tot_r']:+.1f}R</td>"
        f"<td class=\"{'pos' if r['y18_23']['tot_r']>=0 else 'neg'}\">PF {r['y18_23']['pf']:.2f} ({r['y18_23']['tot_r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if r['y24_26']['tot_r']>=0 else 'neg'}\">PF {r['y24_26']['pf']:.2f} ({r['y24_26']['tot_r']:+.1f}R)</td></tr>"
        for r in slice_rows
    )
    exp_html = "".join(
        f"<tr class=\"{'hl' if r['all']['pf']>=1.10 else ''}\"><td><b>{r['name']}</b></td><td>{r['all']['n']:,}</td><td>{r['all']['tp_pct']:.1f}%</td><td>{r['all']['sl_pct']:.1f}%</td>"
        f"<td><b>{r['all']['pf']:.3f}</b></td><td class=\"{'pos' if r['all']['tot_r']>=0 else 'neg'}\">{r['all']['tot_r']:+.1f}R</td>"
        f"<td><b>{r['pos_yrs']}</b></td>"
        f"<td class=\"{'pos' if r['y18_23']['tot_r']>=0 else 'neg'}\">PF {r['y18_23']['pf']:.2f} ({r['y18_23']['tot_r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if r['y24_26']['tot_r']>=0 else 'neg'}\">PF {r['y24_26']['pf']:.2f} ({r['y24_26']['tot_r']:+.1f}R)</td></tr>"
        for r in exp_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Phân tích Pháp y Lý do SL 8 Năm &amp; Cải tiến PA3.1</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 24px 50px;line-height:1.55}}
  .w{{max-width:1240px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #F5B731;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:20px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px;margin:16px 0 22px}}
  .kpi{{background:#141a24;border:1px solid #263042;border-radius:10px;padding:15px}}
  .kpi.warn{{border-color:#F5B731}} .kpi.bad{{border-color:#FF4D6A}}
  .k{{font-size:.82rem;color:#94a3b8}} .v{{font-size:1.45rem;font-weight:700;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 22px;font-size:.88rem}}
  th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left}} th{{background:#1a2230;color:#cbd5e1}}
  tr.hl{{background:rgba(0,200,150,0.12)}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}}
</style></head><body><div class="w">
  <h1>🔬 Phân tích Pháp y Lý do SL (8 Năm: 2018–2026) &amp; Phương án Cải tiến PA3.1</h1>
  <p class="sub">Dữ liệu đầy đủ 2018–2026 (20 Coin Bitget · 8.656 lệnh) · Mổ xẻ {n_sl:,} lệnh dính SL thật</p>

  <div class="grid">
    <div class="kpi bad"><div class="k">1. Vào sai ngay lập tức (MFE &lt; 0.3R)</div><div class="v neg">{len(sl_wrong_now):,} ({len(sl_wrong_now)/n_sl*100:.1f}% SL)</div><div class="k">Đu đỉnh/đáy ngay lúc phá BOS giả</div></div>
    <div class="kpi bad"><div class="k">2. SL cực nhanh (&lt;= 3 nến / 45 phút)</div><div class="v neg">{len(sl_fast):,} ({len(sl_fast)/n_sl*100:.1f}% SL)</div><div class="k">Quét râu ngay sau khi vào Market</div></div>
    <div class="kpi warn"><div class="k">3. Quét SL xong chạy đúng TP (24 nến)</div><div class="v" style="color:#F5B731">{len(sl_stop_hunt):,} ({len(sl_stop_hunt)/n_sl*100:.1f}% SL)</div><div class="k">Stop-Hunt / Đệm SL 0.1 ATR quá sát</div></div>
    <div class="kpi warn"><div class="k">4. Suýt chạm BE (Lãi 0.8–1.2R rồi SL)</div><div class="v" style="color:#38BDF8">{len(sl_near_be):,} ({len(sl_near_be)/n_sl*100:.1f}% SL)</div><div class="k">Ngưỡng BE 1.2R hơi trễ với nhịp giật</div></div>
  </div>

  <h2>1. Phân rã Hiệu suất &amp; Nguồn gốc Lệnh Thua (2018–2023 vs 2024–2026)</h2>
  <table><thead><tr><th>Phân khúc lệnh</th><th>Tổng 8Y</th><th>TP%</th><th>SL%</th><th>PF 8Y</th><th>Tổng R 8Y</th><th>2018–2023</th><th>2024–2026</th></tr></thead><tbody>{sl_html}</tbody></table>

  <h2>2. Bảng Kiểm chứng 8 Phương án Cải tiến trên Toàn bộ 8 Năm (2018–2026)</h2>
  <table><thead><tr><th>Phương án cải tiến</th><th>Lệnh 8Y</th><th>TP%</th><th>SL%</th><th>PF 8Y</th><th>Tổng R 8Y</th><th>Năm dương</th><th>2018–2023</th><th>2024–2026</th></tr></thead><tbody>{exp_html}</tbody></table>
</div></body></html>"""
    out_p = config.REPORTS_DIR / "pa31_8y_sl_postmortem.html"
    out_p.write_text(html, encoding="utf-8")
    print(f"\nDa xuat bao cao phan tich SL 8 nam: {out_p}", flush=True)


if __name__ == "__main__":
    main()

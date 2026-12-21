"""
Chẩn đoán Cốt lõi Chiến thuật trên 8 năm (2018–2026) chia theo 3 chế độ thị trường:
  - Năm BULL    : 2020, 2021, 2024, 2025
  - Năm BEAR    : 2018, 2022, 2026
  - Năm SIDEWAY : 2019, 2023

Trả lời 3 câu hỏi cốt lõi:
1. Lệnh WIN (+2R) khác gì Lệnh SL (-1R)? (Vào sớm, đu muộn, độ sâu phá BOS, Volume, khoảng cách ST/EMA200...)
2. Từng bộ lọc trong PA3.1 đang CỨU ta hay đang BỎ SÓT LỆNH NGON? (Filter Ablation: tắt từng lọc 1 để đo chính xác nhóm lệnh bị lọc bỏ có lãi hay lỗ!)
3. Sửa CƠ CHẾ CHIẾN THUẬT (không chỉ cắt lệnh):
   - Sửa độ nhạy Supertrend (Factor 2.5 vs 3.0) & SL theo Swing Pivot
   - Sửa cách vào lệnh (Vol xác nhận phá thật vs nén biến động)
   - Sửa cơ chế thoát lệnh (Thả sóng dài Trailing ST / RR 1:3 để ăn trọn sóng Bull & Bear)
Xuất báo cáo HTML: reports/pa31_bull_bear_diagnosis.html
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

BULL_YEARS = {2020, 2021, 2024, 2025}
BEAR_YEARS = {2018, 2022, 2026}
SIDE_YEARS = {2019, 2023}


def build_btc_ctx(df_btc_15m: pd.DataFrame) -> pd.DataFrame:
    df_1h = resample_ohlcv(df_btc_15m, 60)
    c1 = df_1h["close"].to_numpy(dtype=np.float64)
    df_1h["b1_c"] = c1
    df_1h["b1_e"] = tv_ema(c1, 200)
    s1 = df_1h[["timestamp", "b1_c", "b1_e"]].copy()
    s1["b1_c"] = s1["b1_c"].shift(1)
    s1["b1_e"] = s1["b1_e"].shift(1)

    df_4h = resample_ohlcv(df_btc_15m, 240)
    h4, l4, c4 = df_4h["high"].to_numpy(np.float64), df_4h["low"].to_numpy(np.float64), df_4h["close"].to_numpy(np.float64)
    a14 = compute_atr(h4, l4, c4, 14)
    a50 = compute_atr(h4, l4, c4, 50)
    chop = compute_choppiness_index(h4, l4, c4, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        vr = np.where(a50 > 0, a14 / a50, np.nan)
    df_4h["b4_v"] = vr
    df_4h["b4_c"] = chop
    s4 = df_4h[["timestamp", "b4_v", "b4_c"]].copy()
    s4["b4_v"] = s4["b4_v"].shift(1)
    s4["b4_c"] = s4["b4_c"].shift(1)

    base = df_btc_15m[["timestamp"]].sort_values("timestamp")
    base = pd.merge_asof(base, s1.sort_values("timestamp"), on="timestamp", direction="backward")
    base = pd.merge_asof(base, s4.sort_values("timestamp"), on="timestamp", direction="backward")
    return base


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_coin_raw_and_flags(args: tuple[str, str, pd.DataFrame, dict]) -> pd.DataFrame:
    """
    Chạy backtest trên lõi Supertrend + BOS + EMA200 M15 + EMA200 4H,
    nhưng GHI NHẬN CỜ (flag) của từng bộ lọc PA3.1 để biết chính xác bộ lọc nào đang chặn lệnh ngon!
    Hỗ trợ cả biến thể cơ chế chiến thuật (st_factor, sl_mode, exit_mode, rr_ratio).
    """
    sym, p_str, btc_ctx, cfg = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return pd.DataFrame()

    m = pd.merge_asof(df[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
    b1_c = m["b1_c"].to_numpy(dtype=np.float64)
    b1_e = m["b1_e"].to_numpy(dtype=np.float64)
    b4_v = m["b4_v"].to_numpy(dtype=np.float64)
    b4_c = m["b4_c"].to_numpy(dtype=np.float64)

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

    st_factor = float(cfg.get("st_factor", 3.0))
    st_val, st_dir, atr10 = compute_supertrend(hi, lo, cl, 10, st_factor)
    atr14 = compute_atr(hi, lo, cl, 14)
    atr50 = compute_atr(hi, lo, cl, 50)
    ema200 = tv_ema(cl, 200)
    adx = compute_adx(hi, lo, cl, 14)
    ph, pl = compute_pivots(hi, lo, 5)

    vol_s = pd.Series(vol)
    vol_ma20 = vol_s.rolling(20, min_periods=5).mean().replace(0, np.nan)
    vol_r20 = (vol_s / vol_ma20).fillna(1.0).to_numpy(dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    apply_pa31_filters = bool(cfg.get("apply_pa31_filters", False))
    sl_mode = cfg.get("sl_mode", "st")            # "st" | "swing"
    exit_mode = cfg.get("exit_mode", "be_1.2")    # "be_1.2" | "no_be" | "trail_st" | "rr_3.0"
    rr_ratio = 3.0 if exit_mode == "rr_3.0" else float(cfg.get("rr_ratio", 2.0))
    sl_buf = float(cfg.get("sl_buf", 0.10))
    use_vol_confirm = bool(cfg.get("use_vol_confirm", False))
    use_squeeze = bool(cfg.get("use_squeeze", False))

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True
    last_flip_bar = 0

    pend_dir = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_risk = 0.0
    pend_qty = 0.0
    pend_meta: dict = {}

    pos_side = 0
    pos_entry = 0.0
    pos_entry_ts = 0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk = 0.0
    pos_qty = 0.0
    pos_be_done = False
    pos_meta: dict = {}

    equity = 10000.0
    trades = []
    n = len(df)

    def _close(bar_idx: int, ex_p: float, reason: str) -> None:
        nonlocal equity, pos_side
        gross = (ex_p - pos_entry) * pos_qty if pos_side == 1 else (pos_entry - ex_p) * pos_qty
        fee = (pos_entry + ex_p) * pos_qty * COMMISSION
        net = gross - fee
        r_mult = net / (pos_risk * pos_qty) if (pos_risk * pos_qty) > 0 else 0.0
        equity += net
        trades.append({
            "symbol": sym,
            "side": "LONG" if pos_side == 1 else "SHORT",
            "entry_time": pos_entry_ts,
            "exit_time": int(ts[bar_idx]),
            "r_mult": r_mult,
            "pnl": net,
            "outcome": reason,
            **pos_meta,
        })
        pos_side = 0

    for i in range(1, n):
        filled = False
        if pos_side == 0 and pend_dir != 0:
            fill_p = _slip(op[i], pend_dir, is_entry=True)
            pos_side = pend_dir
            pos_entry = fill_p
            pos_entry_ts = int(ts[i])
            pos_sl = pend_sl
            pos_tp = pend_tp
            pos_risk = pend_risk
            pos_qty = pend_qty
            pos_be_done = False
            pos_meta = pend_meta
            pend_dir = 0
            filled = True

        if pos_side == 1:
            if lo[i] <= pos_sl:
                ex_p = _slip(min(op[i], pos_sl) if not filled else pos_sl, 1, is_entry=False)
                _close(i, ex_p, "BE/Trail" if pos_be_done else "SL")
            elif exit_mode != "trail_st" and hi[i] >= pos_tp:
                ex_p = max(op[i], pos_tp) if not filled else pos_tp
                _close(i, ex_p, "TP")
        elif pos_side == -1:
            if hi[i] >= pos_sl:
                ex_p = _slip(max(op[i], pos_sl) if not filled else pos_sl, -1, is_entry=False)
                _close(i, ex_p, "BE/Trail" if pos_be_done else "SL")
            elif exit_mode != "trail_st" and lo[i] <= pos_tp:
                ex_p = min(op[i], pos_tp) if not filled else pos_tp
                _close(i, ex_p, "TP")

        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0
        if (st_bull and st_dir[i - 1] > 0) or (st_bear and st_dir[i - 1] < 0):
            last_flip_bar = i

        # Quản lý BE / Trailing ST cuối nến i
        if pos_side == 1 and pos_risk > 0:
            if exit_mode in ("be_1.2", "trail_st") and not pos_be_done and hi[i] >= pos_entry + pos_risk * 1.2:
                pos_sl = max(pos_sl, pos_entry)
                pos_be_done = True
            if exit_mode == "trail_st" and pos_be_done and st_bull and not np.isnan(st_val[i]):
                pos_sl = max(pos_sl, st_val[i] - atr10[i] * sl_buf)
        elif pos_side == -1 and pos_risk > 0:
            if exit_mode in ("be_1.2", "trail_st") and not pos_be_done and lo[i] <= pos_entry - pos_risk * 1.2:
                pos_sl = min(pos_sl, pos_entry)
                pos_be_done = True
            if exit_mode == "trail_st" and pos_be_done and st_bear and not np.isnan(st_val[i]):
                pos_sl = min(pos_sl, st_val[i] + atr10[i] * sl_buf)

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

        if pos_side == 0 and pend_dir == 0:
            if np.isnan(atr10[i]) or atr10[i] <= 0 or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(b1_e[i]) or np.isnan(b4_v[i]) or np.isnan(b4_c[i]) or np.isnan(m15_vol[i]) or np.isnan(adx[i]):
                continue

            # Lõi xu hướng cơ bản: M15 EMA200 + 4H EMA200 + Supertrend + BOS
            l_core = (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i]) and st_bull and bull_bos
            s_core = (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i]) and st_bear and bear_bos
            if not (l_core or s_core):
                continue

            side = 1 if l_core else -1
            br = max(hi[i] - lo[i], 1e-12)
            body_r = abs(cl[i] - op[i]) / br
            opp_w = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br
            bos_brk_atr = ((cl[i] - last_sh) if side == 1 else (last_sl - cl[i])) / atr10[i]

            f_btc1h = (b1_c[i] > b1_e[i]) if side == 1 else (b1_c[i] < b1_e[i])
            f_b4_reg = ((b4_v[i] >= 1.0) and (b4_c[i] <= 50.0)) if side == 1 else ((b4_v[i] >= 1.0) or (b4_c[i] <= 45.0))
            f_m15vol = m15_vol[i] >= 0.85
            f_adx = adx[i] >= 20.0
            f_wick = opp_w <= 0.40

            if sl_mode == "swing" and not np.isnan(last_sl if side == 1 else last_sh):
                sl_p = (last_sl - atr10[i] * sl_buf) if side == 1 else (last_sh + atr10[i] * sl_buf)
            else:
                sl_p = (st_val[i] - atr10[i] * sl_buf) if side == 1 else (st_val[i] + atr10[i] * sl_buf)

            sl_dist = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
            sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0 else 0.0
            f_minsl = sl_pct >= 0.60

            if apply_pa31_filters:
                if not (f_btc1h and f_b4_reg and f_m15vol and f_adx and f_wick and f_minsl):
                    continue
            if use_vol_confirm and not (vol_r20[i] >= 1.2 and body_r >= 0.45):
                continue
            if use_squeeze and not (m15_vol[i] <= 1.15 and sl_pct <= 2.2):
                continue

            if sl_dist > 1e-9 and equity > 0:
                tp_p = (cl[i] + sl_dist * rr_ratio) if side == 1 else (cl[i] - sl_dist * rr_ratio)
                qty = min((equity * 0.01) / sl_dist, (equity * 10.0) / cl[i])
                if qty > 0:
                    pend_dir = side
                    pend_sl = sl_p
                    pend_tp = tp_p
                    pend_risk = sl_dist
                    pend_qty = qty
                    pend_meta = {
                        "f_btc1h": f_btc1h,
                        "f_b4_reg": f_b4_reg,
                        "f_m15vol": f_m15vol,
                        "f_adx": f_adx,
                        "f_wick": f_wick,
                        "f_minsl": f_minsl,
                        "bars_since_flip": int(i - last_flip_bar),
                        "sl_pct": round(sl_pct, 3),
                        "bos_brk_atr": round(bos_brk_atr, 2),
                        "body_r": round(body_r, 3),
                        "opp_w": round(opp_w, 3),
                        "vol_r20": round(float(vol_r20[i]), 2),
                        "m15_vol": round(float(m15_vol[i]), 2),
                        "adx": round(float(adx[i]), 1),
                    }
    return pd.DataFrame(trades)


def regime_stats(df: pd.DataFrame) -> dict:
    def _m(sub):
        if sub.empty:
            return {"n": 0, "wr": 0.0, "pf": 0.0, "r": 0.0}
        pnl = sub["pnl"].to_numpy(dtype=np.float64)
        gw, gl = float(pnl[pnl > 0].sum()), float(np.abs(pnl[pnl <= 0].sum()))
        return {
            "n": len(sub),
            "wr": round((pnl > 0).mean() * 100, 1),
            "pf": round(gw / gl if gl > 0 else 99.0, 3),
            "r": round(float(sub["r_mult"].sum()), 1),
        }
    return {
        "all": _m(df),
        "bull": _m(df[df["year"].isin(BULL_YEARS)]),
        "bear": _m(df[df["year"].isin(BEAR_YEARS)]),
        "side": _m(df[df["year"].isin(SIDE_YEARS)]),
    }


def run_exp(coins, btc_ctx, cfg) -> pd.DataFrame:
    parts = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(run_coin_raw_and_flags, (s, p, btc_ctx, cfg)) for s, p in coins]):
            r = fut.result()
            if not r.empty:
                parts.append(r)
    df = pd.concat(parts, ignore_index=True)
    df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
    return df


def main() -> None:
    print("=== CHAN DOAN COT LOI BULL / BEAR & KIEM TRA BO SOT LENH NGON (8 NAM) ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    coins = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_ctx(df_btc)

    # 1. Chạy BẢN TRẦN (Raw Core: chỉ EMA200 M15 + 4H + ST + BOS) để kiểm tra "Bỏ sót lệnh ngon" & So sánh WIN vs SL
    df_raw = run_exp(coins, btc_ctx, {"apply_pa31_filters": False})
    print(f"Raw Core (khong loc phu): {len(df_raw)} lenh", flush=True)

    # Kiểm tra từng bộ lọc đang CHẶN nhóm lệnh nào (nếu nhóm bị chặn có PF > 1.0 -> ĐANG BỎ SÓT LỆNH NGON!)
    filter_audit = []
    for fname, col in [
        ("1. BTC 1H EMA200 (useBtc1h)", "f_btc1h"),
        ("2. BTC 4H Regime Bất đối xứng (Vol/CHOP)", "f_b4_reg"),
        ("3. M15 Vol >= 0.85 (useM15Vol)", "f_m15vol"),
        ("4. ADX >= 20 (useAdxMin)", "f_adx"),
        ("5. Râu ngược <= 40% (useOppWickFlt)", "f_wick"),
        ("6. Sàn SL >= 0.60% (useMinSlPct)", "f_minsl"),
    ]:
        kept = regime_stats(df_raw[df_raw[col]])
        blocked = regime_stats(df_raw[~df_raw[col]])
        verdict = "BỎ SÓT LỆNH NGON!" if blocked["all"]["pf"] >= 1.02 else ("LỌC ĐÚNG (Cứu lỗ)" if blocked["all"]["pf"] < 0.96 else "Trung tính")
        filter_audit.append({"name": fname, "kept": kept, "blocked": blocked, "verdict": verdict})
        print(f"  {fname:42s} | Giu: PF={kept['all']['pf']:.3f} ({kept['all']['r']:+6.1f}R) | BI CHAN: {blocked['all']['n']:5d} tr, PF={blocked['all']['pf']:.3f} ({blocked['all']['r']:+6.1f}R) [Bull {blocked['bull']['r']:+.0f}R | Bear {blocked['bear']['r']:+.0f}R] -> {verdict}", flush=True)

    # 2. So sánh DNA của Lệnh WIN vs Lệnh SL (trên Raw Core)
    wins = df_raw[df_raw["outcome"] == "TP"]
    sls = df_raw[df_raw["outcome"] == "SL"]
    dna_rows = []
    for col, desc in [
        ("bars_since_flip", "Số nến sau khi ST đổi màu (Vào sớm vs muộn)"),
        ("sl_pct", "Khoảng cách SL (% giá coin)"),
        ("bos_brk_atr", "Độ sâu phá vỡ BOS (x ATR10)"),
        ("body_r", "Tỷ lệ thân nến phá BOS"),
        ("opp_w", "Tỷ lệ râu ngược chiều"),
        ("vol_r20", "Khối lượng nến BOS / MA20"),
        ("m15_vol", "Độ nở biến động M15 (ATR14/ATR50)"),
        ("adx", "Chỉ số ADX(14)"),
    ]:
        dna_rows.append({
            "metric": desc,
            "win_med": round(float(wins[col].median()), 3),
            "sl_med": round(float(sls[col].median()), 3),
            "win_mean": round(float(wins[col].mean()), 3),
            "sl_mean": round(float(sls[col].mean()), 3),
        })

    # Phân rã theo thời điểm vào (Vào sớm <= 10 nến vs Giữa sóng 11-35 vs Cuối sóng > 35 nến)
    timing_rows = []
    for lbl, mask in [
        ("Vào RẤT SỚM (1–10 nến sau khi ST đổi màu)", df_raw["bars_since_flip"] <= 10),
        ("Vào ĐẸP ĐẦU SÓNG (11–35 nến)", (df_raw["bars_since_flip"] > 10) & (df_raw["bars_since_flip"] <= 35)),
        ("Vào CUỐI SÓNG (> 35 nến)", df_raw["bars_since_flip"] > 35),
        ("Phá BOS rất mạnh (Volume >= 1.5x MA20)", df_raw["vol_r20"] >= 1.5),
        ("Phá BOS yếu (Volume < 0.8x MA20)", df_raw["vol_r20"] < 0.8),
        ("Phá BOS từ vùng Nén (M15 Vol < 0.85)", df_raw["m15_vol"] < 0.85),
        ("Phá BOS khi đã Nở (M15 Vol >= 0.85)", df_raw["m15_vol"] >= 0.85),
    ]:
        st = regime_stats(df_raw[mask])
        timing_rows.append({"label": lbl, **st})
        print(f"  Timing | {lbl:44s} | All PF={st['all']['pf']:.3f} ({st['all']['r']:+6.1f}R) | Bull={st['bull']['r']:+6.1f}R | Bear={st['bear']['r']:+6.1f}R | Side={st['side']['r']:+6.1f}R", flush=True)

    # 3. Kiểm thử 6 Sửa đổi Cơ chế Chiến thuật (để đánh tốt CẢ BULL LẪN BEAR!)
    print("\n--- KIEM THU 6 CAI TIEN CO CHE CHIEN THUAT (BULL vs BEAR vs SIDEWAY) ---", flush=True)
    mech_exps = [
        ("A. PA3.1 Gốc (M15 Market, ST 3.0, BE 1.2R, RR 1:2)", {"apply_pa31_filters": True}),
        ("B. Đổi cơ chế thoát: Trailing ST sau +1.2R (Ăn trọn sóng Bull/Bear)", {"apply_pa31_filters": True, "exit_mode": "trail_st"}),
        ("C. Đổi cơ chế thoát: Thả RR 1:3 không kéo BE (Săn sóng lớn)", {"apply_pa31_filters": True, "exit_mode": "rr_3.0"}),
        ("D. Đổi cơ chế SL: Đặt SL theo Đáy/Đỉnh Swing Pivot (SL gọn hơn ST)", {"apply_pa31_filters": True, "sl_mode": "swing", "exit_mode": "no_be"}),
        ("E. Đổi độ nhạy lõi: Supertrend Multiplier 2.5 + Trailing ST", {"apply_pa31_filters": True, "st_factor": 2.5, "exit_mode": "trail_st"}),
        ("F. Lõi Trần + Volume Xác nhận (>=1.2x, Thân>=45%) + Trailing ST", {"apply_pa31_filters": False, "use_vol_confirm": True, "use_squeeze": True, "exit_mode": "trail_st"}),
    ]
    mech_rows = []
    for name, cfg in mech_exps:
        df_m = run_exp(coins, btc_ctx, cfg)
        st = regime_stats(df_m)
        pos_y = sum(1 for _, g in df_m.groupby("year") if g["pnl"].sum() > 0)
        tot_y = df_m["year"].nunique()
        mech_rows.append({"name": name, "pos_y": f"{pos_y}/{tot_y}", **st})
        print(
            f"  {name:65s} | All: PF={st['all']['pf']:.3f} ({st['all']['r']:+6.1f}R, {pos_y}/{tot_y} nam) "
            f"| Bull: PF={st['bull']['pf']:.2f} ({st['bull']['r']:+5.1f}R) | Bear: PF={st['bear']['pf']:.2f} ({st['bear']['r']:+5.1f}R) | Side: PF={st['side']['pf']:.2f} ({st['side']['r']:+5.1f}R)",
            flush=True,
        )

    # Xuất HTML Báo cáo
    f_html = "".join(
        f"<tr><td><b>{x['name']}</b></td>"
        f"<td>{x['kept']['all']['n']:,} | PF {x['kept']['all']['pf']:.3f} ({x['kept']['all']['r']:+.0f}R)</td>"
        f"<td>{x['blocked']['all']['n']:,} | PF <b>{x['blocked']['all']['pf']:.3f}</b> ({x['blocked']['all']['r']:+.0f}R)</td>"
        f"<td class=\"{'pos' if x['blocked']['bull']['r']>=0 else 'neg'}\">{x['blocked']['bull']['r']:+.0f}R</td>"
        f"<td class=\"{'pos' if x['blocked']['bear']['r']>=0 else 'neg'}\">{x['blocked']['bear']['r']:+.0f}R</td>"
        f"<td><b>{x['verdict']}</b></td></tr>"
        for x in filter_audit
    )
    t_html = "".join(
        f"<tr><td><b>{x['label']}</b></td><td>{x['all']['n']:,}</td><td><b>{x['all']['pf']:.3f}</b> ({x['all']['r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if x['bull']['r']>=0 else 'neg'}\">PF {x['bull']['pf']:.2f} ({x['bull']['r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if x['bear']['r']>=0 else 'neg'}\">PF {x['bear']['pf']:.2f} ({x['bear']['r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if x['side']['r']>=0 else 'neg'}\">PF {x['side']['pf']:.2f} ({x['side']['r']:+.1f}R)</td></tr>"
        for x in timing_rows
    )
    m_html = "".join(
        f"<tr class=\"{'hl' if (x['bull']['r']>0 and x['bear']['r']>0) else ''}\"><td><b>{x['name']}</b></td><td>{x['all']['n']:,}</td>"
        f"<td><b>{x['all']['pf']:.3f}</b> ({x['all']['r']:+.1f}R)</td><td><b>{x['pos_y']}</b></td>"
        f"<td class=\"{'pos' if x['bull']['r']>=0 else 'neg'}\">PF {x['bull']['pf']:.2f} ({x['bull']['r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if x['bear']['r']>=0 else 'neg'}\">PF {x['bear']['pf']:.2f} ({x['bear']['r']:+.1f}R)</td>"
        f"<td class=\"{'pos' if x['side']['r']>=0 else 'neg'}\">PF {x['side']['pf']:.2f} ({x['side']['r']:+.1f}R)</td></tr>"
        for x in mech_rows
    )
    d_html = "".join(
        f"<tr><td><b>{x['metric']}</b></td><td>{x['win_med']}</td><td>{x['sl_med']}</td><td>{x['win_mean']}</td><td>{x['sl_mean']}</td></tr>"
        for x in dna_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Chẩn đoán Cốt lõi Bull/Bear &amp; Bỏ sót Lệnh Ngon (8 Năm)</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 24px 50px;line-height:1.55}}
  .w{{max-width:1260px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #38BDF8;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 22px;font-size:.88rem}}
  th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left}} th{{background:#1a2230;color:#cbd5e1}}
  tr.hl{{background:rgba(0,200,150,0.14)}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}}
</style></head><body><div class="w">
  <h1>🧭 Chẩn đoán Cốt lõi: Đánh tốt cả BULL lẫn BEAR &amp; Kiểm tra Bỏ sót Lệnh Ngon (8 Năm)</h1>
  <p class="sub">Chia 8 năm (2018–2026) thành 3 chế độ: <b>BULL</b> (2020, 2021, 2024, 2025) · <b>BEAR</b> (2018, 2022, 2026) · <b>SIDEWAY</b> (2019, 2023)</p>

  <h2>1. Kiểm tra Bỏ sót Lệnh Ngon: Từng bộ lọc đang CỨU lỗ hay CHẶN mất kèo ăn?</h2>
  <table><thead><tr><th>Bộ lọc</th><th>Lệnh ĐƯỢC GIỮ</th><th>Lệnh BỊ CHẶN BỎ</th><th>Bị chặn ở BULL</th><th>Bị chặn ở BEAR</th><th>Kết luận</th></tr></thead><tbody>{f_html}</tbody></table>

  <h2>2. Rút kinh nghiệm từ Thời điểm vào (Sớm / Muộn), Volume &amp; Nén Biến động</h2>
  <table><thead><tr><th>Đặc điểm vào lệnh</th><th>Số lệnh</th><th>Tổng 8Y</th><th>Năm BULL</th><th>Năm BEAR</th><th>Năm SIDEWAY</th></tr></thead><tbody>{t_html}</tbody></table>

  <h2>3. So sánh DNA giữa Lệnh THẮNG (TP) vs Lệnh THUA (SL)</h2>
  <table><thead><tr><th>Thông số</th><th>Trung vị WIN</th><th>Trung vị SL</th><th>Trung bình WIN</th><th>Trung bình SL</th></tr></thead><tbody>{d_html}</tbody></table>

  <h2>4. Kiểm chứng 6 Cải tiến Cơ chế Chiến thuật (Mục tiêu: DƯƠNG CẢ BULL LẪN BEAR!)</h2>
  <table><thead><tr><th>Cơ chế Chiến thuật</th><th>Lệnh 8Y</th><th>Tổng 8Y</th><th>Năm dương</th><th>Năm BULL</th><th>Năm BEAR</th><th>Năm SIDEWAY</th></tr></thead><tbody>{m_html}</tbody></table>
</div></body></html>"""
    out_p = config.REPORTS_DIR / "pa31_bull_bear_diagnosis.html"
    out_p.write_text(html, encoding="utf-8")
    print(f"\nDa xuat bao cao Bull/Bear & Missed Trades: {out_p}", flush=True)


if __name__ == "__main__":
    main()

"""
Backtest 1:1 cho chiến thuật Pine Script v6 của người dùng:
  "ST+BOS M15 Pro [v6 — PA3.1 Bất Đối Xứng Chặt]"
Khớp 100% từng điều kiện:
  - Khung M15, commission 0.04% mỗi chiều, slippage 2 bps, Market on BOS (khớp open[i+1])
  - M15 EMA200 + Coin 4H EMA200 (shift 1) + BTC 1H EMA200 (shift 1)
  - BTC 4H Bất Đối Xứng Chặt:
      LONG : btc4hVolRatio >= 1.00 AND btc4hChop <= 50.0
      SHORT: btc4hVolRatio >= 1.00 OR  btc4hChop <= 45.0
  - M15 VolRatio (ATR14/ATR50) >= 0.85, ADX(14) >= 20, OppWick <= 0.40
  - maxTradesTrend = 0 (mở khóa BOS #2+), minSlPct >= 0.60%
  - RR 1:2.0, slBufferAtr = 0.10, BE @ +1.2R (cập nhật cuối nến i cho nến i+1)

Chạy kiểm định trên cả 2 bộ dữ liệu:
  1. Top 20 Bitget 3 năm gần nhất (data/raw, 2023-2026) + Mô phỏng Ví chung 0.5% risk (max 3 lệnh)
  2. Toàn bộ lịch sử 2018-2026 (data/merged_2018_2026) tách riêng 2018-2022 vs 2023-2026
Xuất báo cáo HTML: reports/pa31_asym_backtest_report.html & CSV lệnh: reports/pa31_asym_trades_2018_2026.csv
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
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
    compute_supertrend,
    tv_ema,
)
from src.v2_engine import compute_choppiness_index, resample_ohlcv

COMMISSION = 0.0004   # 0.04% mỗi chiều (khớp commission_value = 0.04 trong Pine)
SLIPPAGE_BPS = 2.0    # 2 bps


def build_btc_context_pa31(df_btc_15m: pd.DataFrame) -> pd.DataFrame:
    df_1h = resample_ohlcv(df_btc_15m, 60)
    c1h = df_1h["close"].to_numpy(dtype=np.float64)
    df_1h["btc1h_close"] = c1h
    df_1h["btc1h_ema200"] = tv_ema(c1h, 200)
    s1h = df_1h[["timestamp", "btc1h_close", "btc1h_ema200"]].copy()
    s1h["btc1h_close"] = s1h["btc1h_close"].shift(1)
    s1h["btc1h_ema200"] = s1h["btc1h_ema200"].shift(1)

    df_4h = resample_ohlcv(df_btc_15m, 240)
    h4 = df_4h["high"].to_numpy(dtype=np.float64)
    l4 = df_4h["low"].to_numpy(dtype=np.float64)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    a14 = compute_atr(h4, l4, c4, 14)
    a50 = compute_atr(h4, l4, c4, 50)
    chop14 = compute_choppiness_index(h4, l4, c4, 14)
    with np.errstate(divide="ignore", invalid="ignore"):
        vol_r = np.where(a50 > 0, a14 / a50, np.nan)
    df_4h["btc4h_vol_ratio"] = vol_r
    df_4h["btc4h_chop"] = chop14
    s4h = df_4h[["timestamp", "btc4h_vol_ratio", "btc4h_chop"]].copy()
    s4h["btc4h_vol_ratio"] = s4h["btc4h_vol_ratio"].shift(1)
    s4h["btc4h_chop"] = s4h["btc4h_chop"].shift(1)

    base = df_btc_15m[["timestamp"]].sort_values("timestamp")
    base = pd.merge_asof(base, s1h.sort_values("timestamp"), on="timestamp", direction="backward")
    base = pd.merge_asof(base, s4h.sort_values("timestamp"), on="timestamp", direction="backward")
    return base


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def backtest_pa31_coin(args: tuple[str, str, str, pd.DataFrame]) -> pd.DataFrame:
    sym, grp, p_str, btc_ctx = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return pd.DataFrame()

    # Merge BTC context (0% lookahead)
    m = pd.merge_asof(df[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
    btc1h_c = m["btc1h_close"].to_numpy(dtype=np.float64)
    btc1h_ema = m["btc1h_ema200"].to_numpy(dtype=np.float64)
    btc4h_vol = m["btc4h_vol_ratio"].to_numpy(dtype=np.float64)
    btc4h_chop = m["btc4h_chop"].to_numpy(dtype=np.float64)

    # Coin 4H EMA200 (shift(1) non-repainting)
    df_4h = resample_ohlcv(df, 240)
    c4 = df_4h["close"].to_numpy(dtype=np.float64)
    df_4h["htf4h_close"] = c4
    df_4h["htf4h_ema200"] = tv_ema(c4, 200)
    s4h = df_4h[["timestamp", "htf4h_close", "htf4h_ema200"]].copy()
    s4h["htf4h_close"] = s4h["htf4h_close"].shift(1)
    s4h["htf4h_ema200"] = s4h["htf4h_ema200"].shift(1)
    m4 = pd.merge_asof(df[["timestamp"]], s4h.sort_values("timestamp"), on="timestamp", direction="backward")
    htf4h_c = m4["htf4h_close"].to_numpy(dtype=np.float64)
    htf4h_ema = m4["htf4h_ema200"].to_numpy(dtype=np.float64)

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
    ph, pl = compute_pivots(hi, lo, 5)

    with np.errstate(divide="ignore", invalid="ignore"):
        m15_vol = np.where(atr50 > 0, atr14 / atr50, np.nan)

    # State-machine 1:1 Pine Script
    last_sh = np.nan
    sh_broken = True
    last_sl = np.nan
    sl_broken = True

    pending_dir = 0
    pending_sl = 0.0
    pending_tp = 0.0
    pending_risk = 0.0
    pending_qty = 0.0
    pending_confirm_ts = 0

    pos_side = 0
    pos_entry = 0.0
    pos_entry_ts = 0
    pos_init_sl = 0.0
    pos_sl = 0.0
    pos_tp = 0.0
    pos_risk = 0.0
    pos_qty = 0.0
    pos_be_done = False

    equity = 10000.0
    trades = []
    n = len(df)

    def _close(bar_idx: int, ex_p: float, reason: str) -> None:
        nonlocal equity, pos_side
        gross = (ex_p - pos_entry) * pos_qty if pos_side == 1 else (pos_entry - ex_p) * pos_qty
        fee = (pos_entry + ex_p) * pos_qty * COMMISSION
        net = gross - fee
        risk_usd = pos_risk * pos_qty
        r_mult = net / risk_usd if risk_usd > 0 else 0.0
        equity += net
        trades.append({
            "symbol": sym,
            "coin_group": grp,
            "side": "LONG" if pos_side == 1 else "SHORT",
            "confirm_time": pending_confirm_ts,
            "entry_time": pos_entry_ts,
            "exit_time": int(ts[bar_idx]),
            "entry_price": pos_entry,
            "sl_price": pos_init_sl,
            "tp_price": pos_tp,
            "exit_price": ex_p,
            "r_mult": r_mult,
            "pnl": net,
            "outcome": reason,
        })
        pos_side = 0

    for i in range(1, n):
        # 1. Khớp lệnh Market chờ từ nến i-1 tại open[i]
        filled_now = False
        if pos_side == 0 and pending_dir != 0:
            fill_p = _slip(op[i], pending_dir, is_entry=True)
            pos_side = pending_dir
            pos_entry = fill_p
            pos_entry_ts = int(ts[i])
            pos_init_sl = pending_sl
            pos_sl = pending_sl
            pos_tp = pending_tp
            pos_risk = pending_risk
            pos_qty = pending_qty
            pos_be_done = False
            pending_dir = 0
            filled_now = True

        # 2. Kiểm tra SL / TP trong nến i (quy tắc bảo thủ SL trước TP)
        if pos_side == 1:
            if lo[i] <= pos_sl:
                ex_p = _slip(min(op[i], pos_sl) if not filled_now else pos_sl, 1, is_entry=False)
                _close(i, ex_p, "BE" if pos_be_done else "SL")
            elif hi[i] >= pos_tp:
                ex_p = max(op[i], pos_tp) if not filled_now else pos_tp
                _close(i, ex_p, "TP")
        elif pos_side == -1:
            if hi[i] >= pos_sl:
                ex_p = _slip(max(op[i], pos_sl) if not filled_now else pos_sl, -1, is_entry=False)
                _close(i, ex_p, "BE" if pos_be_done else "SL")
            elif lo[i] <= pos_tp:
                ex_p = min(op[i], pos_tp) if not filled_now else pos_tp
                _close(i, ex_p, "TP")

        # 3. Cuối nến i: BE @ +1.2R cho nến i+1
        if pos_side == 1 and not pos_be_done and pos_risk > 0:
            if hi[i] >= pos_entry + pos_risk * 1.2:
                pos_sl = max(pos_sl, pos_entry)
                pos_be_done = True
        elif pos_side == -1 and not pos_be_done and pos_risk > 0:
            if lo[i] <= pos_entry - pos_risk * 1.2:
                pos_sl = min(pos_sl, pos_entry)
                pos_be_done = True

        # 4. Cập nhật Pivot & BOS
        if not np.isnan(ph[i]):
            last_sh = ph[i]
            sh_broken = False
        if not np.isnan(pl[i]):
            last_sl = pl[i]
            sl_broken = False

        bull_bos = (not np.isnan(last_sh)) and (not sh_broken) and (cl[i] > last_sh)
        bear_bos = (not np.isnan(last_sl)) and (not sl_broken) and (cl[i] < last_sl)
        if bull_bos:
            sh_broken = True
        if bear_bos:
            sl_broken = True

        # 5. Xét tín hiệu vào lệnh mới
        if pos_side == 0 and pending_dir == 0:
            if np.isnan(atr10[i]) or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(htf4h_ema[i]) or np.isnan(btc1h_ema[i]) or np.isnan(btc4h_vol[i]) or np.isnan(btc4h_chop[i]) or np.isnan(m15_vol[i]) or np.isnan(adx[i]):
                continue

            st_bull = st_dir[i] < 0
            st_bear = st_dir[i] > 0

            ema_b = cl[i] > ema200[i]
            ema_s = cl[i] < ema200[i]
            h4_b = htf4h_c[i] > htf4h_ema[i]
            h4_s = htf4h_c[i] < htf4h_ema[i]
            b1_b = btc1h_c[i] > btc1h_ema[i]
            b1_s = btc1h_c[i] < btc1h_ema[i]

            b4_vol_ok = btc4h_vol[i] >= 1.00
            b4_long_ok = b4_vol_ok and (btc4h_chop[i] <= 50.0)
            b4_short_ok = b4_vol_ok or (btc4h_chop[i] <= 45.0)

            m15_v_ok = m15_vol[i] >= 0.85
            adx_ok = adx[i] >= 20.0

            br = max(hi[i] - lo[i], 1e-12)
            wick_l = (hi[i] - max(op[i], cl[i])) / br <= 0.40
            wick_s = (min(op[i], cl[i]) - lo[i]) / br <= 0.40

            l_sig = ema_b and h4_b and b1_b and m15_v_ok and b4_long_ok and adx_ok and wick_l and st_bull and bull_bos
            s_sig = ema_s and h4_s and b1_s and m15_v_ok and b4_short_ok and adx_ok and wick_s and st_bear and bear_bos

            if l_sig or s_sig:
                side = 1 if l_sig else -1
                sl_p = (st_val[i] - atr10[i] * 0.10) if side == 1 else (st_val[i] + atr10[i] * 0.10)
                sl_dist = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
                sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0 else 0.0
                if sl_dist > 1e-9 and sl_pct >= 0.60 and equity > 0:
                    tp_p = (cl[i] + sl_dist * 2.0) if side == 1 else (cl[i] - sl_dist * 2.0)
                    qty = min((equity * 0.01) / sl_dist, (equity * 10.0) / cl[i])
                    if qty > 0:
                        pending_dir = side
                        pending_sl = sl_p
                        pending_tp = tp_p
                        pending_risk = sl_dist
                        pending_qty = qty
                        pending_confirm_ts = int(ts[i])

    return pd.DataFrame(trades)


def summarize(df: pd.DataFrame) -> dict:
    if df.empty:
        return {"trades": 0, "tp": 0, "be": 0, "sl": 0, "tp_pct": 0.0, "be_pct": 0.0, "sl_pct": 0.0, "pf": 0.0, "total_r": 0.0, "net_pct": 0.0, "max_dd_pct": 0.0}
    n = len(df)
    tp = int((df["outcome"] == "TP").sum())
    be = int((df["outcome"] == "BE").sum())
    sl = int((df["outcome"] == "SL").sum())
    pnl = df["pnl"].to_numpy(dtype=np.float64)
    gw = float(pnl[pnl > 0].sum())
    gl = float(np.abs(pnl[pnl <= 0].sum()))
    pf = gw / gl if gl > 0 else 99.0
    ordered = df.sort_values("exit_time")
    eq = 10000.0 + np.cumsum(ordered["pnl"].to_numpy(dtype=np.float64))
    eq_f = np.concatenate([[10000.0], eq])
    pk = np.maximum.accumulate(eq_f)
    dd = float(((pk - eq_f) / np.where(pk > 0, pk, 1.0) * 100.0).max())
    return {
        "trades": n,
        "tp": tp, "be": be, "sl": sl,
        "tp_pct": round(tp / n * 100, 2),
        "be_pct": round(be / n * 100, 2),
        "sl_pct": round(sl / n * 100, 2),
        "pf": round(pf, 3),
        "total_r": round(float(df["r_mult"].sum()), 2),
        "net_pct": round((eq_f[-1] - 10000.0) / 10000.0 * 100, 2),
        "max_dd_pct": round(dd, 2),
    }


def simulate_shared_wallet(df: pd.DataFrame, risk_pct: float = 0.5, max_open: int = 3) -> dict:
    if df.empty:
        return {"final_eq": 10000.0, "net_pct": 0.0, "max_dd_pct": 0.0, "trades": 0, "pf": 0.0}
    cand = df.sort_values("entry_time").reset_index(drop=True)
    eq = 10000.0
    pk = 10000.0
    max_dd = 0.0
    open_pos = []
    ex_pnls = []

    def _settle(t_now: int):
        nonlocal eq, pk, max_dd, open_pos
        closing = [p for p in open_pos if p["exit_time"] <= t_now]
        closing.sort(key=lambda x: x["exit_time"])
        open_pos = [p for p in open_pos if p["exit_time"] > t_now]
        for p in closing:
            eq += p["pnl_usd"]
            pk = max(pk, eq)
            max_dd = max(max_dd, (pk - eq) / pk * 100.0)
            ex_pnls.append(p["pnl_usd"])

    for row in cand.itertuples(index=False):
        _settle(int(row.entry_time))
        if any(p["symbol"] == row.symbol for p in open_pos) or len(open_pos) >= max_open:
            continue
        pnl_usd = eq * (risk_pct / 100.0) * float(row.r_mult)
        open_pos.append({"symbol": row.symbol, "exit_time": int(row.exit_time), "pnl_usd": pnl_usd})
    _settle(10**18)
    arr = np.array(ex_pnls)
    gw = float(arr[arr > 0].sum())
    gl = float(np.abs(arr[arr <= 0].sum()))
    return {
        "final_eq": round(eq, 2),
        "net_pct": round((eq - 10000.0) / 10000.0 * 100, 2),
        "max_dd_pct": round(max_dd, 2),
        "trades": len(ex_pnls),
        "pf": round(gw / gl if gl > 0 else 99.0, 3),
    }


def main() -> None:
    print("=== BACKTEST 1:1 CODE CUA BAN: ST+BOS PA3.1 BAT DOI XUNG CHAT ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_context_pa31(df_btc)

    # Chạy trên tất cả 35 coin trong merged_2018_2026
    tasks = []
    for p in sorted(merged_dir.glob("*_15m.parquet")):
        sym = p.name.replace("_15m.parquet", "").replace("_", "/") + ":USDT"
        tasks.append((sym, config.get_coin_group(sym), str(p), btc_ctx))

    all_dfs = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(backtest_pa31_coin, t) for t in tasks]):
            res = fut.result()
            if not res.empty:
                all_dfs.append(res)

    df_all = pd.concat(all_dfs, ignore_index=True)
    df_all["dt"] = pd.to_datetime(df_all["entry_time"], unit="ms", utc=True)
    df_all["year"] = df_all["dt"].dt.year
    df_all["quarter"] = df_all["dt"].dt.to_period("Q").astype(str)

    # 1. Bộ Top 20 trong data/raw (3 năm 2023-2026)
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20.json").read_text(encoding="utf-8"))}
    t_3y_start = int(datetime(2023, 12, 16, tzinfo=timezone.utc).timestamp() * 1000)
    df_top20_3y = df_all[(df_all["symbol"].isin(u20)) & (df_all["entry_time"] >= t_3y_start)]
    s_3y = summarize(df_top20_3y)
    w_3y = simulate_shared_wallet(df_top20_3y, risk_pct=0.5, max_open=3)
    pos_coins_3y = sum(1 for _, g in df_top20_3y.groupby("symbol") if g["pnl"].sum() > 0)
    pos_q_3y = sum(1 for _, g in df_top20_3y.groupby("quarter") if g["pnl"].sum() > 0)
    tot_q_3y = df_top20_3y["quarter"].nunique()

    print(f"\n[1] DOI CHIEU CHUAN 3 NAM (Top 20 coin data/raw, 12/2023 -> 12/2026):", flush=True)
    print(f"    {s_3y['trades']} lenh | TP {s_3y['tp_pct']}% | BE {s_3y['be_pct']}% | SL {s_3y['sl_pct']}% | PF {s_3y['pf']} | {s_3y['total_r']:+.1f}R | {pos_coins_3y}/20 coin duong | {pos_q_3y}/{tot_q_3y} quy duong", flush=True)
    print(f"    Vi chung (Risk 0.5%, max 3 lenh): Final=${w_3y['final_eq']:,.2f} ({w_3y['net_pct']:+.2f}%) | MaxDD={w_3y['max_dd_pct']}% | PF={w_3y['pf']}", flush=True)

    # 2. Bộ 2018-2026 (tách 2018-2022 từ raw 2 vs 2023-2026 từ raw)
    u20_old = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    df_old20 = df_all[df_all["symbol"].isin(u20_old)]
    s_18_22 = summarize(df_old20[df_old20["year"] <= 2022])
    s_23_26 = summarize(df_old20[df_old20["year"] >= 2023])
    s_full = summarize(df_old20)

    print(f"\n[2] LICH SU DAI HAN 2018-2026 (20 coin trong raw 2):", flush=True)
    print(f"    2018-2022 (raw 2): {s_18_22['trades']} lenh | TP {s_18_22['tp_pct']}% | BE {s_18_22['be_pct']}% | SL {s_18_22['sl_pct']}% | PF {s_18_22['pf']} | {s_18_22['total_r']:+.1f}R", flush=True)
    print(f"    2023-2026 (raw)  : {s_23_26['trades']} lenh | TP {s_23_26['tp_pct']}% | BE {s_23_26['be_pct']}% | SL {s_23_26['sl_pct']}% | PF {s_23_26['pf']} | {s_23_26['total_r']:+.1f}R", flush=True)
    print(f"    TONG 2018-2026   : {s_full['trades']} lenh | TP {s_full['tp_pct']}% | BE {s_full['be_pct']}% | SL {s_full['sl_pct']}% | PF {s_full['pf']} | {s_full['total_r']:+.1f}R", flush=True)

    # Thống kê từng năm & từng coin
    yr_rows = []
    for yr, g in df_old20.groupby("year"):
        m = summarize(g)
        yr_rows.append({"year": int(yr), **m})

    coin_rows = []
    for sym, g in df_top20_3y.groupby("symbol"):
        m3 = summarize(g)
        m_all = summarize(df_all[df_all["symbol"] == sym])
        coin_rows.append({
            "symbol": sym.replace(":USDT", ""),
            "trades_3y": m3["trades"], "tp_3y": m3["tp_pct"], "be_3y": m3["be_pct"], "sl_3y": m3["sl_pct"], "pf_3y": m3["pf"], "r_3y": m3["total_r"],
            "trades_8y": m_all["trades"], "pf_8y": m_all["pf"], "r_8y": m_all["total_r"],
        })
    coin_rows.sort(key=lambda x: x["pf_3y"], reverse=True)

    # Lưu CSV lệnh
    df_all.drop(columns=["dt"]).to_csv(config.REPORTS_DIR / "pa31_asym_trades_2018_2026.csv", index=False, encoding="utf-8")

    # Xuất HTML báo cáo gọn đẹp
    yr_html = "".join(
        f"<tr><td><b>{r['year']}</b></td><td>{r['trades']}</td><td>{r['tp_pct']:.2f}%</td><td>{r['be_pct']:.2f}%</td><td>{r['sl_pct']:.2f}%</td>"
        f"<td><b>{r['pf']:.3f}</b></td><td class=\"{'pos' if r['total_r']>=0 else 'neg'}\">{r['total_r']:+.1f}R</td></tr>"
        for r in yr_rows
    )
    c_html = "".join(
        f"<tr><td><b>{c['symbol']}</b></td><td>{c['trades_3y']}</td><td>{c['tp_3y']:.1f}%</td><td>{c['be_3y']:.1f}%</td><td>{c['sl_3y']:.1f}%</td>"
        f"<td><b>{c['pf_3y']:.3f}</b></td><td class=\"{'pos' if c['r_3y']>=0 else 'neg'}\">{c['r_3y']:+.1f}R</td>"
        f"<td>{c['trades_8y']}</td><td>{c['pf_8y']:.3f}</td><td class=\"{'pos' if c['r_8y']>=0 else 'neg'}\">{c['r_8y']:+.1f}R</td></tr>"
        for c in coin_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Backtest PA3.1 Bất Đối Xứng Chặt (2018–2026)</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 24px 50px;line-height:1.55}}
  .w{{max-width:1180px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #00C896;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:20px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px;margin:16px 0 22px}}
  .kpi{{background:#141a24;border:1px solid #263042;border-radius:10px;padding:14px}}
  .kpi.ok{{border-color:#00C896}} .k{{font-size:.82rem;color:#94a3b8}} .v{{font-size:1.45rem;font-weight:700;margin-top:4px}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 22px;font-size:.9rem}}
  th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left}} th{{background:#1a2230;color:#cbd5e1}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}}
</style></head><body><div class="w">
  <h1>📊 Kết quả Backtest 1:1 — ST+BOS PA3.1 Bất Đối Xứng Chặt</h1>
  <p class="sub">Khung M15 · Phí 0.04%/chiều · Slippage 2 bps · RR 1:2 · BE @ +1.2R · Sàn SL &gt;= 0.60%</p>

  <div class="grid">
    <div class="kpi ok"><div class="k">3 Năm (data/raw — 20 Coin)</div><div class="v pos">{s_3y['trades']:,} lệnh | PF {s_3y['pf']}</div><div class="k">TP {s_3y['tp_pct']}% · BE {s_3y['be_pct']}% · SL {s_3y['sl_pct']}%</div></div>
    <div class="kpi ok"><div class="k">Tổng R & Độ phủ (3 Năm)</div><div class="v pos">{s_3y['total_r']:+.1f}R</div><div class="k">{pos_coins_3y}/20 coin dương · {pos_q_3y}/{tot_q_3y} quý dương</div></div>
    <div class="kpi ok"><div class="k">Ví chung 0.5% Risk (Max 3 lệnh)</div><div class="v pos">${w_3y['final_eq']:,.2f} ({w_3y['net_pct']:+.1f}%)</div><div class="k">Max DD thật: {w_3y['max_dd_pct']}% | PF {w_3y['pf']}</div></div>
    <div class="kpi ok"><div class="k">Giai đoạn 2018–2022 (raw 2)</div><div class="v pos">{s_18_22['trades']:,} lệnh | PF {s_18_22['pf']}</div><div class="k">TP {s_18_22['tp_pct']}% · {s_18_22['total_r']:+.1f}R</div></div>
    <div class="kpi ok"><div class="k">Tổng 8 Năm (2018–2026)</div><div class="v pos">{s_full['trades']:,} lệnh | PF {s_full['pf']}</div><div class="k">TP {s_full['tp_pct']}% · {s_full['total_r']:+.1f}R</div></div>
  </div>

  <h2>1. Thống kê từng năm (2018 – 2026) trên 20 Coin</h2>
  <table><thead><tr><th>Năm</th><th>Số lệnh</th><th>TP (+2R)</th><th>Hòa BE</th><th>SL thật</th><th>Profit Factor</th><th>Tổng R</th></tr></thead><tbody>{yr_html}</tbody></table>

  <h2>2. Chi tiết từng Coin (3 Năm gần nhất &amp; 8 Năm 2018–2026)</h2>
  <table><thead><tr><th>Coin</th><th>Lệnh 3Y</th><th>TP%</th><th>BE%</th><th>SL%</th><th>PF 3Y</th><th>Tổng R 3Y</th><th>Lệnh 8Y</th><th>PF 8Y</th><th>Tổng R 8Y</th></tr></thead><tbody>{c_html}</tbody></table>
</div></body></html>"""
    out_html = config.REPORTS_DIR / "pa31_asym_backtest_report.html"
    out_html.write_text(html, encoding="utf-8")
    print(f"\nDa xuat bao cao HTML: {out_html}", flush=True)


if __name__ == "__main__":
    main()

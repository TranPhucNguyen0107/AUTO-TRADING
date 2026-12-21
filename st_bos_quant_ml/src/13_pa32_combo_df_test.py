"""
Kiểm định tổ hợp kết hợp 2 cơ chế đột phá trên 8 năm (2018–2026, 20 coin):
  - D: Đặt SL theo Đáy/Đỉnh Swing Pivot gần nhất (PF 1.198, dương cả Bull/Bear/Sideway)
  - F: Volume >= 1.2x + Thân nến >= 45% + Chặn đu đỉnh (SL <= 2.2%) + Trailing ST (9/9 năm dương)
  - Bỏ lọc BTC 1H (đã chứng minh bỏ sót +86.4R lệnh ngon, đặc biệt +165R năm Bear)

So sánh 5 tổ hợp trực diện theo:
  - Tổng 8 năm (PF, Tổng R, Số năm dương / 9)
  - Từng chế độ thị trường: BULL (20,21,24,25) | BEAR (18,22,26) | SIDEWAY (19,23)
  - Từng năm chi tiết (2018..2026) & Mô phỏng Ví chung $10,000 (Risk 0.5%, max 3 lệnh, max 2 cùng chiều)
Xuất báo cáo HTML: reports/pa32_all_weather_report.html
"""
from __future__ import annotations

import importlib.util
import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config

_spec = importlib.util.spec_from_file_location("diag12", ROOT / "src" / "12_pa31_deep_diagnosis_bull_bear.py")
_d12 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_d12)

build_btc_ctx = _d12.build_btc_ctx
regime_stats = _d12.regime_stats
BULL_YEARS = _d12.BULL_YEARS
BEAR_YEARS = _d12.BEAR_YEARS
SIDE_YEARS = _d12.SIDE_YEARS

from src.indicators import compute_adx, compute_atr, compute_pivots, compute_supertrend, tv_ema
from src.v2_engine import resample_ohlcv

COMMISSION = 0.0004
SLIPPAGE_BPS = 2.0


def _slip(price: float, side: int, is_entry: bool) -> float:
    s = price * (SLIPPAGE_BPS / 10000.0)
    buy_act = (side == 1 and is_entry) or (side == -1 and not is_entry)
    return price + s if buy_act else max(price - s, 1e-12)


def run_combo_coin(args: tuple[str, str, pd.DataFrame, dict]) -> pd.DataFrame:
    sym, p_str, btc_ctx, cfg = args
    df = pd.read_parquet(p_str).sort_values("timestamp").reset_index(drop=True)
    if len(df) < 500:
        return pd.DataFrame()

    m = pd.merge_asof(df[["timestamp"]], btc_ctx, on="timestamp", direction="backward")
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

    use_btc4h = bool(cfg.get("use_btc4h", False))
    use_adx_wick = bool(cfg.get("use_adx_wick", False))
    use_vol_body = bool(cfg.get("use_vol_body", True))
    min_sl_pct = float(cfg.get("min_sl_pct", 0.40))
    max_sl_pct = float(cfg.get("max_sl_pct", 2.50))
    exit_mode = cfg.get("exit_mode", "trail_st")   # "trail_st" | "fixed"
    rr_ratio = float(cfg.get("rr_ratio", 2.0))
    sl_buf = float(cfg.get("sl_buf", 0.10))

    last_sh, sh_broken = np.nan, True
    last_sl, sl_broken = np.nan, True

    pend_dir = 0
    pend_sl = 0.0
    pend_tp = 0.0
    pend_risk = 0.0
    pend_qty = 0.0

    pos_side = 0
    pos_entry = 0.0
    pos_entry_ts = 0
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
        r_mult = net / (pos_risk * pos_qty) if (pos_risk * pos_qty) > 0 else 0.0
        equity += net
        trades.append({
            "symbol": sym,
            "side": 1 if pos_side == 1 else -1,
            "entry_time": pos_entry_ts,
            "exit_time": int(ts[bar_idx]),
            "r_mult": r_mult,
            "pnl": net,
            "outcome": reason,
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
            pend_dir = 0
            filled = True

        if pos_side == 1:
            if lo[i] <= pos_sl:
                ex_p = _slip(min(op[i], pos_sl) if not filled else pos_sl, 1, is_entry=False)
                _close(i, ex_p, "Trail/BE" if pos_be_done else "SL")
            elif exit_mode == "fixed" and hi[i] >= pos_tp:
                ex_p = max(op[i], pos_tp) if not filled else pos_tp
                _close(i, ex_p, "TP")
        elif pos_side == -1:
            if hi[i] >= pos_sl:
                ex_p = _slip(max(op[i], pos_sl) if not filled else pos_sl, -1, is_entry=False)
                _close(i, ex_p, "Trail/BE" if pos_be_done else "SL")
            elif exit_mode == "fixed" and lo[i] <= pos_tp:
                ex_p = min(op[i], pos_tp) if not filled else pos_tp
                _close(i, ex_p, "TP")

        st_bull = st_dir[i] < 0
        st_bear = st_dir[i] > 0

        if pos_side == 1 and exit_mode == "trail_st" and pos_risk > 0:
            if not pos_be_done and hi[i] >= pos_entry + pos_risk * 1.2:
                pos_sl = max(pos_sl, pos_entry)
                pos_be_done = True
            if pos_be_done and st_bull and not np.isnan(st_val[i]):
                pos_sl = max(pos_sl, st_val[i] - atr10[i] * sl_buf)
        elif pos_side == -1 and exit_mode == "trail_st" and pos_risk > 0:
            if not pos_be_done and lo[i] <= pos_entry - pos_risk * 1.2:
                pos_sl = min(pos_sl, pos_entry)
                pos_be_done = True
            if pos_be_done and st_bear and not np.isnan(st_val[i]):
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
            if np.isnan(atr10[i]) or atr10[i] <= 0 or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(h4_e[i]) or np.isnan(b4_v[i]) or np.isnan(b4_c[i]) or np.isnan(m15_vol[i]) or np.isnan(adx[i]):
                continue

            l_core = (cl[i] > ema200[i]) and (h4_c[i] > h4_e[i]) and st_bull and bull_bos
            s_core = (cl[i] < ema200[i]) and (h4_c[i] < h4_e[i]) and st_bear and bear_bos
            if not (l_core or s_core):
                continue

            side = 1 if l_core else -1
            br = max(hi[i] - lo[i], 1e-12)
            body_r = abs(cl[i] - op[i]) / br
            opp_w = ((hi[i] - max(op[i], cl[i])) if side == 1 else (min(op[i], cl[i]) - lo[i])) / br

            if use_btc4h:
                b4_ok = ((b4_v[i] >= 1.0) and (b4_c[i] <= 50.0)) if side == 1 else ((b4_v[i] >= 1.0) and (b4_c[i] <= 45.0))
                if not b4_ok:
                    continue
            if use_adx_wick:
                if not (adx[i] >= 20.0 and opp_w <= 0.40 and m15_vol[i] >= 0.85):
                    continue
            if use_vol_body:
                if not (vol_r20[i] >= 1.20 and body_r >= 0.45):
                    continue

            # Swing Pivot SL (Cơ chế D)
            piv_sl = last_sl if side == 1 else last_sh
            if np.isnan(piv_sl):
                continue
            sl_p = (piv_sl - atr10[i] * sl_buf) if side == 1 else (piv_sl + atr10[i] * sl_buf)
            sl_dist = (cl[i] - sl_p) if side == 1 else (sl_p - cl[i])
            sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0 else 0.0

            if sl_dist > 1e-9 and (min_sl_pct <= sl_pct <= max_sl_pct) and equity > 0:
                tp_p = (cl[i] + sl_dist * rr_ratio) if side == 1 else (cl[i] - sl_dist * rr_ratio)
                qty = min((equity * 0.01) / sl_dist, (equity * 10.0) / cl[i])
                if qty > 0:
                    pend_dir = side
                    pend_sl = sl_p
                    pend_tp = tp_p
                    pend_risk = sl_dist
                    pend_qty = qty

    return pd.DataFrame(trades)


def sim_wallet(df: pd.DataFrame, risk_pct: float = 0.5, max_open: int = 3, max_same: int = 2) -> dict:
    cand = df.sort_values("entry_time").reset_index(drop=True)
    eq, pk, max_dd = 10000.0, 10000.0, 0.0
    open_pos, pnls = [], []

    def _settle(t_now: int):
        nonlocal eq, pk, max_dd, open_pos
        closing = [p for p in open_pos if p["exit_time"] <= t_now]
        closing.sort(key=lambda x: x["exit_time"])
        open_pos = [p for p in open_pos if p["exit_time"] > t_now]
        for p in closing:
            eq += p["pnl_usd"]
            pk = max(pk, eq)
            max_dd = max(max_dd, (pk - eq) / pk * 100.0)
            pnls.append(p["pnl_usd"])

    for r in cand.itertuples(index=False):
        _settle(int(r.entry_time))
        if any(p["symbol"] == r.symbol for p in open_pos) or len(open_pos) >= max_open:
            continue
        if sum(1 for p in open_pos if p["side"] == r.side) >= max_same:
            continue
        pnl_usd = eq * (risk_pct / 100.0) * float(r.r_mult)
        open_pos.append({"symbol": r.symbol, "side": r.side, "exit_time": int(r.exit_time), "pnl_usd": pnl_usd})
    _settle(10**18)
    arr = np.array(pnls)
    gw, gl = float(arr[arr > 0].sum()), float(np.abs(arr[arr <= 0].sum()))
    years = max((cand["exit_time"].max() - cand["entry_time"].min()) / (365.25 * 86400 * 1000), 0.1)
    cagr = ((max(eq, 1.0) / 10000.0) ** (1.0 / years) - 1.0) * 100.0
    return {
        "final_eq": round(eq, 2),
        "net_pct": round((eq - 10000.0) / 10000.0 * 100.0, 1),
        "cagr": round(cagr, 1),
        "max_dd": round(max_dd, 2),
        "trades": len(pnls),
        "pf": round(gw / gl if gl > 0 else 99.0, 3),
    }


def main() -> None:
    print("=== KIEM DINH 5 TO HOP KET HOP D (SWING SL) + F (VOL/BODY + TRAIL) TREN 8 NAM ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    coins = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_ctx(df_btc)

    combos = [
        ("Combo 1: D+F Thuần (Swing SL + Vol>=1.2x + Thân>=45% + Trail ST)", {"use_btc4h": False, "use_adx_wick": False, "use_vol_body": True, "min_sl_pct": 0.4, "max_sl_pct": 2.2, "exit_mode": "trail_st"}),
        ("Combo 2: D+F Fixed RR 1:2 (Swing SL + Vol>=1.2x + Thân>=45%)", {"use_btc4h": False, "use_adx_wick": False, "use_vol_body": True, "min_sl_pct": 0.4, "max_sl_pct": 2.2, "exit_mode": "fixed", "rr_ratio": 2.0}),
        ("Combo 3: D+F Fixed RR 1:2.5 (Swing SL + Vol>=1.2x + Thân>=45%)", {"use_btc4h": False, "use_adx_wick": False, "use_vol_body": True, "min_sl_pct": 0.4, "max_sl_pct": 2.2, "exit_mode": "fixed", "rr_ratio": 2.5}),
        ("Combo 4: D+PA3.1 (Bỏ BTC 1H, giữ BTC 4H AND + ADX/Wick + Swing SL + RR 1:2)", {"use_btc4h": True, "use_adx_wick": True, "use_vol_body": False, "min_sl_pct": 0.6, "max_sl_pct": 2.5, "exit_mode": "fixed", "rr_ratio": 2.0}),
        ("Combo 5: D+F+PA3.1 (BTC 4H AND + Vol/Body + Swing SL + Trail ST)", {"use_btc4h": True, "use_adx_wick": False, "use_vol_body": True, "min_sl_pct": 0.5, "max_sl_pct": 2.5, "exit_mode": "trail_st"}),
    ]

    results = []
    best_df = None
    best_name = ""
    best_score = -1e9

    for name, cfg in combos:
        parts = []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(run_combo_coin, (s, p, btc_ctx, cfg)) for s, p in coins]):
                r = fut.result()
                if not r.empty:
                    parts.append(r)
        df = pd.concat(parts, ignore_index=True)
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        st = regime_stats(df)
        w = sim_wallet(df, risk_pct=0.5, max_open=3, max_same=2)
        pos_y = sum(1 for _, g in df.groupby("year") if g["pnl"].sum() > 0)
        tot_y = df["year"].nunique()

        # Điểm tổng hợp All-Weather: ưu tiên dương đủ năm + PF cao + DD ví chung thấp
        score = st["all"]["pf"] * (pos_y / tot_y) * (100.0 / max(w["max_dd"], 5.0))
        if score > best_score:
            best_score = score
            best_df = df.copy()
            best_name = name

        results.append({"name": name, "pos_y": f"{pos_y}/{tot_y}", "st": st, "wallet": w})
        print(
            f"  {name}\n"
            f"    8Y: {st['all']['n']:5d} tr | WR={st['all']['wr']:4.1f}% | PF={st['all']['pf']:.3f} | {st['all']['r']:+7.1f}R | {pos_y}/{tot_y} nam duong\n"
            f"    Bull: PF={st['bull']['pf']:.2f} ({st['bull']['r']:+6.1f}R) | Bear: PF={st['bear']['pf']:.2f} ({st['bear']['r']:+6.1f}R) | Side: PF={st['side']['pf']:.2f} ({st['side']['r']:+6.1f}R)\n"
            f"    Vi chung $10k (0.5% risk, max 3): ${w['final_eq']:,.0f} ({w['net_pct']:+.1f}%, CAGR {w['cagr']:+.1f}%/nam) | MaxDD={w['max_dd']}% | PF={w['pf']}",
            flush=True,
        )

    # Thống kê từng năm (2018-2026) & từng coin cho Tổ hợp mạnh nhất
    yr_rows = []
    for yr, g in best_df.groupby("year"):
        pnl = g["pnl"].to_numpy(dtype=np.float64)
        gw, gl = float(pnl[pnl > 0].sum()), float(np.abs(pnl[pnl <= 0].sum()))
        era = "BULL" if yr in BULL_YEARS else ("BEAR" if yr in BEAR_YEARS else "SIDEWAY")
        yr_rows.append({
            "year": int(yr), "era": era, "n": len(g),
            "wr": round((pnl > 0).mean() * 100, 1),
            "pf": round(gw / gl if gl > 0 else 99.0, 3),
            "r": round(float(g["r_mult"].sum()), 1),
        })

    coin_rows = []
    for sym, g in best_df.groupby("symbol"):
        pnl = g["pnl"].to_numpy(dtype=np.float64)
        gw, gl = float(pnl[pnl > 0].sum()), float(np.abs(pnl[pnl <= 0].sum()))
        coin_rows.append({
            "sym": sym.replace(":USDT", ""), "n": len(g),
            "wr": round((pnl > 0).mean() * 100, 1),
            "pf": round(gw / gl if gl > 0 else 99.0, 3),
            "r": round(float(g["r_mult"].sum()), 1),
        })
    coin_rows.sort(key=lambda x: x["pf"], reverse=True)

    print(f"\n==> NHA VO DICH ALL-WEATHER (8 NAM): {best_name}", flush=True)
    for y in yr_rows:
        print(f"    {y['year']} ({y['era']:7s}): {y['n']:4d} tr | WR {y['wr']:4.1f}% | PF {y['pf']:.3f} | {y['r']:+6.1f}R", flush=True)

    # Xuất HTML Báo cáo
    c_html = "".join(
        f"<tr class=\"{'hl' if r['name']==best_name else ''}\"><td><b>{r['name']}</b></td><td>{r['st']['all']['n']:,}</td>"
        f"<td><b>{r['st']['all']['pf']:.3f}</b> ({r['st']['all']['r']:+.1f}R)</td><td><b>{r['pos_y']}</b></td>"
        f"<td class=\"pos\">PF {r['st']['bull']['pf']:.2f} ({r['st']['bull']['r']:+.0f}R)</td>"
        f"<td class=\"pos\">PF {r['st']['bear']['pf']:.2f} ({r['st']['bear']['r']:+.0f}R)</td>"
        f"<td class=\"{'pos' if r['st']['side']['r']>=0 else 'neg'}\">PF {r['st']['side']['pf']:.2f} ({r['st']['side']['r']:+.0f}R)</td>"
        f"<td><b>${r['wallet']['final_eq']:,.0f}</b> ({r['wallet']['cagr']:+.1f}%/y) | DD <b>{r['wallet']['max_dd']}%</b></td></tr>"
        for r in results
    )
    y_html = "".join(
        f"<tr><td><b>{y['year']}</b></td><td>{y['era']}</td><td>{y['n']:,}</td><td>{y['wr']:.1f}%</td>"
        f"<td><b>{y['pf']:.3f}</b></td><td class=\"{'pos' if y['r']>=0 else 'neg'}\">{y['r']:+.1f}R</td></tr>"
        for y in yr_rows
    )
    cn_html = "".join(
        f"<tr><td><b>{c['sym']}</b></td><td>{c['n']:,}</td><td>{c['wr']:.1f}%</td><td><b>{c['pf']:.3f}</b></td>"
        f"<td class=\"{'pos' if c['r']>=0 else 'neg'}\">{c['r']:+.1f}R</td></tr>"
        for c in coin_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Bảng Thống kê Tổ hợp D+F All-Weather (8 Năm: 2018–2026)</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 24px 50px;line-height:1.55}}
  .w{{max-width:1280px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #00C896;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:20px}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 22px;font-size:.88rem}}
  th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left}} th{{background:#1a2230;color:#cbd5e1}}
  tr.hl{{background:rgba(0,200,150,0.16)}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}}
</style></head><body><div class="w">
  <h1>🏆 Bảng Thống kê Tổ hợp D + F All-Weather (8 Năm: 2018 – 2026)</h1>
  <p class="sub">20 Coin Bitget Futures · Khung M15 · Phí 0.04%/chiều + 2 bps · Nhà vô địch: <b>{best_name}</b></p>

  <h2>1. So sánh 5 Tổ hợp Kết hợp D (Swing Pivot SL) + F (Volume/Thân nến + Trailing ST)</h2>
  <table><thead><tr><th>Tổ hợp</th><th>Lệnh 8Y</th><th>Tổng 8Y</th><th>Năm dương</th><th>Năm BULL</th><th>Năm BEAR</th><th>Năm SIDEWAY</th><th>Ví chung $10k (0.5% Risk, Max 3)</th></tr></thead><tbody>{c_html}</tbody></table>

  <h2>2. Thống kê Từng Năm (2018 – 2026) của Nhà vô địch: {best_name}</h2>
  <table><thead><tr><th>Năm</th><th>Chế độ</th><th>Số lệnh</th><th>Win Rate</th><th>Profit Factor</th><th>Tổng R</th></tr></thead><tbody>{y_html}</tbody></table>

  <h2>3. Thống kê Từng Coin (8 Năm: 2018 – 2026) của Nhà vô địch</h2>
  <table><thead><tr><th>Coin</th><th>Số lệnh 8Y</th><th>Win Rate</th><th>Profit Factor</th><th>Tổng R 8Y</th></tr></thead><tbody>{cn_html}</tbody></table>
</div></body></html>"""
    out = config.REPORTS_DIR / "pa32_all_weather_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"\nDa xuat bao cao HTML: {out}", flush=True)


if __name__ == "__main__":
    main()

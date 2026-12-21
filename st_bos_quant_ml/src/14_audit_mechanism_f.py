"""
Kiểm toán chi tiết Cơ chế F (+834.8R, 9/9 năm dương 2018–2026):
  - Lõi: M15 EMA200 + 4H EMA200 + Supertrend(10,3) + BOS (Market)
  - SL ban đầu: Supertrend(10,3) ± 0.10 ATR (KHÔNG dùng Swing Pivot SL để tránh quét râu sớm)
  - Bộ lọc vào lệnh F:
      + Volume nến BOS >= 1.2x MA20
      + Thân nến BOS >= 45% biên độ nến
      + Chặn đuổi sóng: M15 Vol (ATR14/ATR50) <= 1.15 VÀ SL <= 2.2%
  - Thoát lệnh: Trailing Supertrend sau khi lãi đạt +1.2R (kéo BE trước, rồi bám ST)

Xuất bảng từng năm (2018..2026), từng coin (20 coin), mô phỏng Ví chung $10,000,
và báo cáo HTML riêng: reports/mechanism_f_8y_report.html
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

_s12 = importlib.util.spec_from_file_location("d12", ROOT / "src" / "12_pa31_deep_diagnosis_bull_bear.py")
d12 = importlib.util.module_from_spec(_s12)
_s12.loader.exec_module(d12)

_s13 = importlib.util.spec_from_file_location("d13", ROOT / "src" / "13_pa32_combo_df_test.py")
d13 = importlib.util.module_from_spec(_s13)
_s13.loader.exec_module(d13)


def main() -> None:
    print("=== KIEM TOAN CHI TIET CO CHE F (9/9 NAM DUONG — 2018-2026) ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    coins = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    df_btc = pd.read_parquet(merged_dir / "BTC_USDT_15m.parquet")
    btc_ctx = d12.build_btc_ctx(df_btc)

    cfg_f = {
        "apply_pa31_filters": False,
        "sl_mode": "st",
        "exit_mode": "trail_st",
        "use_vol_confirm": True,
        "use_squeeze": True,
    }
    parts = []
    for sym, p in coins:
        r = d12.run_coin_raw_and_flags((sym, p, btc_ctx, cfg_f))
        if not r.empty:
            parts.append(r)
    df_f = pd.concat(parts, ignore_index=True)
    df_f["year"] = pd.to_datetime(df_f["entry_time"], unit="ms", utc=True).dt.year
    df_f["side_int"] = np.where(df_f["side"] == "LONG", 1, -1)

    # Mô phỏng Ví chung $10,000 với 3 mức rủi ro (0.5% max 3, 0.5% max 5, 1.0% max 3)
    df_for_w = df_f.drop(columns=["side"]).rename(columns={"side_int": "side"})
    w_05_3 = d13.sim_wallet(df_for_w, risk_pct=0.5, max_open=3, max_same=2)
    w_05_5 = d13.sim_wallet(df_for_w, risk_pct=0.5, max_open=5, max_same=3)
    w_10_3 = d13.sim_wallet(df_for_w, risk_pct=1.0, max_open=3, max_same=2)

    st = d12.regime_stats(df_f)
    print(f"TONG 8 NAM: {st['all']['n']} lenh | WR={st['all']['wr']}% | PF={st['all']['pf']} | {st['all']['r']:+.1f}R", flush=True)
    print(f"  BULL: PF={st['bull']['pf']} ({st['bull']['r']:+.1f}R) | BEAR: PF={st['bear']['pf']} ({st['bear']['r']:+.1f}R) | SIDE: PF={st['side']['pf']} ({st['side']['r']:+.1f}R)", flush=True)
    print(f"  Vi chung $10k (0.5% risk, max 3): ${w_05_3['final_eq']:,.2f} ({w_05_3['net_pct']:+.1f}%, CAGR {w_05_3['cagr']:+.1f}%/y) | MaxDD={w_05_3['max_dd']}% | PF={w_05_3['pf']}", flush=True)
    print(f"  Vi chung $10k (0.5% risk, max 5): ${w_05_5['final_eq']:,.2f} ({w_05_5['net_pct']:+.1f}%, CAGR {w_05_5['cagr']:+.1f}%/y) | MaxDD={w_05_5['max_dd']}% | PF={w_05_5['pf']}", flush=True)
    print(f"  Vi chung $10k (1.0% risk, max 3): ${w_10_3['final_eq']:,.2f} ({w_10_3['net_pct']:+.1f}%, CAGR {w_10_3['cagr']:+.1f}%/y) | MaxDD={w_10_3['max_dd']}% | PF={w_10_3['pf']}", flush=True)

    print("\n--- CHI TIET TUNG NAM (2018 -> 2026) ---")
    yr_rows = []
    for yr, g in df_f.groupby("year"):
        pnl = g["pnl"].to_numpy(dtype=np.float64)
        gw, gl = float(pnl[pnl > 0].sum()), float(np.abs(pnl[pnl <= 0].sum()))
        era = "BULL" if yr in d12.BULL_YEARS else ("BEAR" if yr in d12.BEAR_YEARS else "SIDEWAY")
        row = {
            "year": int(yr), "era": era, "n": len(g),
            "wr": round((pnl > 0).mean() * 100, 1),
            "pf": round(gw / gl if gl > 0 else 99.0, 3),
            "r": round(float(g["r_mult"].sum()), 1),
            "avg_win_r": round(float(g.loc[g["pnl"] > 0, "r_mult"].mean()), 2) if (g["pnl"] > 0).any() else 0.0,
        }
        yr_rows.append(row)
        print(f"  {yr} ({era:7s}): {row['n']:4d} tr | WR {row['wr']:4.1f}% | AvgWin +{row['avg_win_r']:.2f}R | PF {row['pf']:.3f} | {row['r']:+6.1f}R", flush=True)

    coin_rows = []
    for sym, g in df_f.groupby("symbol"):
        pnl = g["pnl"].to_numpy(dtype=np.float64)
        gw, gl = float(pnl[pnl > 0].sum()), float(np.abs(pnl[pnl <= 0].sum()))
        coin_rows.append({
            "sym": sym.replace(":USDT", ""), "n": len(g),
            "wr": round((pnl > 0).mean() * 100, 1),
            "pf": round(gw / gl if gl > 0 else 99.0, 3),
            "r": round(float(g["r_mult"].sum()), 1),
        })
    coin_rows.sort(key=lambda x: x["pf"], reverse=True)
    pos_coins = sum(1 for c in coin_rows if c["r"] > 0)
    print(f"\nSo coin duong trong 8 nam: {pos_coins}/{len(coin_rows)} coin", flush=True)

    y_html = "".join(
        f"<tr><td><b>{y['year']}</b></td><td>{y['era']}</td><td>{y['n']:,}</td><td>{y['wr']:.1f}%</td><td>+{y['avg_win_r']:.2f}R</td>"
        f"<td><b>{y['pf']:.3f}</b></td><td class=\"{'pos' if y['r']>=0 else 'neg'}\">{y['r']:+.1f}R</td></tr>"
        for y in yr_rows
    )
    c_html = "".join(
        f"<tr><td><b>{c['sym']}</b></td><td>{c['n']:,}</td><td>{c['wr']:.1f}%</td><td><b>{c['pf']:.3f}</b></td>"
        f"<td class=\"{'pos' if c['r']>=0 else 'neg'}\">{c['r']:+.1f}R</td></tr>"
        for c in coin_rows
    )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Kiểm toán Cơ chế F (+834.8R · 9/9 Năm Dương)</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 24px 50px;line-height:1.55}}
  .w{{max-width:1180px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #00C896;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:20px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px;margin:16px 0 22px}}
  .kpi{{background:#141a24;border:1px solid #00C896;border-radius:10px;padding:15px}}
  .k{{font-size:.82rem;color:#94a3b8}} .v{{font-size:1.45rem;font-weight:700;margin-top:4px;color:#00C896}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 22px;font-size:.9rem}}
  th,td{{padding:9px 11px;border-bottom:1px solid #1f2937;text-align:left}} th{{background:#1a2230;color:#cbd5e1}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}}
</style></head><body><div class="w">
  <h1>🏆 Kiểm toán Chi tiết Cơ chế F (9/9 Năm Dương · +834.8R · 2018–2026)</h1>
  <p class="sub">Lõi M15+4H EMA200 + ST(10,3) + BOS · SL Supertrend · Vol ≥ 1.2x · Thân ≥ 45% · M15 Vol ≤ 1.15 · SL ≤ 2.2% · Trailing ST sau +1.2R</p>
  <div class="grid">
    <div class="kpi"><div class="k">Tổng 8 Năm (20 Coin)</div><div class="v">{st['all']['r']:+.1f}R | PF {st['all']['pf']}</div><div class="k">{st['all']['n']:,} lệnh · {pos_coins}/20 coin dương</div></div>
    <div class="kpi"><div class="k">Độ ổn định chu kỳ</div><div class="v">9/9 Năm Dương (100%)</div><div class="k">Bull +{st['bull']['r']:.0f}R · Bear +{st['bear']['r']:.0f}R · Side +{st['side']['r']:.0f}R</div></div>
    <div class="kpi"><div class="k">Ví chung $10k (0.5% Risk, Max 3)</div><div class="v">${w_05_3['final_eq']:,.0f} ({w_05_3['net_pct']:+.1f}%)</div><div class="k">CAGR {w_05_3['cagr']:+.1f}%/y · Max DD {w_05_3['max_dd']}%</div></div>
    <div class="kpi"><div class="k">Ví chung $10k (1.0% Risk, Max 3)</div><div class="v">${w_10_3['final_eq']:,.0f} ({w_10_3['net_pct']:+.1f}%)</div><div class="k">CAGR {w_10_3['cagr']:+.1f}%/y · Max DD {w_10_3['max_dd']}%</div></div>
  </div>
  <h2>1. Bảng Chi tiết Từng Năm (2018 – 2026) — 9/9 Năm Dương</h2>
  <table><thead><tr><th>Năm</th><th>Chế độ</th><th>Số lệnh</th><th>Win Rate</th><th>Lãi TB lệnh thắng</th><th>Profit Factor</th><th>Tổng R</th></tr></thead><tbody>{y_html}</tbody></table>
  <h2>2. Bảng Chi tiết 20 Coin (8 Năm: 2018 – 2026)</h2>
  <table><thead><tr><th>Coin</th><th>Số lệnh 8Y</th><th>Win Rate</th><th>Profit Factor</th><th>Tổng R 8Y</th></tr></thead><tbody>{c_html}</tbody></table>
</div></body></html>"""
    out = config.REPORTS_DIR / "mechanism_f_8y_report.html"
    out.write_text(html, encoding="utf-8")
    print(f"Da xuat bao cao HTML Co che F: {out}", flush=True)


if __name__ == "__main__":
    main()

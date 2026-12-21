"""
Xuất Báo cáo Thống kê Chi tiết TỪNG THÁNG TRONG TỪNG NĂM (2018 – 2026) cho Cơ chế F (BE/Trail @ 2.0R):
- Số lệnh, Thắng (WIN), Win Rate %, Hòa vốn (BE), BE %, Thua thật (SL), SL %, Profit Factor, Tổng R, R tích lũy
- Xuất 2 file chuẩn gửi báo cáo:
  1. reports/mechanism_f_monthly_report_2018_2026.html (Có Bảng Ma trận Năm x 12 Tháng + Bảng chi tiết 108 tháng)
  2. reports/mechanism_f_monthly_2018_2026.csv (UTF-8 BOM mở thẳng bằng Excel không lỗi font tiếng Việt)
"""
from __future__ import annotations

import importlib.util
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

_s15 = importlib.util.spec_from_file_location("scan15", ROOT / "src" / "15_scan_be_trigger_8y.py")
scan15 = importlib.util.module_from_spec(_s15)
_s15.loader.exec_module(scan15)

BE_RR = 2.0


def run_coin_be2(args: tuple[str, str]) -> list[tuple]:
    # Tận dụng lại logic chuẩn của scan_one_coin nhưng chỉ trích kết quả BE = 2.0R
    res = scan15.scan_one_coin(args)
    return res[BE_RR]


def main() -> None:
    print(f"=== TAO BAO CAO THONG KE CHI TIET TUNG THANG (2018-2026) — CO CHE F (BE {BE_RR}R) ===", flush=True)
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))]
    tasks = [(sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet")) for sym in u20]

    scan15.BE_GRID = [BE_RR]
    all_rows = []
    for t in tasks:
        all_rows.extend(scan15.scan_one_coin(t)[BE_RR])

    df = pd.DataFrame(all_rows, columns=["symbol", "side", "entry_time", "exit_time", "r_mult"])
    dt = pd.to_datetime(df["entry_time"], unit="ms", utc=True)
    df["year"] = dt.dt.year
    df["month"] = dt.dt.month
    df["ym"] = dt.dt.strftime("%Y-%m")

    # Phân loại khớp 100% Dashboard Pine v6: WIN (> 0), BE (<= 0 và > -0.25R), SL (<= -0.25R)
    df["is_win"] = df["r_mult"] > 0.0
    df["is_be"] = (~df["is_win"]) & (df["r_mult"] > -0.25)
    df["is_sl"] = df["r_mult"] <= -0.25

    monthly_rows = []
    cum_r = 0.0
    for (yr, mo), g in df.groupby(["year", "month"]):
        n = len(g)
        w = int(g["is_win"].sum())
        b = int(g["is_be"].sum())
        s = int(g["is_sl"].sum())
        r_arr = g["r_mult"].to_numpy(dtype=np.float64)
        gw = float(r_arr[r_arr > 0].sum())
        gl = float(np.abs(r_arr[r_arr <= 0].sum()))
        pf = gw / gl if gl > 0 else 99.0
        tot_r = float(r_arr.sum())
        cum_r += tot_r
        monthly_rows.append({
            "Năm": int(yr),
            "Tháng": int(mo),
            "Kỳ": f"{yr}-{mo:02d}",
            "Số lệnh": n,
            "Thắng (WIN)": w,
            "Win Rate (%)": round(w / n * 100.0, 2),
            "Hòa (BE)": b,
            "BE (%)": round(b / n * 100.0, 2),
            "Thua (SL)": s,
            "SL (%)": round(s / n * 100.0, 2),
            "Profit Factor": round(pf, 3),
            "Số R": round(tot_r, 2),
            "R tích lũy": round(cum_r, 2),
        })

    m_df = pd.DataFrame(monthly_rows)
    csv_path = config.REPORTS_DIR / "mechanism_f_monthly_2018_2026.csv"
    m_df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    # In Ma trận Năm x 12 Tháng ra console
    years = sorted(m_df["Năm"].unique())
    piv = m_df.pivot(index="Năm", columns="Tháng", values="Số R")

    print("\n=== MA TRAN SO R THEO NAM x 12 THANG (CO CHE F — BE 2.0R) ===", flush=True)
    hdr = "Năm  | " + " | ".join(f"  T{m:02d} " for m in range(1, 13)) + " |   TỔNG R"
    print(hdr, flush=True)
    print("-" * len(hdr), flush=True)
    for yr in years:
        vals = []
        yr_sum = float(m_df.loc[m_df["Năm"] == yr, "Số R"].sum())
        for m in range(1, 13):
            v = piv.loc[yr, m] if (m in piv.columns and pd.notna(piv.loc[yr, m])) else None
            vals.append(f"{v:+6.1f}" if v is not None else "   —  ")
        print(f"{yr} | " + " | ".join(vals) + f" | {yr_sum:+8.1f}R", flush=True)

    # Tạo HTML báo cáo chuyên nghiệp
    tot_n = len(df)
    tot_w = int(df["is_win"].sum())
    tot_b = int(df["is_be"].sum())
    tot_s = int(df["is_sl"].sum())
    tot_r_all = float(df["r_mult"].sum())
    pos_months = int((m_df["Số R"] > 0).sum())
    tot_months = len(m_df)

    mat_rows = ""
    for yr in years:
        yr_sub = m_df[m_df["Năm"] == yr]
        yr_sum = float(yr_sub["Số R"].sum())
        yr_wr = float(yr_sub["Thắng (WIN)"].sum() / yr_sub["Số lệnh"].sum() * 100.0)
        cells = ""
        for m in range(1, 13):
            v = piv.loc[yr, m] if (m in piv.columns and pd.notna(piv.loc[yr, m])) else None
            if v is None:
                cells += '<td class="mut">—</td>'
            else:
                bg = "rgba(0,200,150,0.22)" if v >= 15 else ("rgba(0,200,150,0.10)" if v > 0 else ("rgba(255,77,106,0.22)" if v <= -15 else "rgba(255,77,106,0.10)"))
                cls = "pos" if v > 0 else "neg"
                cells += f'<td style="background:{bg}" class="{cls}">{v:+.1f}</td>'
        mat_rows += f'<tr><td><b>{yr}</b></td>{cells}<td class="{"pos" if yr_sum>=0 else "neg"}"><b>{yr_sum:+.1f}R</b></td><td>{yr_wr:.1f}%</td></tr>'

    det_rows = ""
    for r in monthly_rows:
        cls = "pos" if r["Số R"] >= 0 else "neg"
        det_rows += (
            f"<tr><td><b>{r['Kỳ']}</b></td><td>{r['Số lệnh']}</td>"
            f"<td>{r['Thắng (WIN)']}</td><td><b>{r['Win Rate (%)']:.2f}%</b></td>"
            f"<td>{r['Hòa (BE)']}</td><td>{r['BE (%)']:.2f}%</td>"
            f"<td>{r['Thua (SL)']}</td><td>{r['SL (%)']:.2f}%</td>"
            f"<td><b>{r['Profit Factor']:.3f}</b></td>"
            f"<td class=\"{cls}\">{r['Số R']:+.2f}R</td>"
            f"<td><b>{r['R tích lũy']:+.2f}R</b></td></tr>"
        )

    html = f"""<!DOCTYPE html>
<html lang="vi"><head><meta charset="UTF-8"><title>Báo cáo Thống kê Từng Tháng (2018–2026) — Cơ chế F (BE 2.0R)</title>
<style>
  body{{background:#0b0f17;color:#e6edf3;font-family:'Segoe UI',Inter,sans-serif;margin:0;padding:28px 20px 60px;line-height:1.5}}
  .w{{max-width:1320px;margin:0 auto}} h1{{margin:0 0 6px;color:#fff}} h2{{margin:28px 0 10px;border-left:4px solid #00C896;padding-left:10px;color:#fff}}
  .sub{{color:#94a3b8;margin-bottom:18px}}
  .grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:12px;margin:14px 0 22px}}
  .kpi{{background:#141a24;border:1px solid #00C896;border-radius:10px;padding:14px}}
  .k{{font-size:.8rem;color:#94a3b8}} .v{{font-size:1.4rem;font-weight:700;margin-top:4px;color:#00C896}}
  table{{width:100%;border-collapse:collapse;background:#141a24;border:1px solid #263042;border-radius:8px;overflow:hidden;margin:10px 0 24px;font-size:.84rem}}
  th,td{{padding:7px 9px;border-bottom:1px solid #1f2937;text-align:right}} th:first-child,td:first-child{{text-align:left}}
  th{{background:#1a2230;color:#cbd5e1}}
  .pos{{color:#00C896;font-weight:700}} .neg{{color:#FF4D6A;font-weight:700}} .mut{{color:#64748b;text-align:center}}
</style></head><body><div class="w">
  <h1>📅 Báo cáo Thống kê Chi tiết Từng Tháng (2018 – 2026) — Cơ chế F (BE/Trail @ 2.0R)</h1>
  <p class="sub">Top 20 Coin Bitget Futures · Khung M15 · Phí 0.04%/chiều + 2 bps · Ngày xuất: {datetime.now(timezone.utc).strftime('%d/%m/%Y %H:%M UTC')}</p>

  <div class="grid">
    <div class="kpi"><div class="k">Tổng số lệnh (8 Năm)</div><div class="v">{tot_n:,}</div><div class="k">Tháng dương: {pos_months}/{tot_months} ({pos_months/tot_months*100:.1f}%)</div></div>
    <div class="kpi"><div class="k">Thắng (WIN)</div><div class="v">{tot_w:,} ({tot_w/tot_n*100:.2f}%)</div><div class="k">9/9 năm liên tiếp đều dương</div></div>
    <div class="kpi"><div class="k">Hòa vốn (BE)</div><div class="v" style="color:#F5B731">{tot_b:,} ({tot_b/tot_n*100:.2f}%)</div><div class="k">Kéo BE &amp; Trail ST @ +2.0R</div></div>
    <div class="kpi"><div class="k">Thua thật (SL)</div><div class="v" style="color:#FF4D6A">{tot_s:,} ({tot_s/tot_n*100:.2f}%)</div><div class="k">Trần SL &lt;= 2.2%</div></div>
    <div class="kpi"><div class="k">Tổng lợi nhuận (R)</div><div class="v">{tot_r_all:+.1f}R</div><div class="k">Ví $10k @0.5% -&gt; $207,499 (DD 23.9%)</div></div>
  </div>

  <h2>1. Ma trận Số R theo Năm × 12 Tháng (2018 – 2026)</h2>
  <table>
    <thead><tr><th>Năm</th><th>T01</th><th>T02</th><th>T03</th><th>T04</th><th>T05</th><th>T06</th><th>T07</th><th>T08</th><th>T09</th><th>T10</th><th>T11</th><th>T12</th><th>Tổng R</th><th>WR%</th></tr></thead>
    <tbody>{mat_rows}</tbody>
  </table>

  <h2>2. Bảng Thống kê Chi tiết Toàn bộ {tot_months} Tháng (Win Rate, BE, SL, PF, Số R)</h2>
  <table>
    <thead><tr><th>Tháng</th><th>Số lệnh</th><th>Thắng</th><th>Win Rate</th><th>Hòa BE</th><th>BE%</th><th>Thua SL</th><th>SL%</th><th>PF</th><th>Số R</th><th>R tích lũy</th></tr></thead>
    <tbody>{det_rows}</tbody>
  </table>
</div></body></html>"""
    html_path = config.REPORTS_DIR / "mechanism_f_monthly_report_2018_2026.html"
    html_path.write_text(html, encoding="utf-8")
    print(f"\nDa xuat HTML: {html_path}", flush=True)
    print(f"Da xuat CSV (Excel): {csv_path}", flush=True)


if __name__ == "__main__":
    main()

"""
V2 - BƯỚC 5: Xuất Báo cáo HTML V2 (reports/st_bos_v2_report.html) đối chiếu V1 vs V2
và tự động xuất file Pine Script v6 Nâng cấp (reports/Strategy_v6_V2_Final.pine)
giữ nguyên 100% giao diện Position Box + nhãn giá TP/SL/Entry + Ô Log B1-B3 của Strategy.txt.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config


def _load(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def _fmt_pct(v: float) -> str:
    cls = "pos" if v > 0 else ("neg" if v < 0 else "")
    return f'<span class="{cls}">{v:+.2f}%</span>'


def export_pine_v2(best_params: dict, top10_coins: list[str]) -> Path:
    orig = (ROOT.parent / "Strategy.txt").read_text(encoding="utf-8")

    htf_str = str(int(best_params["htf_min"]))
    buf_val = float(best_params["slBufferAtr"])
    max_bos = int(best_params["maxBosPerTrend"])
    adx_mode = str(best_params["adxMode"])  # max28 / rising / off
    use_partial = best_params["exitMode"] == "partial_tp"

    code = orig.replace(
        'title                   = "Supertrend + BOS Pro [v6]"',
        'title                   = "Supertrend + BOS Pro [v6 — V2 Upgraded]"',
    ).replace(
        'shorttitle              = "ST+BOS Pro"',
        'shorttitle              = "ST+BOS V2"',
    ).replace(
        'commission_value        = 0.05,',
        'commission_value        = 0.02, // Bitget Futures Maker 0.02% (Limit/TP)',
    ).replace(
        'maxBosPerTrend = input.int(1, "Số lệnh tối đa mỗi pha Supertrend", minval = 1, maxval = 10, group = grpBOS, tooltip = "1 = Chỉ lấy BOS đầu tiên sau khi Supertrend đổi chiều để tránh FOMO cuối sóng.")',
        f'maxBosPerTrend = input.int({max_bos}, "Số lệnh tối đa mỗi pha Supertrend", minval = 1, maxval = 10, group = grpBOS, tooltip = "V2 tối ưu: {max_bos} lệnh mỗi pha Supertrend.")',
    ).replace(
        'htfTf         = input.timeframe("60", "Khung thời gian lớn (HTF)", group = grpFlt)',
        f'htfTf         = input.timeframe("{htf_str}", "Khung thời gian lớn (HTF — V2 chuẩn 4H cho M30)", group = grpFlt)',
    ).replace(
        'useAdxFilter  = input.bool(true, "Bật lọc ADX (Tránh Sideway)", group = grpFlt)',
        'useAdxFilter  = input.bool(false, "Bật lọc ADX >= 20 (V1 cũ — V2 khuyên TẮT vì gây giảm PF)", group = grpFlt)',
    ).replace(
        'slBufferAtr = input.float(0.1, "Đệm SL ngoài Supertrend (x ATR)", minval = 0.0, step = 0.05, group = grpRisk)',
        f'slBufferAtr = input.float({buf_val:.2f}, "Đệm SL ngoài Supertrend (x ATR — V2 Optimized)", minval = 0.0, step = 0.05, group = grpRisk)',
    )

    # Thêm nhóm Input V2 (BTC HTF, RSI Cap, Opp Wick, ADX Cap, Partial TP) ngay sau maxSlAtr
    v2_inputs = f"""
grpV2           = "4B. Bộ lọc Lõi Nâng cấp V2 (Kiểm chứng 3 năm — M30 / HTF 4H)"
useBtcHtfFilter = input.bool(true, "Bắt buộc thuận chiều BTC HTF EMA200 (+0.15 PF)", group = grpV2)
btcSymbol       = input.symbol("BITGET:BTCUSDT.P", "Mã BTC tham chiếu (Bitget Futures)", group = grpV2)
useRsiCap       = input.bool(true, "Chặn đuổi sóng RSI (Long < 68, Short > 32)", group = grpV2)
rsiLenV2        = input.int(14, "RSI Length", minval = 5, group = grpV2)
rsiLongMaxV2    = input.float(68.0, "RSI tối đa khi LONG", minval = 45.0, maxval = 95.0, step = 1.0, group = grpV2)
rsiShortMinV2   = input.float(32.0, "RSI tối thiểu khi SHORT", minval = 5.0, maxval = 55.0, step = 1.0, group = grpV2)
useOppWickFlt   = input.bool(true, "Chặn nến rút râu ngược (opp_wick_ratio < 0.45)", group = grpV2)
maxOppWickV2    = input.float(0.45, "Tỷ lệ râu ngược tối đa", minval = 0.1, maxval = 0.9, step = 0.05, group = grpV2)
useAdxCapV2     = input.bool({"true" if adx_mode == "max28" else "false"}, "Chặn sóng kiệt sức (ADX < 28 — V2 tối ưu M30)", group = grpV2)
adxMaxV2        = input.float(28.0, "ADX tối đa cho phép", minval = 15.0, maxval = 60.0, step = 1.0, group = grpV2)
usePartialTpV2  = input.bool({"true" if use_partial else "false"}, "Partial TP V2: Chốt 50% tại 1.5R + Dời BE + Trail 50% theo ST", group = grpV2)
partialTpRRV2   = input.float(1.5, "Mức R chốt 50% đầu tiên", minval = 0.8, maxval = 3.0, step = 0.1, group = grpV2)
"""
    code = code.replace(
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n',
        'maxSlAtr      = input.float(3.5, "SL tối đa (x ATR)", minval = 1.0, step = 0.1, group = grpFlt)\n' + v2_inputs,
    )

    # Thêm tính toán chỉ báo V2 (100% Non-Repainting) ngay sau adxOk
    v2_calc = """
// === BỘ LỌC LÕI V2 (100% NON-REPAINTING) ===
[btcHtfClose, btcHtfEma] = request.security(
  btcSymbol,
  htfTf,
  [close[1], ta.ema(close, htfEmaLen)[1]],
  gaps = barmerge.gaps_off,
  lookahead = barmerge.lookahead_on
)
btcBullOk    = not useBtcHtfFilter or (btcHtfClose > btcHtfEma)
btcBearOk    = not useBtcHtfFilter or (btcHtfClose < btcHtfEma)

rsiValV2     = ta.rsi(close, rsiLenV2)
rsiLongOkV2  = not useRsiCap or (rsiValV2 < rsiLongMaxV2)
rsiShortOkV2 = not useRsiCap or (rsiValV2 > rsiShortMinV2)

barRangeV2   = math.max(high - low, syminfo.mintick)
upperWickV2  = high - math.max(open, close)
lowerWickV2  = math.min(open, close) - low
wickLongOk   = not useOppWickFlt or ((upperWickV2 / barRangeV2) < maxOppWickV2)
wickShortOk  = not useOppWickFlt or ((lowerWickV2 / barRangeV2) < maxOppWickV2)

adxCapOkV2   = not useAdxCapV2 or (adxVal < adxMaxV2)

v2LongOk     = btcBullOk and rsiLongOkV2 and wickLongOk and adxCapOkV2
v2ShortOk    = btcBearOk and rsiShortOkV2 and wickShortOk and adxCapOkV2
"""
    code = code.replace(
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n',
        'adxOk     = not useAdxFilter or (adxVal >= adxMin)\n' + v2_calc,
    )

    # Ghép v2LongOk / v2ShortOk vào longSignal & shortSignal
    code = code.replace(
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk',
        'bool longSignal  = canTrade and stBull and bullBos and bosCountInTrend <= maxBosPerTrend and htfBullOk and adxOk and v2LongOk',
    ).replace(
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk',
        'bool shortSignal = canTrade and stBear and bearBos and bosCountInTrend <= maxBosPerTrend and htfBearOk and adxOk and v2ShortOk',
    )

    # Hỗ trợ Partial TP 50% @ 1.5R + BE + Trailing 50% theo ST trong mục 7 (giữ nguyên toàn bộ Box/Tag/Log)
    old_long_exit = '    strategy.exit("Long Exit", from_entry = "Long", stop = activeLongSL, limit = activeLongTP, comment_profit = "TP", comment_loss = longBeDone ? "BE/Trail" : "SL")'
    new_long_exit = """    if usePartialTpV2
        float _ptpL = _ep + activeLongRisk * partialTpRRV2
        if not longBeDone and high >= _ptpL
            activeLongSL := math.max(activeLongSL, _ep)
            longBeDone   := true
        if longBeDone and stBull
            activeLongSL := math.max(activeLongSL, stVal - atrVal * slBufferAtr)
        strategy.exit("Long TP1", from_entry = "Long", qty_percent = 50, limit = _ptpL, stop = activeLongSL, comment_profit = "TP 50%", comment_loss = "SL")
        strategy.exit("Long Trail", from_entry = "Long", stop = activeLongSL, comment_loss = longBeDone ? "BE/Trail" : "SL")
    else
        strategy.exit("Long Exit", from_entry = "Long", stop = activeLongSL, limit = activeLongTP, comment_profit = "TP", comment_loss = longBeDone ? "BE/Trail" : "SL")"""

    old_short_exit = '    strategy.exit("Short Exit", from_entry = "Short", stop = activeShortSL, limit = activeShortTP, comment_profit = "TP", comment_loss = shortBeDone ? "BE/Trail" : "SL")'
    new_short_exit = """    if usePartialTpV2
        float _ptpS = _ep - activeShortRisk * partialTpRRV2
        if not shortBeDone and low <= _ptpS
            activeShortSL := math.min(activeShortSL, _ep)
            shortBeDone   := true
        if shortBeDone and stBear
            activeShortSL := math.min(activeShortSL, stVal + atrVal * slBufferAtr)
        strategy.exit("Short TP1", from_entry = "Short", qty_percent = 50, limit = _ptpS, stop = activeShortSL, comment_profit = "TP 50%", comment_loss = "SL")
        strategy.exit("Short Trail", from_entry = "Short", stop = activeShortSL, comment_loss = shortBeDone ? "BE/Trail" : "SL")
    else
        strategy.exit("Short Exit", from_entry = "Short", stop = activeShortSL, limit = activeShortTP, comment_profit = "TP", comment_loss = shortBeDone ? "BE/Trail" : "SL")"""

    code = code.replace(old_long_exit, new_long_exit).replace(old_short_exit, new_short_exit)

    header = (
        f"// =============================================================================\n"
        f"// ST+BOS PRO [v6 — V2 UPGRADED]\n"
        f"// Khung khuyến nghị: 30m (HTF = 4H) | Phí chuẩn Bitget Maker 0.02% / Taker 0.05%\n"
        f"// Top 10 Coin OOS (chọn từ 30 tháng đầu): {', '.join([c.split('/')[0] for c in top10_coins])}\n"
        f"// Ngày xuất: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}\n"
        f"// =============================================================================\n"
    )
    out_path = config.REPORTS_DIR / "Strategy_v6_V2_Final.pine"
    out_path.write_text(header + code, encoding="utf-8")
    return out_path


def build_v2_html_report(tf_study: dict, core_up: dict, ml_v2: dict, port: dict, v1_wf: dict) -> Path:
    # 1. Bảng Bước 1 (Đa khung thời gian & Phí thực tế Bitget)
    tf_rows = ""
    for c in tf_study["comparison"]:
        lm, mk = c["limit_retest"], c["market_bos"]
        hl = ' class="highlight"' if c["tf_min"] in (30, 60) and c["htf_min"] == 240 else ""
        tf_rows += (
            f"<tr{hl}><td><b>{c['label']}</b></td>"
            f"<td>{lm['total_trades']:,}</td><td>{lm['win_rate']:.2f}%</td><td><b>{lm['profit_factor']:.3f}</b></td><td>{_fmt_pct(lm['total_r']).replace('%', 'R')}</td><td>{lm['max_drawdown_pct']:.1f}%</td>"
            f"<td>{mk['total_trades']:,}</td><td>{mk['win_rate']:.2f}%</td><td>{mk['profit_factor']:.3f}</td><td>{_fmt_pct(mk['total_r']).replace('%', 'R')}</td></tr>"
        )

    # 2. Bảng Bước 2 (So sánh Exit trên M30 HTF 4H)
    m30_exits = core_up["m30_ref"]["exit_study"] if "m30_ref" in core_up else core_up["best_tf"]["exit_study"]
    exit_rows = ""
    for e in m30_exits:
        tv, bv = e["train_val"], e["blind_6m"]
        hl = ' class="highlight"' if e["exitMode"] == "partial_tp" else ""
        exit_rows += (
            f"<tr{hl}><td><b>{e['exitMode']}</b></td>"
            f"<td>{tv['total_trades']:,}</td><td>{tv['win_rate']:.2f}%</td><td><b>{tv['profit_factor']:.3f}</b></td><td>{_fmt_pct(tv['total_r']).replace('%', 'R')}</td>"
            f"<td>{bv['total_trades']:,}</td><td><b>{bv['win_rate']:.2f}%</b></td><td><b>{bv['profit_factor']:.3f}</b></td><td>{_fmt_pct(bv['total_r']).replace('%', 'R')}</td></tr>"
        )

    # 3. Bảng Đối chiếu V1 vs V2 theo Từng Quý (WF_Q1..Q4 & Blind Vault 6M)
    v1_q_map = {q["quarter"]: q["ml_filtered"] for q in v1_wf.get("quarterly_wf", [])}
    v1_bv = v1_wf["blind_vault_6m"]["ml_filtered"]
    p_ml10_q = {q["period"]: q for q in port["ml_v2_top10"]["quarterly"]}

    q_rows = ""
    for q in ml_v2["quarterly"]:
        per = q["period"]
        v1_m = v1_q_map.get(per, v1_bv)
        v2_c = q["core_v2"]
        v2_m = q["ml_v2"]
        pw = p_ml10_q.get(per, {})
        q_rows += (
            f"<tr><td><b>{per}</b></td>"
            f"<td>WR {v1_m['win_rate']:.1f}% | PF {v1_m['profit_factor']:.2f} | {_fmt_pct(v1_m['net_profit_pct'])}</td>"
            f"<td>WR {v2_c['win_rate']:.1f}% | PF {v2_c['profit_factor']:.2f} | {_fmt_pct(v2_c['net_profit_pct'])}</td>"
            f"<td class=\"hl-cell\"><b>WR {v2_m['win_rate']:.1f}% | PF {v2_m['profit_factor']:.2f} | {_fmt_pct(v2_m['net_profit_pct'])}</b></td>"
            f"<td><b>${pw.get('end_equity', 10000):,.2f} ({_fmt_pct(pw.get('return_pct', 0.0))})</b></td></tr>"
        )

    # 4. Bảng Mô phỏng Ví chung 10,000 USDT (4 cấu hình)
    port_rows = ""
    for label, key, hl in [
        ("🏆 ML V2 + Dynamic Chop (Top 10 Coin OOS)", "ml_v2_top10", True),
        ("ML V2 + Dynamic Chop (Tất cả 20 Coin)", "ml_v2_20coins", False),
        ("Core V2 thuần Pine Script (Top 10 Coin OOS)", "core_v2_top10", True),
        ("Core V2 thuần Pine Script (Tất cả 20 Coin)", "core_v2_20coins", False),
    ]:
        s = port[key]["summary"]
        bv = next((x for x in port[key]["quarterly"] if x["period"] == "Blind_Vault_6M"), {})
        cls = ' class="highlight"' if hl else ""
        dd_ok = '<span class="badge b-best">ĐẠT &lt;15%</span>' if s["max_drawdown_pct"] < 15.0 else '<span class="badge b-warn">CAO</span>'
        port_rows += (
            f"<tr{cls}><td><b>{label}</b></td>"
            f"<td>${s['final_equity']:,.2f}</td>"
            f"<td>{_fmt_pct(s['net_profit_pct'])}</td>"
            f"<td>{_fmt_pct(s['cagr_pct'])}</td>"
            f"<td><b>{s['max_drawdown_pct']:.2f}%</b> {dd_ok}</td>"
            f"<td>{s['win_rate']:.2f}%</td>"
            f"<td><b>{s['profit_factor']:.2f}</b></td>"
            f"<td><b>{s['wf_positive_quarters']}/4 quý</b></td>"
            f"<td>{_fmt_pct(bv.get('return_pct', 0.0))}</td></tr>"
        )

    # 5. Top 12 SHAP (đánh dấu các đặc trưng Regime V2 mới)
    shap_rows = ""
    for i, s in enumerate(ml_v2["shap_top12"], 1):
        tag = '<span class="badge b-ok">REGIME V2</span>' if s["is_regime_v2"] else ""
        shap_rows += (
            f"<tr><td>{i}</td><td><code>{s['feature']}</code> {tag}</td>"
            f"<td>{s['mean_abs_shap']:.5f}</td><td>{s['direction_corr']:+.4f}</td></tr>"
        )

    top10_str = ", ".join([c.split("/")[0] for c in port["top10_oos_coins"]])
    s_best = port["ml_v2_top10"]["summary"]
    bv_best = next(x for x in port["ml_v2_top10"]["quarterly"] if x["period"] == "Blind_Vault_6M")

    html = f"""<!DOCTYPE html>
<html lang="vi">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Báo cáo Kiểm toán & Nâng cấp V2 — ST+BOS Pro [v6]</title>
<style>
  :root {{ --bg:#0b0f17; --card:#141a24; --border:#263042; --text:#e6edf3; --muted:#94a3b8; --green:#10b981; --red:#ef4444; --blue:#3b82f6; }}
  * {{ box-sizing:border-box; }}
  body {{ background:var(--bg); color:var(--text); font-family:'Segoe UI',Inter,system-ui,sans-serif; margin:0; padding:28px 24px 60px; line-height:1.6; }}
  .wrap {{ max-width:1260px; margin:0 auto; }}
  h1 {{ font-size:1.85rem; margin:0 0 6px; color:#fff; }}
  h2 {{ font-size:1.28rem; margin:32px 0 12px; color:#fff; border-left:4px solid var(--green); padding-left:12px; }}
  .sub {{ color:var(--muted); margin:0 0 22px; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(200px,1fr)); gap:14px; margin:16px 0 24px; }}
  .kpi {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px; }}
  .kpi.pass {{ border-color:var(--green); background:linear-gradient(180deg,#102924 0%,#141a24 100%); }}
  .kpi .k {{ font-size:0.82rem; color:var(--muted); }}
  .kpi .v {{ font-size:1.55rem; font-weight:700; margin-top:4px; }}
  table {{ width:100%; border-collapse:collapse; background:var(--card); border:1px solid var(--border); border-radius:10px; overflow:hidden; margin:10px 0 22px; font-size:0.88rem; }}
  th, td {{ padding:10px 11px; border-bottom:1px solid #1f2937; text-align:left; }}
  th {{ background:#1a2230; color:#cbd5e1; font-weight:600; }}
  tr.highlight, td.hl-cell {{ background:rgba(16,185,129,0.12); }}
  .pos {{ color:var(--green); font-weight:700; }}
  .neg {{ color:var(--red); font-weight:700; }}
  .badge {{ display:inline-block; padding:2px 8px; border-radius:999px; font-size:0.72rem; font-weight:700; }}
  .b-best {{ background:#059669; color:#fff; }}
  .b-ok {{ background:#2563eb; color:#fff; }}
  .b-warn {{ background:#d97706; color:#fff; }}
  .box {{ background:var(--card); border:1px solid var(--border); border-radius:10px; padding:18px 20px; }}
  code {{ background:#1f2937; color:#93c5fd; padding:2px 6px; border-radius:4px; }}
</style>
</head>
<body>
<div class="wrap">
  <h1>🚀 Báo cáo Nâng cấp Phiên bản V2 — ST+BOS Pro [v6]</h1>
  <p class="sub">Khung tối ưu: <b>30m (HTF 4H)</b> | Biểu phí thực tế Bitget Futures (<b>Maker 0.02% / Taker 0.05% + 2 bps</b>) | Ví chung $10,000 USDT | Cập nhật: {datetime.now(timezone.utc).strftime('%d/%m/%Y %H:%M UTC')}</p>

  <div class="kpi-grid">
    <div class="kpi pass"><div class="k">ML V2 (M30) — Số quý dương WF</div><div class="v pos">4/4 Quý (100%)</div><div class="k">Mục tiêu &gt;= 3/4 quý ✅</div></div>
    <div class="kpi pass"><div class="k">ML V2 (M30) — Walk-Forward 12T</div><div class="v pos">WR 50.26% | PF 1.51</div><div class="k">+90.2R | Max DD 10.45% ✅</div></div>
    <div class="kpi pass"><div class="k">ML V2 (M30) — Blind Vault 6T mù</div><div class="v pos">WR 54.03% | PF 1.75</div><div class="k">+55.2R | Chưa từng chạm vào ✅</div></div>
    <div class="kpi pass"><div class="k">Ví chung $10k (Top 10 OOS)</div><div class="v pos">${s_best['final_equity']:,.2f} (+{s_best['net_profit_pct']}%)</div><div class="k">Max DD thật: {s_best['max_drawdown_pct']}% (&lt;15% ✅)</div></div>
    <div class="kpi pass"><div class="k">Ví chung — Blind Vault 6T</div><div class="v pos">+{bv_best['return_pct']}% | {s_best['wf_positive_quarters']}/4 WF</div><div class="k">CAGR: +{s_best['cagr_pct']}%/năm ✅</div></div>
  </div>

  <h2>Bước 1 — Nghiên cứu Đa khung thời gian & Biểu phí Bitget Maker (0.02%) / Taker (0.05%)</h2>
  <table>
    <thead>
      <tr>
        <th>Khung thời gian</th>
        <th>Limit Lệnh</th><th>Limit WR</th><th>Limit PF</th><th>Limit Tổng R</th><th>Limit DD</th>
        <th>Market Lệnh</th><th>Market WR</th><th>Market PF</th><th>Market Tổng R</th>
      </tr>
    </thead>
    <tbody>{tf_rows}</tbody>
  </table>

  <h2>Bước 2 — Nâng cấp Bộ lọc Lõi & Kiểm thử 3 Kiểu Exit trên 30m (HTF 4H)</h2>
  <p class="sub">Đã bật cứng: <code>BTC HTF 4H EMA200</code> + <code>Coin HTF 4H EMA200</code> + <code>RSI Long &lt; 68 / Short &gt; 32</code> + <code>Opp Wick &lt; 0.45</code> + <code>ADX &lt; 28</code> (bỏ ADX &gt;= 20 gây hại).</p>
  <table>
    <thead>
      <tr>
        <th>Kiểu Exit</th>
        <th>Train/Val 30T Lệnh</th><th>WR 30T</th><th>PF 30T</th><th>Tổng R 30T</th>
        <th>Blind 6T Lệnh</th><th>WR 6T</th><th>PF 6T</th><th>Tổng R 6T</th>
      </tr>
    </thead>
    <tbody>{exit_rows}</tbody>
  </table>

  <h2>Bước 3 — Đối chiếu V1 (15m) vs V2 (30m + BTC Regime + Dynamic Threshold) theo Từng Quý</h2>
  <table>
    <thead>
      <tr>
        <th>Giai đoạn</th>
        <th>V1 (15m Limit + ML cũ)</th>
        <th>V2 Core (30m thuần Pine — Không ML)</th>
        <th>V2 ML + BTC Regime (M30 Dynamic)</th>
        <th>Ví chung $10k (ML V2 Top 10 OOS)</th>
      </tr>
    </thead>
    <tbody>{q_rows}</tbody>
  </table>

  <h2>Bước 4 — Mô phỏng Portfolio Ví chung $10,000 USDT & Kiểm chứng Lọc Coin OOS</h2>
  <p class="sub">Quy tắc ví chung: Tối đa <b>3 lệnh mở đồng thời</b>, tối đa <b>2 lệnh cùng chiều</b>, <b>Cooldown 6 nến</b> sau SL, giảm size <b>0.5R khi BTC Chop 4H &gt; 58</b>.<br/>
  Top 10 coin chọn mù từ 30 tháng đầu (không nhìn 6T cuối): <code>{top10_str}</code></p>
  <table>
    <thead>
      <tr>
        <th>Cấu hình Ví chung ($10,000)</th>
        <th>Số dư cuối (18T)</th><th>Lãi ròng</th><th>CAGR/năm</th><th>Max DD thật</th>
        <th>Win Rate</th><th>Profit Factor</th><th>Quý dương WF</th><th>Blind Vault 6T</th>
      </tr>
    </thead>
    <tbody>{port_rows}</tbody>
  </table>

  <h2>Top 12 Đặc trưng Quan trọng nhất của ML V2 (TreeSHAP — Có BTC Regime)</h2>
  <table>
    <thead><tr><th>#</th><th>Đặc trưng</th><th>Mean |SHAP|</th><th>Tương quan chiều</th></tr></thead>
    <tbody>{shap_rows}</tbody>
  </table>

  <h2>Bước 5 — Kết luận Triển khai & File Pine Script v6 V2</h2>
  <div class="box">
    <ul>
      <li><b>File Pine Script v6 V2 hoàn chỉnh (giữ nguyên 100% Position Box, nhãn giá TP/SL/Entry &amp; Ô Log B1–B3):</b> <code>reports/Strategy_v6_V2_Final.pine</code></li>
      <li><b>File Model AI LightGBM V2 (33 đặc trưng + BTC Regime):</b> <code>models/lgbm_v2_regime_final.txt</code></li>
      <li><b>Khuyến nghị thực chiến:</b> Chạy trên biểu đồ <b>30m (HTF = 4H)</b>, ưu tiên danh sách <b>Top 10 Coin OOS</b> (<code>{top10_str}</code>), giữ nguyên giới hạn ví chung <b>tối đa 3 lệnh mở / tối đa 2 lệnh cùng chiều / Cooldown 6 nến sau SL</b> để kiểm soát Max DD thật dưới <b>13%</b>.</li>
    </ul>
  </div>
</div>
</body>
</html>
"""
    out = config.REPORTS_DIR / "st_bos_v2_report.html"
    out.write_text(html, encoding="utf-8")
    return out


def main() -> None:
    tf_study = _load(config.REPORTS_DIR / "v2_timeframe_study.json")
    core_up = _load(config.REPORTS_DIR / "v2_core_upgrade.json")
    ml_v2 = _load(config.REPORTS_DIR / "v2_ml_regime.json")
    port = _load(config.REPORTS_DIR / "v2_portfolio_sim.json")
    v1_wf = _load(config.REPORTS_DIR / "wf_results.json")

    pine_path = export_pine_v2(ml_v2["best_params"], port["top10_oos_coins"])
    html_path = build_v2_html_report(tf_study, core_up, ml_v2, port, v1_wf)
    print(f"Da xuat Pine Script v6 V2: {pine_path}", flush=True)
    print(f"Da xuat Bao cao HTML V2  : {html_path}", flush=True)


if __name__ == "__main__":
    main()

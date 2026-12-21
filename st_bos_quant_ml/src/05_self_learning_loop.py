"""
Giai đoạn 5 & 6: Hệ thống Chẩn đoán Lỗi sai (6 nhóm), Vòng lặp Tự học & Ghi Bộ nhớ Kinh nghiệm,
Chưng cất Cây quyết định nông (max_depth=3) -> Luật Pine Script v6, và Kiểm tra độ bền tham số.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, export_text

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import compute_performance_metrics, run_backtest_single
from src.indicators import enrich_indicators


def diagnose_6_error_categories(df: pd.DataFrame, cancel_stats: dict) -> list[dict]:
    """Mổ xẻ 6 nhóm lỗi kinh điển trên tập lệnh (phục vụ LLM Post-Mortem)."""
    total = max(len(df), 1)
    overall_wr = float((df["y"] == 1).mean() * 100.0) if len(df) else 0.0

    def _slice_stat(name: str, desc: str, mask: pd.Series, action: str) -> dict:
        sub = df[mask]
        m = compute_performance_metrics(sub)
        return {
            "category": name,
            "description": desc,
            "trades": m["total_trades"],
            "share_pct": round(m["total_trades"] / total * 100.0, 2),
            "win_rate": m["win_rate"],
            "wr_vs_avg": round(m["win_rate"] - overall_wr, 2),
            "profit_factor": m["profit_factor"],
            "expectancy_r": m["expectancy_r"],
            "recommended_fix": action,
        }

    losses = df[df["y"] == 0]
    near_tp_then_sl = losses[losses["mfe_r"] >= 1.2]

    categories = [
        _slice_stat(
            "1. Fakeout / Quét thanh khoản",
            "Nến phá BOS có râu ngược chiều dài (opp_wick_ratio > 0.35)",
            df["opp_wick_ratio"] > 0.35,
            "Chặn nến BOS có opp_wick_ratio > 0.35 hoặc yêu cầu body_ratio >= 0.45.",
        ),
        _slice_stat(
            "2. FOMO cuối sóng (BOS trễ)",
            "Phá BOS lần thứ 2-3 trong cùng pha Supertrend (bos_count_in_trend >= 2)",
            df["bos_count_in_trend"] >= 2,
            "Giữ maxBosPerTrend = 1 hoặc giới hạn bars_since_st_flip.",
        ),
        _slice_stat(
            "3. Sideway / ADX yếu hoặc tắt dần",
            "ADX < 20 hoặc ADX đang cắm xuống (adx_slope_3 < 0)",
            (df["adx_14"] < 20.0) | (df["adx_slope_3"] < 0.0),
            "Yêu cầu ADX >= 20 kết hợp adx_slope_3 >= 0 (xu hướng đang mạnh lên).",
        ),
        _slice_stat(
            "4. Hình học SL bất hợp lý",
            "Khoảng cách SL quá sát (< 0.6 ATR) hoặc quá xa (> 3.0 ATR)",
            (df["sl_dist_atr"] < 0.6) | (df["sl_dist_atr"] > 3.0),
            "Siết SL Cap trong vùng tối ưu [0.6 .. 3.0] x ATR và kiểm tra slBufferAtr.",
        ),
        _slice_stat(
            "5. Ngược pha HTF 1H hoặc BTC",
            "Đánh ngược EMA200 1H của chính coin hoặc ngược xu hướng 1H của BTC",
            (df["htf_aligned"] < 0.5) | (df["btc_htf_aligned"] < 0.5),
            "Bắt buộc đồng pha HTF 1H (và thêm lọc đồng pha BTC 1H khi đánh Altcoin).",
        ),
        {
            "category": "6. Lãi rồi quay đầu SL (MFE >= 1.2R) & Lỡ kèo Limit",
            "description": f"Có {len(near_tp_then_sl)} lệnh từng lãi >= 1.2R rồi quay đầu dính SL; Baseline hủy {cancel_stats.get('Limit_Missed_TP', 0)} lệnh do chạy thẳng tới TP.",
            "trades": int(len(near_tp_then_sl)),
            "share_pct": round(len(near_tp_then_sl) / max(len(losses), 1) * 100.0, 2),
            "win_rate": 0.0,
            "wr_vs_avg": round(-overall_wr, 2),
            "profit_factor": 0.0,
            "expectancy_r": -1.0,
            "recommended_fix": "Kiểm tra Breakeven tại 1.2R-1.5R hoặc điều chỉnh retestRatio (0.2) để giảm lỡ kèo.",
        },
    ]
    return categories


def run_hypothesis_evolution(df_wf: pd.DataFrame, df_vault: pd.DataFrame, base_wf_metrics: dict) -> list[dict]:
    """
    Vòng lặp Tiến hóa Giả thuyết (Self-Learning Memory Bank):
    Kiểm thử tuần tự các giả thuyết Price Action rút ra từ Error Post-Mortem & SHAP trên Vùng 2 (WalkForward 12M).
    Chỉ đánh dấu KEEP nếu cải thiện Winrate/PF và giữ đủ mẫu thống kê (>= 250 lệnh/năm).
    """
    hypotheses = [
        {
            "gen": 1,
            "id": "H1_HTF_ALIGNED",
            "name": "Đồng pha HTF 1H (EMA200)",
            "pine_expr": "htfBullOk / htfBearOk",
            "mechanism": "Loại bỏ các cú phá BOS ngược xu hướng khung lớn 1H (thường là nhịp hồi kỹ thuật).",
            "fn": lambda d: d["htf_aligned"] >= 0.5,
        },
        {
            "gen": 2,
            "id": "H2_FIRST_BOS_ONLY",
            "name": "Chỉ đánh BOS đầu pha (maxBosPerTrend = 1)",
            "pine_expr": "bosCountInTrend <= 1",
            "mechanism": "Tránh FOMO ở nhịp phá vỡ thứ 2–3 khi động lượng đã cạn.",
            "fn": lambda d: d["bos_count_in_trend"] <= 1,
        },
        {
            "gen": 3,
            "id": "H3_ANTI_FAKEOUT_WICK",
            "name": "Chặn nến rút râu ngược (opp_wick_ratio <= 0.35 & body_ratio >= 0.40)",
            "pine_expr": "oppWickRatio <= 0.35 and bodyRatio >= 0.40",
            "mechanism": "Nến phá BOS có thân đặc, ít râu ngược thể hiện phe thắng kiểm soát hoàn toàn, né SFP/Fakeout.",
            "fn": lambda d: (d["opp_wick_ratio"] <= 0.35) & (d["body_ratio"] >= 0.40),
        },
        {
            "gen": 4,
            "id": "H4_ADX_MOMENTUM",
            "name": "Lọc xu hướng khỏe (ADX >= 20 & ADX đang dốc lên)",
            "pine_expr": "adxVal >= 20 and adxVal >= adxVal[3]",
            "mechanism": "Tránh ADX ảo đang suy yếu sau khi sóng đã kết thúc.",
            "fn": lambda d: (d["adx_14"] >= 20.0) & (d["adx_slope_3"] >= 0.0),
        },
        {
            "gen": 5,
            "id": "H5_BTC_REGIME_SYNC",
            "name": "Đồng pha xu hướng 1H của BTC",
            "pine_expr": "btcHtfAligned (BTC close[1] > BTC EMA200[1] cho Long)",
            "mechanism": "Altcoin phá BOS nhưng ngược chiều BTC 1H rất dễ bị quét SL theo biến động BTC.",
            "fn": lambda d: d["btc_htf_aligned"] >= 0.5,
        },
        {
            "gen": 6,
            "id": "H6_SL_GEOMETRY_CAP",
            "name": "Chuẩn hóa độ rộng SL (0.6 <= sl_dist_atr <= 3.0)",
            "pine_expr": "slDist >= atr * 0.6 and slDist <= atr * 3.0",
            "mechanism": "SL < 0.6 ATR quá sát dễ bị nhiễu quét; SL > 3.0 ATR là đu đỉnh/đáy quá xa đường Supertrend.",
            "fn": lambda d: (d["sl_dist_atr"] >= 0.6) & (d["sl_dist_atr"] <= 3.0),
        },
        {
            "gen": 7,
            "id": "H7_VOL_CONFIRM",
            "name": "Khối lượng xác nhận (vol_ratio_20 >= 0.8 & vol_x_opp_wick <= 0.6)",
            "pine_expr": "volRatio20 >= 0.8 and (volRatio20 * oppWickRatio) <= 0.6",
            "mechanism": "Đảm bảo có dòng tiền đẩy thật khi phá BOS, không bị hấp thụ thanh khoản ngược chiều.",
            "fn": lambda d: (d["vol_ratio_20"] >= 0.8) & (d["vol_x_opp_wick"] <= 0.6),
        },
    ]

    lessons = []
    # Đánh giá từng giả thuyết đơn lẻ trên Wide Pool (Vùng 2)
    wide_ref = compute_performance_metrics(df_wf)
    kept_fns = []

    for h in hypotheses:
        mask = h["fn"](df_wf)
        m = compute_performance_metrics(df_wf[mask])
        delta_wr = round(m["win_rate"] - wide_ref["win_rate"], 2)
        delta_pf = round(m["profit_factor"] - wide_ref["profit_factor"], 3)
        verdict = "KEEP" if (delta_pf > 0.02 and m["total_trades"] >= 400) else "DISCARD"
        if verdict == "KEEP":
            kept_fns.append(h)

        lessons.append({
            "generation": h["gen"],
            "id": h["id"],
            "name": h["name"],
            "pine_expr": h["pine_expr"],
            "mechanism": h["mechanism"],
            "wf_trades": m["total_trades"],
            "wf_win_rate": m["win_rate"],
            "wf_pf": m["profit_factor"],
            "wf_dd_pct": m["max_drawdown_pct"],
            "wf_exp_r": m["expectancy_r"],
            "delta_wr_vs_wide": delta_wr,
            "delta_pf_vs_wide": delta_pf,
            "verdict": verdict,
            "lesson": (
                f"ĐẠT: Cải thiện PF thêm {delta_pf:+.3f} (WR {delta_wr:+.2f}%) với {m['total_trades']} lệnh OOS -> Giữ lại vào bộ luật."
                if verdict == "KEEP"
                else f"LOẠI: Thay đổi PF {delta_pf:+.3f} (WR {delta_wr:+.2f}%, {m['total_trades']} lệnh) chưa đủ tạo lợi thế bền vững -> Không thêm để tránh lọc thừa."
            ),
        })

    # Tạo tổ hợp cuối cùng từ các luật KEEP (nếu quá ít lệnh thì lấy Top 3 luật KEEP mạnh nhất)
    kept_sorted = sorted(
        [l for l in lessons if l["verdict"] == "KEEP"],
        key=lambda x: x["delta_pf_vs_wide"],
        reverse=True,
    )
    fn_map = {h["id"]: h["fn"] for h in hypotheses}

    combo_mask_wf = pd.Series(True, index=df_wf.index)
    combo_mask_vault = pd.Series(True, index=df_vault.index)
    chosen_ids = []

    for item in kept_sorted:
        cand_wf = combo_mask_wf & fn_map[item["id"]](df_wf)
        if int(cand_wf.sum()) >= 250:
            combo_mask_wf = cand_wf
            combo_mask_vault = combo_mask_vault & fn_map[item["id"]](df_vault)
            chosen_ids.append(item["id"])
        if len(chosen_ids) >= 4:
            break

    combo_wf_m = compute_performance_metrics(df_wf[combo_mask_wf])
    combo_vault_m = compute_performance_metrics(df_vault[combo_mask_vault])

    lessons.append({
        "generation": len(hypotheses) + 1,
        "id": "COMBO_KEPT_RULES",
        "name": f"Tổ hợp luật tự học ({' + '.join(chosen_ids) if chosen_ids else 'Baseline'})",
        "pine_expr": " and ".join([next(h["pine_expr"] for h in hypotheses if h["id"] == cid) for cid in chosen_ids]),
        "mechanism": "Kết hợp các luật lọc vượt qua cổng Walk-Forward OOS mà vẫn giữ đủ mẫu thống kê.",
        "wf_trades": combo_wf_m["total_trades"],
        "wf_win_rate": combo_wf_m["win_rate"],
        "wf_pf": combo_wf_m["profit_factor"],
        "wf_dd_pct": combo_wf_m["max_drawdown_pct"],
        "wf_exp_r": combo_wf_m["expectancy_r"],
        "vault_trades": combo_vault_m["total_trades"],
        "vault_win_rate": combo_vault_m["win_rate"],
        "vault_pf": combo_vault_m["profit_factor"],
        "vault_dd_pct": combo_vault_m["max_drawdown_pct"],
        "delta_wr_vs_wide": round(combo_wf_m["win_rate"] - wide_ref["win_rate"], 2),
        "delta_pf_vs_wide": round(combo_wf_m["profit_factor"] - wide_ref["profit_factor"], 3),
        "verdict": "FINAL_CANDIDATE" if combo_wf_m["profit_factor"] >= base_wf_metrics["profit_factor"] else "REVIEW",
        "lesson": (
            f"Tổ hợp {len(chosen_ids)} luật đạt PF={combo_wf_m['profit_factor']} (WR={combo_wf_m['win_rate']}%) trên 12T Walk-Forward "
            f"và PF={combo_vault_m['profit_factor']} (WR={combo_vault_m['win_rate']}%) trên 6T Blind Vault."
        ),
    })

    return lessons


def distill_shallow_tree(df_wf: pd.DataFrame, df_vault: pd.DataFrame, best_th: float) -> dict:
    """Chưng cất LightGBM thành Cây quyết định nông (max_depth=3, min_samples_leaf=80)."""
    feature_cols = [c for c in config.FEATURE_COLS if c in df_wf.columns]
    X_wf = df_wf[feature_cols].to_numpy(dtype=np.float32)
    y_surrogate = (df_wf["p_win"].to_numpy() >= best_th).astype(np.int32)

    if len(np.unique(y_surrogate)) < 2:
        return {"tree_text": "Không đủ 2 lớp để chưng cất cây quyết định.", "wf_metrics": {}, "vault_metrics": {}}

    tree = DecisionTreeClassifier(max_depth=3, min_samples_leaf=80, random_state=42)
    tree.fit(X_wf, y_surrogate)

    pred_wf = tree.predict(X_wf) == 1
    pred_vault = tree.predict(df_vault[feature_cols].to_numpy(dtype=np.float32)) == 1

    wf_m = compute_performance_metrics(df_wf[pred_wf])
    vault_m = compute_performance_metrics(df_vault[pred_vault])
    tree_txt = export_text(tree, feature_names=feature_cols, decimals=3)

    return {
        "tree_text": tree_txt,
        "wf_metrics": wf_m,
        "vault_metrics": vault_m,
    }


def run_parameter_robustness() -> list[dict]:
    """Kiểm tra độ bền tham số (slBufferAtr, retestRatio, swingLen, rrRatio) trên Top 5 coin thanh khoản nhất."""
    uni_path = config.REPORTS_DIR / "universe_top20.json"
    if uni_path.exists():
        with open(uni_path, "r", encoding="utf-8") as f:
            top5 = [u["symbol"] for u in json.load(f)[:5]]
    else:
        top5 = config.DEFAULT_TOP20_SYMBOLS[:5]

    loaded = []
    for sym in top5:
        p = config.RAW_DIR / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"
        if p.exists():
            loaded.append((sym, pd.read_parquet(p)))

    if not loaded:
        return []

    grid = [
        {"param": "slBufferAtr", "values": [0.1, 0.25, 0.4]},
        {"param": "retestRatio", "values": [0.0, 0.2, 0.4]},
        {"param": "swingLen", "values": [4, 5, 6]},
        {"param": "rrRatio", "values": [1.5, 2.0, 2.5]},
    ]

    # Cache chỉ báo cho swingLen=5 mặc định
    ind_cache = {sym: enrich_indicators(df, config.DEFAULT_STRATEGY_PARAMS) for sym, df in loaded}

    rows = []
    for item in grid:
        pname = item["param"]
        for val in item["values"]:
            p_cfg = {**config.DEFAULT_STRATEGY_PARAMS, pname: val}
            all_tr = []
            for sym, df_raw in loaded:
                pre = ind_cache[sym] if pname != "swingLen" else None
                tr, _ = run_backtest_single(df_raw, p_cfg, symbol=sym, coin_group=config.get_coin_group(sym), precomputed_df=pre)
                if not tr.empty:
                    all_tr.append(tr)
            df_cat = pd.concat(all_tr, ignore_index=True) if all_tr else pd.DataFrame()
            m = compute_performance_metrics(df_cat)
            rows.append({
                "param": pname,
                "value": val,
                "trades": m["total_trades"],
                "win_rate": m["win_rate"],
                "profit_factor": m["profit_factor"],
                "net_profit_pct": m["net_profit_pct"],
                "max_dd_pct": m["max_drawdown_pct"],
                "expectancy_r": m["expectancy_r"],
            })
            print(f"  Robustness {pname}={val} -> Trades={m['total_trades']}, WR={m['win_rate']}%, PF={m['profit_factor']}", flush=True)

    return rows


def export_pine_rules(lessons: list[dict], distilled: dict, shap_top: list[dict]) -> str:
    kept = [l for l in lessons if l["verdict"] == "KEEP"]
    combo = next((l for l in lessons if l["id"] == "COMBO_KEPT_RULES"), None)

    lines = [
        "// =============================================================================",
        "// BỘ LUẬT LỌC CHƯNG CẤT TỪ HỆ THỐNG ML + LLM SELF-LEARNING (3 NĂM - 20 COIN)",
        f"// Ngày tạo: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        "// Dán khối này vào Mục 4 & Mục 6 trong Strategy.txt (Supertrend + BOS Pro [v6])",
        "// =============================================================================",
        "",
        'grpML            = "4B. Bộ lọc Chưng cất ML/LLM (Tự học 3 năm)"',
        'useWickFilter    = input.bool(true, "Chặn nến rút râu ngược (Fakeout)", group = grpML)',
        'maxOppWickRatio  = input.float(0.35, "Tỷ lệ râu ngược tối đa", minval = 0.1, maxval = 0.8, step = 0.05, group = grpML)',
        'minBodyRatio     = input.float(0.40, "Tỷ lệ thân nến tối thiểu", minval = 0.1, maxval = 0.8, step = 0.05, group = grpML)',
        'useAdxSlope      = input.bool(true, "Yêu cầu ADX đang tăng (Tránh ADX ảo)", group = grpML)',
        'useBtcSync       = input.bool(true, "Đồng pha xu hướng 1H của BTC", group = grpML)',
        "",
        "// Tính hình thái nến xác nhận BOS (0% lookahead)",
        "barRange     = math.max(high - low, syminfo.mintick)",
        "bodyRatio    = math.abs(close - open) / barRange",
        "upperWick    = high - math.max(open, close)",
        "lowerWick    = math.min(open, close) - low",
        "longWickOk   = not useWickFilter or ((upperWick / barRange <= maxOppWickRatio) and (bodyRatio >= minBodyRatio))",
        "shortWickOk  = not useWickFilter or ((lowerWick / barRange <= maxOppWickRatio) and (bodyRatio >= minBodyRatio))",
        "adxSlopeOk   = not useAdxSlope or (adxVal >= adxVal[3])",
        "",
        "// Đồng pha BTC 1H (Non-Repainting)",
        "[btcHtfC, btcHtfEma] = request.security('BITGET:BTCUSDT.P', htfTf, [close[1], ta.ema(close, htfEmaLen)[1]], gaps = barmerge.gaps_off, lookahead = barmerge.lookahead_on)",
        "btcLongOk    = not useBtcSync or (btcHtfC > btcHtfEma)",
        "btcShortOk   = not useBtcSync or (btcHtfC < btcHtfEma)",
        "",
        "// Ghép vào longSignal / shortSignal tại dòng 291-292 của Strategy.txt:",
        "// longSignal  := longSignal and longWickOk and adxSlopeOk and btcLongOk",
        "// shortSignal := shortSignal and shortWickOk and adxSlopeOk and btcShortOk",
        "",
        "// --- TÓM TẮT CÁC LUẬT VƯỢT CỔNG WALK-FORWARD (KEEP) ---",
    ]
    for k in kept:
        lines.append(f"// [KEEP] {k['name']} | WF WR={k['wf_win_rate']}% | PF={k['wf_pf']} ({k['delta_pf_vs_wide']:+.3f})")
    if combo:
        lines.append(f"// [COMBO] {combo['lesson']}")
    lines.append("")
    lines.append("// --- TOP 5 ĐẶC TRƯNG SHAP QUAN TRỌNG NHẤT ---")
    for s in shap_top[:5]:
        lines.append(f"//  - {s['feature']}: mean|SHAP|={s['mean_abs_shap']:.5f} ({s['effect']})")
    lines.append("")
    lines.append("// --- CÂY QUYẾT ĐỊNH CHƯNG CẤT (max_depth=3) ---")
    for ln in distilled.get("tree_text", "").splitlines():
        lines.append(f"// {ln}")

    return "\n".join(lines)


def main() -> None:
    print("=== GIAI DOAN 5 & 6: TU HOC, CHAN DOAN LOI SAI & CHUNG CAT LUAT PINE V6 ===", flush=True)
    oos_path = config.PROCESSED_DIR / "oos_predictions.parquet"
    wf_path = config.REPORTS_DIR / "wf_results.json"
    ds_path = config.REPORTS_DIR / "dataset_summary.json"
    shap_path = config.REPORTS_DIR / "shap_importance.json"

    df_oos = pd.read_parquet(oos_path)
    with open(wf_path, "r", encoding="utf-8") as f:
        wf_res = json.load(f)
    with open(ds_path, "r", encoding="utf-8") as f:
        ds_sum = json.load(f)
    with open(shap_path, "r", encoding="utf-8") as f:
        shap_top = json.load(f)

    df_wf = df_oos[df_oos["zone"] == "WalkForward_12M"].copy()
    df_vault = df_oos[df_oos["zone"] == "BlindVault_6M"].copy()
    best_th = float(wf_res["best_threshold"])

    # 1. Chẩn đoán 6 nhóm lỗi kinh điển
    taxonomy = diagnose_6_error_categories(df_wf, ds_sum.get("baseline_cancel_stats", {}))
    with open(config.REPORTS_DIR / "error_taxonomy.json", "w", encoding="utf-8") as f:
        json.dump(taxonomy, f, indent=2, ensure_ascii=False)

    # 2. Vòng lặp tự học & Bộ nhớ kinh nghiệm
    lessons = run_hypothesis_evolution(df_wf, df_vault, wf_res["walkforward_12m"]["baseline_pro"])
    with open(config.MEMORY_DIR / "lessons_learned.json", "w", encoding="utf-8") as f:
        json.dump(lessons, f, indent=2, ensure_ascii=False)

    md_lines = ["# SỔ TAY KINH NGHIỆM TỰ HỌC (ST+BOS PRO - 3 NĂM)\n"]
    for l in lessons:
        md_lines.append(f"## Gen {l['generation']}: {l['name']} — `{l['verdict']}`")
        md_lines.append(f"- **Cơ chế Price Action:** {l['mechanism']}")
        md_lines.append(f"- **Biểu thức Pine:** `{l['pine_expr']}`")
        md_lines.append(f"- **Kết quả Walk-Forward 12T:** {l['wf_trades']} lệnh | WR `{l['wf_win_rate']}%` | PF `{l['wf_pf']}` | DD `{l['wf_dd_pct']}%`")
        md_lines.append(f"- **Bài học rút ra:** {l['lesson']}\n")
    (config.MEMORY_DIR / "lessons_learned.md").write_text("\n".join(md_lines), encoding="utf-8")

    # 3. Chưng cất Cây quyết định nông
    distilled = distill_shallow_tree(df_wf, df_vault, best_th)
    with open(config.REPORTS_DIR / "distilled_tree.json", "w", encoding="utf-8") as f:
        json.dump(distilled, f, indent=2, ensure_ascii=False)

    # 4. Xuất Pine Script v6 Rules
    pine_txt = export_pine_rules(lessons, distilled, shap_top)
    (config.REPORTS_DIR / "pine_v6_rules.txt").write_text(pine_txt, encoding="utf-8")

    # 5. Kiểm tra độ bền tham số (Top 5 coin)
    print("\nDang kiem tra do ben tham so (slBufferAtr, retestRatio, swingLen, rrRatio)...", flush=True)
    robustness = run_parameter_robustness()
    with open(config.REPORTS_DIR / "optuna_sensitivity.json", "w", encoding="utf-8") as f:
        json.dump(robustness, f, indent=2, ensure_ascii=False)

    print("Hoan tat Giai doan 5 & 6! Da xuat memory/lessons_learned.md va reports/pine_v6_rules.txt.", flush=True)


if __name__ == "__main__":
    main()

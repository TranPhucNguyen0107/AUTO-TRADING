"""
Giai đoạn 4: Huấn luyện LightGBM Meta-Labeling theo Purged Walk-Forward 3 năm:
  - Vùng 1 (18 tháng đầu): Discovery & Initial Train
  - Vùng 2 (12 tháng tiếp theo, 4 quý Q1..Q4): Purged Walk-Forward Validation
  - Vùng 3 (6 tháng gần nhất): Blind Vault (Két sắt mù kiểm định cuối cùng)
Sử dụng TreeSHAP tích hợp trong LightGBM (pred_contrib=True) để giải mã chính xác yếu tố Thắng/Thua.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.backtest_engine import compute_performance_metrics


def _evaluate_subset(df: pd.DataFrame, initial_capital: float = 10000.0) -> dict:
    return compute_performance_metrics(df, initial_capital=initial_capital)


def _stress_test_drop_top2(df: pd.DataFrame) -> dict:
    """Tiêu chí nghiệm thu: Bỏ 2 coin lãi cao nhất, các coin còn lại vẫn giữ PF >= 1.30."""
    if df.empty or df["symbol"].nunique() <= 2:
        return {"dropped_coins": [], "remaining_metrics": _evaluate_subset(df)}
    by_coin = df.groupby("symbol")["pnl"].sum().sort_values(ascending=False)
    top2 = list(by_coin.index[:2])
    rem = df[~df["symbol"].isin(top2)]
    return {
        "dropped_coins": top2,
        "remaining_metrics": _evaluate_subset(rem),
    }


def main() -> None:
    print("=== GIAI DOAN 4: HUAN LUYEN LIGHTGBM PURGED WALK-FORWARD (3 NAM) ===", flush=True)
    wide_path = config.PROCESSED_DIR / "ml_trades_dataset.parquet"
    base_path = config.PROCESSED_DIR / "baseline_trades.parquet"
    if not wide_path.exists():
        raise FileNotFoundError(f"Chưa có {wide_path}. Hãy chạy 03_build_dataset.py trước.")

    df_wide = pd.read_parquet(wide_path).sort_values("confirm_time").reset_index(drop=True)
    df_base = pd.read_parquet(base_path).sort_values("confirm_time").reset_index(drop=True)

    df_wide["confirm_dt"] = pd.to_datetime(df_wide["confirm_time"], unit="ms", utc=True)
    df_base["confirm_dt"] = pd.to_datetime(df_base["confirm_time"], unit="ms", utc=True)

    t_min = df_wide["confirm_dt"].min()
    t_max = df_wide["confirm_dt"].max()
    total_days = (t_max - t_min).total_seconds() / 86400.0
    print(f"Khoang du lieu: {t_min.strftime('%Y-%m-%d')} -> {t_max.strftime('%Y-%m-%d')} ({total_days:.0f} ngay)", flush=True)

    # Chia mốc thời gian 3 vùng (tỷ lệ linh hoạt nếu tổng ngày < 1095: 50% Train / 33.3% WF / 16.7% Vault)
    vault_start = t_max - pd.Timedelta(days=int(round(total_days * (6.0 / 36.0))))
    wf_start = vault_start - pd.Timedelta(days=int(round(total_days * (12.0 / 36.0))))
    q_days = (vault_start - wf_start) / 4.0

    print(
        f"  Vung 1 (Train Init) : {t_min.strftime('%Y-%m-%d')} -> {wf_start.strftime('%Y-%m-%d')}\n"
        f"  Vung 2 (Walk-Fwd 4Q): {wf_start.strftime('%Y-%m-%d')} -> {vault_start.strftime('%Y-%m-%d')}\n"
        f"  Vung 3 (Blind Vault): {vault_start.strftime('%Y-%m-%d')} -> {t_max.strftime('%Y-%m-%d')}",
        flush=True,
    )

    feature_cols = [c for c in config.FEATURE_COLS if c in df_wide.columns]

    # Purged Walk-Forward: 4 folds cho Vùng 2 + 1 fold cuối cho Blind Vault (Vùng 3)
    fold_specs = []
    for k in range(4):
        f_start = wf_start + q_days * k
        f_end = wf_start + q_days * (k + 1) if k < 3 else vault_start
        fold_specs.append({"name": f"WF_Q{k+1}", "zone": "WalkForward_12M", "start": f_start, "end": f_end})
    fold_specs.append({"name": "Blind_Vault_6M", "zone": "BlindVault_6M", "start": vault_start, "end": t_max + pd.Timedelta(seconds=1)})

    oos_parts = []
    shap_matrix_list = []
    shap_x_list = []
    fold_logs = []

    for spec in fold_specs:
        test_start_ms = int(spec["start"].timestamp() * 1000)
        test_end_ms = int(spec["end"].timestamp() * 1000)

        # PURGE BẮT BUỘC: chỉ lấy lệnh Train đã đóng HOÀN TOÀN trước thời điểm bắt đầu tập Test
        train_mask = (df_wide["confirm_time"] < test_start_ms) & (df_wide["exit_time"] < test_start_ms)
        test_mask = (df_wide["confirm_time"] >= test_start_ms) & (df_wide["confirm_time"] < test_end_ms)

        df_tr = df_wide[train_mask]
        df_te = df_wide[test_mask].copy()

        if len(df_tr) < 100 or len(df_te) == 0:
            print(f"  [WARN] Fold {spec['name']} thiếu mẫu (train={len(df_tr)}, test={len(df_te)})", flush=True)
            continue

        X_tr = df_tr[feature_cols].to_numpy(dtype=np.float32)
        y_tr = df_tr["y"].to_numpy(dtype=np.int32)
        X_te = df_te[feature_cols].to_numpy(dtype=np.float32)

        model = lgb.LGBMClassifier(**config.LGBM_PARAMS)
        model.fit(X_tr, y_tr)

        probs = model.predict_proba(X_te)[:, 1]
        df_te["p_win"] = probs
        df_te["fold"] = spec["name"]
        df_te["zone"] = spec["zone"]
        oos_parts.append(df_te)

        # Tính TreeSHAP chính xác (cột cuối là bias term nên bỏ [:, :-1])
        contribs = model.booster_.predict(X_te, pred_contrib=True)
        shap_vals = contribs[:, :-1]
        shap_matrix_list.append(shap_vals)
        shap_x_list.append(X_te)

        fold_logs.append({
            "fold": spec["name"],
            "zone": spec["zone"],
            "train_trades": int(len(df_tr)),
            "test_trades": int(len(df_te)),
            "start": spec["start"].strftime("%Y-%m-%d"),
            "end": spec["end"].strftime("%Y-%m-%d"),
            "purged_count": int(((df_wide["confirm_time"] < test_start_ms) & (df_wide["exit_time"] >= test_start_ms)).sum()),
        })
        print(
            f"  Fold {spec['name']:15s} | Train={len(df_tr):5d} (Purged={fold_logs[-1]['purged_count']:3d}) | Test={len(df_te):4d}",
            flush=True,
        )

    df_oos_all = pd.concat(oos_parts, ignore_index=True).sort_values("confirm_time").reset_index(drop=True)
    df_wf = df_oos_all[df_oos_all["zone"] == "WalkForward_12M"].copy()
    df_vault = df_oos_all[df_oos_all["zone"] == "BlindVault_6M"].copy()

    # Tìm ngưỡng xác suất P(Win) tối ưu CHỈ TRÊN VÙNG 2 (Walk-Forward 12M) — KHÔNG CHẠM VÙNG 3
    best_th = 0.40
    best_score = -1e9
    threshold_scan = []

    for th in np.round(np.arange(0.30, 0.62, 0.02), 2):
        sub = df_wf[df_wf["p_win"] >= th]
        m = _evaluate_subset(sub)
        # Đếm số quý dương
        q_pos = 0
        for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4"):
            qm = _evaluate_subset(sub[sub["fold"] == q])
            if qm["net_profit_pct"] > 0:
                q_pos += 1
        stability = 0.5 + 0.5 * (q_pos / 4.0)
        # Hàm mục tiêu: Expectancy_R * sqrt(Trades) * Stability (ràng buộc tối thiểu 250 lệnh/năm trên 20 coin)
        score = m["expectancy_r"] * np.sqrt(max(m["total_trades"], 1)) * stability
        if m["total_trades"] < 250:
            score -= 100.0
        threshold_scan.append({
            "threshold": float(th),
            "trades": m["total_trades"],
            "win_rate": m["win_rate"],
            "profit_factor": m["profit_factor"],
            "expectancy_r": m["expectancy_r"],
            "max_dd_pct": m["max_drawdown_pct"],
            "positive_quarters": q_pos,
            "score": round(float(score), 4),
        })
        if score > best_score:
            best_score = score
            best_th = float(th)

    print(f"\nNguong P(Win) toi uu tren Walk-Forward 12M: {best_th:.2f}", flush=True)

    # So sánh trực diện 3 phiên bản trên Vùng 2 (WalkForward 12M) & Vùng 3 (Blind Vault 6M)
    wf_start_ms = int(wf_start.timestamp() * 1000)
    vault_start_ms = int(vault_start.timestamp() * 1000)

    base_wf = df_base[(df_base["confirm_time"] >= wf_start_ms) & (df_base["confirm_time"] < vault_start_ms)]
    base_vault = df_base[df_base["confirm_time"] >= vault_start_ms]

    ml_wf = df_wf[df_wf["p_win"] >= best_th]
    ml_vault = df_vault[df_vault["p_win"] >= best_th]

    # Phân rã theo 4 quý Walk-Forward
    quarterly = []
    for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4"):
        q_wide = df_wf[df_wf["fold"] == q]
        q_ml = ml_wf[ml_wf["fold"] == q]
        if not q_wide.empty:
            t0, t1 = q_wide["confirm_time"].min(), q_wide["confirm_time"].max()
            q_base = base_wf[(base_wf["confirm_time"] >= t0) & (base_wf["confirm_time"] <= t1)]
        else:
            q_base = base_wf.iloc[0:0]
        quarterly.append({
            "quarter": q,
            "wide": _evaluate_subset(q_wide),
            "baseline": _evaluate_subset(q_base),
            "ml_filtered": _evaluate_subset(q_ml),
        })

    # Phân rã theo nhóm coin trên Walk-Forward 12M
    by_group = []
    for grp in sorted(df_wf["coin_group"].unique()):
        by_group.append({
            "group": grp,
            "wide": _evaluate_subset(df_wf[df_wf["coin_group"] == grp]),
            "baseline": _evaluate_subset(base_wf[base_wf["coin_group"] == grp]),
            "ml_filtered": _evaluate_subset(ml_wf[ml_wf["coin_group"] == grp]),
        })

    # Lưu bảng dự đoán OOS phục vụ Dashboard & Giai đoạn 5
    df_oos_all.drop(columns=["confirm_dt"]).to_parquet(
        config.PROCESSED_DIR / "oos_predictions.parquet", index=False
    )

    # Tổng hợp TreeSHAP Importance & Chiều tác động (Correlation giữa Feature và SHAP value)
    shap_all = np.vstack(shap_matrix_list)
    x_all = np.vstack(shap_x_list)
    shap_summary = []
    for idx, col in enumerate(feature_cols):
        sv = shap_all[:, idx]
        xv = x_all[:, idx]
        mean_abs = float(np.mean(np.abs(sv)))
        corr = float(np.corrcoef(xv, sv)[0, 1]) if (np.std(xv) > 1e-9 and np.std(sv) > 1e-9) else 0.0
        shap_summary.append({
            "feature": col,
            "mean_abs_shap": round(mean_abs, 5),
            "direction_corr": round(corr, 4),
            "effect": "Tăng giá trị -> Tăng Winrate" if corr > 0.05 else ("Tăng giá trị -> Giảm Winrate" if corr < -0.05 else "Phi tuyến / Trung tính"),
        })
    shap_summary.sort(key=lambda d: d["mean_abs_shap"], reverse=True)

    with open(config.REPORTS_DIR / "shap_importance.json", "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2, ensure_ascii=False)

    wf_results = {
        "best_threshold": best_th,
        "splits": {
            "train_start": t_min.strftime("%Y-%m-%d"),
            "wf_start": wf_start.strftime("%Y-%m-%d"),
            "vault_start": vault_start.strftime("%Y-%m-%d"),
            "end": t_max.strftime("%Y-%m-%d"),
        },
        "folds": fold_logs,
        "walkforward_12m": {
            "wide_pool": _evaluate_subset(df_wf),
            "baseline_pro": _evaluate_subset(base_wf),
            "ml_filtered": _evaluate_subset(ml_wf),
            "stress_test_drop_top2": _stress_test_drop_top2(ml_wf),
        },
        "blind_vault_6m": {
            "wide_pool": _evaluate_subset(df_vault),
            "baseline_pro": _evaluate_subset(base_vault),
            "ml_filtered": _evaluate_subset(ml_vault),
            "stress_test_drop_top2": _stress_test_drop_top2(ml_vault),
        },
        "quarterly_wf": quarterly,
        "by_coin_group_wf": by_group,
        "threshold_scan": threshold_scan,
    }
    with open(config.REPORTS_DIR / "wf_results.json", "w", encoding="utf-8") as f:
        json.dump(wf_results, f, indent=2, ensure_ascii=False)

    print("\n=== KET QUA WALK-FORWARD 12 THANG (OOS) ===", flush=True)
    for label, key in [("Wide Pool   ", "wide_pool"), ("Baseline Pro", "baseline_pro"), ("ML Filtered ", "ml_filtered")]:
        m = wf_results["walkforward_12m"][key]
        print(f"  {label}: {m['total_trades']:4d} lenh | WR={m['win_rate']:5.2f}% | PF={m['profit_factor']:.3f} | Net={m['net_profit_pct']:7.2f}% | DD={m['max_drawdown_pct']:5.2f}% | ExpR={m['expectancy_r']:.4f}", flush=True)

    print("\n=== KET QUA BLIND VAULT 6 THANG (KET SAT MU) ===", flush=True)
    for label, key in [("Wide Pool   ", "wide_pool"), ("Baseline Pro", "baseline_pro"), ("ML Filtered ", "ml_filtered")]:
        m = wf_results["blind_vault_6m"][key]
        print(f"  {label}: {m['total_trades']:4d} lenh | WR={m['win_rate']:5.2f}% | PF={m['profit_factor']:.3f} | Net={m['net_profit_pct']:7.2f}% | DD={m['max_drawdown_pct']:5.2f}% | ExpR={m['expectancy_r']:.4f}", flush=True)


if __name__ == "__main__":
    main()

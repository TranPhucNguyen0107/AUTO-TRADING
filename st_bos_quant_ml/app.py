"""
Giao diện Quan sát Hệ thống Backtest 3 Năm & LLM Self-Learning (ST+BOS Pro [v6]).
Chạy bằng: streamlit run app.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

import config
from src.backtest_engine import compute_performance_metrics

st.set_page_config(
    page_title="ST+BOS Pro [v6] — 3Y Quant ML & LLM Self-Learning",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Dark-mode styling gọn gàng, dễ nhìn số liệu
st.markdown(
    """
    <style>
    .block-container { padding-top: 1.2rem; padding-bottom: 2rem; }
    div[data-testid="stMetricValue"] { font-size: 1.55rem; font-weight: 700; }
    .badge-pass { background:#089981; color:white; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600; }
    .badge-warn { background:#FF9100; color:black; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600; }
    .badge-fail { background:#F23645; color:white; padding:2px 8px; border-radius:4px; font-size:0.8rem; font-weight:600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def load_json(path: Path) -> dict | list | None:
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


@st.cache_data(ttl=15)
def load_parquet_cached(path_str: str) -> pd.DataFrame | None:
    p = Path(path_str)
    if not p.exists():
        return None
    return pd.read_parquet(p)


def build_equity_df(trades: pd.DataFrame, initial_capital: float = 10000.0) -> pd.DataFrame:
    if trades.empty:
        return pd.DataFrame(columns=["time", "equity", "cum_r"])
    df = trades.sort_values("exit_time").copy()
    df["time"] = pd.to_datetime(df["exit_time"], unit="ms", utc=True)
    df["equity"] = initial_capital + df["pnl"].cumsum()
    df["cum_r"] = df["r_mult"].cumsum()
    cols = [c for c in ["time", "equity", "cum_r", "symbol", "zone"] if c in df.columns]
    return df[cols]


# =============================================================================
# HEADER & SIDEBAR
# =============================================================================
st.title("📈 ST+BOS Pro [v6] — Trung tâm Quan sát Backtest 3 Năm & LLM Tự học")
st.caption("Khung 15m | Top 20 Bitget Futures | Purged Walk-Forward 12T + Blind Vault 6T | LightGBM TreeSHAP & Distillation")

data_q = load_json(config.REPORTS_DIR / "data_quality.json")
ds_sum = load_json(config.REPORTS_DIR / "dataset_summary.json")
wf_res = load_json(config.REPORTS_DIR / "wf_results.json")
shap_imp = load_json(config.REPORTS_DIR / "shap_importance.json")
err_tax = load_json(config.REPORTS_DIR / "error_taxonomy.json")
lessons = load_json(config.MEMORY_DIR / "lessons_learned.json")
distilled = load_json(config.REPORTS_DIR / "distilled_tree.json")
robustness = load_json(config.REPORTS_DIR / "optuna_sensitivity.json")
pine_opt_sum = load_json(config.REPORTS_DIR / "pine_optimized_summary.json")
pine_path = config.REPORTS_DIR / "pine_v6_rules.txt"
pine_txt = pine_path.read_text(encoding="utf-8") if pine_path.exists() else None
full_pine_path = config.REPORTS_DIR / "Strategy_v6_Optimized.pine"
full_pine_txt = full_pine_path.read_text(encoding="utf-8") if full_pine_path.exists() else None

df_oos = load_parquet_cached(str(config.PROCESSED_DIR / "oos_predictions.parquet"))
df_base = load_parquet_cached(str(config.PROCESSED_DIR / "baseline_trades.parquet"))

with st.sidebar:
    st.header("⚙️ Trạng thái Pipeline")
    st.write(f"{'✅' if data_q else '⏳'} **GĐ 1:** Dữ liệu 3 năm Top 20 Bitget")
    st.write(f"{'✅' if ds_sum else '⏳'} **GĐ 2–3:** Backtest 1:1 & 28 Features")
    st.write(f"{'✅' if wf_res else '⏳'} **GĐ 4:** LightGBM Purged Walk-Forward")
    st.write(f"{'✅' if lessons else '⏳'} **GĐ 5–6:** Tự học, SHAP & Luật Pine v6")

    if st.button("🔄 Làm mới dữ liệu", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    st.divider()
    default_th = float(wf_res["best_threshold"]) if wf_res else 0.42
    sim_th = st.slider(
        "🎯 Ngưỡng lọc P(Win) mô phỏng trực tiếp",
        min_value=0.25,
        max_value=0.65,
        value=default_th,
        step=0.01,
        help="Kéo thanh trượt để quan sát tức thì sự đánh đổi giữa Win Rate, Profit Factor và Số lệnh trên OOS & Blind Vault.",
    )

    zone_choice = st.radio(
        "🛡️ Vùng dữ liệu kiểm định",
        options=["Tất cả OOS (18 tháng)", "Walk-Forward (12 tháng)", "Blind Vault (6 tháng gần nhất)"],
        index=0,
    )

    available_groups = ["Tất cả"] + (sorted(df_oos["coin_group"].unique().tolist()) if df_oos is not None and not df_oos.empty else [])
    grp_choice = st.selectbox("Nhóm Coin", available_groups)

# =============================================================================
# MAIN TABS
# =============================================================================
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Tổng quan & Equity",
    "🪙 Top 20 Bitget (3 Năm)",
    "🧠 SHAP & Lỗi sai",
    "📓 Sổ tay Tự học",
    "🌲 Luật Pine v6 & Độ bền",
    "📜 Nhật ký Lệnh",
])

# -----------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & EQUITY CURVE
# -----------------------------------------------------------------------------
with tab1:
    if df_oos is None or wf_res is None:
        st.info("⏳ Pipeline đang tải dữ liệu hoặc chạy huấn luyện. Bấm **Làm mới dữ liệu** ở thanh bên sau ít phút.")
    else:
        sub_oos = df_oos.copy()
        if zone_choice == "Walk-Forward (12 tháng)":
            sub_oos = sub_oos[sub_oos["zone"] == "WalkForward_12M"]
        elif zone_choice == "Blind Vault (6 tháng gần nhất)":
            sub_oos = sub_oos[sub_oos["zone"] == "BlindVault_6M"]
        if grp_choice != "Tất cả":
            sub_oos = sub_oos[sub_oos["coin_group"] == grp_choice]

        ml_sub = sub_oos[sub_oos["p_win"] >= sim_th]
        m_wide = compute_performance_metrics(sub_oos)
        m_ml = compute_performance_metrics(ml_sub)

        # Lấy Baseline tương ứng cùng khung thời gian
        if df_base is not None and not sub_oos.empty:
            t0, t1 = int(sub_oos["confirm_time"].min()), int(sub_oos["confirm_time"].max())
            sub_base = df_base[(df_base["confirm_time"] >= t0) & (df_base["confirm_time"] <= t1)]
            if grp_choice != "Tất cả":
                sub_base = sub_base[sub_base["coin_group"] == grp_choice]
            m_base = compute_performance_metrics(sub_base)
        else:
            sub_base = pd.DataFrame()
            m_base = compute_performance_metrics(sub_base)

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Win Rate (ML)", f"{m_ml['win_rate']:.2f}%", f"{m_ml['win_rate'] - m_base['win_rate']:+.2f}% vs Baseline")
        c2.metric("Profit Factor (ML)", f"{m_ml['profit_factor']:.3f}", f"{m_ml['profit_factor'] - m_base['profit_factor']:+.3f} vs Baseline")
        c3.metric("Expectancy (R)", f"{m_ml['expectancy_r']:+.4f}R", f"{m_ml['expectancy_r'] - m_base['expectancy_r']:+.4f}R")
        c4.metric("Max Drawdown", f"{m_ml['max_drawdown_pct']:.2f}%", f"{m_ml['max_drawdown_pct'] - m_base['max_drawdown_pct']:+.2f}%", delta_color="inverse")
        c5.metric("Số lệnh OOS", f"{m_ml['total_trades']:,}", f"Baseline: {m_base['total_trades']:,}")

        # Bảng so sánh 3 phiên bản
        comp_df = pd.DataFrame([
            {"Phiên bản": "1. Wide Pool (Gốc mở rộng)", **m_wide},
            {"Phiên bản": "2. Baseline Pro (Code gốc Strategy.txt)", **m_base},
            {"Phiên bản": f"3. ML Filtered (P >= {sim_th:.2f})", **m_ml},
        ])[["Phiên bản", "total_trades", "win_rate", "profit_factor", "net_profit_pct", "max_drawdown_pct", "expectancy_r", "avg_mae_r", "avg_mfe_r"]]
        comp_df.columns = ["Phiên bản", "Số lệnh", "Win Rate (%)", "Profit Factor", "Lãi ròng (%)", "Max DD (%)", "Expectancy (R)", "MAE TB (R)", "MFE TB (R)"]
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        if ds_sum is not None:
            b3y = ds_sum["baseline_aggregate"]
            with st.expander("📌 Thống kê TOÀN BỘ 3 NĂM của Code gốc Strategy.txt (Baseline Pro — 20 coin)", expanded=True):
                b1, b2, b3, b4, b5 = st.columns(5)
                b1.metric("Tổng lệnh (3 năm)", f"{b3y['total_trades']:,}")
                b2.metric("Win Rate gốc", f"{b3y['win_rate']:.2f}%")
                b3.metric("Profit Factor gốc", f"{b3y['profit_factor']:.3f}")
                b4.metric("Max DD gốc", f"{b3y['max_drawdown_pct']:.2f}%")
                b5.metric("Expectancy gốc", f"{b3y['expectancy_r']:+.4f}R")

        # Bảng Thống kê Đối chiếu 4 Phiên bản (Walk-Forward 12T vs Blind Vault 6T)
        if wf_res is not None:
            st.subheader("📋 Bảng Thống kê Đối chiếu Toàn diện (Walk-Forward 12T vs Blind Vault 6T)")
            wf12 = wf_res["walkforward_12m"]
            bv6 = wf_res["blind_vault_6m"]
            rows_4 = [
                {
                    "Phiên bản": "1. Wide Pool (Mở rộng)",
                    "WF12 Lệnh": wf12["wide_pool"]["total_trades"],
                    "WF12 WR (%)": wf12["wide_pool"]["win_rate"],
                    "WF12 PF": wf12["wide_pool"]["profit_factor"],
                    "WF12 DD (%)": wf12["wide_pool"]["max_drawdown_pct"],
                    "Vault6 Lệnh": bv6["wide_pool"]["total_trades"],
                    "Vault6 WR (%)": bv6["wide_pool"]["win_rate"],
                    "Vault6 PF": bv6["wide_pool"]["profit_factor"],
                    "Vault6 DD (%)": bv6["wide_pool"]["max_drawdown_pct"],
                },
                {
                    "Phiên bản": "2. Baseline Pro (Code gốc Strategy.txt)",
                    "WF12 Lệnh": wf12["baseline_pro"]["total_trades"],
                    "WF12 WR (%)": wf12["baseline_pro"]["win_rate"],
                    "WF12 PF": wf12["baseline_pro"]["profit_factor"],
                    "WF12 DD (%)": wf12["baseline_pro"]["max_drawdown_pct"],
                    "Vault6 Lệnh": bv6["baseline_pro"]["total_trades"],
                    "Vault6 WR (%)": bv6["baseline_pro"]["win_rate"],
                    "Vault6 PF": bv6["baseline_pro"]["profit_factor"],
                    "Vault6 DD (%)": bv6["baseline_pro"]["max_drawdown_pct"],
                },
            ]
            if pine_opt_sum:
                rows_4.append({
                    "Phiên bản": "3. Pine v6 lọc if/else đơn giản",
                    "WF12 Lệnh": pine_opt_sum["wf_12m"]["total_trades"],
                    "WF12 WR (%)": pine_opt_sum["wf_12m"]["win_rate"],
                    "WF12 PF": pine_opt_sum["wf_12m"]["profit_factor"],
                    "WF12 DD (%)": pine_opt_sum["wf_12m"]["max_drawdown_pct"],
                    "Vault6 Lệnh": pine_opt_sum["blind_vault_6m"]["total_trades"],
                    "Vault6 WR (%)": pine_opt_sum["blind_vault_6m"]["win_rate"],
                    "Vault6 PF": pine_opt_sum["blind_vault_6m"]["profit_factor"],
                    "Vault6 DD (%)": pine_opt_sum["blind_vault_6m"]["max_drawdown_pct"],
                })
            rows_4.append({
                "Phiên bản": f"4. LightGBM ML (P >= {wf_res['best_threshold']:.2f})",
                "WF12 Lệnh": wf12["ml_filtered"]["total_trades"],
                "WF12 WR (%)": wf12["ml_filtered"]["win_rate"],
                "WF12 PF": wf12["ml_filtered"]["profit_factor"],
                "WF12 DD (%)": wf12["ml_filtered"]["max_drawdown_pct"],
                "Vault6 Lệnh": bv6["ml_filtered"]["total_trades"],
                "Vault6 WR (%)": bv6["ml_filtered"]["win_rate"],
                "Vault6 PF": bv6["ml_filtered"]["profit_factor"],
                "Vault6 DD (%)": bv6["ml_filtered"]["max_drawdown_pct"],
            })
            st.dataframe(pd.DataFrame(rows_4), use_container_width=True, hide_index=True)

            html_rep_path = config.REPORTS_DIR / "st_bos_3y_report.html"
            if html_rep_path.exists():
                st.download_button(
                    "⬇️ Tải Báo cáo Thống kê HTML độc lập (st_bos_3y_report.html)",
                    data=html_rep_path.read_text(encoding="utf-8"),
                    file_name="st_bos_3y_report.html",
                    mime="text/html",
                )

        # Đường cong vốn OOS + đường chia Blind Vault
        eq_wide = build_equity_df(sub_oos)
        eq_base = build_equity_df(sub_base)
        eq_ml = build_equity_df(ml_sub)

        fig_eq = go.Figure()
        if not eq_wide.empty:
            fig_eq.add_trace(go.Scatter(x=eq_wide["time"], y=eq_wide["cum_r"], name="Wide Pool (R)", line=dict(color="#6C757D", width=1.2, dash="dot")))
        if not eq_base.empty:
            fig_eq.add_trace(go.Scatter(x=eq_base["time"], y=eq_base["cum_r"], name="Baseline Pro (R)", line=dict(color="#2962FF", width=2.0)))
        if not eq_ml.empty:
            fig_eq.add_trace(go.Scatter(x=eq_ml["time"], y=eq_ml["cum_r"], name=f"ML Filtered P>={sim_th:.2f} (R)", line=dict(color="#089981", width=2.6)))

        if zone_choice == "Tất cả OOS (18 tháng)" and wf_res.get("splits", {}).get("vault_start"):
            v_dt = wf_res["splits"]["vault_start"]
            fig_eq.add_vline(x=v_dt, line_width=2, line_dash="dash", line_color="#FFD600")
            fig_eq.add_annotation(x=v_dt, y=1, yref="paper", text="🔒 Bắt đầu Blind Vault 6T", showarrow=False, font=dict(color="#FFD600"), yanchor="bottom")

        fig_eq.update_layout(
            title="Đường cong lợi nhuận tích lũy theo đơn vị R (Out-of-Sample & Blind Vault)",
            template="plotly_dark",
            height=420,
            xaxis_title="Thời gian (UTC)",
            yaxis_title="Tổng R tích lũy",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        st.plotly_chart(fig_eq, use_container_width=True)

        # Hiệu suất từng quý & Stress test
        col_q, col_st = st.columns([2, 1])
        with col_q:
            q_rows = []
            for q in wf_res.get("quarterly_wf", []):
                q_rows.append({"Quý": q["quarter"], "Phiên bản": "Baseline Pro", "Profit Factor": q["baseline"]["profit_factor"], "Lãi (%)": q["baseline"]["net_profit_pct"]})
                q_rows.append({"Quý": q["quarter"], "Phiên bản": "ML Filtered", "Profit Factor": q["ml_filtered"]["profit_factor"], "Lãi (%)": q["ml_filtered"]["net_profit_pct"]})
            bv = wf_res.get("blind_vault_6m", {})
            if bv:
                q_rows.append({"Quý": "Blind Vault 6M", "Phiên bản": "Baseline Pro", "Profit Factor": bv["baseline_pro"]["profit_factor"], "Lãi (%)": bv["baseline_pro"]["net_profit_pct"]})
                q_rows.append({"Quý": "Blind Vault 6M", "Phiên bản": "ML Filtered", "Profit Factor": bv["ml_filtered"]["profit_factor"], "Lãi (%)": bv["ml_filtered"]["net_profit_pct"]})
            q_df = pd.DataFrame(q_rows)
            fig_q = px.bar(q_df, x="Quý", y="Profit Factor", color="Phiên bản", barmode="group", template="plotly_dark",
                           color_discrete_map={"Baseline Pro": "#2962FF", "ML Filtered": "#089981"}, title="Profit Factor theo từng Quý & Blind Vault")
            fig_q.add_hline(y=1.0, line_dash="dot", line_color="#FF5252")
            fig_q.update_layout(height=340)
            st.plotly_chart(fig_q, use_container_width=True)

        with col_st:
            st.subheader("🧪 Nghiệm thu Chống ăn may")
            st_wf = wf_res["walkforward_12m"]["stress_test_drop_top2"]
            rem_m = st_wf["remaining_metrics"]
            st.write(f"**Loại bỏ 2 coin lãi cao nhất:** `{', '.join(st_wf['dropped_coins'])}`")
            st.metric("PF 18 coin còn lại (WF 12T)", f"{rem_m['profit_factor']:.3f}", "Đạt >= 1.30" if rem_m["profit_factor"] >= 1.30 else "Cần siết thêm")
            st.metric("Win Rate 18 coin còn lại", f"{rem_m['win_rate']:.2f}%")
            st.metric("Số lệnh còn lại", f"{rem_m['total_trades']:,}")

# -----------------------------------------------------------------------------
# TAB 2: TOP 20 BITGET FUTURES & CHẤT LƯỢNG DỮ LIỆU 3 NĂM
# -----------------------------------------------------------------------------
with tab2:
    if data_q is None:
        st.info("⏳ Chưa có báo cáo data_quality.json. Hãy chạy `src/01_download_data.py`.")
    else:
        st.subheader(f"Chất lượng dữ liệu 15m — 3 năm ({data_q['start_utc']} → {data_q['end_utc']} UTC)")
        k1, k2, k3 = st.columns(3)
        k1.metric("Tổng số coin", data_q["total_coins"])
        k2.metric("Đạt chuẩn PASS", f"{data_q['passed_coins']}/{data_q['total_coins']}")
        k3.metric("Khung thời gian", data_q["timeframe"])

        dq_df = pd.DataFrame(data_q["coins"])
        st.dataframe(dq_df, use_container_width=True, hide_index=True)

    if ds_sum is not None:
        st.subheader("Hiệu suất Baseline Pro (Strategy.txt) trên từng Coin (3 năm)")
        pc_df = pd.DataFrame(ds_sum["per_coin_baseline"])
        cols_show = ["symbol", "coin_group", "total_trades", "win_rate", "profit_factor", "net_profit_pct", "max_drawdown_pct", "expectancy_r"]
        st.dataframe(pc_df[[c for c in cols_show if c in pc_df.columns]], use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 3: SHAP & PHÂN TÍCH LỖI SAI (POST-MORTEM)
# -----------------------------------------------------------------------------
with tab3:
    col_s, col_e = st.columns([1.1, 1.0])
    with col_s:
        st.subheader("🔥 Top 15 Đặc trưng ảnh hưởng Thắng/Thua (TreeSHAP)")
        if shap_imp:
            sdf = pd.DataFrame(shap_imp[:15]).iloc[::-1]
            colors = ["#089981" if c > 0.05 else ("#F23645" if c < -0.05 else "#9E9E9E") for c in sdf["direction_corr"]]
            fig_sh = go.Figure(go.Bar(
                x=sdf["mean_abs_shap"],
                y=sdf["feature"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.4f}" for v in sdf["mean_abs_shap"]],
                textposition="outside",
                hovertext=sdf["effect"],
            ))
            fig_sh.update_layout(
                template="plotly_dark",
                height=480,
                xaxis_title="Mean |SHAP| (Mức độ tác động)",
                margin=dict(l=10, r=40, t=20, b=20),
            )
            st.plotly_chart(fig_sh, use_container_width=True)
            st.caption("🟢 Xanh: Giá trị càng cao → Win Rate càng tăng | 🔴 Đỏ: Giá trị càng cao → Win Rate càng giảm.")
        else:
            st.info("Chưa có dữ liệu SHAP.")

    with col_e:
        st.subheader("🩺 Mổ xẻ 6 Nhóm Lỗi sai (Error Post-Mortem)")
        if err_tax:
            et_df = pd.DataFrame(err_tax)
            st.dataframe(
                et_df[["category", "trades", "win_rate", "wr_vs_avg", "profit_factor", "recommended_fix"]],
                use_container_width=True,
                hide_index=True,
                height=480,
            )
        else:
            st.info("Chưa có báo cáo Error Taxonomy.")

    if df_oos is not None and not df_oos.empty:
        st.subheader("🎯 Phân bố MAE vs MFE (Nhận diện lệnh bị quét SL & lệnh lãi rồi quay đầu)")
        sample_df = df_oos.sample(min(2500, len(df_oos)), random_state=42).copy()
        sample_df["Kết quả"] = np.where(sample_df["y"] == 1, "Thắng (TP)", "Thua (SL)")
        fig_mm = px.scatter(
            sample_df,
            x="mae_r",
            y="mfe_r",
            color="Kết quả",
            opacity=0.55,
            color_discrete_map={"Thắng (TP)": "#089981", "Thua (SL)": "#F23645"},
            hover_data=["symbol", "r_mult", "sl_dist_atr", "opp_wick_ratio"],
            template="plotly_dark",
            height=380,
            labels={"mae_r": "MAE (Độ âm tối đa theo R)", "mfe_r": "MFE (Độ lãi tối đa theo R)"},
        )
        fig_mm.add_hline(y=1.2, line_dash="dot", line_color="#FFD600", annotation_text="Vùng lãi >= 1.2R nhưng quay đầu SL")
        st.plotly_chart(fig_mm, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: SỔ TAY TỰ HỌC (LLM MEMORY BANK)
# -----------------------------------------------------------------------------
with tab4:
    st.subheader("📓 Sổ tay Tiến hóa Giả thuyết & Bài học rút ra (Memory Bank)")
    if lessons:
        ldf = pd.DataFrame(lessons)
        show_cols = ["generation", "name", "verdict", "wf_trades", "wf_win_rate", "wf_pf", "delta_pf_vs_wide", "wf_dd_pct", "lesson"]
        st.dataframe(ldf[[c for c in show_cols if c in ldf.columns]], use_container_width=True, hide_index=True)

        if wf_res and wf_res.get("threshold_scan"):
            st.subheader("📈 Đường cong đánh đổi Ngưỡng xác suất P(Win) trên Walk-Forward 12T")
            ts_df = pd.DataFrame(wf_res["threshold_scan"])
            fig_th = go.Figure()
            fig_th.add_trace(go.Scatter(x=ts_df["threshold"], y=ts_df["win_rate"], name="Win Rate (%)", line=dict(color="#089981", width=2.5)))
            fig_th.add_trace(go.Scatter(x=ts_df["threshold"], y=ts_df["profit_factor"] * 25, name="Profit Factor (x25)", line=dict(color="#FFD600", width=2.0)))
            fig_th.add_trace(go.Bar(x=ts_df["threshold"], y=ts_df["trades"] / max(ts_df["trades"].max(), 1) * 50, name="Mật độ số lệnh", opacity=0.25, marker_color="#2962FF"))
            fig_th.update_layout(template="plotly_dark", height=340, xaxis_title="Ngưỡng P(Win)", yaxis_title="Giá trị quy đổi")
            st.plotly_chart(fig_th, use_container_width=True)
    else:
        st.info("Chưa có dữ liệu Memory Bank (`memory/lessons_learned.json`).")

# -----------------------------------------------------------------------------
# TAB 5: LUẬT PINE SCRIPT V6 & ĐỘ BỀN THAM SỐ
# -----------------------------------------------------------------------------
with tab5:
    c_left, c_right = st.columns([1.15, 1.0])
    with c_left:
        st.subheader("🌲 Mã Pine Script v6 Chưng cất (Sẵn sàng ghép vào Strategy.txt)")
        if pine_txt:
            st.code(pine_txt, language="javascript")
            st.download_button("⬇️ Tải file pine_v6_rules.txt", data=pine_txt, file_name="pine_v6_rules.txt", mime="text/plain")
        else:
            st.info("Chưa có reports/pine_v6_rules.txt.")

    with c_right:
        st.subheader("🛡️ Kiểm tra Độ bền Tham số (Top 5 Coin - 3 Năm)")
        if robustness:
            rdf = pd.DataFrame(robustness)
            fig_rob = px.bar(
                rdf,
                x=rdf["param"] + "=" + rdf["value"].astype(str),
                y="profit_factor",
                color="param",
                text="win_rate",
                template="plotly_dark",
                height=380,
                title="Profit Factor & Win Rate theo từng vùng tham số",
            )
            fig_rob.add_hline(y=1.0, line_dash="dot", line_color="#FF5252")
            st.plotly_chart(fig_rob, use_container_width=True)
            st.dataframe(rdf, use_container_width=True, hide_index=True)
        else:
            st.info("Chưa có báo cáo độ bền tham số.")

# -----------------------------------------------------------------------------
# TAB 6: NHẬT KÝ LỆNH CHI TIẾT
# -----------------------------------------------------------------------------
with tab6:
    st.subheader("📜 Nhật ký Lệnh Kiểm định Mù (OOS & Blind Vault)")
    if df_oos is not None and not df_oos.empty:
        f1, f2, f3 = st.columns(3)
        sym_sel = f1.selectbox("Lọc Coin", ["Tất cả"] + sorted(df_oos["symbol"].unique().tolist()))
        res_sel = f2.selectbox("Kết quả", ["Tất cả", "Chỉ lệnh Thắng (TP)", "Chỉ lệnh Thua (SL)"])
        only_ml = f3.checkbox(f"Chỉ hiện lệnh qua lọc ML (P >= {sim_th:.2f})", value=True)

        view = df_oos.copy()
        if sym_sel != "Tất cả":
            view = view[view["symbol"] == sym_sel]
        if res_sel == "Chỉ lệnh Thắng (TP)":
            view = view[view["y"] == 1]
        elif res_sel == "Chỉ lệnh Thua (SL)":
            view = view[view["y"] == 0]
        if only_ml:
            view = view[view["p_win"] >= sim_th]

        view["confirm_utc"] = pd.to_datetime(view["confirm_time"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M")
        view["side_txt"] = np.where(view["side"] == 1, "LONG", "SHORT")
        cols = [
            "confirm_utc", "symbol", "zone", "side_txt", "p_win", "entry_price", "sl_price", "tp_price",
            "exit_price", "r_mult", "pnl", "mae_r", "mfe_r", "exit_reason", "opp_wick_ratio", "adx_14", "sl_dist_atr",
        ]
        st.dataframe(view[[c for c in cols if c in view.columns]].tail(500), use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Tải toàn bộ lệnh đã lọc (.csv)",
            data=view[[c for c in cols if c in view.columns]].to_csv(index=False).encode("utf-8"),
            file_name="oos_filtered_trades.csv",
            mime="text/csv",
        )
    else:
        st.info("Chưa có dữ liệu oos_predictions.parquet.")

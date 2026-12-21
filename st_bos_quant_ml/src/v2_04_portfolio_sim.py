"""
V2 - BƯỚC 4: Mô phỏng Ví chung Portfolio thực tế (10,000 USDT) & Kiểm chứng Lọc Coin OOS.
- Xếp hạng Top 10 coin CHỈ DỰA TRÊN 30 tháng đầu (trước Blind Vault), tuyệt đối không nhìn 6 tháng mù.
- Bộ mô phỏng 1 tài khoản duy nhất (initial_capital = 10,000 USDT):
  + Tối đa 3 lệnh mở đồng thời trên toàn danh mục.
  + Tối đa 2 lệnh cùng chiều (Long hoặc Short) chống quét SL chùm.
  + Ưu tiên lệnh có điểm ML p_win cao hơn khi trùng nến xác nhận.
  + Cooldown 6 nến trên cùng 1 coin sau khi dính SL.
  + Giảm risk về 0.5% (0.5R) khi BTC Chop 4H > 58 (Dynamic Regime Sizing).
- Tính Equity thật, CAGR, Max Drawdown % thật và lãi/lỗ từng quý (WF_Q1..Q4 & Blind Vault 6T).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config


def simulate_shared_wallet(
    df_trades: pd.DataFrame,
    tf_minutes: int,
    initial_capital: float = 10000.0,
    base_risk_pct: float = 1.0,
    max_open_total: int = 3,
    max_open_same_dir: int = 2,
    cooldown_bars_after_sl: int = 6,
    use_dynamic_chop_size: bool = True,
) -> dict:
    """Mô phỏng 1 ví chung theo thời gian thực (event-driven theo entry_time & exit_time)."""
    if df_trades.empty:
        return {"summary": {}, "quarterly": [], "equity_curve": [], "executed_trades": pd.DataFrame()}

    # Ưu tiên lệnh theo entry_time tăng dần; nếu trùng thời gian thì ưu tiên p_win cao hơn
    sort_cols = ["entry_time", "p_win"] if "p_win" in df_trades.columns else ["entry_time"]
    asc = [True, False] if "p_win" in df_trades.columns else [True]
    cand = df_trades.sort_values(sort_cols, ascending=asc).reset_index(drop=True)

    cooldown_ms = cooldown_bars_after_sl * tf_minutes * 60 * 1000
    equity = initial_capital
    peak_eq = initial_capital
    max_dd_pct = 0.0

    # Danh sách lệnh đang mở: list of dicts {symbol, side, exit_time, pnl_usd, r_eff, fold, zone}
    open_positions: list[dict] = []
    last_sl_exit_by_coin: dict[str, int] = {}
    executed: list[dict] = []
    eq_points: list[dict] = []

    skipped = {"max_total": 0, "max_dir": 0, "same_coin_open": 0, "cooldown": 0}

    def _settle_until(t_now: int) -> None:
        nonlocal equity, peak_eq, max_dd_pct, open_positions
        closing = [p for p in open_positions if p["exit_time"] <= t_now]
        if not closing:
            return
        closing.sort(key=lambda x: x["exit_time"])
        open_positions = [p for p in open_positions if p["exit_time"] > t_now]
        for p in closing:
            equity += p["pnl_usd"]
            if equity > peak_eq:
                peak_eq = equity
            dd = (peak_eq - equity) / peak_eq * 100.0 if peak_eq > 0 else 0.0
            if dd > max_dd_pct:
                max_dd_pct = dd
            if p["pnl_usd"] <= 0:
                last_sl_exit_by_coin[p["symbol"]] = max(last_sl_exit_by_coin.get(p["symbol"], 0), p["exit_time"])
            p["equity_after"] = equity
            executed.append(p)
            eq_points.append({"time": p["exit_time"], "equity": round(equity, 2), "zone": p["zone"]})

    for row in cand.itertuples(index=False):
        t_in = int(row.entry_time)
        _settle_until(t_in)

        sym = str(row.symbol)
        side = int(row.side)

        # Kiểm tra 4 ràng buộc ví chung
        if any(p["symbol"] == sym for p in open_positions):
            skipped["same_coin_open"] += 1
            continue
        if len(open_positions) >= max_open_total:
            skipped["max_total"] += 1
            continue
        if sum(1 for p in open_positions if p["side"] == side) >= max_open_same_dir:
            skipped["max_dir"] += 1
            continue
        last_sl = last_sl_exit_by_coin.get(sym, -1)
        if last_sl > 0 and (t_in - last_sl) < cooldown_ms:
            skipped["cooldown"] += 1
            continue

        # Tính rủi ro theo ví hiện tại (Dynamic Regime Size: 0.5R khi BTC Chop 4H > 58)
        chop4h = float(getattr(row, "btc_chop_4h", 50.0))
        size_mult = 0.5 if (use_dynamic_chop_size and chop4h > 58.0) else 1.0
        risk_usd = equity * (base_risk_pct / 100.0) * size_mult
        pnl_usd = risk_usd * float(row.r_mult)

        open_positions.append({
            "symbol": sym,
            "side": side,
            "entry_time": t_in,
            "exit_time": int(row.exit_time),
            "r_mult": float(row.r_mult),
            "size_mult": size_mult,
            "risk_usd": risk_usd,
            "pnl_usd": pnl_usd,
            "p_win": float(getattr(row, "p_win", 0.5)),
            "fold": str(getattr(row, "fold", "ALL")),
            "zone": str(getattr(row, "zone", "ALL")),
        })

    # Tất toán các lệnh còn lại ở cuối kỳ
    _settle_until(10**18)

    ex_df = pd.DataFrame(executed)
    if ex_df.empty:
        return {"summary": {}, "quarterly": [], "equity_curve": [], "executed_trades": ex_df}

    # Tính CAGR & chỉ số tổng hợp trên toàn bộ OOS (18 tháng = 1.5 năm)
    span_years = max((ex_df["exit_time"].max() - ex_df["entry_time"].min()) / (365.25 * 86400 * 1000), 0.1)
    net_pct = (equity - initial_capital) / initial_capital * 100.0
    cagr_pct = ((max(equity, 1.0) / initial_capital) ** (1.0 / span_years) - 1.0) * 100.0

    wins = ex_df["pnl_usd"] > 0
    gw = float(ex_df.loc[wins, "pnl_usd"].sum())
    gl = float(np.abs(ex_df.loc[~wins, "pnl_usd"].sum()))
    pf = gw / gl if gl > 0 else (99.0 if gw > 0 else 0.0)

    # Phân rã từng quý (WF_Q1..Q4 & Blind_Vault_6M) trên ví chung thật
    quarterly = []
    prev_eq = initial_capital
    for q in ("WF_Q1", "WF_Q2", "WF_Q3", "WF_Q4", "Blind_Vault_6M"):
        qdf = ex_df[ex_df["fold"] == q]
        if qdf.empty:
            quarterly.append({"period": q, "trades": 0, "win_rate": 0.0, "pf": 0.0, "pnl_usd": 0.0, "return_pct": 0.0, "end_equity": round(prev_eq, 2)})
            continue
        qw = qdf["pnl_usd"] > 0
        qgw = float(qdf.loc[qw, "pnl_usd"].sum())
        qgl = float(np.abs(qdf.loc[~qw, "pnl_usd"].sum()))
        qpf = qgw / qgl if qgl > 0 else (99.0 if qgw > 0 else 0.0)
        qpnl = float(qdf["pnl_usd"].sum())
        end_eq = float(qdf["equity_after"].iloc[-1])
        ret_pct = (qpnl / prev_eq * 100.0) if prev_eq > 0 else 0.0
        quarterly.append({
            "period": q,
            "trades": int(len(qdf)),
            "win_rate": round(float(qw.mean() * 100.0), 2),
            "pf": round(float(qpf), 3),
            "pnl_usd": round(qpnl, 2),
            "return_pct": round(ret_pct, 2),
            "end_equity": round(end_eq, 2),
        })
        prev_eq = end_eq

    wf_pos_q = sum(1 for r in quarterly[:4] if r["pnl_usd"] > 0)

    return {
        "summary": {
            "initial_capital": initial_capital,
            "final_equity": round(equity, 2),
            "net_profit_pct": round(net_pct, 2),
            "cagr_pct": round(cagr_pct, 2),
            "max_drawdown_pct": round(max_dd_pct, 2),
            "total_trades": int(len(ex_df)),
            "win_rate": round(float(wins.mean() * 100.0), 2),
            "profit_factor": round(float(pf), 3),
            "wf_positive_quarters": wf_pos_q,
            "skipped": skipped,
        },
        "quarterly": quarterly,
        "equity_curve": eq_points,
        "executed_trades": ex_df,
    }


def main() -> None:
    print("=== V2 BUOC 4: MO PHONG VI CHUNG 10,000 USDT & KIEM CHUNG LOC COIN OOS ===", flush=True)
    with open(config.REPORTS_DIR / "v2_ml_regime.json", "r", encoding="utf-8") as f:
        ml_v2 = json.load(f)

    tf_min = int(ml_v2["best_params"]["tf_min"])
    vault_start_ms = int(ml_v2["splits"]["vault_start_ms"])

    df_core = pd.read_parquet(config.PROCESSED_DIR / "v2_core_trades.parquet")
    df_oos = pd.read_parquet(config.PROCESSED_DIR / "v2_oos_predictions.parquet")

    # 1. Xếp hạng Top 10 coin CHỈ DỰA TRÊN 30 tháng đầu (trước Blind Vault) -> 0% lookahead!
    df_pre_vault = df_core[df_core["confirm_time"] < vault_start_ms]
    coin_rank = []
    for sym, grp in df_pre_vault.groupby("symbol"):
        pnl = grp["pnl"].to_numpy(dtype=np.float64)
        gw = float(pnl[pnl > 0].sum())
        gl = float(np.abs(pnl[pnl <= 0].sum()))
        pf = gw / gl if gl > 0 else 0.0
        coin_rank.append({
            "symbol": sym,
            "pre_vault_trades": int(len(grp)),
            "pre_vault_wr": round(float((pnl > 0).mean() * 100.0), 2),
            "pre_vault_pf": round(pf, 3),
            "pre_vault_r": round(float(grp["r_mult"].sum()), 2),
        })
    coin_rank.sort(key=lambda x: x["pre_vault_pf"], reverse=True)
    top10_coins = [c["symbol"] for c in coin_rank[:10]]
    print("Top 10 coin chon tu 30 thang dau (OOS Selection):", [s.split("/")[0] for s in top10_coins], flush=True)

    # 2. Chạy mô phỏng Ví chung 10,000 USDT cho 3 cấu hình:
    #    (A) ML V2 Dynamic trên cả 20 coin
    #    (B) ML V2 Dynamic trên Top 10 coin chọn OOS
    #    (C) Core V2 (thuần Pine, không cần ML) trên cả 20 coin & Top 10 coin
    ml_pass = df_oos[df_oos["dyn_pass"]].copy()

    # Gắn nhãn fold/zone cho df_core trong 18 tháng OOS
    wf_start_ms = int(ml_v2["splits"]["wf_start_ms"])
    core_oos = df_core[df_core["confirm_time"] >= wf_start_ms].copy()
    q_len = (vault_start_ms - wf_start_ms) / 4.0

    def _assign_fold(t: int) -> tuple[str, str]:
        if t >= vault_start_ms:
            return "Blind_Vault_6M", "BlindVault_6M"
        idx = min(3, max(0, int((t - wf_start_ms) // q_len)))
        return f"WF_Q{idx + 1}", "WalkForward_12M"

    fz = core_oos["confirm_time"].map(_assign_fold)
    core_oos["fold"] = [x[0] for x in fz]
    core_oos["zone"] = [x[1] for x in fz]
    core_oos["p_win"] = 0.50

    sim_ml_20 = simulate_shared_wallet(ml_pass, tf_minutes=tf_min)
    sim_ml_top10 = simulate_shared_wallet(ml_pass[ml_pass["symbol"].isin(top10_coins)], tf_minutes=tf_min)
    sim_core_20 = simulate_shared_wallet(core_oos, tf_minutes=tf_min)
    sim_core_top10 = simulate_shared_wallet(core_oos[core_oos["symbol"].isin(top10_coins)], tf_minutes=tf_min)

    for label, sim in [
        ("ML V2 (20 coin)   ", sim_ml_20),
        ("ML V2 (Top 10 OOS)", sim_ml_top10),
        ("Core V2 (20 coin) ", sim_core_20),
        ("Core V2 (Top 10)  ", sim_core_top10),
    ]:
        s = sim["summary"]
        bv = next((q for q in sim["quarterly"] if q["period"] == "Blind_Vault_6M"), {})
        print(
            f"  {label}: Final=${s.get('final_equity', 0):,.2f} ({s.get('net_profit_pct', 0):+.2f}%) | CAGR={s.get('cagr_pct', 0):+.1f}% | "
            f"MaxDD={s.get('max_drawdown_pct', 0):.2f}% | PF={s.get('profit_factor', 0):.2f} | WF Pos={s.get('wf_positive_quarters', 0)}/4 | "
            f"Blind6M={bv.get('return_pct', 0):+.2f}%",
            flush=True,
        )

    out = {
        "wallet_rules": {
            "initial_capital": 10000.0,
            "base_risk_pct": 1.0,
            "chop_risk_pct": 0.5,
            "max_open_total": 3,
            "max_open_same_dir": 2,
            "cooldown_bars_after_sl": 6,
        },
        "oos_coin_ranking_pre_vault": coin_rank,
        "top10_oos_coins": top10_coins,
        "ml_v2_20coins": {"summary": sim_ml_20["summary"], "quarterly": sim_ml_20["quarterly"]},
        "ml_v2_top10": {"summary": sim_ml_top10["summary"], "quarterly": sim_ml_top10["quarterly"]},
        "core_v2_20coins": {"summary": sim_core_20["summary"], "quarterly": sim_core_20["quarterly"]},
        "core_v2_top10": {"summary": sim_core_top10["summary"], "quarterly": sim_core_top10["quarterly"]},
    }
    with open(config.REPORTS_DIR / "v2_portfolio_sim.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("Hoan tat mo phong Portfolio vi chung -> reports/v2_portfolio_sim.json", flush=True)


if __name__ == "__main__":
    main()

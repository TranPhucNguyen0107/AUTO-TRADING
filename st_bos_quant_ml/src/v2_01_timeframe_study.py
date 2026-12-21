"""
V2 - BƯỚC 1: Nghiên cứu Đa khung thời gian & Phí thực tế Bitget Futures
(Maker 0.02% Limit/TP, Taker 0.05% Market/SL, slippage 2 bps).
Đối chiếu công bằng trên 20 coin x 3 năm giữa:
  1. 15m (HTF 1H)  — Limit Retest & Market on BOS
  2. 30m (HTF 4H)  — Limit Retest & Market on BOS
  3. 1H  (HTF 4H)  — Limit Retest & Market on BOS
  4. 1H  (HTF 1D)  — Limit Retest & Market on BOS
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config
from src.v2_engine import (
    build_btc_regime_context,
    compute_v2_metrics,
    enrich_indicators_v2,
    resample_ohlcv,
    run_backtest_v2,
)

TIMEFRAME_CONFIGS = [
    {"id": "15m_HTF1H", "label": "15m (HTF 1H)", "tf": 15, "htf": 60},
    {"id": "30m_HTF4H", "label": "30m (HTF 4H)", "tf": 30, "htf": 240},
    {"id": "1H_HTF4H",  "label": "1H (HTF 4H)",  "tf": 60, "htf": 240},
    {"id": "1H_HTF1D",  "label": "1H (HTF 1D)",  "tf": 60, "htf": 1440},
]


def _run_coin_tf(args: tuple[str, str, str, int, int, pd.DataFrame]) -> dict:
    sym, grp, p_str, tf_min, htf_min, btc_ctx = args
    df_15m = pd.read_parquet(p_str)
    df_tf = resample_ohlcv(df_15m, tf_min)
    df_ind = enrich_indicators_v2(df_tf, htf_minutes=htf_min, swing_len=5)

    p_lim = {"entryMode": "Pullback Retest", "adxMode": "min20", "useHtfFilter": True, "useBtcHtfFilter": False}
    p_mkt = {"entryMode": "Market on BOS",   "adxMode": "min20", "useHtfFilter": True, "useBtcHtfFilter": False}

    tr_lim, _ = run_backtest_v2(df_ind, p_lim, sym, grp, btc_ctx)
    tr_mkt, _ = run_backtest_v2(df_ind, p_mkt, sym, grp, btc_ctx)
    return {"symbol": sym, "tr_lim": tr_lim, "tr_mkt": tr_mkt}


def main() -> None:
    print("=== V2 BUOC 1: NGHIEN CUU DA KHUNG THOI GIAN & PHI BITGET MAKER/TAKER ===", flush=True)
    with open(config.REPORTS_DIR / "universe_top20.json", "r", encoding="utf-8") as f:
        universe = json.load(f)

    df_btc_15m = pd.read_parquet(config.RAW_DIR / "BTC_USDT_15m.parquet")
    results = []

    for cfg in TIMEFRAME_CONFIGS:
        btc_ctx = build_btc_regime_context(df_btc_15m, cfg["tf"], cfg["htf"])
        tasks = []
        for u in universe:
            sym = u["symbol"]
            p = config.RAW_DIR / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"
            if p.exists():
                tasks.append((sym, u.get("group", config.get_coin_group(sym)), str(p), cfg["tf"], cfg["htf"], btc_ctx))

        lim_dfs, mkt_dfs = [], []
        with ProcessPoolExecutor(max_workers=4) as pool:
            for fut in as_completed([pool.submit(_run_coin_tf, t) for t in tasks]):
                r = fut.result()
                if not r["tr_lim"].empty:
                    lim_dfs.append(r["tr_lim"])
                if not r["tr_mkt"].empty:
                    mkt_dfs.append(r["tr_mkt"])

        df_lim = pd.concat(lim_dfs, ignore_index=True) if lim_dfs else pd.DataFrame()
        df_mkt = pd.concat(mkt_dfs, ignore_index=True) if mkt_dfs else pd.DataFrame()

        m_lim = compute_v2_metrics(df_lim)
        m_mkt = compute_v2_metrics(df_mkt)
        results.append({
            "id": cfg["id"],
            "label": cfg["label"],
            "tf_min": cfg["tf"],
            "htf_min": cfg["htf"],
            "limit_retest": m_lim,
            "market_bos": m_mkt,
        })
        print(
            f"  {cfg['label']:14s} | Limit(0.02%): {m_lim['total_trades']:4d} tr, WR={m_lim['win_rate']:5.2f}%, PF={m_lim['profit_factor']:.3f}, TotR={m_lim['total_r']:+7.1f}R, DD={m_lim['max_drawdown_pct']:5.1f}%"
            f" || Market(0.05%): {m_mkt['total_trades']:4d} tr, WR={m_mkt['win_rate']:5.2f}%, PF={m_mkt['profit_factor']:.3f}, TotR={m_mkt['total_r']:+7.1f}R, DD={m_mkt['max_drawdown_pct']:5.1f}%",
            flush=True,
        )

    # Chọn khung thời gian có PF gốc (Limit Retest) cao nhất
    best_tf = max(results, key=lambda x: x["limit_retest"]["profit_factor"])
    out = {
        "fee_model": "Bitget Futures: Limit/TP Maker 0.02% (0 slip), Market/SL Taker 0.05% + 2 bps",
        "best_timeframe": best_tf["id"],
        "best_tf_min": best_tf["tf_min"],
        "best_htf_min": best_tf["htf_min"],
        "best_label": best_tf["label"],
        "comparison": results,
    }
    with open(config.REPORTS_DIR / "v2_timeframe_study.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print(f"\n==> KHUNG THOI GIAN CO LOI THE LOI MANH NHAT: {best_tf['label']} (PF Limit = {best_tf['limit_retest']['profit_factor']})", flush=True)


if __name__ == "__main__":
    main()

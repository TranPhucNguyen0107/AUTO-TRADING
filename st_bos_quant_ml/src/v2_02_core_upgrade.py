"""
V2 - BƯỚC 2: Sửa bộ lọc lõi theo đúng bằng chứng dữ liệu & Kiểm thử Exit.
- Chạy trên khung thời gian tốt nhất từ Bước 1 (và đối chiếu thêm 15m HTF 1H).
- Bắt buộc bật: BTC HTF EMA200 + Coin HTF EMA200 + RSI Cap (Long < 68, Short > 32) + Opp Wick < 0.45.
- Bỏ ADX >= 20; test 3 chế độ ADX: off | max28 | rising.
- Test slBufferAtr in [0.1, 0.25, 0.4], maxBosPerTrend in [1, 2].
- Test 3 kiểu Exit: fixed_2.0 | fixed_2.5 | partial_tp (50% @ 1.5R + BE + 50% Trailing ST).
- CHỈ chọn cấu hình tối ưu trên 30 tháng đầu (Train/Val), TUYỆT ĐỐI KHÔNG nhìn 6 tháng cuối (Blind Vault).
"""
from __future__ import annotations

import json
import sys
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


def _preload_coins(universe: list[dict], tf_min: int, htf_min: int) -> tuple[list[tuple[str, str, pd.DataFrame]], pd.DataFrame]:
    df_btc_15m = pd.read_parquet(config.RAW_DIR / "BTC_USDT_15m.parquet")
    btc_ctx = build_btc_regime_context(df_btc_15m, tf_min, htf_min)
    loaded = []
    for u in universe:
        sym = u["symbol"]
        p = config.RAW_DIR / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"
        if p.exists():
            df_tf = resample_ohlcv(pd.read_parquet(p), tf_min)
            df_ind = enrich_indicators_v2(df_tf, htf_minutes=htf_min, swing_len=5)
            loaded.append((sym, u.get("group", config.get_coin_group(sym)), df_ind))
    return loaded, btc_ctx


def _eval_config(loaded, btc_ctx, params: dict, vault_start_ms: int) -> dict:
    parts = []
    for sym, grp, df_ind in loaded:
        tr, _ = run_backtest_v2(df_ind, params, sym, grp, btc_ctx)
        if not tr.empty:
            parts.append(tr)
    df_all = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
    if df_all.empty:
        empty_m = compute_v2_metrics(df_all)
        return {"train_val": empty_m, "blind_6m": empty_m, "full_3y": empty_m}

    tv = df_all[df_all["confirm_time"] < vault_start_ms]
    bv = df_all[df_all["confirm_time"] >= vault_start_ms]
    return {
        "train_val": compute_v2_metrics(tv),
        "blind_6m": compute_v2_metrics(bv),
        "full_3y": compute_v2_metrics(df_all),
    }


def run_study_for_tf(universe: list[dict], tf_min: int, htf_min: int, label: str) -> dict:
    print(f"\n--- Dang chay Buoc 2 tren khung {label} ---", flush=True)
    loaded, btc_ctx = _preload_coins(universe, tf_min, htf_min)
    t_max = int(btc_ctx["timestamp"].max())
    vault_start_ms = t_max - 183 * 86400 * 1000  # 6 tháng cuối = Blind Vault

    base_core = {
        "entryMode": "Pullback Retest",
        "useHtfFilter": True,
        "useBtcHtfFilter": True,
        "useRsiCap": True,
        "rsiLongMax": 68.0,
        "rsiShortMin": 32.0,
        "useOppWickFilter": True,
        "maxOppWickRatio": 0.45,
        "useSlCap": True,
        "minSlAtr": 0.4,
        "maxSlAtr": 3.5,
    }

    # 1. So sánh 3 chế độ ADX (trên core mới, slBuffer=0.1, maxBos=1, fixed_2.0)
    adx_results = []
    for adx_m in ("off", "max28", "rising"):
        p = {**base_core, "adxMode": adx_m, "slBufferAtr": 0.1, "maxBosPerTrend": 1, "exitMode": "fixed_2.0"}
        ev = _eval_config(loaded, btc_ctx, p, vault_start_ms)
        adx_results.append({"adxMode": adx_m, **ev})
        print(f"  ADX={adx_m:6s} | TrainVal(30T): {ev['train_val']['total_trades']:4d} tr, WR={ev['train_val']['win_rate']:5.2f}%, PF={ev['train_val']['profit_factor']:.3f}, TotR={ev['train_val']['total_r']:+6.1f}R", flush=True)

    best_adx = max(adx_results, key=lambda x: x["train_val"]["profit_factor"])["adxMode"]

    # 2. So sánh slBufferAtr [0.1, 0.25, 0.4] x maxBosPerTrend [1, 2]
    geom_results = []
    for buf in (0.1, 0.25, 0.4):
        for mb in (1, 2):
            p = {**base_core, "adxMode": best_adx, "slBufferAtr": buf, "maxBosPerTrend": mb, "exitMode": "fixed_2.0"}
            ev = _eval_config(loaded, btc_ctx, p, vault_start_ms)
            geom_results.append({"slBufferAtr": buf, "maxBosPerTrend": mb, **ev})
            print(f"  Buf={buf:.2f}, maxBOS={mb} | TrainVal(30T): {ev['train_val']['total_trades']:4d} tr, WR={ev['train_val']['win_rate']:5.2f}%, PF={ev['train_val']['profit_factor']:.3f}, TotR={ev['train_val']['total_r']:+6.1f}R", flush=True)

    best_geom = max(geom_results, key=lambda x: x["train_val"]["profit_factor"])
    best_buf = best_geom["slBufferAtr"]
    best_mb = best_geom["maxBosPerTrend"]

    # 3. So sánh 3 kiểu Exit: fixed_2.0 | fixed_2.5 | partial_tp
    exit_results = []
    for ex_m in ("fixed_2.0", "fixed_2.5", "partial_tp"):
        p = {**base_core, "adxMode": best_adx, "slBufferAtr": best_buf, "maxBosPerTrend": best_mb, "exitMode": ex_m}
        ev = _eval_config(loaded, btc_ctx, p, vault_start_ms)
        exit_results.append({"exitMode": ex_m, **ev})
        print(
            f"  Exit={ex_m:10s} | TrainVal(30T): WR={ev['train_val']['win_rate']:5.2f}%, PF={ev['train_val']['profit_factor']:.3f}, TotR={ev['train_val']['total_r']:+6.1f}R "
            f"| Blind6M: WR={ev['blind_6m']['win_rate']:5.2f}%, PF={ev['blind_6m']['profit_factor']:.3f}, TotR={ev['blind_6m']['total_r']:+5.1f}R",
            flush=True,
        )

    best_exit = max(exit_results, key=lambda x: x["train_val"]["profit_factor"])["exitMode"]
    best_params = {
        **base_core,
        "tf_min": tf_min,
        "htf_min": htf_min,
        "label": label,
        "adxMode": best_adx,
        "slBufferAtr": best_buf,
        "maxBosPerTrend": best_mb,
        "exitMode": best_exit,
    }
    best_eval = next(e for e in exit_results if e["exitMode"] == best_exit)

    return {
        "label": label,
        "tf_min": tf_min,
        "htf_min": htf_min,
        "adx_study": adx_results,
        "geom_study": geom_results,
        "exit_study": exit_results,
        "best_params": best_params,
        "best_eval": best_eval,
    }


def main() -> None:
    print("=== V2 BUOC 2: NANG CAP BO LOC LOI & KIEM THU EXIT (KHONG NHIN BLIND VAULT) ===", flush=True)
    with open(config.REPORTS_DIR / "universe_top20.json", "r", encoding="utf-8") as f:
        universe = json.load(f)
    with open(config.REPORTS_DIR / "v2_timeframe_study.json", "r", encoding="utf-8") as f:
        tf_study = json.load(f)

    best_tf_min = int(tf_study["best_tf_min"])
    best_htf_min = int(tf_study["best_htf_min"])
    best_label = str(tf_study["best_label"])

    studies = {}
    studies["best_tf"] = run_study_for_tf(universe, best_tf_min, best_htf_min, best_label)
    if best_tf_min != 30:
        studies["m30_ref"] = run_study_for_tf(universe, 30, 240, "30m (HTF 4H)")
    if best_tf_min != 15:
        studies["m15_ref"] = run_study_for_tf(universe, 15, 60, "15m (HTF 1H)")

    # Chọn khung mạnh nhất sau khi nâng cấp lõi (ưu tiên PF * sqrt(Trades) trên Train/Val 30T — không nhìn Blind Vault)
    best_key = max(
        studies.keys(),
        key=lambda k: studies[k]["best_eval"]["train_val"]["expectancy_r"] * (studies[k]["best_eval"]["train_val"]["total_trades"] ** 0.5),
    )
    studies["selected_for_v2"] = best_key

    with open(config.REPORTS_DIR / "v2_core_upgrade.json", "w", encoding="utf-8") as f:
        json.dump(studies, f, indent=2, ensure_ascii=False)

    bp = studies["best_tf"]["best_params"]
    be = studies["best_tf"]["best_eval"]
    print(f"\n==> CAU HINH LOI TOI UU TREN {best_label}: ADX={bp['adxMode']}, Buf={bp['slBufferAtr']}, maxBOS={bp['maxBosPerTrend']}, Exit={bp['exitMode']}", flush=True)
    print(f"    Train/Val 30T: PF={be['train_val']['profit_factor']} | WR={be['train_val']['win_rate']}% | TotR={be['train_val']['total_r']}R", flush=True)
    print(f"    Blind Vault 6T: PF={be['blind_6m']['profit_factor']} | WR={be['blind_6m']['win_rate']}% | TotR={be['blind_6m']['total_r']}R", flush=True)


if __name__ == "__main__":
    main()

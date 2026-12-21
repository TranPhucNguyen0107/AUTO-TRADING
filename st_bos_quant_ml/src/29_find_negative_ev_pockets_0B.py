"""
Tìm đúng các vùng GIAO CẮT ÂM TIỀN THẬT (PF < 1.00 — càng đánh càng lỗ) trong PA 0 (0B)
trên Top 1–20 VÀ kiểm chứng chéo trên Top 21–40 (Out-of-Sample), rồi backtest 8 năm
để xem khi cắt bỏ đúng các vùng lỗ đó (+ thử giảm lỗ nửa chừng -0.5R @ 1.2R và đệm SL 0.20 ATR)
có TĂNG ĐỒNG THỜI cả WR, PF, Tổng R (> +1,767.6R) và GIẢM SL thật sự hay không.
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

_spec = importlib.util.spec_from_file_location("f26", ROOT / "src" / "26_forensics_0B_8y.py")
f26 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(f26)


def _worker(args: tuple[str, str, str]) -> list[dict]:
    return f26.run_coin_forensics(args)


def _eval_mask(df: pd.DataFrame, bad_mask: pd.Series, label: str) -> None:
    bad = df[bad_mask]
    keep = df[~bad_mask]
    rb = bad["r_mult"].to_numpy()
    rk = keep["r_mult"].to_numpy()
    pf_b = (rb[rb > 0].sum() / abs(rb[rb <= 0].sum())) if (rb <= 0).any() else 99.0
    pf_k = (rk[rk > 0].sum() / abs(rk[rk <= 0].sum())) if (rk <= 0).any() else 99.0
    print(
        f"  {label:46s} | Bo:{len(bad):4d} tr (SL:{int(bad['is_sl'].sum()):4d}, PF {pf_b:.3f}, {rb.sum():+6.1f}R) "
        f"-> Con:{len(keep):5d} tr | SL {keep['is_sl'].mean()*100:4.1f}% | WR {(rk>0).mean()*100:4.1f}% | PF {pf_k:.3f} | {rk.sum():+7.1f}R",
        flush=True,
    )


def main() -> None:
    merged_dir = config.DATA_DIR / "merged_2018_2026"
    u20 = {x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top20_2018_2022.json").read_text(encoding="utf-8"))}
    u40 = [x["symbol"] for x in json.loads((config.REPORTS_DIR / "universe_top40_8y.json").read_text(encoding="utf-8"))]
    tasks = [
        (sym, str(merged_dir / f"{sym.split(':')[0].replace('/', '_')}_15m.parquet"), "TOP1_20" if sym in u20 else "TOP21_40")
        for sym in u40
    ]

    all_rec: list[dict] = []
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(_worker, t) for t in tasks]):
            all_rec.extend(fut.result())

    df_all = pd.DataFrame(all_rec)
    df20 = df_all[df_all["grp"] == "TOP1_20"].copy()
    df_oos = df_all[df_all["grp"] == "TOP21_40"].copy()

    def build_rules(d: pd.DataFrame) -> list[tuple[str, pd.Series]]:
        sl_hi = d["sl_pct"] > 1.80
        wknd = d["weekend"]
        late = d["hour"] >= 18
        far_e = d["dist_e200"] > 5.0
        far_4h = d["dist_4h"] > 10.0
        wick_hi = d["opp_wick"] > 0.35
        rsi_hot = d["rsi_dir"] > 78.0
        is_long = d["side"] == 1
        return [
            ("R1. Cuoi tuan + SL > 1.8%", wknd & sl_hi),
            ("R2. Phien Khuya (18-23U) + SL > 1.8%", late & sl_hi),
            ("R3. Cuoi tuan + Phien Khuya (18-23U)", wknd & late),
            ("R4. LONG + SL > 1.8%", is_long & sl_hi),
            ("R5. Xa EMA200 M15 (>5 ATR) + SL > 1.8%", far_e & sl_hi),
            ("R6. Xa EMA200 4H (>10%) + SL > 1.8%", far_4h & sl_hi),
            ("R7. Rau nguoc > 35% + SL > 1.8%", wick_hi & sl_hi),
            ("R8. RSI cuc nong (> 78)", rsi_hot),
            ("R9. Cuoi tuan + Xa EMA200 M15 (>5 ATR)", wknd & far_e),
            ("R10. Rau nguoc > 45% + Cuoi tuan", (d["opp_wick"] > 0.45) & wknd),
            ("COMBO A: Bo (Wknd&SL>1.8) | (Late&SL>1.8) | RSI>78", (wknd & sl_hi) | (late & sl_hi) | rsi_hot),
            ("COMBO B: COMBO A | (Xa EMA200>5ATR & SL>1.8)", (wknd & sl_hi) | (late & sl_hi) | rsi_hot | (far_e & sl_hi)),
            ("COMBO C: COMBO B | (LONG & SL>1.8) | (Wknd & Late)", (wknd & sl_hi) | (late & sl_hi) | rsi_hot | (far_e & sl_hi) | (is_long & sl_hi) | (wknd & late)),
        ]

    print(f"=== TOP 1-20 GOC: {len(df20)} tr | SL {df20['is_sl'].mean()*100:.1f}% | WR {(df20['r_mult']>0).mean()*100:.1f}% | Tong {df20['r_mult'].sum():+.1f}R ===", flush=True)
    for lbl, m in build_rules(df20):
        _eval_mask(df20, m, lbl)

    print(f"\n=== TOP 21-40 (OOS) GOC: {len(df_oos)} tr | SL {df_oos['is_sl'].mean()*100:.1f}% | WR {(df_oos['r_mult']>0).mean()*100:.1f}% | Tong {df_oos['r_mult'].sum():+.1f}R ===", flush=True)
    for lbl, m in build_rules(df_oos):
        _eval_mask(df_oos, m, lbl)

    print(f"\n=== TOAN BO 40 COIN GOC: {len(df_all)} tr | SL {df_all['is_sl'].mean()*100:.1f}% | WR {(df_all['r_mult']>0).mean()*100:.1f}% | Tong {df_all['r_mult'].sum():+.1f}R ===", flush=True)
    for lbl, m in build_rules(df_all):
        _eval_mask(df_all, m, lbl)


if __name__ == "__main__":
    main()

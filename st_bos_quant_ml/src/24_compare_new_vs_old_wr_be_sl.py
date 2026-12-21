"""
Thống kê chi tiết 8 năm (2018–2026): Win (WR%), BE (BE%), SL (SL%), Tổng R, PF, Ví chung
so sánh trực tiếp giữa:
  - Bản cũ: Trail ST M15(3.0) @ 1.2R (BE 0.0R)
  - Code mới đang xài: Trail ST 1H(2.5) @ 2.0R + Sàn +0.3R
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

_spec = importlib.util.spec_from_file_location("b23", ROOT / "src" / "23_backtest_40coins_8y.py")
b23 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(b23)


def _worker(args: tuple[str, str, str]) -> dict[str, list[tuple]]:
    res = b23.run_coin(args)
    return {"OLD": res["M15_12R"], "NEW": res["H1_25_F03"]}


def stats_line(df: pd.DataFrame, label: str) -> None:
    r = df["r_mult"].to_numpy(dtype=np.float64)
    n = len(r)
    w = int((r > 0.0).sum())
    be = int(((r <= 0.0) & (r > -0.25)).sum())
    sl = int((r <= -0.25).sum())
    gw, gl = float(r[r > 0].sum()), float(np.abs(r[r <= 0].sum()))
    pf = gw / gl if gl > 0 else 99.0
    tot_r = float(r.sum())
    eq, cagr, dd = b23.sim_wallet(df)
    print(
        f"  {label:30s} | {n:5d} tr | W:{w:5d} ({w/n*100:5.2f}%) | BE:{be:4d} ({be/n*100:4.2f}%) | "
        f"SL:{sl:5d} ({sl/n*100:5.2f}%) | PF {pf:.3f} | {tot_r:+7.1f}R | Vi ${eq:7,.0f} (DD {dd:4.1f}%)",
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

    agg = {"OLD": [], "NEW": []}
    with ProcessPoolExecutor(max_workers=4) as pool:
        for fut in as_completed([pool.submit(_worker, t) for t in tasks]):
            res = fut.result()
            agg["OLD"].extend(res["OLD"])
            agg["NEW"].extend(res["NEW"])

    dfs = {}
    for k in ("OLD", "NEW"):
        df = pd.DataFrame(agg[k], columns=["symbol", "grp", "side", "entry_time", "exit_time", "r_mult"])
        df["year"] = pd.to_datetime(df["entry_time"], unit="ms", utc=True).dt.year
        dfs[k] = df

    print("=== 1. TOP 1-20 COIN (2018-2026) ===", flush=True)
    stats_line(dfs["OLD"][dfs["OLD"]["grp"] == "TOP1_20"], "Ban cu (M15 @1.2R)")
    stats_line(dfs["NEW"][dfs["NEW"]["grp"] == "TOP1_20"], "Code moi (1H 2.5 @2.0R +0.3R)")

    print("\n=== 2. TOAN BO 40 COIN (2018-2026) ===", flush=True)
    stats_line(dfs["OLD"], "Ban cu (M15 @1.2R)")
    stats_line(dfs["NEW"], "Code moi (1H 2.5 @2.0R +0.3R)")

    print("\n=== 3. CHI TIET TUNG NAM — TOP 1-20 COIN (2018 -> 2026) ===", flush=True)
    print("  Nam  | [CU]  Lenh   WR%    BE%    SL%     Tong R  | [MOI] Lenh   WR%    BE%    SL%     Tong R", flush=True)
    d_old = dfs["OLD"][dfs["OLD"]["grp"] == "TOP1_20"]
    d_new = dfs["NEW"][dfs["NEW"]["grp"] == "TOP1_20"]
    for y in sorted(d_old["year"].unique()):
        ro = d_old.loc[d_old["year"] == y, "r_mult"].to_numpy(dtype=np.float64)
        rn = d_new.loc[d_new["year"] == y, "r_mult"].to_numpy(dtype=np.float64)
        no, nn = len(ro), len(rn)
        print(
            f"  {y} | {no:5d} {(ro>0).mean()*100:5.1f}% {((ro<=0)&(ro>-0.25)).mean()*100:5.1f}% {(ro<=-0.25).mean()*100:5.1f}% {ro.sum():+8.1f}R | "
            f"{nn:5d} {(rn>0).mean()*100:5.1f}% {((rn<=0)&(rn>-0.25)).mean()*100:5.1f}% {(rn<=-0.25).mean()*100:5.1f}% {rn.sum():+8.1f}R",
            flush=True,
        )


if __name__ == "__main__":
    main()

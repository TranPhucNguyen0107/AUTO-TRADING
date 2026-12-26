"""
LM v4 Champion Live Scorer & Walk-Forward Stats Lookup cho Bitget Demo/Live Bot.
- Chạy hoàn toàn tự động khi cfg.use_lm_filter == True.
- Khi cfg.use_lm_filter == False: không gọi bất kỳ hàm nào -> bot chạy 100% nguyên trạng.
- Tích hợp:
    1. Live Gatekeeper (<50ms): nạp sl_nham_gatekeeper_v4_champion.pkl + sl_memory_bank_v3.npz +
       kéo nhanh Derivatives/Microflow live từ Binance Futures public API (fallback an toàn nếu lỗi mạng).
    2. Historical WF Lookup (lm_v4_wf_mults.parquet): phục vụ backtest_engine.py & preview_8y_stats_lm.json
       với 100% kết quả Walk-Forward Out-of-Sample không lookahead.
"""
from __future__ import annotations

from datetime import datetime
import json
import os
import pickle
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests
from requests.adapters import HTTPAdapter

_HTTP_SESSION = requests.Session()
_HTTP_ADAPTER = HTTPAdapter(pool_connections=16, pool_maxsize=32)
_HTTP_SESSION.mount("https://", _HTTP_ADAPTER)
_HTTP_SESSION.mount("http://", _HTTP_ADAPTER)

BOT_DIR = Path(__file__).resolve().parent
DATA_DIR = BOT_DIR.parent
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
V4_MODEL_PATH = SL_AI_DIR / "sl_nham_gatekeeper_v4_champion.pkl"
V3_MODEL_PATH = SL_AI_DIR / "sl_nham_gatekeeper_v3.pkl"
TRAIL_MODEL_PATH = SL_AI_DIR / "ml_dynamic_trail_c1.pkl"
MEMORY_BANK_PATH = SL_AI_DIR / "sl_memory_bank_v3.npz"
KNN_META_PATH = SL_AI_DIR / "knn_memory_meta.json"
WF_MULTS_PATH = SL_AI_DIR / "lm_v4_wf_mults.parquet"

_LOCK = threading.RLock()
_BUNDLE_CACHE: dict[str, Any] | None = None
_TRAIL_BUNDLE_CACHE: dict[str, Any] | None = None
_MEM_CACHE: dict[str, Any] | None = None
_WF_LOOKUP: dict[tuple[str, int], tuple[float, float]] | None = None  # (base_sym, entry_ts) -> (base_mult, is_boost)


def _sym_to_base(sym: str) -> str:
    return sym.split("/")[0].strip().upper()


def load_wf_mult_lookup() -> dict[tuple[str, int], tuple[float, float]]:
    """Load pre-computed OOS Walk-Forward multipliers (0.0 / 0.5 / 1.0 / boost_flag) for fast backtest."""
    global _WF_LOOKUP
    with _LOCK:
        if _WF_LOOKUP is not None:
            return _WF_LOOKUP
        out: dict[tuple[str, int], tuple[float, float]] = {}
        if WF_MULTS_PATH.exists():
            df = pd.read_parquet(WF_MULTS_PATH)
            for sym, ts, bm, is_b in zip(
                df["base"].to_numpy(),
                df["entry_ts"].to_numpy(dtype=np.int64),
                df["base_mult"].to_numpy(dtype=np.float64),
                df["is_boost"].to_numpy(dtype=np.int8),
            ):
                out[(str(sym), int(ts))] = (float(bm), float(is_b))
        _WF_LOOKUP = out
        return out


def get_historical_lm_mult(sym: str, entry_ts: int, boost_mult: float = 1.25) -> float:
    """Return OOS Walk-Forward size multiplier for a historical trade (defaults to 1.0 if outside WF coverage)."""
    lookup = load_wf_mult_lookup()
    base = _sym_to_base(sym)
    hit = lookup.get((base, int(entry_ts)))
    if hit is None:
        return 1.0
    bm, is_b = hit
    if is_b > 0.5:
        return float(max(1.0, boost_mult))
    return float(bm)


def reload_lm_v4_models() -> None:
    """Hot-reload LM v4 entry model, ML Trailing C1 model, 8-year memory bank, and WF multipliers into RAM."""
    global _BUNDLE_CACHE, _TRAIL_BUNDLE_CACHE, _MEM_CACHE, _WF_LOOKUP
    with _LOCK:
        _BUNDLE_CACHE = None
        _TRAIL_BUNDLE_CACHE = None
        _MEM_CACHE = None
        _WF_LOOKUP = None
    _load_v4_bundle()
    _load_trail_bundle()
    _load_memory_bank()
    load_wf_mult_lookup()


def _compute_online_memory_from_state(symbol: str, state: dict[str, Any] | None) -> dict[str, float]:
    """Compute live coin_sl_streak, mkt_sl_rate_6h/24h, mkt_net_r_6h directly from bot history."""
    out = {
        "coin_sl_streak": 0.0,
        "coin_sl_cnt_24h": 0.0,
        "coin_sl_cnt_72h": 0.0,
        "coin_last_r": 0.0,
        "coin_hrs_last_sl": 168.0,
        "mkt_sl_rate_6h": 0.35,
        "mkt_sl_rate_24h": 0.35,
        "mkt_net_r_6h": 0.0,
    }
    if not state:
        return out
    hist = state.get("history") or []
    if not hist:
        return out

    now_ts = time.time()
    coin_streak = 0
    coin_sl_24 = 0
    coin_sl_72 = 0
    last_r_found = False
    last_sl_hrs = 168.0
    mkt_6h_r: list[float] = []
    mkt_6h_sl: list[int] = []
    mkt_24h_sl: list[int] = []

    for h in reversed(hist):
        rv = float(h.get("r_multiple") or 0.0)
        is_sl = 1 if rv <= -0.5 else 0
        dt_h = None
        ca = str(h.get("closed_at") or "").strip()
        if ca:
            try:
                from datetime import datetime
                dt_obj = datetime.strptime(ca[:16], "%Y-%m-%d %H:%M")
                dt_h = max(0.0, (now_ts - dt_obj.timestamp()) / 3600.0)
            except Exception:
                dt_h = None

        if dt_h is not None and dt_h <= 6.0:
            mkt_6h_r.append(float(np.clip(rv, -1.5, 5.0)))
            mkt_6h_sl.append(is_sl)
        if dt_h is not None and dt_h <= 24.0:
            mkt_24h_sl.append(is_sl)

        if str(h.get("symbol", "")) == symbol:
            if not last_r_found:
                out["coin_last_r"] = float(np.clip(rv, -1.5, 5.0))
                last_r_found = True
            if is_sl and dt_h is not None:
                last_sl_hrs = min(last_sl_hrs, dt_h)
                if dt_h <= 24.0:
                    coin_sl_24 += 1
                if dt_h <= 72.0:
                    coin_sl_72 += 1

    # Coin consecutive SL streak from most recent trade backwards
    for h in reversed(hist):
        if str(h.get("symbol", "")) != symbol:
            continue
        rv = float(h.get("r_multiple") or 0.0)
        if rv <= -0.5:
            coin_streak += 1
        elif rv > 0:
            break

    out["coin_sl_streak"] = float(coin_streak)
    out["coin_sl_cnt_24h"] = float(coin_sl_24)
    out["coin_sl_cnt_72h"] = float(coin_sl_72)
    out["coin_hrs_last_sl"] = float(min(last_sl_hrs, 168.0))
    if len(mkt_6h_sl) >= 2:
        out["mkt_sl_rate_6h"] = float(np.mean(mkt_6h_sl))
        out["mkt_net_r_6h"] = float(np.mean(mkt_6h_r))
    if len(mkt_24h_sl) >= 3:
        out["mkt_sl_rate_24h"] = float(np.mean(mkt_24h_sl))
    return out


def append_closed_trade_to_memory(
    symbol: str,
    side: str,
    entry_ts: int,
    exit_ts: int,
    net_r: float,
    max_r: float,
    exit_type: str,
    feat_snapshot: dict[str, Any] | None,
) -> bool:
    """
    Auto-Append closed live/demo trade into sl_memory_bank_v3.npz + RAM cache (atomic write).
    Helps LM v4 continuously learn from newly closed SL/Win trades in real time.
    """
    if not feat_snapshot or not MEMORY_BANK_PATH.exists() or not KNN_META_PATH.exists():
        return False
    mb = _load_memory_bank()
    if mb is None:
        return False
    try:
        raw = np.array([
            float(feat_snapshot[c]) if (c in feat_snapshot and feat_snapshot[c] is not None and not np.isnan(float(feat_snapshot[c]))) else mb["med"][i]
            for i, c in enumerate(mb["cols"])
        ], dtype=np.float64)
        z = np.clip((raw - mb["med"]) / mb["iqr"], -4.0, 4.0)
        vec = (z / max(float(np.linalg.norm(z)), 1e-9)).astype(np.float32).reshape(1, -1)

        is_fsl = np.int8(1 if (exit_type == "sl" or net_r <= -0.8) else 0)
        is_sln = np.int8(1 if (is_fsl == 1 and max_r < 0.75) else 0)
        is_sup = np.int8(1 if net_r >= 3.0 else 0)
        sym_clean = f"{_sym_to_base(symbol)}/USDT"

        with _LOCK:
            data = dict(np.load(MEMORY_BANK_PATH, allow_pickle=False))
            data["vectors"] = np.vstack([data["vectors"].astype(np.float32), vec])
            data["entry_ts"] = np.append(data["entry_ts"], np.int64(entry_ts))
            data["exit_ts"] = np.append(data["exit_ts"], np.int64(exit_ts))
            data["symbols"] = np.append(data["symbols"], np.array([sym_clean], dtype="U16"))
            data["sides"] = np.append(data["sides"], np.array([side.lower()], dtype="U8"))
            data["is_sl_nham"] = np.append(data["is_sl_nham"], is_sln)
            data["is_full_sl"] = np.append(data["is_full_sl"], is_fsl)
            data["is_super_win"] = np.append(data["is_super_win"], is_sup)
            data["net_r"] = np.append(data["net_r"], np.float32(net_r))
            data["max_r"] = np.append(data["max_r"], np.float32(max_r))

            tmp_path = MEMORY_BANK_PATH.with_name("sl_memory_bank_v3.tmp.npz")
            np.savez_compressed(tmp_path, **data)
            os.replace(tmp_path, MEMORY_BANK_PATH)

            # Update in-RAM cache immediately
            mb["vectors"] = data["vectors"]
            mb["is_sl_nham"] = data["is_sl_nham"].astype(np.float32)
            mb["is_full_sl"] = data["is_full_sl"].astype(np.float32)
            mb["is_super_win"] = data["is_super_win"].astype(np.float32)
            mb["net_r"] = np.clip(data["net_r"].astype(np.float32), -1.5, 6.0)
            mb["max_r"] = np.clip(data["max_r"].astype(np.float32), 0.0, 10.0)
        return True
    except Exception:
        return False


def _load_v4_bundle() -> dict[str, Any] | None:
    global _BUNDLE_CACHE
    with _LOCK:
        if _BUNDLE_CACHE is not None:
            return _BUNDLE_CACHE
        p = V4_MODEL_PATH if V4_MODEL_PATH.exists() else (V3_MODEL_PATH if V3_MODEL_PATH.exists() else None)
        if p is None:
            return None
        with open(p, "rb") as f:
            _BUNDLE_CACHE = pickle.load(f)
        return _BUNDLE_CACHE


def _load_memory_bank() -> dict[str, Any] | None:
    global _MEM_CACHE
    with _LOCK:
        if _MEM_CACHE is not None:
            return _MEM_CACHE
        if not MEMORY_BANK_PATH.exists() or not KNN_META_PATH.exists():
            return None
        meta = json.loads(KNN_META_PATH.read_text(encoding="utf-8"))
        npz = np.load(MEMORY_BANK_PATH, allow_pickle=False)
        _MEM_CACHE = {
            "cols": list(meta["cols"]),
            "med": np.asarray(meta["med"], dtype=np.float64),
            "iqr": np.asarray(meta["iqr"], dtype=np.float64),
            "k": int(meta.get("k", 35)),
            "vectors": npz["vectors"].astype(np.float32),
            "symbols": npz["symbols"] if "symbols" in npz else None,
            "sides": npz["sides"] if "sides" in npz else None,
            "entry_ts": npz["entry_ts"] if "entry_ts" in npz else None,
            "is_sl_nham": npz["is_sl_nham"].astype(np.float32),
            "is_full_sl": npz["is_full_sl"].astype(np.float32),
            "is_super_win": npz["is_super_win"].astype(np.float32),
            "net_r": np.clip(npz["net_r"].astype(np.float32), -1.5, 6.0),
            "max_r": np.clip(npz["max_r"].astype(np.float32), 0.0, 10.0),
        }
        return _MEM_CACHE


FEATURE_VI: dict[str, str] = {
    "sl_pct": "Độ rộng SL gốc (%)",
    "vol_ratio": "Đột biến Volume M15",
    "body_ratio": "Độ đặc thân nến phá BOS",
    "opp_wick_ratio": "Râu cản ngược chiều",
    "rsi_aligned": "RSI M15 theo hướng lệnh",
    "m15_vol_ratio": "Độ nén biến động ATR14/50",
    "ema_dist_atr": "Khoảng cách tới EMA200 M15",
    "room_4h_r": "Khoảng trống sóng khung 4H",
    "room_1h_r": "Khoảng trống sóng khung 1H",
    "dist_wall_4h_r": "Khoảng cách tới tường Swing 4H",
    "dist_pdhl_r": "Khoảng cách tới đỉnh/đáy ngày (PDH/PDL)",
    "dist_weekly_hl_r": "Khoảng cách tới đỉnh/đáy tuần",
    "wall_squeeze_r": "Khoảng thở trước tường thanh khoản",
    "pos_in_weekly_range": "Vị trí giá trong biên độ 7 ngày",
    "near_wall_1r": "Sát tường 4H/1D (<1R)",
    "m5_last_taker_dir": "Lực mua/bán Taker 5m cuối nến",
    "m5_taker_accel": "Gia tốc Taker 5m trong nến BOS",
    "m5_last_bar_fade": "Độ giữ lực 5m cuối trước khi đóng",
    "m5_vol_frontload": "Tỷ trọng Volume đầu nến 5m",
    "m5_absorption_score": "Dấu hiệu tường hấp thụ 5m cuối",
    "m5_whale_size_ratio": "Cỡ lệnh trung bình cá mập 5m",
    "mf_fut_delta_dir": "Dòng tiền Futures Delta 15m",
    "mf_spot_delta_dir": "Dòng tiền Spot Delta 15m",
    "mf_basis_dir": "Chênh lệch Basis Futures-Spot",
    "funding_bps_dir": "Funding Rate theo hướng lệnh",
    "funding_z30d_dir": "Độ nóng Funding Z-score 30 ngày",
    "oi_chg_1h": "Biến động Open Interest 1h",
    "oi_chg_4h": "Biến động Open Interest 4h",
    "oi_chg_24h": "Biến động Open Interest 24h",
    "ls_global_dir": "Tỷ lệ Long/Short Retail",
    "ls_top_dir": "Định vị Top Trader",
    "smart_money_div_dir": "Phân kỳ Smart Money vs Retail",
    "taker_ratio_dir": "Tỷ lệ Taker Buy/Sell 15m",
    "taker_ratio_4h_dir": "Tỷ lệ Taker Buy/Sell 4h",
    "bybit_fr_btc_dir": "Funding BTC sàn Bybit",
    "xex_fr_spread_btc_dir": "Chênh lệch Funding BTC Binance-Bybit",
    "xex_fr_spread_eth_dir": "Chênh lệch Funding ETH Binance-Bybit",
    "funding_x_oi_squeeze": "Chỉ báo quá tải Funding × OI",
    "crowded_ls_squeeze": "Áp lực đám đông Funding × L/S",
    "mins_to_funding_8h": "Thời gian tới giờ trả Funding 8h",
    "herd_same_dir_1h": "Số coin phá cùng chiều trong 1h",
    "btc_ret_1h_dir": "Đà BTC 1h thuận chiều",
    "btc_ret_4h_dir": "Đà BTC 4h thuận chiều",
    "btc_ret_12h_dir": "Đà BTC 12h thuận chiều",
    "btc_adx_1h": "Sức mạnh xu hướng BTC 1H (ADX)",
    "btc_pos_24h_dir": "Vị trí giá BTC 24h",
    "btc_chop_15m": "Độ nhiễu răng cưa của BTC",
    "rel_str_btc_4h": "Sức mạnh tương đối coin vs BTC 4h",
    "rel_str_btc_12h": "Sức mạnh tương đối coin vs BTC 12h",
    "chop_15m": "Độ nhiễu sideway M15 (CHOP)",
    "chop_1h": "Độ nhiễu sideway 1H (CHOP)",
    "adx_15m": "Sức mạnh xu hướng M15 (ADX)",
    "adx_1h": "Sức mạnh xu hướng 1H (ADX)",
    "st_flips_12h": "Số lần đảo Supertrend 12h",
    "st_flips_24h": "Số lần đảo Supertrend 24h",
    "coin_sl_streak": "Chuỗi SL liên tiếp của coin này",
    "mkt_sl_rate_6h": "Tỷ lệ SL toàn thị trường 6h qua",
    "mkt_sl_rate_24h": "Tỷ lệ SL toàn thị trường 24h qua",
    "mf_spot_vol_share": "Tỷ trọng Volume Spot / (Spot+Futures)",
    "mf_spot_vol_share_z24h": "Đột biến tỷ trọng Spot Z-score 24h",
    "mf_spot_vol_share_chg4h": "Thay đổi tỷ trọng Spot 4h",
    "mf_spot_cvd_1h_dir": "Tích lũy Spot CVD 1h thuận chiều",
    "mf_spot_cvd_4h_dir": "Tích lũy Spot CVD 4h thuận chiều",
    "mf_spot_cvd_24h_dir": "Tích lũy Spot CVD 24h thuận chiều",
    "mf_fut_cvd_1h_dir": "Tích lũy Futures CVD 1h thuận chiều",
    "mf_fut_cvd_4h_dir": "Tích lũy Futures CVD 4h thuận chiều",
    "mf_fut_cvd_24h_dir": "Tích lũy Futures CVD 24h thuận chiều",
    "mf_perp_spot_div_15m_dir": "Phân kỳ Futures vs Spot 15m",
    "mf_perp_spot_div_1h_dir": "Phân kỳ Futures vs Spot 1h",
    "mf_perp_spot_div_4h_dir": "Phân kỳ Futures vs Spot 4h",
    "mf_perp_spot_div_24h_dir": "Phân kỳ Futures vs Spot 24h",
    "mf_basis_4h_mean_dir": "Basis Futures-Spot trung bình 4h",
    "mf_basis_z24h_dir": "Độ nóng Basis Z-score 24h",
    "mf_basis_chg_1h_dir": "Tốc độ phình Basis 1h",
    "mf_fut_trades_ratio": "Đột biến số lệnh khớp Futures 15m",
    "br_mkt_green_1h_dir": "Độ rộng thị trường 1h thuận chiều",
    "br_mkt_green_4h_dir": "Độ rộng thị trường 4h thuận chiều",
    "br_mkt_med_ret_1h_dir": "Trung vị đà thị trường 1h",
    "br_mkt_med_ret_4h_dir": "Trung vị đà thị trường 4h",
    "br_alt_beat_btc_1h_dir": "Tỷ lệ Altcoin mạnh hơn BTC 1h",
    "br_alt_beat_btc_4h_dir": "Tỷ lệ Altcoin mạnh hơn BTC 4h",
    "br_btc_dom_4h_dir": "Áp lực hút máu BTC Dominance 4h",
    "br_mkt_vol_surge": "Đột biến Volume toàn thị trường",
    "br_eth_btc_1h_dir": "Đà ETH/BTC 1h thuận chiều",
    "br_eth_btc_4h_dir": "Đà ETH/BTC 4h thuận chiều",
    "br_eth_btc_24h_dir": "Đà ETH/BTC 24h thuận chiều",
    "br_sol_btc_4h_dir": "Đà SOL/BTC 4h thuận chiều",
    "br_sol_btc_24h_dir": "Đà SOL/BTC 24h thuận chiều",
    "br_coin_excess_4h_dir": "Độ vượt trội coin vs thị trường 4h",
    "br_herd_same_15m": "Số coin nổ tín hiệu cùng nến M15",
    "m1_break_minute": "Phút phá BOS trong nến M15 (1m)",
    "m1_hold_ratio": "Độ giữ giá sau khi phá (1m)",
    "m1_last3_ret_ratio": "Biên độ giật 3 phút cuối (1m)",
    "m1_last3_vol_share": "Tỷ trọng Volume 3 phút cuối (1m)",
    "m1_last3_taker_dir": "Lực Taker 3 phút cuối (1m)",
    "m1_last1_taker_dir": "Lực Taker phút 14 cuối nến (1m)",
    "m1_cvd_slope_dir": "Độ dốc CVD 1 phút trong nến BOS",
    "m1_cvd_end_div": "Phân kỳ tụt CVD 1m cuối nến",
    "m1_max_vol_min": "Phút bùng nổ Volume lớn nhất (1m)",
    "m1_climax_vol_ratio": "Độ dựng đứng Volume 1 phút cực đại",
    "m1_green_mins_ratio": "Tỷ lệ phút 1m thuận chiều lệnh",
    "m1_whale_last3": "Cỡ lệnh cá mập 3 phút cuối (1m)",
    "m1_pre15_taker_dir": "Lực Taker 15 phút trước phá BOS",
    "m1_vol_accel_ratio": "Gia tốc Volume nửa cuối nến M15",
}


def _query_memory_with_cases(feat: dict[str, Any], top_cases: int = 3) -> tuple[dict[str, float], list[dict[str, Any]]]:
    mb = _load_memory_bank()
    if mb is None:
        return {}, []
    raw = np.array([
        float(feat[c]) if (c in feat and feat[c] is not None and not np.isnan(float(feat[c]))) else mb["med"][i]
        for i, c in enumerate(mb["cols"])
    ], dtype=np.float64)
    z = np.clip((raw - mb["med"]) / mb["iqr"], -4.0, 4.0)
    q = (z / max(float(np.linalg.norm(z)), 1e-9)).astype(np.float32)
    sims = mb["vectors"] @ q
    k = mb["k"]
    top_idx = np.argpartition(sims, -k)[-k:]
    top_sims = sims[top_idx]
    w = np.maximum(top_sims, 0.05) ** 2
    w /= max(float(w.sum()), 1e-9)
    stats = {
        "mem_sl_nham_rate_k35": float(np.dot(w, mb["is_sl_nham"][top_idx])),
        "mem_full_sl_rate_k35": float(np.dot(w, mb["is_full_sl"][top_idx])),
        "mem_mean_r_k35": float(np.dot(w, mb["net_r"][top_idx])),
        "mem_super_win_rate_k35": float(np.dot(w, mb["is_super_win"][top_idx])),
        "mem_med_maxr_k35": float(np.median(mb["max_r"][top_idx])),
        "mem_avg_sim_k35": float(np.mean(top_sims)),
    }
    cases: list[dict[str, Any]] = []
    if mb.get("symbols") is not None and mb.get("entry_ts") is not None:
        order = top_idx[np.argsort(top_sims)[::-1]][:top_cases]
        for idx in order:
            ts_v = int(mb["entry_ts"][idx])
            dt_s = pd.to_datetime(ts_v, unit="ms", utc=True).strftime("%d/%m/%Y") if ts_v > 0 else "—"
            nr = float(mb["net_r"][idx])
            mr = float(mb["max_r"][idx])
            out_lbl = "SL" if nr < -0.5 else ("BE" if nr <= 0.25 else "WIN")
            cases.append({
                "date": dt_s,
                "symbol": str(mb["symbols"][idx]),
                "side": str(mb["sides"][idx]).upper() if mb.get("sides") is not None else "",
                "sim_pct": round(float(sims[idx]) * 100.0, 1),
                "net_r": round(nr, 2),
                "max_r": round(mr, 2),
                "outcome": out_lbl,
            })
    return stats, cases


def _query_memory(feat: dict[str, Any]) -> dict[str, float]:
    s, _ = _query_memory_with_cases(feat, top_cases=0)
    return s


def _fetch_live_pa_a_micro(base: str, sgn: float, px: float, ru: float, df_4h: pd.DataFrame) -> dict[str, float]:
    """Fetch live 5m intra-bar Taker Buy/Absorption + 4H/1D/1W Structural Walls for PA-A 20%."""
    out: dict[str, float] = {
        "dist_wall_4h_r": 6.0, "dist_pdhl_r": 6.0, "dist_weekly_hl_r": 8.0,
        "wall_squeeze_r": 6.0, "pos_in_weekly_range": 0.5, "near_wall_1r": 0.0,
    }
    is_long = sgn > 0
    # 1. 4H Swing Wall from already-fetched df_4h
    try:
        d4 = df_4h.iloc[:-1] if len(df_4h) > 15 else df_4h
        hi4 = d4["high"].to_numpy(dtype=np.float64)
        lo4 = d4["low"].to_numpy(dtype=np.float64)
        pivs = []
        for i in range(6, len(hi4)):
            p = i - 3
            if is_long and hi4[p] == np.max(hi4[p - 3 : p + 4]) and hi4[p] > px:
                pivs.append(hi4[p])
            elif (not is_long) and lo4[p] == np.min(lo4[p - 3 : p + 4]) and lo4[p] < px:
                pivs.append(lo4[p])
        if pivs:
            d_w4 = ((min(pivs) - px) / ru) if is_long else ((px - max(pivs)) / ru)
            out["dist_wall_4h_r"] = float(np.clip(d_w4, 0.0, 12.0))
    except Exception:
        pass

    bin_sym = "1000PEPEUSDT" if base == "PEPE" else f"{base}USDT"
    try:
        sess = _HTTP_SESSION
        # 2. 1D PDH/PDL & 7D Weekly High/Low
        r1d = sess.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": bin_sym, "interval": "1d", "limit": 9}, timeout=2.5)
        if r1d.status_code == 200 and len(r1d.json()) >= 3:
            bars_1d = r1d.json()[:-1]  # strictly closed prior days
            hi1 = float(bars_1d[-1][2])
            lo1 = float(bars_1d[-1][3])
            hi7 = max(float(b[2]) for b in bars_1d[-7:])
            lo7 = min(float(b[3]) for b in bars_1d[-7:])
            rng_w = max(hi7 - lo7, 1e-9)
            if is_long:
                d_pd = float(np.clip((hi1 - px) / ru, -3.0, 12.0))
                d_wk = float(np.clip((hi7 - px) / ru, -3.0, 15.0))
                pos_wk = float(np.clip((px - lo7) / rng_w, 0.0, 1.2))
            else:
                d_pd = float(np.clip((px - lo1) / ru, -3.0, 12.0))
                d_wk = float(np.clip((px - lo7) / ru, -3.0, 15.0))
                pos_wk = float(np.clip((hi7 - px) / rng_w, 0.0, 1.2))
            out["dist_pdhl_r"] = d_pd
            out["dist_weekly_hl_r"] = d_wk
            out["pos_in_weekly_range"] = pos_wk
            out["wall_squeeze_r"] = min(out["dist_wall_4h_r"], max(d_pd, 0.0)) if d_pd > 0 else out["dist_wall_4h_r"]
            out["near_wall_1r"] = 1.0 if (out["dist_wall_4h_r"] < 1.0 or (0.0 < d_pd < 0.8)) else 0.0

        # 3. Real 5m intra-bar Taker Buy & Absorption (last 3 closed 5m bars = last closed M15 bar)
        r5 = sess.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": bin_sym, "interval": "5m", "limit": 16}, timeout=2.5)
        if r5.status_code == 200 and len(r5.json()) >= 6:
            bars5 = r5.json()[:-1]  # strictly closed 5m bars
            b0, b1, b2 = bars5[-3], bars5[-2], bars5[-1]
            v0, v1, v2 = float(b0[5]), float(b1[5]), float(b2[5])
            tb0, tb2 = float(b0[9]), float(b2[9])
            vt = max(v0 + v1 + v2, 1e-9)
            tk0 = (2.0 * tb0 / max(v0, 1e-9) - 1.0) * sgn
            tk2 = (2.0 * tb2 / max(v2, 1e-9) - 1.0) * sgn
            rng15 = max(max(float(b0[2]), float(b1[2]), float(b2[2])) - min(float(b0[3]), float(b1[3]), float(b2[3])), 1e-9)
            prog2 = ((float(b2[4]) - float(b2[1])) / rng15) * sgn
            vpts = [float(b[5]) / max(float(b[8]), 1.0) for b in bars5[-12:]]
            vpt_ma = float(np.mean(vpts)) if vpts else 1.0
            out["m5_last_taker_dir"] = float(np.clip(tk2, -1.0, 1.0))
            out["m5_taker_accel"] = float(np.clip(tk2 - tk0, -2.0, 2.0))
            out["m5_last_bar_fade"] = float(np.clip(prog2, -1.0, 1.0))
            out["m5_vol_frontload"] = float(v0 / vt)
            out["m5_absorption_score"] = float((v2 / vt) * max(0.0, 0.25 - prog2))
            out["m5_whale_size_ratio"] = float(np.clip(vpts[-1] / max(vpt_ma, 1e-9), 0.1, 8.0))
            # 15m futures delta proxy from the 3 closed 5m bars
            tb_15 = float(b0[9]) + float(b1[9]) + float(b2[9])
            out["mf_fut_delta_dir"] = float(np.clip((2.0 * tb_15 / vt - 1.0) * sgn, -1.0, 1.0))
        sess.close()
    except Exception:
        pass
    return out


def _fetch_live_binance_derivs(base_coin: str, sgn: float) -> dict[str, float]:
    """Best-effort live Derivatives snapshot from Binance public API (timeout 2.5s, never blocks bot)."""
    bin_sym = "1000PEPEUSDT" if base_coin == "PEPE" else f"{base_coin}USDT"
    out: dict[str, float] = {"has_deriv": 0.0}
    try:
        sess = _HTTP_SESSION
        # 1. Funding rate
        r_f = sess.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": bin_sym, "limit": 90}, timeout=2.5)
        if r_f.status_code == 200:
            arr = [float(x["fundingRate"]) for x in r_f.json() if "fundingRate" in x]
            if arr:
                fr = arr[-1]
                out["funding_bps_dir"] = fr * sgn * 10000.0
                if len(arr) >= 15:
                    sd = float(np.std(arr))
                    out["funding_z30d_dir"] = float(np.clip((fr - float(np.mean(arr))) / max(sd, 1e-7), -6.0, 6.0) * sgn)
        # 1b. Live Futures-Spot Basis (bps) via premiumIndex
        r_pi = sess.get("https://fapi.binance.com/fapi/v1/premiumIndex", params={"symbol": bin_sym}, timeout=2.0)
        if r_pi.status_code == 200:
            pj = r_pi.json() or {}
            mp = float(pj.get("markPrice") or 0.0)
            ip = float(pj.get("indexPrice") or 0.0)
            if mp > 0 and ip > 0:
                out["mf_basis_dir"] = float(np.clip((mp - ip) / ip * 10000.0 * sgn, -100.0, 100.0))
        # 2. Open Interest 15m history
        r_oi = sess.get("https://fapi.binance.com/futures/data/openInterestHist", params={"symbol": bin_sym, "period": "15m", "limit": 97}, timeout=2.5)
        if r_oi.status_code == 200:
            vals = [float(x["sumOpenInterestValue"]) for x in r_oi.json() if "sumOpenInterestValue" in x]
            if len(vals) >= 17 and vals[-1] > 0:
                out["has_deriv"] = 1.0
                out["oi_chg_1h"] = float(np.clip(vals[-1] / max(vals[-5], 1e-9) - 1.0, -0.5, 0.5))
                out["oi_chg_4h"] = float(np.clip(vals[-1] / max(vals[-17], 1e-9) - 1.0, -0.8, 0.8))
                if len(vals) >= 97:
                    out["oi_chg_24h"] = float(np.clip(vals[-1] / max(vals[-97], 1e-9) - 1.0, -1.0, 2.0))
        # 3. Global & TopTrader L/S + Taker Ratio
        r_lg = sess.get("https://fapi.binance.com/futures/data/globalLongShortAccountRatio", params={"symbol": bin_sym, "period": "15m", "limit": 2}, timeout=2.5)
        if r_lg.status_code == 200 and r_lg.json():
            v = float(r_lg.json()[-1]["longShortRatio"])
            out["ls_global_dir"] = float(np.log(np.clip(v, 0.05, 20.0)) * sgn)
        r_lt = sess.get("https://fapi.binance.com/futures/data/topLongShortPositionRatio", params={"symbol": bin_sym, "period": "15m", "limit": 2}, timeout=2.5)
        if r_lt.status_code == 200 and r_lt.json():
            v = float(r_lt.json()[-1]["longShortRatio"])
            out["ls_top_dir"] = float(np.log(np.clip(v, 0.05, 20.0)) * sgn)
            if "ls_global_dir" in out:
                out["smart_money_div_dir"] = out["ls_top_dir"] - out["ls_global_dir"]
        r_tk = sess.get("https://fapi.binance.com/futures/data/takerlongshortRatio", params={"symbol": bin_sym, "period": "15m", "limit": 16}, timeout=2.5)
        if r_tk.status_code == 200 and r_tk.json():
            arr_t = [float(np.log(np.clip(float(x["buySellRatio"]), 0.05, 20.0))) for x in r_tk.json()]
            if arr_t:
                out["taker_ratio_dir"] = float(arr_t[-1] * sgn)
                out["taker_ratio_4h_dir"] = float(np.mean(arr_t) * sgn)
        # 4. Cross-Exchange Funding Spread (Binance vs Bybit BTC/ETH)
        try:
            r_bb = sess.get("https://api.bybit.com/v5/market/funding/history", params={"category": "linear", "symbol": "BTCUSDT", "limit": 1}, timeout=2.0)
            r_bf = sess.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": "BTCUSDT", "limit": 1}, timeout=2.0)
            if r_bb.status_code == 200 and r_bf.status_code == 200:
                bl = ((r_bb.json().get("result") or {}).get("list")) or []
                fl = r_bf.json() or []
                if bl and fl:
                    byb_fr = float(bl[0]["fundingRate"])
                    bin_fr = float(fl[-1]["fundingRate"])
                    out["bybit_fr_btc_dir"] = byb_fr * 10000.0 * sgn
                    out["xex_fr_spread_btc_dir"] = (bin_fr - byb_fr) * 10000.0 * sgn
            r_be = sess.get("https://api.bybit.com/v5/market/funding/history", params={"category": "linear", "symbol": "ETHUSDT", "limit": 1}, timeout=2.0)
            r_fe = sess.get("https://fapi.binance.com/fapi/v1/fundingRate", params={"symbol": "ETHUSDT", "limit": 1}, timeout=2.0)
            if r_be.status_code == 200 and r_fe.status_code == 200:
                bl = ((r_be.json().get("result") or {}).get("list")) or []
                fl = r_fe.json() or []
                if bl and fl:
                    out["xex_fr_spread_eth_dir"] = (float(fl[-1]["fundingRate"]) - float(bl[0]["fundingRate"])) * 10000.0 * sgn
        except Exception:
            pass
        sess.close()
    except Exception:
        pass
    return out


def _calc_chop_last(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, length: int = 14) -> float:
    if len(cl) <= length + 1:
        return 50.0
    h, l, c = hi[-(length + 1):], lo[-(length + 1):], cl[-(length + 1):]
    tr = np.maximum(h[1:] - l[1:], np.maximum(np.abs(h[1:] - c[:-1]), np.abs(l[1:] - c[:-1])))
    tr_sum = float(np.sum(tr))
    rng = float(np.max(h[1:]) - np.min(l[1:]))
    if rng <= 1e-12 or tr_sum <= 1e-12:
        return 50.0
    return float(100.0 * np.log10(tr_sum / rng) / np.log10(float(length)))


def _fetch_live_1m_and_spot_perp(base: str, sgn: float, sig_open_ms: int) -> dict[str, float]:
    """Fetch live 1m intra-bar BOS microstructure (14f) + 15m Spot-vs-Perp CVD/VolShare/Basis (17f)."""
    out: dict[str, float] = {}
    is_long = sgn > 0
    bin_fut = "1000PEPEUSDT" if base == "PEPE" else f"{base}USDT"
    bin_spot = f"{base}USDT"
    try:
        sess = _HTTP_SESSION
        # 1. Live 1m Futures klines (last 35 closed 1m bars -> covers [sig_open_ms-900s .. sig_open_ms+840s])
        r1 = sess.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": bin_fut, "interval": "1m", "limit": 45}, timeout=2.5)
        if r1.status_code == 200 and len(r1.json()) >= 20:
            raw1 = r1.json()
            ts1 = np.array([int(b[0]) for b in raw1], dtype=np.int64)
            k0 = int(np.searchsorted(ts1, sig_open_ms))
            if k0 + 14 < len(raw1) and ts1[k0] == sig_open_ms:
                bars15 = raw1[k0 : k0 + 15]
                o15 = np.array([float(b[1]) for b in bars15], dtype=np.float64)
                h15 = np.array([float(b[2]) for b in bars15], dtype=np.float64)
                l15 = np.array([float(b[3]) for b in bars15], dtype=np.float64)
                c15 = np.array([float(b[4]) for b in bars15], dtype=np.float64)
                v15 = np.array([float(b[5]) for b in bars15], dtype=np.float64)
                tr15 = np.maximum(np.array([float(b[8]) for b in bars15], dtype=np.float64), 1.0)
                tb15 = np.array([float(b[9]) for b in bars15], dtype=np.float64)
                vt = max(float(v15.sum()), 1e-9)
                rng15 = max(float(h15.max() - l15.min()), 1e-9)
                if is_long:
                    above = c15 >= (float(l15.min()) + 0.75 * rng15)
                    green_m = c15 >= o15
                else:
                    above = c15 <= (float(h15.max()) - 0.75 * rng15)
                    green_m = c15 <= o15
                hits = np.where(above)[0]
                brk_min = float(hits[0]) if len(hits) > 0 else 14.0
                v_last3 = float(v15[12:15].sum())
                delta15 = (2.0 * tb15 - v15) * sgn
                cvd = np.cumsum(delta15)
                vpt_l3 = v_last3 / max(float(tr15[12:15].sum()), 1.0)
                vpt_f12 = float(v15[:12].sum()) / max(float(tr15[:12].sum()), 1.0)
                out.update({
                    "m1_break_minute": brk_min,
                    "m1_hold_ratio": float(np.mean(above[int(brk_min):])) if int(brk_min) < 15 else 0.0,
                    "m1_last3_ret_ratio": float(np.clip(((c15[14] - o15[12]) / rng15) * sgn, -1.5, 1.5)),
                    "m1_last3_vol_share": v_last3 / vt,
                    "m1_last3_taker_dir": float(np.clip(delta15[12:15].sum() / max(v_last3, 1e-9), -1.0, 1.0)),
                    "m1_last1_taker_dir": float(np.clip(delta15[14] / max(v15[14], 1e-9), -1.0, 1.0)),
                    "m1_cvd_slope_dir": float(np.clip((delta15[8:15].sum() - delta15[:7].sum()) / vt, -2.0, 2.0)),
                    "m1_cvd_end_div": float(np.clip((float(cvd.max()) - float(cvd[14])) / vt, 0.0, 2.0)),
                    "m1_max_vol_min": float(np.argmax(v15)),
                    "m1_climax_vol_ratio": float(np.clip(float(v15.max()) / max(vt / 15.0, 1e-9), 1.0, 15.0)),
                    "m1_green_mins_ratio": float(np.mean(green_m)),
                    "m1_whale_last3": float(np.clip(vpt_l3 / max(vpt_f12, 1e-9), 0.1, 8.0)),
                    "m1_vol_accel_ratio": float(np.clip(float(v15[8:15].sum()) / max(float(v15[:7].sum()), 1e-9), 0.1, 10.0)),
                })
                if k0 >= 15 and ts1[k0 - 15] == sig_open_ms - 900_000:
                    pre15 = raw1[k0 - 15 : k0]
                    vp = sum(float(b[5]) for b in pre15)
                    tbp = sum(float(b[9]) for b in pre15)
                    out["m1_pre15_taker_dir"] = float(np.clip((2.0 * tbp / max(vp, 1e-9) - 1.0) * sgn, -1.0, 1.0))

        # 2. Live 15m Futures vs Spot klines (last 98 bars = 24h) -> Spot-vs-Perp CVD, Vol Share, Basis 4h/Z24h
        rf = sess.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": bin_fut, "interval": "15m", "limit": 98}, timeout=2.5)
        rs = sess.get("https://api.binance.com/api/v3/klines", params={"symbol": bin_spot, "interval": "15m", "limit": 98}, timeout=2.5)
        if rf.status_code == 200 and rs.status_code == 200:
            bf = rf.json()[:-1]  # strictly closed
            bs = rs.json()[:-1]
            s_map = {int(b[0]): b for b in bs}
            fdr_l, sdr_l, bas_l, svs_l, ftr_l = [], [], [], [], []
            mult_px = 1000.0 if base == "PEPE" else 1.0
            for b in bf:
                t_b = int(b[0])
                sb = s_map.get(t_b)
                if sb is None:
                    continue
                fqv, ftq = float(b[7]), float(b[10])
                sqv, stq = float(sb[7]), float(sb[10])
                fcl, scl = float(b[4]), float(sb[4]) * mult_px
                fdr_l.append((2.0 * ftq / max(fqv, 1e-9)) - 1.0)
                sdr_l.append((2.0 * stq / max(sqv, 1e-9)) - 1.0)
                bas_l.append(((fcl - scl) / max(scl, 1e-9)) * 10000.0)
                svs_l.append(sqv / max(sqv + fqv, 1e-9))
                ftr_l.append(float(b[8]))
            if len(fdr_l) >= 16:
                fdr_a, sdr_a = np.array(fdr_l), np.array(sdr_l)
                bas_a, svs_a, ftr_a = np.array(bas_l), np.array(svs_l), np.array(ftr_l)
                sc1, sc4, sc24 = float(sdr_a[-4:].mean() * sgn), float(sdr_a[-16:].mean() * sgn), float(sdr_a.mean() * sgn)
                fc1, fc4, fc24 = float(fdr_a[-4:].mean() * sgn), float(fdr_a[-16:].mean() * sgn), float(fdr_a.mean() * sgn)
                svs_sd = float(np.std(svs_a))
                bas_sd = float(np.std(bas_a))
                out.update({
                    "mf_fut_delta_dir": float(fdr_a[-1] * sgn),
                    "mf_spot_delta_dir": float(sdr_a[-1] * sgn),
                    "mf_basis_dir": float(bas_a[-1] * sgn),
                    "mf_spot_vol_share": float(svs_a[-1]),
                    "mf_spot_vol_share_z24h": float(np.clip((svs_a[-1] - float(svs_a.mean())) / max(svs_sd, 1e-6), -5.0, 5.0)),
                    "mf_spot_vol_share_chg4h": float(svs_a[-1] - float(svs_a[-16:].mean())),
                    "mf_spot_cvd_1h_dir": sc1, "mf_spot_cvd_4h_dir": sc4, "mf_spot_cvd_24h_dir": sc24,
                    "mf_fut_cvd_1h_dir": fc1, "mf_fut_cvd_4h_dir": fc4, "mf_fut_cvd_24h_dir": fc24,
                    "mf_perp_spot_div_15m_dir": float((fdr_a[-1] - sdr_a[-1]) * sgn),
                    "mf_perp_spot_div_1h_dir": fc1 - sc1,
                    "mf_perp_spot_div_4h_dir": fc4 - sc4,
                    "mf_perp_spot_div_24h_dir": fc24 - sc24,
                    "mf_basis_4h_mean_dir": float(bas_a[-16:].mean() * sgn),
                    "mf_basis_z24h_dir": float(np.clip((bas_a[-1] - float(bas_a.mean())) / max(bas_sd, 1e-6), -6.0, 6.0) * sgn),
                    "mf_basis_chg_1h_dir": float(np.clip((bas_a[-1] - bas_a[-5]) * sgn, -50.0, 50.0)) if len(bas_a) >= 5 else 0.0,
                    "mf_fut_trades_ratio": float(np.clip(ftr_a[-1] / max(float(ftr_a.mean()), 1e-9), 0.05, 15.0)),
                })
        sess.close()
    except Exception:
        pass
    return out


def _compute_live_breadth(
    symbol: str,
    sgn: float,
    candle_cache: Any,
    state: dict[str, Any] | None = None,
) -> dict[str, float]:
    """Compute 15 Altcoin Market Breadth features in <5ms directly from cached 15m candles (16 Bot Coins)."""
    out: dict[str, float] = {}
    is_long = sgn > 0
    base_self = _sym_to_base(symbol)
    if candle_cache is not None:
        try:
            r1_map, r4_map, r24_map, vs_map = {}, {}, {}, {}
            coins_16 = [
                "BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT", "BNB/USDT:USDT",
                "XRP/USDT:USDT", "ADA/USDT:USDT", "DOGE/USDT:USDT", "LINK/USDT:USDT",
                "DOT/USDT:USDT", "UNI/USDT:USDT", "AVAX/USDT:USDT", "BCH/USDT:USDT",
                "LTC/USDT:USDT", "NEAR/USDT:USDT", "PEPE/USDT:USDT", "TRX/USDT:USDT",
            ]
            for s in coins_16:
                d = candle_cache.get_cached(s, "15m")
                if d is None or len(d) < 100:
                    continue
                b = _sym_to_base(s)
                c = d["close"].to_numpy(dtype=np.float64)
                v = d["volume"].to_numpy(dtype=np.float64)
                r1_map[b] = (c[-1] / max(c[-5], 1e-9) - 1.0) * 100.0
                r4_map[b] = (c[-1] / max(c[-17], 1e-9) - 1.0) * 100.0
                if b in ("BTC", "ETH", "SOL"):
                    r24_map[b] = (c[-1] / max(c[-97], 1e-9) - 1.0) * 100.0
                vma = float(np.mean(v[-96:])) if len(v) >= 96 else float(np.mean(v))
                vs_map[b] = float(np.clip(v[-1] / max(vma, 1e-9), 0.05, 10.0))

            if len(r4_map) >= 4 and "BTC" in r4_map:
                r1_vals = np.array(list(r1_map.values()))
                r4_vals = np.array(list(r4_map.values()))
                btc1, btc4 = r1_map["BTC"], r4_map["BTC"]
                alt1 = np.array([val for k, val in r1_map.items() if k != "BTC"])
                alt4 = np.array([val for k, val in r4_map.items() if k != "BTC"])
                g1, g4 = float(np.mean(r1_vals > 0)), float(np.mean(r4_vals > 0))
                ab1, ab4 = float(np.mean(alt1 > btc1)), float(np.mean(alt4 > btc4))
                med1, med4 = float(np.median(r1_vals)), float(np.median(r4_vals))
                out.update({
                    "br_mkt_green_1h_dir": g1 if is_long else (1.0 - g1),
                    "br_mkt_green_4h_dir": g4 if is_long else (1.0 - g4),
                    "br_mkt_med_ret_1h_dir": med1 * sgn,
                    "br_mkt_med_ret_4h_dir": med4 * sgn,
                    "br_alt_beat_btc_1h_dir": ab1 if is_long else (1.0 - ab1),
                    "br_alt_beat_btc_4h_dir": ab4 if is_long else (1.0 - ab4),
                    "br_btc_dom_4h_dir": (btc4 - med4) * sgn,
                    "br_mkt_vol_surge": float(np.median(list(vs_map.values()))),
                })
                if "ETH" in r1_map and "ETH" in r24_map and "BTC" in r24_map:
                    out["br_eth_btc_1h_dir"] = (r1_map["ETH"] - btc1) * sgn
                    out["br_eth_btc_4h_dir"] = (r4_map["ETH"] - btc4) * sgn
                    out["br_eth_btc_24h_dir"] = (r24_map["ETH"] - r24_map["BTC"]) * sgn
                if "SOL" in r4_map and "SOL" in r24_map and "BTC" in r24_map:
                    out["br_sol_btc_4h_dir"] = (r4_map["SOL"] - btc4) * sgn
                    out["br_sol_btc_24h_dir"] = (r24_map["SOL"] - r24_map["BTC"]) * sgn
                if base_self in r4_map:
                    out["br_coin_excess_4h_dir"] = (r4_map[base_self] - med4) * sgn
        except Exception:
            pass

    herd_15 = 0
    if state:
        now_ms = int(time.time() * 1000)
        for lg in (state.get("lm_reasoning_logs") or []):
            if str(lg.get("side", "")).lower() == ("long" if is_long else "short") and (now_ms - int(lg.get("ts_ms") or 0)) <= 900_000 and str(lg.get("symbol", "")) != symbol:
                herd_15 += 1
    out["br_herd_same_15m"] = float(herd_15)
    return out


def evaluate_live_signal(
    symbol: str,
    side: str,
    sig: Any,
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    cfg: Any,
    state: dict[str, Any] | None = None,
    candle_cache: Any = None,
) -> dict[str, Any]:
    """
    Chấm điểm tín hiệu K6-E5 Live bằng LM v4 Champion.
    Trả về: {"verdict", "size_mult", "p_sl", "p_sup", "utility", "reason"}.
    """
    bundle = _load_v4_bundle()
    if bundle is None:
        return {"verdict": "PASS", "size_mult": 1.0, "p_sl": 0.4, "p_sup": 0.07, "utility": 0.0, "reason": "Không tìm thấy model LM v4 -> PASS 1.0x"}

    from strategy_k6e5 import pine_atr, pine_ema, pine_rsi, pine_sma, pine_supertrend

    base = _sym_to_base(symbol)
    is_long = side == "long"
    sgn = 1.0 if is_long else -1.0

    # Last closed bar (excluding forming bar)
    d15 = df_15m.iloc[:-1] if len(df_15m) > 260 else df_15m
    op = d15["open"].to_numpy(dtype=np.float64)
    hi = d15["high"].to_numpy(dtype=np.float64)
    lo = d15["low"].to_numpy(dtype=np.float64)
    cl = d15["close"].to_numpy(dtype=np.float64)
    vol = d15["volume"].to_numpy(dtype=np.float64)
    ts_last = int(d15["timestamp"].iloc[-1])
    dt_last = pd.to_datetime(ts_last, unit="ms", utc=True)

    _, st_dir, _ = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)
    ema50 = pine_ema(cl, 50)
    vol_ma = pine_sma(vol, cfg.vol_ma_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)

    px = float(cl[-1])
    ru = max(float(sig.risk_unit), 1e-9)
    sl_pct = ru / max(px, 1e-9) * 100.0
    br = max(float(hi[-1] - lo[-1]), 1e-9)

    st_flip = (np.diff(st_dir, prepend=st_dir[0]) != 0).astype(np.float64)
    e200_x = (np.diff((cl > ema200).astype(np.int8), prepend=int(cl[0] > ema200[0])) != 0).astype(np.float64)
    e50_x = (np.diff((cl > ema50).astype(np.int8), prepend=int(cl[0] > ema50[0])) != 0).astype(np.float64)

    cl1 = df_1h["close"].iloc[:-1].to_numpy(dtype=np.float64)
    hi1 = df_1h["high"].iloc[:-1].to_numpy(dtype=np.float64)
    lo1 = df_1h["low"].iloc[:-1].to_numpy(dtype=np.float64)
    ema1 = pine_ema(cl1, cfg.htf_ema_len)

    cl4 = df_4h["close"].iloc[:-1].to_numpy(dtype=np.float64)
    hi4 = df_4h["high"].iloc[:-1].to_numpy(dtype=np.float64)
    lo4 = df_4h["low"].iloc[:-1].to_numpy(dtype=np.float64)
    ema4 = pine_ema(cl4, cfg.htf_ema_len)

    r12 = max(float(np.max(hi[-48:]) - np.min(lo[-48:])), 1e-9)
    r24 = max(float(np.max(hi[-96:]) - np.min(lo[-96:])), 1e-9)
    r48 = max(float(np.max(hi[-192:]) - np.min(lo[-192:])), 1e-9)

    path12 = float(np.sum(np.abs(np.diff(cl[-49:]))))
    er12 = abs(px - float(cl[-49])) / max(path12, 1e-9)
    path6 = float(np.sum(np.abs(np.diff(cl[-25:]))))
    er6 = abs(px - float(cl[-25])) / max(path6, 1e-9)

    feat: dict[str, Any] = {
        "is_long": 1.0 if is_long else 0.0,
        "hour_utc": float(dt_last.hour),
        "dow_utc": float(dt_last.dayofweek),
        "st_flips_6h": float(np.sum(st_flip[-24:])),
        "st_flips_12h": float(np.sum(st_flip[-48:])),
        "st_flips_24h": float(np.sum(st_flip[-96:])),
        "ema200_x_12h": float(np.sum(e200_x[-48:])),
        "ema200_x_24h": float(np.sum(e200_x[-96:])),
        "ema50_x_12h": float(np.sum(e50_x[-48:])),
        "chop_15m": _calc_chop_last(hi, lo, cl, 14),
        "chop_1h": _calc_chop_last(hi1, lo1, cl1, 14),
        "er_6h": er6,
        "er_12h": er12,
        "pos_12h": (px - float(np.min(lo[-48:]))) / r12 if is_long else (float(np.max(hi[-48:])) - px) / r12,
        "pos_24h": (px - float(np.min(lo[-96:]))) / r24 if is_long else (float(np.max(hi[-96:])) - px) / r24,
        "pos_48h": (px - float(np.min(lo[-192:]))) / r48 if is_long else (float(np.max(hi[-192:])) - px) / r48,
        "room_1h_r": ((float(np.max(hi1[-24:])) - px) / ru) if is_long else ((px - float(np.min(lo1[-24:]))) / ru),
        "room_4h_r": ((float(np.max(hi4[-20:])) - px) / ru) if is_long else ((px - float(np.min(lo4[-20:]))) / ru),
        "rng_24h_atr": r24 / max(float(atr14[-1]), 1e-9),
        "rng_24h_r": r24 / ru,
        "dist_e200_15m_r": sgn * (px - float(ema200[-1])) / ru,
        "dist_e200_1h_r": sgn * (px - float(ema1[-1])) / ru,
        "dist_e200_4h_r": sgn * (px - float(ema4[-1])) / ru,
        "e200_slope_15m": sgn * (float(ema200[-1]) - float(ema200[-13])) / max(float(atr14[-1]), 1e-9),
        "e200_slope_1h": sgn * (float(ema1[-1]) - float(ema1[-11])) / max(float(ema1[-1]) * 0.01, 1e-9),
        "ret_3h_r": sgn * (px - float(cl[-13])) / ru,
        "ret_6h_r": sgn * (px - float(cl[-25])) / ru,
        "ret_12h_r": sgn * (px - float(cl[-49])) / ru,
        "ok_4h": 1.0 if ((is_long and cl4[-1] > ema4[-1]) or ((not is_long) and cl4[-1] < ema4[-1])) else 0.0,
        "ok_1h": 1.0 if ((is_long and cl1[-1] > ema1[-1]) or ((not is_long) and cl1[-1] < ema1[-1])) else 0.0,
        "sl_pct": sl_pct,
        "vol_ratio": float(vol[-1] / max(float(vol_ma[-1]), 1e-9)),
        "body_ratio": abs(float(cl[-1] - op[-1])) / br,
        "opp_wick_ratio": ((float(hi[-1] - cl[-1])) / br) if is_long else ((float(cl[-1] - lo[-1])) / br),
        "rsi_aligned": float(rsi14[-1]) if is_long else float(100.0 - rsi14[-1]),
        "m15_vol_ratio": float(atr14[-1] / max(float(atr50[-1]), 1e-9)),
        "ema_dist_atr": abs(px - float(ema200[-1])) / max(float(atr14[-1]), 1e-9),
    }

    # Online SL Streak + Live Derivatives + 8Y Memory + PA-A 5m/Walls + S9b 1m/Spot-vs-Perp/Breadth
    feat.update(_compute_online_memory_from_state(symbol, state))
    feat.update(_fetch_live_binance_derivs(base, sgn))
    mem_stats, top3_cases = _query_memory_with_cases(feat, top_cases=3)
    feat.update(mem_stats)
    feat.update(_fetch_live_pa_a_micro(base, sgn, px, ru, df_4h))
    feat.update(_fetch_live_1m_and_spot_perp(base, sgn, ts_last))
    feat.update(_compute_live_breadth(symbol, sgn, candle_cache, state=state))

    # Count herd signals fired in same direction in last 60 minutes from live reasoning logs
    herd_cnt = 0
    if state:
        now_ms = int(time.time() * 1000)
        for lg in (state.get("lm_reasoning_logs") or []):
            if str(lg.get("side", "")).lower() == side and (now_ms - int(lg.get("ts_ms") or 0)) <= 3_600_000 and str(lg.get("symbol", "")) != symbol:
                herd_cnt += 1
    feat["herd_same_dir_1h"] = float(herd_cnt)

    # Crypto-Pure v4.5 / PA-A native features (Funding 8h countdown + Crowded Squeeze + ETH/BTC)
    sec_in_8h = (ts_last // 1000) % 28800
    mins_nearest = min(sec_in_8h / 60.0, (28800 - sec_in_8h) / 60.0)
    feat["mins_to_funding_8h"] = float(mins_nearest)
    feat["is_near_funding_30m"] = 1.0 if mins_nearest <= 30.0 else 0.0
    fr_v = float(feat.get("funding_bps_dir") or 0.0)
    oi4_v = float(feat.get("oi_chg_4h") or 0.0)
    lsg_v = float(feat.get("ls_global_dir") or 0.0)
    feat["funding_x_oi_squeeze"] = float(np.clip(fr_v * oi4_v * 10.0, -50.0, 50.0))
    feat["crowded_ls_squeeze"] = float(np.clip(fr_v * lsg_v, -50.0, 50.0))
    feat.setdefault("eth_btc_ret_4h_dir", 0.0)
    feat.setdefault("eth_btc_ret_24h_dir", 0.0)
    try:
        r_eb = _HTTP_SESSION.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": "ETHUSDT", "interval": "1h", "limit": 26}, timeout=2.0)
        r_bb = _HTTP_SESSION.get("https://fapi.binance.com/fapi/v1/klines", params={"symbol": "BTCUSDT", "interval": "1h", "limit": 26}, timeout=2.0)
        if r_eb.status_code == 200 and r_bb.status_code == 200:
            ec = [float(k[4]) for k in r_eb.json()[:-1]]
            bc = [float(k[4]) for k in r_bb.json()[:-1]]
            if len(ec) >= 25 and len(bc) >= 25:
                rat = [e / max(b, 1e-9) for e, b in zip(ec, bc)]
                feat["eth_btc_ret_4h_dir"] = float((rat[-1] / max(rat[-5], 1e-9) - 1.0) * 100.0 * sgn)
                feat["eth_btc_ret_24h_dir"] = float((rat[-1] / max(rat[-25], 1e-9) - 1.0) * 100.0 * sgn)
    except Exception:
        pass

    mb_cols = (_load_memory_bank() or {}).get("cols", [])
    feat_snap = {c: float(feat[c]) for c in mb_cols if c in feat and feat[c] is not None and not np.isnan(float(feat[c]))}

    # Score with Surgical Sniper S9b / S6 (2-layer: Funding Physics + Fat-Tail-Safe AI Consensus), PA-A 20%, or fallback v4.5/v4
    ver = str(bundle.get("version") or "")
    is_sniper_s9b = ver == "ML_SNIPER_S9B_Pure01"
    is_sniper_s6 = ver in ("ML_SNIPER_S9B_Pure01", "ML_SNIPER_S6_Pure01")
    is_pa_a = ver == "ML_PA_A_20_Pure01"
    is_v45 = ver == "ML_v45_CryptoPure_Pure01"

    p_doa = 0.0
    p_sl = 0.0
    shap_risks: list[dict[str, Any]] = []
    shap_strengths: list[dict[str, Any]] = []
    red_flags_vi: list[str] = []
    layer_hit = ""

    if is_sniper_s6:
        cols = bundle["feature_cols"]
        row = {c: (float(feat[c]) if c in feat and feat[c] is not None else np.nan) for c in cols}
        X = pd.DataFrame([row], columns=cols).replace([np.inf, -np.inf], np.nan)

        def _pred_s6_branch(sub_b: dict[str, Any]) -> tuple[float, float, float, float]:
            er_ = float((sub_b["reg_lgb"].predict(X)[0] + sub_b["reg_cat"].predict(X)[0] + sub_b["reg_xgb"].predict(X)[0]) / 3.0)
            pd_ = float(0.5 * (sub_b["doa_lgb"].predict_proba(X)[0, 1] + sub_b["doa_cat"].predict_proba(X)[0, 1]))
            pu_ = float(sub_b["sup_lgb"].predict_proba(X)[0, 1])
            sc_ = er_ + 1.50 * pu_ - 0.60 * pd_
            return er_, pd_, pu_, sc_

        p1 = _pred_s6_branch(bundle["unified_8y"])
        if bundle.get("micro_deriv_specialist") is not None:
            p2 = _pred_s6_branch(bundle["micro_deriv_specialist"])
            exp_r, p_doa, p_sup, util = (0.40 * p1[k] + 0.60 * p2[k] for k in range(4))
            shap_model = bundle["micro_deriv_specialist"]["reg_lgb"]
        else:
            exp_r, p_doa, p_sup, util = p1
            shap_model = bundle["unified_8y"]["reg_lgb"]
        p_sl = p_doa  # Sniper S6 focuses directly on Fast/DOA SL Trap probability

        # Exact TreeSHAP explanation (<1ms)
        try:
            contrib = shap_model.predict(X, pred_contrib=True)[0, :-1]
            vals_arr = X.iloc[0].to_numpy(dtype=np.float64)
            pairs = sorted(zip(cols, contrib, vals_arr), key=lambda x: x[1])
            for fn, sv, fv in pairs[:3]:
                if sv < -0.001:
                    shap_risks.append({
                        "feature": fn,
                        "label": FEATURE_VI.get(fn, fn),
                        "value": None if np.isnan(fv) else round(float(fv), 3),
                        "impact": round(float(sv), 4),
                    })
            for fn, sv, fv in pairs[-3:][::-1]:
                if sv > 0.001:
                    shap_strengths.append({
                        "feature": fn,
                        "label": FEATURE_VI.get(fn, fn),
                        "value": None if np.isnan(fv) else round(float(fv), 3),
                        "impact": round(float(sv), 4),
                    })
        except Exception:
            pass
    elif is_pa_a:
        cols = bundle["feature_cols"]
        row = {c: (float(feat[c]) if c in feat and feat[c] is not None else np.nan) for c in cols}
        X = pd.DataFrame([row], columns=cols).replace([np.inf, -np.inf], np.nan)

        def _pred_pa_branch(sub_b: dict[str, Any]) -> tuple[float, float, float, float, float]:
            pd_ = float((sub_b["doa_lgb"].predict_proba(X)[0, 1] + sub_b["doa_xgb"].predict_proba(X)[0, 1] + sub_b["doa_cat"].predict_proba(X)[0, 1]) / 3.0)
            ps_ = float(0.5 * (sub_b["sl_lgb"].predict_proba(X)[0, 1] + sub_b["sl_cat"].predict_proba(X)[0, 1]))
            er_ = float((sub_b["reg_lgb"].predict(X)[0] + sub_b["reg_xgb"].predict(X)[0] + sub_b["reg_cat"].predict(X)[0]) / 3.0)
            pu_ = float(sub_b["sup_lgb"].predict_proba(X)[0, 1])
            sc_ = er_ + 1.10 * pu_ - 0.85 * pd_ - 0.45 * ps_
            return pd_, ps_, er_, pu_, sc_

        p1 = _pred_pa_branch(bundle["unified_8y"])
        if bundle.get("micro_deriv_specialist") is not None:
            p2 = _pred_pa_branch(bundle["micro_deriv_specialist"])
            p_doa, p_sl, exp_r, p_sup, util = (0.45 * p1[k] + 0.55 * p2[k] for k in range(5))
            shap_model = bundle["micro_deriv_specialist"]["reg_lgb"]
        else:
            p_doa, p_sl, exp_r, p_sup, util = p1
            shap_model = bundle["unified_8y"]["reg_lgb"]

        # Exact TreeSHAP explanation (<1ms)
        try:
            contrib = shap_model.predict(X, pred_contrib=True)[0, :-1]
            vals_arr = X.iloc[0].to_numpy(dtype=np.float64)
            pairs = sorted(zip(cols, contrib, vals_arr), key=lambda x: x[1])
            for fn, sv, fv in pairs[:3]:
                if sv < -0.001:
                    shap_risks.append({
                        "feature": fn,
                        "label": FEATURE_VI.get(fn, fn),
                        "value": None if np.isnan(fv) else round(float(fv), 3),
                        "impact": round(float(sv), 4),
                    })
            for fn, sv, fv in pairs[-3:][::-1]:
                if sv > 0.001:
                    shap_strengths.append({
                        "feature": fn,
                        "label": FEATURE_VI.get(fn, fn),
                        "value": None if np.isnan(fv) else round(float(fv), 3),
                        "impact": round(float(sv), 4),
                    })
        except Exception:
            pass
    else:
        def _pred_tri(sub_b: dict[str, Any]) -> tuple[float, float, float, float]:
            cols = sub_b["cols"]
            row = {c: (float(feat[c]) if c in feat and feat[c] is not None else np.nan) for c in cols}
            X = pd.DataFrame([row], columns=cols).replace([np.inf, -np.inf], np.nan)
            if is_v45:
                p_sl = float((sub_b["lgb_cls"].predict_proba(X)[0, 1] + sub_b["xgb_cls"].predict_proba(X)[0, 1] + sub_b["cat_cls"].predict_proba(X)[0, 1]) / 3.0)
                exp_r = float((sub_b["lgb_reg"].predict(X)[0] + sub_b["xgb_reg"].predict(X)[0] + sub_b["cat_reg"].predict(X)[0]) / 3.0)
                p_sup = float(0.50 * sub_b["lgb_sup"].predict_proba(X)[0, 1] + 0.50 * sub_b["cat_sup"].predict_proba(X)[0, 1])
                util = exp_r + 1.15 * p_sup - 0.65 * p_sl
            else:
                p_sl = float(0.35 * sub_b["lgb_cls"].predict_proba(X)[0, 1] + 0.30 * sub_b["xgb_cls"].predict_proba(X)[0, 1] + 0.35 * sub_b["cat_cls"].predict_proba(X)[0, 1])
                exp_r = float(0.35 * sub_b["lgb_reg"].predict(X)[0] + 0.30 * sub_b["xgb_reg"].predict(X)[0] + 0.35 * sub_b["cat_reg"].predict(X)[0])
                p_sup = float(0.50 * sub_b["lgb_sup"].predict_proba(X)[0, 1] + 0.50 * sub_b["cat_sup"].predict_proba(X)[0, 1])
                util = exp_r - 0.85 * p_sl + 1.25 * p_sup
            return p_sl, exp_r, p_sup, util

        if is_v45:
            p1 = _pred_tri(bundle["unified_8y"])
            if bundle.get("deriv_specialist") is not None:
                p2 = _pred_tri(bundle["deriv_specialist"])
                base_sl, base_er, base_sp, base_ut = (0.5 * (p1[i] + p2[i]) for i in range(4))
            else:
                base_sl, base_er, base_sp, base_ut = p1
            dir_branch = bundle.get("long_specialist") if is_long else bundle.get("short_specialist")
            if dir_branch is not None:
                pd_ = _pred_tri(dir_branch)
                p_sl = 0.65 * base_sl + 0.35 * pd_[0]
                exp_r = 0.65 * base_er + 0.35 * pd_[1]
                p_sup = 0.65 * base_sp + 0.35 * pd_[2]
                util = 0.65 * base_ut + 0.35 * pd_[3]
            else:
                p_sl, exp_r, p_sup, util = base_sl, base_er, base_sp, base_ut
        elif ver == "ML_v4_Final_Pure01":
            p1 = _pred_tri(bundle["unified_branch"])
            if bundle.get("deriv_specialist") is not None:
                p2 = _pred_tri(bundle["deriv_specialist"])
                p_sl, exp_r, p_sup, util = (0.5 * (p1[i] + p2[i]) for i in range(4))
            else:
                p_sl, exp_r, p_sup, util = p1
        else:
            p_sl, exp_r, p_sup, util = _pred_tri(bundle.get("unified_pruned65") or {
                "cols": bundle["feature_cols"],
                "lgb_cls": bundle["lgb_cls"], "xgb_cls": bundle["xgb_cls"], "cat_cls": bundle["cat_cls"],
                "lgb_reg": bundle["lgb_reg"], "xgb_reg": bundle["xgb_reg"], "cat_reg": bundle["cat_reg"],
                "lgb_sup": bundle["lgb_sup"], "cat_sup": bundle["cat_sup"],
            })

    thr_blk = float(bundle["thr_block_util"])
    sup_thr = float(bundle["sup_guard_thr"])
    if is_sniper_s6:
        fr_bps = float(feat.get("funding_bps_dir") or 0.0)
        fr_z30 = float(feat.get("funding_z30d_dir") or 0.0)
        mf_bas = float(feat.get("mf_basis_dir") or 0.0)
        mf_fdr = float(feat.get("mf_fut_delta_dir") or 0.0)
        tk_dir = float(feat.get("taker_ratio_dir") or 0.0)
        near_w = float(feat.get("near_wall_1r") or 0.0)
        has_deriv = (feat.get("funding_bps_dir") is not None) or (feat.get("taker_ratio_dir") is not None)

        # Layer 1: Hard Funding-Crowd Trap (5/5 years negative EV physics)
        l1_reasons = []
        if fr_bps > 1.8:
            l1_reasons.append(f"Funding cực nóng {fr_bps:+.2f} bps (>1.8)")
        if fr_bps > 1.2 and sl_pct > 1.3:
            l1_reasons.append(f"Funding nóng {fr_bps:+.2f} bps + SL rộng {sl_pct:.2f}%")
        if fr_z30 > 1.5 and sl_pct > 1.3:
            l1_reasons.append(f"Funding Z30d quá tải {fr_z30:+.2f}σ + SL rộng {sl_pct:.2f}%")
        blk_l1 = len(l1_reasons) > 0

        # Red Flags for Layer 2 Consensus
        if fr_bps > 0.9:
            red_flags_vi.append(f"Funding nóng ({fr_bps:+.2f} bps)")
        if fr_z30 > 0.9:
            red_flags_vi.append(f"Funding Z30d cao ({fr_z30:+.2f}σ)")
        if mf_bas > 4.0:
            red_flags_vi.append(f"Basis lệch nóng ({mf_bas:+.1f} bps)")
        if mf_fdr < -0.15:
            red_flags_vi.append(f"Futures Delta xả ngược ({mf_fdr:+.2f})")
        if tk_dir < -0.22:
            red_flags_vi.append(f"Taker 15m bán ngược ({tk_dir:+.2f})")
        if sl_pct > 1.55 and near_w > 0.5:
            red_flags_vi.append(f"SL rộng {sl_pct:.2f}% đâm sát tường 4H/1D")

        blk_l2 = bool(has_deriv and (util <= thr_blk) and (p_sup < sup_thr) and (len(red_flags_vi) >= 1))
        is_blocked = blk_l1 or blk_l2
        if blk_l1:
            layer_hit = "TẦNG 1 · BẪY FUNDING ĐÁM ĐÔNG"
            if not red_flags_vi:
                red_flags_vi = l1_reasons
        elif blk_l2:
            layer_hit = "TẦNG 2 · AI SNIPER + CỜ ĐỎ"
        else:
            layer_hit = "SIÊU SÓNG GUARD" if (util <= thr_blk and p_sup >= sup_thr) else ("KHÔNG CỜ ĐỎ" if util <= thr_blk else "ĐẠT CHUẨN")
    else:
        is_blocked = (util <= thr_blk) and (p_sup < sup_thr)

    # Structured Vietnamese Chain-of-Thought Reasoning Log for Dashboard UI
    top_r_txt = ", ".join(r["label"] for r in shap_risks[:2]) if shap_risks else "Chưa phát hiện rủi ro lớn"
    top_s_txt = ", ".join(s["label"] for s in shap_strengths[:2]) if shap_strengths else "Bối cảnh trung tính"
    mem_sl_pct = round(float(mem_stats.get("mem_sl_nham_rate_k35", 0.0)) * 100.0, 1)
    if is_sniper_s6:
        rf_txt = "; ".join(red_flags_vi[:2]) if red_flags_vi else "không có cờ đỏ"
        if is_blocked:
            summary_vi = f"[{layer_hit}] Chặn bẫy SL ({rf_txt}); Điểm AI {util:+.2f}, E[R]={exp_r:+.2f}R, P(DOA)={p_doa:.0%}."
        elif layer_hit == "SIÊU SÓNG GUARD":
            summary_vi = f"Giữ lệnh 1.0R nhờ Khiên Siêu Sóng (P_Sup={p_sup:.1%} >= {sup_thr:.1%}) — tránh lọc nhầm sóng lớn!"
        elif layer_hit == "KHÔNG CỜ ĐỎ":
            summary_vi = f"Giữ lệnh 1.0R dù điểm AI thấp ({util:+.2f}) vì KHÔNG có cờ đỏ Funding/Taker/Tường xác nhận."
        else:
            summary_vi = f"Duyệt 1.0R nhờ lợi thế rõ ({top_s_txt}); Điểm {util:+.2f} > {thr_blk:+.2f}, E[R]={exp_r:+.2f}R."
    else:
        summary_vi = (
            f"Chặn bẫy SL vì rủi ro cao ({top_r_txt}); xác suất SL nhanh {p_doa:.0%}, dưới ngưỡng duyệt."
            if is_blocked
            else f"Duyệt 1.0R nhờ lợi thế rõ ({top_s_txt}); điểm {util:+.2f} vượt ngưỡng {thr_blk:+.2f}."
        )
    reasoning_log = {
        "ts_ms": int(time.time() * 1000),
        "time": datetime.now().strftime("%d/%m %H:%M"),
        "symbol": symbol,
        "side": side,
        "verdict": "CHẶN BẪY SL" if is_blocked else "DUYỆT 1.0R",
        "blocked": bool(is_blocked),
        "model": "Sniper S9b + TD0.18" if is_sniper_s9b else ("Sniper S6 + TD0.18" if is_sniper_s6 else ("PA-A 20%" if is_pa_a else ver)),
        "layer_hit": layer_hit,
        "red_flags": red_flags_vi,
        "score": round(util, 3),
        "threshold": round(thr_blk, 3),
        "p_doa_trap": round(p_doa * 100.0, 1),
        "p_sl": round(p_sl * 100.0, 1),
        "p_sup": round(p_sup * 100.0, 1),
        "exp_r": round(exp_r, 3),
        "sl_pct": round(sl_pct, 2),
        "mem_sl_pct": mem_sl_pct,
        "risks": shap_risks,
        "strengths": shap_strengths,
        "similar_cases": top3_cases,
        "summary_vi": summary_vi,
    }

    # Pure Binary Filter 0x / 1x (Fixed 1.0R — KHÔNG phân bổ vốn!)
    if ver in ("ML_SNIPER_S9B_Pure01", "ML_SNIPER_S6_Pure01", "ML_PA_A_20_Pure01", "ML_v4_Final_Pure01", "ML_v45_CryptoPure_Pure01"):
        tag_v = "AI Sniper S9b" if is_sniper_s9b else ("AI Sniper S6" if is_sniper_s6 else ("AI PA-A 20%" if is_pa_a else ("ML v4.5 Crypto" if is_v45 else "ML v4")))
        if is_blocked:
            rf_short = ", ".join(red_flags_vi[:2]) if red_flags_vi else top_r_txt
            return {
                "verdict": "SKIP_SL_NHAM", "size_mult": 0.0,
                "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
                "feature_snapshot": feat_snap,
                "reasoning_log": reasoning_log,
                "reason": f"{tag_v} CHẶN BẪY SL [{layer_hit or 'AI'}] (Điểm={util:+.3f}, Cờ đỏ: {rf_short})",
            }
        return {
            "verdict": "PASS", "size_mult": 1.0,
            "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
            "feature_snapshot": feat_snap,
            "reasoning_log": reasoning_log,
            "reason": f"{tag_v} DUYỆT 1.0R (Điểm={util:+.3f}, E[R]={exp_r:+.2f}R, Lợi thế: {top_s_txt})",
        }

    thr_wrn = float(bundle.get("thr_warn_util", thr_blk))
    thr_bst = float(bundle.get("thr_boost_util", 99.0))
    boost_val = float(getattr(cfg, "lm_boost_mult", 1.0))

    if util <= thr_blk and p_sup < sup_thr:
        return {
            "verdict": "SKIP_SL_NHAM", "size_mult": 0.0,
            "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
            "feature_snapshot": feat_snap,
            "reason": f"LM v4 CHẶN SL nhảm (Util={util:+.3f}, P_SL={p_sl:.1%}, P_Sup={p_sup:.1%})",
        }
    if util <= thr_wrn:
        return {
            "verdict": "WARN_HALF", "size_mult": 0.5,
            "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
            "feature_snapshot": feat_snap,
            "reason": f"LM v4 Vùng xám -> hạ 0.5x (Util={util:+.3f}, P_SL={p_sl:.1%})",
        }
    if boost_val > 1.0 and util >= thr_bst:
        return {
            "verdict": "BOOST", "size_mult": boost_val,
            "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
            "feature_snapshot": feat_snap,
            "reason": f"LM v4 Setup tinh hoa -> tăng {boost_val:.2f}x (Util={util:+.3f}, P_Sup={p_sup:.1%})",
        }
    return {
        "verdict": "PASS", "size_mult": 1.0,
        "p_sl": round(p_sl, 3), "p_sup": round(p_sup, 3), "utility": round(util, 4),
        "feature_snapshot": feat_snap,
        "reason": f"LM v4 Đạt chuẩn 1.0x (Util={util:+.3f}, P_SL={p_sl:.1%})",
    }


def _load_trail_bundle() -> dict[str, Any] | None:
    global _TRAIL_BUNDLE_CACHE
    with _LOCK:
        if _TRAIL_BUNDLE_CACHE is not None:
            return _TRAIL_BUNDLE_CACHE
        if TRAIL_MODEL_PATH.exists():
            with open(TRAIL_MODEL_PATH, "rb") as f:
                _TRAIL_BUNDLE_CACHE = pickle.load(f)
            return _TRAIL_BUNDLE_CACHE
        return None


def evaluate_live_trailing_mode(
    symbol: str,
    pos_state: dict[str, Any],
    df_15m: pd.DataFrame,
    df_2h: pd.DataFrame,
    btc_df_2h: pd.DataFrame | None = None,
) -> dict[str, Any]:
    """
    ML Trailing Cách 1 (BASE -> WIDE Selective Unlocker):
    Chấm điểm trạng thái con sóng tại mốc BE/TD để quyết định:
      - 'wide': Mở khóa ST 2H (4.8), bỏ DC30 & TD4h để ăn trọn siêu sóng.
      - 'base': Giữ nguyên Khóa Kép 2H (ST 3.9 + DC 30 + TD 4h) an toàn bảo vệ DD.
    """
    bundle = _load_trail_bundle()
    if bundle is None:
        return {"mode": "base", "score": 0.0, "threshold": 0.0, "wide_st_factor": 4.8}

    from strategy_k6e5 import pine_atr, pine_ema, pine_rsi

    side = str(pos_state.get("side", "long"))
    is_long = side == "long"
    sgn = 1.0 if is_long else -1.0
    ep = float(pos_state.get("entry_price") or 0.0)
    ru = max(float(pos_state.get("risk_unit") or 0.0), 1e-9)
    active_sl = float(pos_state.get("active_sl") or ep)
    max_r = float(pos_state.get("max_r") or 0.0)
    bars_held = float(pos_state.get("bars_held") or 1)
    sl_pct = ru / max(ep, 1e-9) * 100.0

    d15 = df_15m.iloc[:-1] if len(df_15m) > 220 else df_15m
    hi15 = d15["high"].to_numpy(dtype=np.float64)
    lo15 = d15["low"].to_numpy(dtype=np.float64)
    cl15 = d15["close"].to_numpy(dtype=np.float64)
    px = float(cl15[-1])

    ema200 = float(pine_ema(cl15, 200)[-1])
    ema50 = float(pine_ema(cl15, 50)[-1])
    atr14 = float(pine_atr(hi15, lo15, cl15, 14)[-1])
    atr50 = float(pine_atr(hi15, lo15, cl15, 50)[-1])
    rsi15_v = float(pine_rsi(cl15, 14)[-1])

    d2 = df_2h.iloc[:-1] if len(df_2h) > 35 else df_2h
    op2 = d2["open"].to_numpy(dtype=np.float64)
    hi2 = d2["high"].to_numpy(dtype=np.float64)
    lo2 = d2["low"].to_numpy(dtype=np.float64)
    cl2 = d2["close"].to_numpy(dtype=np.float64)
    vol2 = d2["volume"].to_numpy(dtype=np.float64)
    rsi2_v = float(pine_rsi(cl2, 14)[-1])
    vol2_ma = float(np.mean(vol2[-20:])) if len(vol2) >= 5 else float(max(vol2[-1], 1e-9))

    rng2 = max(float(hi2[-1] - lo2[-1]), 1e-9)
    opp_w2 = ((float(hi2[-1]) - float(cl2[-1])) / rng2) if is_long else ((float(cl2[-1]) - float(lo2[-1])) / rng2)
    body2 = ((float(cl2[-1]) - float(op2[-1])) / rng2) * sgn
    ret6 = ((float(cl2[-1]) - float(cl2[-4] if len(cl2) >= 4 else cl2[0])) / ru) * sgn
    ret24 = ((float(cl2[-1]) - float(cl2[-13] if len(cl2) >= 13 else cl2[0])) / ru) * sgn

    btc_r2, btc_r6 = 0.0, 0.0
    if btc_df_2h is not None and len(btc_df_2h) >= 5:
        b2 = btc_df_2h.iloc[:-1] if len(btc_df_2h) > 10 else btc_df_2h
        bc = b2["close"].to_numpy(dtype=np.float64)
        btc_r2 = ((bc[-1] - bc[-2]) / max(bc[-2], 1e-9) * 100.0) * sgn
        btc_r6 = ((bc[-1] - bc[-4]) / max(bc[-4], 1e-9) * 100.0) * sgn

    cur_r = ((px - ep) / ru) if is_long else ((ep - px) / ru)
    locked_r = ((active_sl - ep) / ru) if is_long else ((ep - active_sl) / ru)
    max_r = max(max_r, cur_r)
    bars_since_peak = float(pos_state.get("bars_since_peak", 0.0))

    feat = {
        "cur_r": float(cur_r),
        "max_r": float(max_r),
        "dd_from_peak_r": float(max(0.0, max_r - cur_r)),
        "dd_from_peak_pct": float(max(0.0, max_r - cur_r) / max(max_r, 0.5)),
        "locked_r": float(locked_r),
        "cushion_r": float(cur_r - locked_r),
        "bars_held": bars_held,
        "bars_since_peak": bars_since_peak,
        "dist_ema200_atr": float(((px - ema200) / max(atr14, 1e-9)) * sgn),
        "dist_ema50_atr": float(((px - ema50) / max(atr14, 1e-9)) * sgn),
        "rsi_15m": float(rsi15_v if is_long else (100.0 - rsi15_v)),
        "rsi_2h": float(rsi2_v if is_long else (100.0 - rsi2_v)),
        "atr_ratio_14_50": float(atr14 / max(atr50, 1e-9)),
        "vol_ratio_2h": float(vol2[-1] / max(vol2_ma, 1e-9)),
        "opp_wick_2h": float(opp_w2),
        "body_dir_2h": float(body2),
        "ret_6h_r": float(ret6),
        "ret_24h_r": float(ret24),
        "sl_pct": float(sl_pct),
        "is_long": 1.0 if is_long else 0.0,
        "btc_ret_2h_dir": float(btc_r2),
        "btc_ret_6h_dir": float(btc_r6),
    }

    cols = bundle["features"]
    X = pd.DataFrame([[feat.get(c, 0.0) for c in cols]], columns=cols)
    preds = []
    if bundle.get("lgb") is not None:
        preds.append(float(bundle["lgb"].predict(X)[0]))
    if bundle.get("xgb") is not None:
        preds.append(float(bundle["xgb"].predict(X)[0]))
    if bundle.get("cat") is not None:
        preds.append(float(bundle["cat"].predict(X)[0]))
    score = float(np.mean(preds)) if preds else 0.0
    thr = float(bundle.get("threshold", -0.12))
    mode = "wide" if score >= thr else "base"
    return {
        "mode": mode,
        "score": round(score, 4),
        "threshold": round(thr, 4),
        "wide_st_factor": float(bundle.get("wide_st_factor", 4.8)),
    }

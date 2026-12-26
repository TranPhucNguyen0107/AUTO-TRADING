"""
Lõi tính toán chỉ báo và tín hiệu 100% tương đương Pine Script v6:
ST+BOS M15 Pro [v6 — K6-E5 | Khóa Kép 2H + Time-Decay 4h]
- 100% không repaint: chỉ dùng nến M15 / 1H / 2H / 4H đã đóng hoàn toàn.
- Công thức EMA, RMA (Wilder), ATR, RSI, Supertrend, Pivot 5-5 khớp chuẩn TradingView.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional
import numpy as np
import pandas as pd

from config import StrategyConfig

try:
    from numba import njit as _njit
except ImportError:
    def _njit(*args, **kwargs):
        def _dec(fn):
            return fn
        return _dec


@_njit(cache=True, nogil=True)
def _ema_core(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    alpha = 2.0 / (length + 1.0)
    one_m = 1.0 - alpha
    start = -1
    for i in range(length - 1, n):
        s = 0.0
        ok = True
        for j in range(i - length + 1, i + 1):
            v = src[j]
            if np.isnan(v):
                ok = False
                break
            s += v
        if ok:
            out[i] = s / length
            start = i + 1
            break
    if start == -1:
        return out
    for i in range(start, n):
        out[i] = alpha * src[i] + one_m * out[i - 1]
    return out


@_njit(cache=True, nogil=True)
def _rma_core(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    alpha = 1.0 / length
    one_m = 1.0 - alpha
    start = -1
    for i in range(length - 1, n):
        s = 0.0
        ok = True
        for j in range(i - length + 1, i + 1):
            v = src[j]
            if np.isnan(v):
                ok = False
                break
            s += v
        if ok:
            out[i] = s / length
            start = i + 1
            break
    if start == -1:
        return out
    for i in range(start, n):
        out[i] = alpha * src[i] + one_m * out[i - 1]
    return out


@_njit(cache=True, nogil=True)
def _supertrend_core(
    hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, atr: np.ndarray, factor: float
) -> tuple[np.ndarray, np.ndarray]:
    n = len(cl)
    upper = np.full(n, np.nan, dtype=np.float64)
    lower = np.full(n, np.nan, dtype=np.float64)
    st_val = np.full(n, np.nan, dtype=np.float64)
    st_dir = np.full(n, np.nan, dtype=np.float64)

    for i in range(n):
        a = atr[i]
        if np.isnan(a):
            continue
        hl2 = (hi[i] + lo[i]) * 0.5
        basic_u = hl2 + factor * a
        basic_l = hl2 - factor * a

        if i == 0 or np.isnan(upper[i - 1]):
            upper[i] = basic_u
            lower[i] = basic_l
            st_dir[i] = 1.0
            st_val[i] = upper[i]
            continue

        prev_u = upper[i - 1]
        prev_l = lower[i - 1]
        prev_c = cl[i - 1]
        prev_d = st_dir[i - 1]

        lower[i] = basic_l if (basic_l > prev_l or prev_c < prev_l) else prev_l
        upper[i] = basic_u if (basic_u < prev_u or prev_c > prev_u) else prev_u

        if prev_d == 1.0:
            st_dir[i] = -1.0 if cl[i] > upper[i] else 1.0
        else:
            st_dir[i] = 1.0 if cl[i] < lower[i] else -1.0

        st_val[i] = lower[i] if st_dir[i] < 0 else upper[i]

    return st_val, st_dir


@_njit(cache=True, nogil=True)
def _bos_core(
    hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, swing_len: int, use_body_break: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(cl)
    bull_bos = np.zeros(n, dtype=np.bool_)
    bear_bos = np.zeros(n, dtype=np.bool_)
    last_sh_arr = np.full(n, np.nan, dtype=np.float64)
    last_sl_arr = np.full(n, np.nan, dtype=np.float64)

    last_sh = np.nan
    sh_broken = True
    last_sl = np.nan
    sl_broken = True
    two_sw = 2 * swing_len

    for i in range(n):
        if i >= two_sw:
            c = i - swing_len
            hc = hi[c]
            lc = lo[c]
            is_ph = True
            for j in range(c - swing_len, c):
                if hi[j] > hc:
                    is_ph = False
                    break
            if is_ph:
                for j in range(c + 1, c + swing_len + 1):
                    if hi[j] >= hc:
                        is_ph = False
                        break
            if is_ph:
                last_sh = hc
                sh_broken = False

            is_pl = True
            for j in range(c - swing_len, c):
                if lo[j] < lc:
                    is_pl = False
                    break
            if is_pl:
                for j in range(c + 1, c + swing_len + 1):
                    if lo[j] <= lc:
                        is_pl = False
                        break
            if is_pl:
                last_sl = lc
                sl_broken = False

        last_sh_arr[i] = last_sh
        last_sl_arr[i] = last_sl

        if not np.isnan(last_sh) and not sh_broken:
            brk = (cl[i] > last_sh) if use_body_break else (hi[i] > last_sh)
            if brk:
                bull_bos[i] = True
                sh_broken = True

        if not np.isnan(last_sl) and not sl_broken:
            brk = (cl[i] < last_sl) if use_body_break else (lo[i] < last_sl)
            if brk:
                bear_bos[i] = True
                sl_broken = True

    return bull_bos, bear_bos, last_sh_arr, last_sl_arr


def pine_ema(src: np.ndarray, length: int) -> np.ndarray:
    """Exact TradingView ta.ema (SMA seed at index length-1, then recursive)."""
    return _ema_core(np.ascontiguousarray(src, dtype=np.float64), int(length))


def pine_rma(src: np.ndarray, length: int) -> np.ndarray:
    """Exact TradingView ta.rma (Wilder's moving average, SMA seed)."""
    return _rma_core(np.ascontiguousarray(src, dtype=np.float64), int(length))


def pine_sma(src: np.ndarray, length: int) -> np.ndarray:
    n = len(src)
    out = np.full(n, np.nan, dtype=np.float64)
    if n < length or length <= 0:
        return out
    csum = np.cumsum(np.insert(src, 0, 0.0))
    out[length - 1 :] = (csum[length:] - csum[:-length]) / length
    return out


def pine_true_range(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray) -> np.ndarray:
    n = len(cl)
    tr = np.empty(n, dtype=np.float64)
    if n == 0:
        return tr
    tr[0] = hi[0] - lo[0]
    if n > 1:
        hl = hi[1:] - lo[1:]
        hc = np.abs(hi[1:] - cl[:-1])
        lc = np.abs(lo[1:] - cl[:-1])
        np.maximum(hl, hc, out=tr[1:])
        np.maximum(tr[1:], lc, out=tr[1:])
    return tr


def pine_atr(hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, length: int) -> np.ndarray:
    return pine_rma(pine_true_range(hi, lo, cl), length)


def pine_rsi(cl: np.ndarray, length: int) -> np.ndarray:
    n = len(cl)
    out = np.full(n, np.nan, dtype=np.float64)
    if n <= length:
        return out
    diff = np.diff(cl, prepend=np.nan)
    up = np.where(np.isnan(diff), np.nan, np.maximum(diff, 0.0))
    dn = np.where(np.isnan(diff), np.nan, np.maximum(-diff, 0.0))
    rma_up = pine_rma(up, length)
    rma_dn = pine_rma(dn, length)
    valid = (~np.isnan(rma_up)) & (~np.isnan(rma_dn))
    zero_dn = valid & (rma_dn == 0.0)
    zero_up = valid & (rma_dn != 0.0) & (rma_up == 0.0)
    both = valid & (rma_dn != 0.0) & (rma_up != 0.0)
    out[zero_dn] = 100.0
    out[zero_up] = 0.0
    with np.errstate(over="ignore", divide="ignore"):
        rs = rma_up[both] / rma_dn[both]
        out[both] = 100.0 - (100.0 / (1.0 + rs))
    return out


def pine_supertrend(
    hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, factor: float, atr_len: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact TradingView ta.supertrend(factor, atr_len). dir: -1 = Bull, +1 = Bear."""
    hi_c = np.ascontiguousarray(hi, dtype=np.float64)
    lo_c = np.ascontiguousarray(lo, dtype=np.float64)
    cl_c = np.ascontiguousarray(cl, dtype=np.float64)
    atr = pine_atr(hi_c, lo_c, cl_c, atr_len)
    st_val, st_dir = _supertrend_core(hi_c, lo_c, cl_c, atr, float(factor))
    return st_val, st_dir, atr


def pine_bos_series(
    hi: np.ndarray, lo: np.ndarray, cl: np.ndarray, swing_len: int, use_body_break: bool
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact TradingView Pivot (swing_len, swing_len) + single-use BOS detection.
    Returns (bull_bos, bear_bos, last_sh_arr, last_sl_arr).
    """
    return _bos_core(
        np.ascontiguousarray(hi, dtype=np.float64),
        np.ascontiguousarray(lo, dtype=np.float64),
        np.ascontiguousarray(cl, dtype=np.float64),
        int(swing_len),
        bool(use_body_break),
    )


@dataclass
class EntrySignal:
    side: str               # "long" or "short"
    bar_ts: int             # timestamp (ms) of the confirmed M15 signal candle
    signal_close: float
    init_sl: float
    risk_unit: float
    sl_pct: float
    ok_4h: bool
    summary: str


@dataclass
class TrailContext:
    st_val: float
    st_dir: float
    st_atr: float
    dc_lo: float
    dc_hi: float


def compute_htf_trail_context(df_2h_closed: pd.DataFrame, cfg: StrategyConfig) -> TrailContext:
    """Tính ST 2H (10, 3.9) và Donchian 2H (30) trên cây nến 2H ĐÃ ĐÓNG gần nhất."""
    hi = df_2h_closed["high"].to_numpy(dtype=np.float64)
    lo = df_2h_closed["low"].to_numpy(dtype=np.float64)
    cl = df_2h_closed["close"].to_numpy(dtype=np.float64)

    st_val, st_dir, st_atr = pine_supertrend(hi, lo, cl, cfg.trail_st_factor, cfg.trail_st_atr_len)
    dc_lo = float(np.min(lo[-cfg.donchian_len :])) if len(lo) >= cfg.donchian_len else np.nan
    dc_hi = float(np.max(hi[-cfg.donchian_len :])) if len(hi) >= cfg.donchian_len else np.nan

    return TrailContext(
        st_val=float(st_val[-1]),
        st_dir=float(st_dir[-1]),
        st_atr=float(st_atr[-1]),
        dc_lo=dc_lo,
        dc_hi=dc_hi,
    )


def evaluate_entry_signal(
    df_15m_closed: pd.DataFrame,
    df_1h_closed: pd.DataFrame,
    df_4h_closed: pd.DataFrame,
    cfg: StrategyConfig,
    mintick: float = 1e-6,
    btc_df_4h_closed: Optional[pd.DataFrame] = None,
) -> Optional[EntrySignal]:
    """
    Kiểm tra xem cây nến M15 vừa đóng (iloc[-1]) có kích hoạt tín hiệu vào lệnh K6-E5 không.
    Tất cả DataFrame truyền vào PHẢI chỉ chứa nến ĐÃ ĐÓNG hoàn toàn.
    """
    if len(df_15m_closed) < max(cfg.ema200_m15_len + 20, 260):
        return None
    if len(df_1h_closed) < cfg.htf_ema_len + 5 or len(df_4h_closed) < cfg.htf_ema_len + 5:
        return None

    op = df_15m_closed["open"].to_numpy(dtype=np.float64)
    hi = df_15m_closed["high"].to_numpy(dtype=np.float64)
    lo = df_15m_closed["low"].to_numpy(dtype=np.float64)
    cl = df_15m_closed["close"].to_numpy(dtype=np.float64)
    vol = df_15m_closed["volume"].to_numpy(dtype=np.float64)
    ts_arr = df_15m_closed["timestamp"].to_numpy(dtype=np.int64)

    # --- R3: Bỏ tối cuối tuần T7–CN >= 18:00 UTC ---
    bar_dt = pd.to_datetime(int(ts_arr[-1]), unit="ms", utc=True)
    is_wknd_eve = (bar_dt.dayofweek in (5, 6)) and (bar_dt.hour >= 18)
    if cfg.use_r3_wknd and is_wknd_eve:
        return None

    # --- Chỉ báo lõi M15 ---
    st_val, st_dir, atr_core = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200_m15 = pine_ema(cl, cfg.ema200_m15_len)
    vol_ma = pine_sma(vol, cfg.vol_ma_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)
    bull_bos, bear_bos, last_sh, last_sl = pine_bos_series(
        hi, lo, cl, cfg.swing_len, cfg.use_body_break
    )

    i = len(cl) - 1
    if not (bull_bos[i] or bear_bos[i]):
        return None

    if np.isnan(st_val[i]) or np.isnan(atr_core[i]) or np.isnan(ema200_m15[i]):
        return None

    # --- Bộ lọc răng cưa: Bỏ khi ST M15 lật >= max_st_flips_12h trong cửa sổ lookback ---
    lb = max(1, int(getattr(cfg, "st_flip_lookback", 48)))
    st_flips_12h = int(np.sum(np.diff(st_dir[-(lb + 1):]) != 0)) if len(st_dir) > lb else 0
    if getattr(cfg, "use_st_flip_filter", False) and st_flips_12h >= int(getattr(cfg, "max_st_flips_12h", 4)):
        return None

    # --- HTF 4H & 1H EMA200 (chỉ dùng nến đã đóng gần nhất) ---
    cl_4h = df_4h_closed["close"].to_numpy(dtype=np.float64)
    ema_4h = pine_ema(cl_4h, cfg.htf_ema_len)
    cl_1h = df_1h_closed["close"].to_numpy(dtype=np.float64)
    ema_1h = pine_ema(cl_1h, cfg.htf_ema_len)

    if np.isnan(ema_4h[-1]) or np.isnan(ema_1h[-1]):
        return None

    ok4_bull = cl_4h[-1] > ema_4h[-1]
    ok4_bear = cl_4h[-1] < ema_4h[-1]
    ok1_bull = cl_1h[-1] > ema_1h[-1]
    ok1_bear = cl_1h[-1] < ema_1h[-1]

    htf_bull_ok = (not cfg.use_htf_4h) or ((ok4_bull or ok1_bull) if cfg.use_htf_1h_or else ok4_bull)
    htf_bear_ok = (not cfg.use_htf_4h) or ((ok4_bear or ok1_bear) if cfg.use_htf_1h_or else ok4_bear)

    # --- S9 (BTC 4H EMA200 Guard) & H2 (4H EMA200 Slope Guard cho SHORT) ---
    ema_dist_atr = (abs(cl[i] - ema200_m15[i]) / atr14[i]) if (not np.isnan(atr14[i]) and atr14[i] > 0.0) else 0.0
    h4_slope_up = bool(len(ema_4h) >= 7 and not np.isnan(ema_4h[-7]) and ema_4h[-1] > ema_4h[-7])
    btc4_bull = True
    btc4_bear = True
    if btc_df_4h_closed is not None and len(btc_df_4h_closed) >= cfg.htf_ema_len + 2:
        btc_cl_4h = btc_df_4h_closed["close"].to_numpy(dtype=np.float64)
        btc_ema_4h = pine_ema(btc_cl_4h, cfg.htf_ema_len)
        if not np.isnan(btc_ema_4h[-1]):
            btc4_bull = bool(btc_cl_4h[-1] > btc_ema_4h[-1])
            btc4_bear = bool(btc_cl_4h[-1] < btc_ema_4h[-1])

    # --- Bộ lọc chất lượng K6-E5 ---
    vol_ratio = (vol[i] / vol_ma[i]) if (not np.isnan(vol_ma[i]) and vol_ma[i] > 0.0) else 1.0
    m15_vol_ratio = (atr14[i] / atr50[i]) if (not np.isnan(atr50[i]) and atr50[i] > 0.0) else np.nan
    bar_range = max(hi[i] - lo[i], mintick)
    body_ratio = abs(cl[i] - op[i]) / bar_range
    opp_wick_long = (hi[i] - cl[i]) / bar_range
    opp_wick_short = (cl[i] - lo[i]) / bar_range

    if cfg.use_vol_confirm and vol_ratio < cfg.min_vol_ratio:
        return None
    if cfg.use_body_filter and body_ratio < cfg.min_body_ratio:
        return None
    if cfg.use_squeeze_cap and (np.isnan(m15_vol_ratio) or m15_vol_ratio > cfg.max_m15_vol_ratio):
        return None

    st_bull = st_dir[i] < 0
    st_bear = st_dir[i] > 0
    ema_m15_bull = (not cfg.use_ema200_m15) or (cl[i] > ema200_m15[i])
    ema_m15_bear = (not cfg.use_ema200_m15) or (cl[i] < ema200_m15[i])

    # --- Long Signal ---
    if bull_bos[i] and st_bull and ema_m15_bull and htf_bull_ok:
        if getattr(cfg, "use_s9_btc_ema_guard", False) and (not btc4_bull) and ema_dist_atr > float(getattr(cfg, "s9_max_ema_dist_atr", 4.0)):
            return None
        if cfg.use_opp_wick_flt and opp_wick_long > cfg.max_opp_wick_ratio:
            return None
        if cfg.use_rsi_filter and (not np.isnan(rsi14[i]) and rsi14[i] > cfg.rsi_long_max):
            return None

        sl = float(st_val[i] - atr_core[i] * cfg.sl_buffer_atr)
        sl_dist = float(cl[i] - sl)
        sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0.0 else 0.0
        sl_cap = min(cfg.max_sl_long_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_bull) else cfg.max_sl_long_pct

        if sl_dist < mintick * 2:
            return None
        if cfg.use_max_sl_pct and sl_pct > sl_cap:
            return None
        if cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct:
            return None

        htf_tag = "4H & M15 > EMA200" if ok4_bull else "1H SỚM (E5 SL<=1.5%)"
        summary = (
            f"LONG [K6-E5] | {htf_tag} | BOS>{last_sh[i]:.6g} | "
            f"Vol {vol_ratio:.2f}x | Thân {body_ratio*100:.0f}% | Râu {opp_wick_long*100:.0f}% | "
            f"Nén {m15_vol_ratio:.2f}x | RSI {rsi14[i]:.0f} | SL {sl_pct:.2f}%"
        )
        return EntrySignal(
            side="long",
            bar_ts=int(ts_arr[i]),
            signal_close=float(cl[i]),
            init_sl=sl,
            risk_unit=sl_dist,
            sl_pct=sl_pct,
            ok_4h=bool(ok4_bull),
            summary=summary,
        )

    # --- Short Signal ---
    if bear_bos[i] and st_bear and ema_m15_bear and htf_bear_ok:
        if getattr(cfg, "use_h2_short_4h_slope", False) and h4_slope_up:
            return None
        if getattr(cfg, "use_s9_btc_ema_guard", False) and (not btc4_bear) and ema_dist_atr > float(getattr(cfg, "s9_max_ema_dist_atr", 4.0)):
            return None
        if cfg.use_opp_wick_flt and opp_wick_short > cfg.max_opp_wick_ratio:
            return None
        if cfg.use_rsi_filter and (not np.isnan(rsi14[i]) and rsi14[i] < cfg.rsi_short_min):
            return None

        sl = float(st_val[i] + atr_core[i] * cfg.sl_buffer_atr)
        sl_dist = float(sl - cl[i])
        sl_pct = (sl_dist / cl[i] * 100.0) if cl[i] > 0.0 else 0.0
        sl_cap = min(cfg.max_sl_short_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_bear) else cfg.max_sl_short_pct

        if sl_dist < mintick * 2:
            return None
        if cfg.use_max_sl_pct and sl_pct > sl_cap:
            return None
        if cfg.use_min_sl_pct and sl_pct < cfg.min_sl_pct:
            return None

        htf_tag = "4H & M15 < EMA200" if ok4_bear else "1H SỚM (E5 SL<=1.5%)"
        summary = (
            f"SHORT [K6-E5] | {htf_tag} | BOS<{last_sl[i]:.6g} | "
            f"Vol {vol_ratio:.2f}x | Thân {body_ratio*100:.0f}% | Râu {opp_wick_short*100:.0f}% | "
            f"Nén {m15_vol_ratio:.2f}x | RSI {rsi14[i]:.0f} | SL {sl_pct:.2f}%"
        )
        return EntrySignal(
            side="short",
            bar_ts=int(ts_arr[i]),
            signal_close=float(cl[i]),
            init_sl=sl,
            risk_unit=sl_dist,
            sl_pct=sl_pct,
            ok_4h=bool(ok4_bear),
            summary=summary,
        )

    return None


def update_position_sl(
    pos_state: dict,
    bar_high: float,
    bar_low: float,
    bar_close: float,
    trail_ctx: TrailContext,
    cfg: StrategyConfig,
    wide_trail_ctx: Optional[TrailContext] = None,
    ml_trail_decider=None,
) -> tuple[float, bool, str]:
    """
    Cập nhật trạng thái BE 1.4R (+0.2R) + Time-Decay 4h + Trailing Khóa Kép 2H
    khớp 100% Section 6 trong Pine Script v6.
    Khi bật ML (`ml_trail_decider` != None): tự động áp dụng ML Trailing Cách 1 (BASE -> WIDE).
    Trả về: (new_sl, sl_changed, event_note).
    """
    side = pos_state["side"]
    ep = float(pos_state["entry_price"])
    risk_unit = float(pos_state["risk_unit"])
    active_sl = float(pos_state["active_sl"])
    trail_on = bool(pos_state.get("trail_on", False))
    td_triggered = bool(pos_state.get("td_triggered", False))
    max_r = float(pos_state.get("max_r", 0.0))
    bars_held = int(pos_state.get("bars_held", 0)) + 1
    bars_since_peak = int(pos_state.get("bars_since_peak", 0))

    old_sl = active_sl
    note = ""

    def _decide_ml_mode() -> str:
        if ml_trail_decider is None:
            return "base"
        cur_m = pos_state.get("ml_trail_mode")
        if cur_m in ("wide", "base"):
            return cur_m
        try:
            res = ml_trail_decider()
            m = str(res.get("mode", "base"))
            pos_state["ml_trail_mode"] = m
            pos_state["ml_trail_score"] = float(res.get("score", 0.0))
            return m
        except Exception:
            return "base"

    eff_td_floor = max(cfg.td_floor_rr, 0.18) if getattr(cfg, "use_lm_filter", False) else cfg.td_floor_rr
    eff_td_min_close = max(cfg.td_min_close_rr, 0.22) if getattr(cfg, "use_lm_filter", False) else cfg.td_min_close_rr

    if side == "long":
        cur_best_r = (bar_high - ep) / risk_unit
        cur_close_r = (bar_close - ep) / risk_unit
        if cur_best_r > max_r:
            max_r = cur_best_r
            bars_since_peak = 0
        else:
            bars_since_peak += 1
        pos_state["max_r"] = float(max_r)
        pos_state["bars_held"] = bars_held
        pos_state["bars_since_peak"] = bars_since_peak

        if cfg.use_trailing_st:
            if not trail_on and cur_best_r >= cfg.be_trigger_rr:
                ml_mode = _decide_ml_mode()
                lock_px = ep + risk_unit * cfg.profit_floor_rr
                active_sl = max(active_sl, min(lock_px, bar_close))
                trail_on = True
                tag = " [ML-WIDE ST4.8]" if ml_mode == "wide" else ""
                note = f"Kích hoạt BE +{cfg.be_trigger_rr:.1f}R -> khóa sàn +{cfg.profit_floor_rr:.1f}R{tag}"
            elif (
                not trail_on
                and cfg.use_time_decay_be
                and bars_held >= cfg.td_bars
                and max_r >= cfg.td_peak_rr
                and cur_close_r >= eff_td_min_close
            ):
                ml_mode = _decide_ml_mode()
                if ml_mode != "wide":
                    lock_px = ep + risk_unit * eff_td_floor
                    active_sl = max(active_sl, min(lock_px, bar_close))
                    trail_on = True
                    td_triggered = True
                    note = f"Kích hoạt Time-Decay ({bars_held} nến, Peak {max_r:.2f}R) -> khóa +{eff_td_floor:.2f}R"

            if trail_on:
                use_wide = (ml_trail_decider is not None) and (pos_state.get("ml_trail_mode") == "wide") and (wide_trail_ctx is not None)
                ctx_use = wide_trail_ctx if use_wide else trail_ctx
                st_cand = (
                    (ctx_use.st_val - ctx_use.st_atr * cfg.trail_buf_atr)
                    if (ctx_use.st_dir < 0 and not np.isnan(ctx_use.st_val) and not np.isnan(ctx_use.st_atr))
                    else np.nan
                )
                dc_cand = np.nan if use_wide else (trail_ctx.dc_lo if (cfg.use_donchian_dual and not np.isnan(trail_ctx.dc_lo)) else np.nan)
                if not np.isnan(st_cand) and not np.isnan(dc_cand):
                    cand_sl = max(st_cand, dc_cand)
                elif not np.isnan(st_cand):
                    cand_sl = st_cand
                else:
                    cand_sl = dc_cand

                if not np.isnan(cand_sl):
                    new_candidate = min(cand_sl, bar_close)
                    if new_candidate > active_sl:
                        active_sl = new_candidate
                        if not note:
                            note = "Dời SL ML-WIDE 2H (ST 4.8 · Long)" if use_wide else "Dời SL Khóa Kép 2H (Long)"
    else:
        cur_best_r = (ep - bar_low) / risk_unit
        cur_close_r = (ep - bar_close) / risk_unit
        if cur_best_r > max_r:
            max_r = cur_best_r
            bars_since_peak = 0
        else:
            bars_since_peak += 1
        pos_state["max_r"] = float(max_r)
        pos_state["bars_held"] = bars_held
        pos_state["bars_since_peak"] = bars_since_peak

        if cfg.use_trailing_st:
            if not trail_on and cur_best_r >= cfg.be_trigger_rr:
                ml_mode = _decide_ml_mode()
                lock_px = ep - risk_unit * cfg.profit_floor_rr
                active_sl = min(active_sl, max(lock_px, bar_close))
                trail_on = True
                tag = " [ML-WIDE ST4.8]" if ml_mode == "wide" else ""
                note = f"Kích hoạt BE +{cfg.be_trigger_rr:.1f}R -> khóa sàn +{cfg.profit_floor_rr:.1f}R{tag}"
            elif (
                not trail_on
                and cfg.use_time_decay_be
                and bars_held >= cfg.td_bars
                and max_r >= cfg.td_peak_rr
                and cur_close_r >= eff_td_min_close
            ):
                ml_mode = _decide_ml_mode()
                if ml_mode != "wide":
                    lock_px = ep - risk_unit * eff_td_floor
                    active_sl = min(active_sl, max(lock_px, bar_close))
                    trail_on = True
                    td_triggered = True
                    note = f"Kích hoạt Time-Decay ({bars_held} nến, Peak {max_r:.2f}R) -> khóa +{eff_td_floor:.2f}R"

            if trail_on:
                use_wide = (ml_trail_decider is not None) and (pos_state.get("ml_trail_mode") == "wide") and (wide_trail_ctx is not None)
                ctx_use = wide_trail_ctx if use_wide else trail_ctx
                st_cand = (
                    (ctx_use.st_val + ctx_use.st_atr * cfg.trail_buf_atr)
                    if (ctx_use.st_dir > 0 and not np.isnan(ctx_use.st_val) and not np.isnan(ctx_use.st_atr))
                    else np.nan
                )
                dc_cand = np.nan if use_wide else (trail_ctx.dc_hi if (cfg.use_donchian_dual and not np.isnan(trail_ctx.dc_hi)) else np.nan)
                if not np.isnan(st_cand) and not np.isnan(dc_cand):
                    cand_sl = min(st_cand, dc_cand)
                elif not np.isnan(st_cand):
                    cand_sl = st_cand
                else:
                    cand_sl = dc_cand

                if not np.isnan(cand_sl):
                    new_candidate = max(cand_sl, bar_close)
                    if new_candidate < active_sl:
                        active_sl = new_candidate
                        if not note:
                            note = "Dời SL ML-WIDE 2H (ST 4.8 · Short)" if use_wide else "Dời SL Khóa Kép 2H (Short)"

    pos_state["active_sl"] = float(active_sl)
    pos_state["trail_on"] = trail_on
    pos_state["td_triggered"] = td_triggered
    pos_state["max_r"] = float(max_r)
    pos_state["bars_held"] = bars_held
    pos_state["bars_since_peak"] = bars_since_peak

    sl_changed = abs(active_sl - old_sl) > 1e-12
    return float(active_sl), sl_changed, note


def compute_radar_snapshot(
    df_15m: pd.DataFrame,
    df_1h: pd.DataFrame,
    df_4h: pd.DataFrame,
    cfg: StrategyConfig,
) -> dict[str, Any]:
    """
    Tính Radar sắp nổ lệnh (Proximity Indicator) cho Watchlist 16 Coin:
      - Xu hướng 3 khung: dir_4h, dir_1h, dir_m15 ('up' | 'down' | 'flat')
      - Điểm sẵn sàng 0..5 theo bias hiện tại của ST M15:
          1. HTF 4H/1H thuận pha
          2. M15 EMA200 & ST21 đồng pha
          3. Nén ATR14/ATR50 & RSI đạt chuẩn
          4. SL gốc nằm trong trần R4/E5
          5. Cận đường BOS chưa phá (<= 0.60% tới Swing High/Low)
      - Khoảng cách % tới đường BOS (bos_dist_pct) & mức giá BOS (bos_price)
    """
    empty = {
        "bias": "",
        "dir_4h": "flat",
        "dir_1h": "flat",
        "dir_m15": "flat",
        "radar_score": 0,
        "radar_max": 5,
        "radar_label": "Đang chờ dữ liệu",
        "radar_level": "muted",
        "bos_price": None,
        "bos_dist_pct": None,
        "sl_pct": None,
    }
    if len(df_15m) < max(cfg.ema200_m15_len + 10, 220) or len(df_1h) < cfg.htf_ema_len + 5 or len(df_4h) < cfg.htf_ema_len + 5:
        return empty

    hi = df_15m["high"].to_numpy(dtype=np.float64)
    lo = df_15m["low"].to_numpy(dtype=np.float64)
    cl = df_15m["close"].to_numpy(dtype=np.float64)

    st_val, st_dir, atr_core = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)
    bull_bos, bear_bos, last_sh_arr, last_sl_arr = pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)

    cl1 = df_1h["close"].to_numpy(dtype=np.float64)
    ema1 = pine_ema(cl1, cfg.htf_ema_len)
    cl4 = df_4h["close"].to_numpy(dtype=np.float64)
    ema4 = pine_ema(cl4, cfg.htf_ema_len)

    i = len(cl) - 1
    px = float(cl[i])
    if px <= 0 or np.isnan(st_val[i]) or np.isnan(ema200[i]) or np.isnan(ema1[-1]) or np.isnan(ema4[-1]):
        return empty

    ok4_b = bool(cl4[-1] > ema4[-1])
    ok1_b = bool(cl1[-1] > ema1[-1])
    dir_4h = "up" if ok4_b else "down"
    dir_1h = "up" if ok1_b else "down"

    is_bull = bool(st_dir[i] < 0)
    bias = "long" if is_bull else "short"
    ema_m15_bull = bool(px > ema200[i])
    if is_bull and ema_m15_bull:
        dir_m15 = "up"
    elif (not is_bull) and (not ema_m15_bull):
        dir_m15 = "down"
    else:
        dir_m15 = "flat"

    # 1. HTF aligned
    if is_bull:
        htf_ok = (not cfg.use_htf_4h) or ((ok4_b or ok1_b) if cfg.use_htf_1h_or else ok4_b)
        m15_ok = (not cfg.use_ema200_m15) or ema_m15_bull
    else:
        htf_ok = (not cfg.use_htf_4h) or (((not ok4_b) or (not ok1_b)) if cfg.use_htf_1h_or else (not ok4_b))
        m15_ok = (not cfg.use_ema200_m15) or (not ema_m15_bull)

    # 3. Squeeze + RSI
    m15_vr = float(atr14[i] / atr50[i]) if (not np.isnan(atr50[i]) and atr50[i] > 0) else 9.9
    sq_ok = (not cfg.use_squeeze_cap) or (m15_vr <= cfg.max_m15_vol_ratio)
    rsi_ok = (not cfg.use_rsi_filter) or np.isnan(rsi14[i]) or (rsi14[i] <= cfg.rsi_long_max if is_bull else rsi14[i] >= cfg.rsi_short_min)
    cond3_ok = bool(sq_ok and rsi_ok)

    # 4. SL % within cap
    sl_px = float(st_val[i] - atr_core[i] * cfg.sl_buffer_atr) if is_bull else float(st_val[i] + atr_core[i] * cfg.sl_buffer_atr)
    sl_dist = (px - sl_px) if is_bull else (sl_px - px)
    sl_pct = (sl_dist / px * 100.0) if sl_dist > 0 else 99.0
    if is_bull:
        cap = min(cfg.max_sl_long_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and not ok4_b) else cfg.max_sl_long_pct
    else:
        cap = min(cfg.max_sl_short_pct, cfg.max_sl_counter_4h_pct) if (cfg.use_e5_counter_4h_sl and ok4_b) else cfg.max_sl_short_pct
    sl_ok = bool(sl_dist > 0 and ((not cfg.use_max_sl_pct) or sl_pct <= cap))

    # 5. BOS proximity (check unbroken swing high/low)
    bos_price = None
    bos_dist_pct = None
    bos_near = False
    if is_bull and not np.isnan(last_sh_arr[i]):
        sh = float(last_sh_arr[i])
        if sh > px * 0.999:
            bos_price = sh
            bos_dist_pct = round(max(0.0, (sh - px) / px * 100.0), 2)
            bos_near = bool(bull_bos[i] or bos_dist_pct <= 0.60)
    elif (not is_bull) and not np.isnan(last_sl_arr[i]):
        sl_lv = float(last_sl_arr[i])
        if sl_lv < px * 1.001:
            bos_price = sl_lv
            bos_dist_pct = round(max(0.0, (px - sl_lv) / px * 100.0), 2)
            bos_near = bool(bear_bos[i] or bos_dist_pct <= 0.60)

    score = int(htf_ok) + int(m15_ok) + int(cond3_ok) + int(sl_ok) + int(bos_near)

    if score >= 5 or (score == 4 and htf_ok and m15_ok and bos_dist_pct is not None and bos_dist_pct <= 0.35):
        radar_label = f"Sắp phá BOS {'↑' if is_bull else '↓'}"
        radar_level = "hot"
    elif score == 4:
        radar_label = f"Sẵn sàng ({'Long' if is_bull else 'Short'})"
        radar_level = "warm"
    elif score == 3:
        radar_label = "Đang gom sóng"
        radar_level = "cool"
    else:
        radar_label = "Chờ xu hướng"
        radar_level = "muted"

    return {
        "bias": bias,
        "dir_4h": dir_4h,
        "dir_1h": dir_1h,
        "dir_m15": dir_m15,
        "radar_score": score,
        "radar_max": 5,
        "radar_label": radar_label,
        "radar_level": radar_level,
        "bos_price": bos_price,
        "bos_dist_pct": bos_dist_pct,
        "sl_pct": round(sl_pct, 2) if sl_pct < 50 else None,
    }

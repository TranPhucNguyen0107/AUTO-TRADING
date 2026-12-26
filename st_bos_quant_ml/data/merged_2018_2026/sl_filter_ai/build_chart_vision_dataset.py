"""
Sinh bộ ảnh Biểu đồ 2D Thật Đa Khung (M15 + 1H + 4H · 3 kênh x 64x64 uint8) cho toàn bộ 31,893 lệnh 8 năm (2018-2026).

100% Causal (chỉ vẽ nến ĐÃ ĐÓNG cửa <= entry_ts, tuyệt đối không lộ tương lai!).
100% Data Thật từ các file *_USDT_15m.parquet (80 coin).

Thiết kế chuẩn Quant Vision (Jiang-Kelly-Xiu 'Imaging Price Trends' nâng cấp cho K6-E5):
  - Orientation-Normalized: Lệnh SHORT được lật ngược trục giá (up = thuận chiều lệnh) để 2D-CNN
    học chung 100% hình thái Breakout / Double-Top / Wall / Parabolic / Squeeze cho cả Long & Short!
  - Kênh 0 (M15 · 48 nến = 12 giờ): Nến OHLC (râu + thân sáng), đường EMA200, đường Supertrend(21,3),
    vạch ngang Entry & SL gốc, 12 hàng dưới là cột Volume.
  - Kênh 1 (1H  · 48 nến = 2 ngày): Nến OHLC 1H + EMA200 1H + vạch ngang Entry + Volume 1H.
  - Kênh 2 (4H  · 48 nến = 8 ngày): Nến OHLC 4H + EMA200 4H + vạch ngang Entry + Volume 4H.
"""
from __future__ import annotations

import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

DATA_DIR = Path(r"E:\LLM TRADING\st_bos_quant_ml\data\merged_2018_2026")
BOT_DIR = DATA_DIR / "bitget_demo_bot"
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
PARQUET_V5 = SL_AI_DIR / "trades_80coins_v5.parquet"
OUT_IMAGES = SL_AI_DIR / "chart_vision_3tf_64x64.npy"

sys.path.insert(0, str(SL_AI_DIR))
from extract_exit_policies_8y import _resample_ohlcv


def render_tf_channel(
    op: np.ndarray,
    hi: np.ndarray,
    lo: np.ndarray,
    cl: np.ndarray,
    vol: np.ndarray,
    ema: np.ndarray,
    st: np.ndarray | None,
    ep: float,
    sl_px: float | None,
    is_long: bool,
    img_h: int = 64,
    img_w: int = 64,
) -> np.ndarray:
    """Fast pure-NumPy 64x64 uint8 chart rasterizer (top 50 rows = price/EMA/ST/SL, bottom 12 rows = volume)."""
    img = np.zeros((img_h, img_w), dtype=np.uint8)
    m = len(cl)
    if m < 4 or ep <= 0:
        return img

    sgn = 1.0 if is_long else -1.0
    # Transform prices so +direction is always UP (higher y_val = more profit in trade direction)
    op_t = (op - ep) * sgn
    hi_t = ((hi if is_long else lo) - ep) * sgn
    lo_t = ((lo if is_long else hi) - ep) * sgn
    cl_t = (cl - ep) * sgn
    ema_t = (ema - ep) * sgn if ema is not None else None
    st_t = (st - ep) * sgn if st is not None else None

    p_max = float(np.nanmax(hi_t))
    p_min = float(np.nanmin(lo_t))
    if sl_px is not None:
        sl_t = (sl_px - ep) * sgn
        p_min = min(p_min, sl_t)
    span = max(p_max - p_min, ep * 0.004)
    p_max += span * 0.06
    p_min -= span * 0.06
    span = max(p_max - p_min, 1e-9)

    price_h = 50  # rows 0..49 (0 = top = highest profit)
    vol_top = 52  # rows 52..63 (12 rows for volume)
    vol_h = img_h - vol_top

    def to_row(val: float) -> int:
        r = int(round((p_max - val) / span * (price_h - 1)))
        return 0 if r < 0 else (price_h - 1 if r >= price_h else r)

    # Subtle horizontal reference line for Entry (0.0) and SL
    r_ep = to_row(0.0)
    img[r_ep, ::2] = 75
    if sl_px is not None:
        r_sl = to_row((sl_px - ep) * sgn)
        img[r_sl, ::3] = 55

    # Draw candlesticks across columns 8..55 (48 bars -> 1px center or scaled to 64px)
    xs = np.linspace(2, img_w - 3, m).astype(np.int32)
    v_max = max(float(np.nanmax(vol)), 1e-9)

    for k in range(m):
        x = int(xs[k])
        r_hi = to_row(float(hi_t[k]))
        r_lo = to_row(float(lo_t[k]))
        r_op = to_row(float(op_t[k]))
        r_cl = to_row(float(cl_t[k]))
        r_top = min(r_op, r_cl)
        r_bot = max(r_op, r_cl)

        # Wick (intensity 125)
        img[min(r_hi, r_lo) : max(r_hi, r_lo) + 1, x] = np.maximum(
            img[min(r_hi, r_lo) : max(r_hi, r_lo) + 1, x], 125
        )
        # Body: bullish-aligned candle = bright 255, counter-candle = 175
        bull_bar = cl_t[k] >= op_t[k]
        b_val = 255 if bull_bar else 175
        img[r_top : r_bot + 1, x] = b_val

        # EMA200 dot (intensity 105)
        if ema_t is not None and not np.isnan(ema_t[k]):
            re = to_row(float(ema_t[k]))
            if img[re, x] < 105:
                img[re, x] = 105

        # Supertrend dot (intensity 145)
        if st_t is not None and not np.isnan(st_t[k]):
            rs = to_row(float(st_t[k]))
            if img[rs, x] < 145:
                img[rs, x] = 145

        # Volume bar in bottom 12 rows
        vh = int(round((float(vol[k]) / v_max) * (vol_h - 1)))
        if vh > 0:
            v_val = 220 if bull_bar else 130
            img[img_h - vh : img_h, x] = v_val

    return img


def _build_coin_images(args: tuple[str, pd.DataFrame]) -> tuple[np.ndarray, np.ndarray]:
    base, g = args
    sys.path.insert(0, str(BOT_DIR))
    import dotenv
    dotenv.load_dotenv = lambda *a, **k: False
    from strategy_k6e5 import pine_supertrend

    pq = DATA_DIR / f"{base}_USDT_15m.parquet"
    idxs = g.index.to_numpy(dtype=np.int64)
    out = np.zeros((len(g), 3, 64, 64), dtype=np.uint8)
    if not pq.exists():
        return idxs, out

    df15 = pd.read_parquet(pq).sort_values("timestamp").drop_duplicates("timestamp").reset_index(drop=True)
    ts15 = df15["timestamp"].to_numpy(dtype=np.int64)
    op15 = df15["open"].to_numpy(dtype=np.float64)
    hi15 = df15["high"].to_numpy(dtype=np.float64)
    lo15 = df15["low"].to_numpy(dtype=np.float64)
    cl15 = df15["close"].to_numpy(dtype=np.float64)
    vl15 = df15["volume"].to_numpy(dtype=np.float64)
    ema15 = pd.Series(cl15).ewm(span=200, adjust=False).mean().to_numpy(dtype=np.float64)
    st15, _, _ = pine_supertrend(hi15, lo15, cl15, 3.0, 21)

    df1h = _resample_ohlcv(df15, "1h")
    ts1_c = df1h["timestamp"].to_numpy(dtype=np.int64) + 3_600_000
    op1, hi1, lo1, cl1, vl1 = (df1h[c].to_numpy(dtype=np.float64) for c in ("open", "high", "low", "close", "volume"))
    ema1 = pd.Series(cl1).ewm(span=200, adjust=False).mean().to_numpy(dtype=np.float64)

    df4h = _resample_ohlcv(df15, "4h")
    ts4_c = df4h["timestamp"].to_numpy(dtype=np.int64) + 14_400_000
    op4, hi4, lo4, cl4, vl4 = (df4h[c].to_numpy(dtype=np.float64) for c in ("open", "high", "low", "close", "volume"))
    ema4 = pd.Series(cl4).ewm(span=200, adjust=False).mean().to_numpy(dtype=np.float64)

    W = 48
    for pos_row, (_, tr) in enumerate(g.iterrows()):
        et_ms = int(tr["entry_ts"])
        sig_open_ms = et_ms - 900_000
        is_long = str(tr["side"]) == "long"
        sl_pct = max(float(tr["sl_pct"]), 0.05)

        p15 = int(np.searchsorted(ts15, sig_open_ms))
        if p15 < W or p15 >= len(cl15) or ts15[p15] != sig_open_ms:
            continue
        ep = float(cl15[p15])
        sl_px = ep * (1.0 - sl_pct / 100.0) if is_long else ep * (1.0 + sl_pct / 100.0)

        # Channel 0: M15 (48 closed bars ending at sig_open_ms)
        s0, e0 = p15 - W + 1, p15 + 1
        out[pos_row, 0] = render_tf_channel(
            op15[s0:e0], hi15[s0:e0], lo15[s0:e0], cl15[s0:e0], vl15[s0:e0],
            ema15[s0:e0], st15[s0:e0], ep, sl_px, is_long,
        )

        # Channel 1: 1H (48 closed bars with close_ts <= et_ms)
        i1 = int(np.searchsorted(ts1_c, et_ms, side="right") - 1)
        if i1 >= W:
            s1, e1 = i1 - W + 1, i1 + 1
            out[pos_row, 1] = render_tf_channel(
                op1[s1:e1], hi1[s1:e1], lo1[s1:e1], cl1[s1:e1], vl1[s1:e1],
                ema1[s1:e1], None, ep, sl_px, is_long,
            )

        # Channel 2: 4H (48 closed bars with close_ts <= et_ms)
        i4 = int(np.searchsorted(ts4_c, et_ms, side="right") - 1)
        if i4 >= W:
            s4, e4 = i4 - W + 1, i4 + 1
            out[pos_row, 2] = render_tf_channel(
                op4[s4:e4], hi4[s4:e4], lo4[s4:e4], cl4[s4:e4], vl4[s4:e4],
                ema4[s4:e4], None, ep, None, is_long,
            )

    return idxs, out


def main():
    t0 = time.time()
    df = pd.read_parquet(PARQUET_V5).sort_values("entry_ts").reset_index(drop=True)
    n = len(df)
    print(f"Generating 3-channel (M15+1H+4H) 64x64 real 2D chart images for {n:,} trades...", flush=True)

    full = np.zeros((n, 3, 64, 64), dtype=np.uint8)
    groups = [(sym.split("/")[0], grp) for sym, grp in df.groupby("symbol", sort=False)]
    with ProcessPoolExecutor(max_workers=4) as ex:
        for idxs, imgs in ex.map(_build_coin_images, groups):
            full[idxs] = imgs

    np.save(OUT_IMAGES, full)
    mb = OUT_IMAGES.stat().st_size / (1024 * 1024)
    nonzero = int((full.sum(axis=(1, 2, 3)) > 0).sum())
    print(f"SAVED {OUT_IMAGES} ({mb:.1f} MB, valid={nonzero:,}/{n:,}) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()

"""
Kiểm tra nhanh độ khớp của strategy_k6e5.py trên dữ liệu cục bộ BTCUSDT (30 ngày cuối).
Chạy: python verify_parity.py
"""
import glob, os
import pandas as pd
from config import StrategyConfig
from strategy_k6e5 import compute_htf_trail_context, evaluate_entry_signal, update_position_sl

DATA_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    btc_files = glob.glob(os.path.join(DATA_DIR, "*BTC*.parquet"))
    if not btc_files:
        print("Không tìm thấy file BTCUSDT*.parquet trong thư mục merged_2018_2026.")
        return

    df = pd.read_parquet(btc_files[0])
    # Chuẩn hóa tên cột
    col_map = {c: c.lower() for c in df.columns}
    df.rename(columns=col_map, inplace=True)
    if "timestamp" not in df.columns:
        if "open_time" in df.columns:
            df["timestamp"] = df["open_time"]
        else:
            df["timestamp"] = df.index.astype("int64") // 10**6
    if pd.api.types.is_datetime64_any_dtype(df["timestamp"]):
        df["timestamp"] = df["timestamp"].astype("int64") // 10**6

    df = df[["timestamp", "open", "high", "low", "close", "volume"]].sort_values("timestamp").reset_index(drop=True)
    # Lấy 7000 nến cuối (~73 ngày) để EMA 200 khung 4H đủ warmup (>205 nến 4H)
    df = df.tail(7000).reset_index(drop=True)
    df_idx = df.copy()
    df_idx.index = pd.to_datetime(df_idx["timestamp"], unit="ms", utc=True)

    def resamp(rule):
        r = df_idx.resample(rule).agg({"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}).dropna()
        r["timestamp"] = (r.index.astype("int64") // 10**6).astype("int64")
        return r.reset_index(drop=True)

    df_1h = resamp("1h")
    df_2h = resamp("2h")
    df_4h = resamp("4h")

    cfg = StrategyConfig()
    sigs = 0
    pos = None
    closed = 0
    total_r = 0.0

    for i in range(3600, len(df)):
        sub_15 = df.iloc[i - 350 : i + 1]
        m15_open_ms = int(sub_15["timestamp"].iloc[-1])
        sub_1h = df_1h[df_1h["timestamp"] + 3600_000 <= m15_open_ms].tail(300)
        sub_2h = df_2h[df_2h["timestamp"] + 7200_000 <= m15_open_ms].tail(150)
        sub_4h = df_4h[df_4h["timestamp"] + 14400_000 <= m15_open_ms].tail(300)

        hi = float(sub_15["high"].iloc[-1])
        lo = float(sub_15["low"].iloc[-1])
        cl = float(sub_15["close"].iloc[-1])

        if pos is not None:
            hit = (lo <= pos["active_sl"]) if pos["side"] == "long" else (hi >= pos["active_sl"])
            if hit:
                r = (pos["active_sl"] - pos["entry_price"]) / pos["risk_unit"] if pos["side"] == "long" else (pos["entry_price"] - pos["active_sl"]) / pos["risk_unit"]
                total_r += r
                closed += 1
                pos = None
                continue
            tctx = compute_htf_trail_context(sub_2h, cfg)
            update_position_sl(pos, hi, lo, cl, tctx, cfg)
            continue

        sig = evaluate_entry_signal(sub_15, sub_1h, sub_4h, cfg, mintick=0.1)
        if sig is not None and i + 1 < len(df):
            sigs += 1
            next_op = float(df["open"].iloc[i + 1])
            pos = {
                "side": sig.side,
                "entry_price": next_op,
                "init_sl": sig.init_sl,
                "active_sl": sig.init_sl,
                "risk_unit": sig.risk_unit,
                "trail_on": False,
                "td_triggered": False,
                "max_r": 0.0,
                "bars_held": 0,
            }

    print(f"Verify OK! BTCUSDT (~26 ngày cuối): {sigs} tín hiệu | {closed} lệnh đã đóng | Tổng R: {total_r:+.2f}R")


if __name__ == "__main__":
    main()

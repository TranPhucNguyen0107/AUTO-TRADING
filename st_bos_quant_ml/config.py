"""
Cấu hình trung tâm cho hệ thống ST+BOS Pro [v6] Quant ML & LLM Self-Learning.
Khớp 1:1 với các tham số trong Strategy.txt (Pine Script v6).
"""
from pathlib import Path

# === ĐƯỜNG DẪN THƯ MỤC ===
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = BASE_DIR / "reports"
MEMORY_DIR = BASE_DIR / "memory"

for _d in (RAW_DIR, PROCESSED_DIR, REPORTS_DIR, MEMORY_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# === CẤU HÌNH DỮ LIỆU 3 NĂM (36 THÁNG) - BITGET FUTURES ===
EXCHANGE_ID = "bitget"
FALLBACK_EXCHANGE_ID = "binance"  # Chỉ dùng nếu Bitget thiếu lịch sử đầu 3 năm
TIMEFRAME = "15m"
HTF_TIMEFRAME = "1h"
MONTHS_BACK = 36                  # 3 năm (~105,120 nến M15/coin)
TOP_N_COINS = 20

# Danh sách dự phòng Top 20 USDT-M Perpetual thanh khoản cao trên Bitget Futures
# (Script 01_download_data.py sẽ tự động lấy Top 20 theo Volume 24h trực tiếp từ Bitget Futures,
#  loại bỏ stablecoin/leveraged tokens, và lưu danh sách thực tế vào reports/universe_top20.json)
DEFAULT_TOP20_SYMBOLS = [
    "BTC/USDT:USDT",
    "ETH/USDT:USDT",
    "SOL/USDT:USDT",
    "XRP/USDT:USDT",
    "DOGE/USDT:USDT",
    "BNB/USDT:USDT",
    "ADA/USDT:USDT",
    "SUI/USDT:USDT",
    "LINK/USDT:USDT",
    "AVAX/USDT:USDT",
    "LTC/USDT:USDT",
    "DOT/USDT:USDT",
    "NEAR/USDT:USDT",
    "UNI/USDT:USDT",
    "ARB/USDT:USDT",
    "OP/USDT:USDT",
    "APT/USDT:USDT",
    "ATOM/USDT:USDT",
    "ETC/USDT:USDT",
    "BCH/USDT:USDT",
]

# Phân nhóm coin để đánh giá tính tổng quát (chống thiên lệch)
COIN_GROUPS = {
    "Major": {"BTC", "ETH", "BNB", "SOL", "XRP", "BCH", "LTC"},
    "Layer1_2": {"AVAX", "NEAR", "SUI", "ARB", "OP", "LINK", "APT", "TON", "SEI", "TIA", "INJ", "ICP", "FIL", "RENDER", "HBAR"},
    "Sideway_Mid": {"ADA", "DOT", "ATOM", "ETC", "UNI", "AAVE", "XLM", "TRX", "ALGO", "VET", "EOS"},
    "HighVol_Meme": {"DOGE", "PEPE", "WIF", "SHIB", "BONK", "FLOKI", "1000PEPE", "1000SHIB", "1000BONK", "ORDI", "TRUMP", "PNUT", "PENGU", "FARTCOIN"},
}

def get_coin_group(symbol: str) -> str:
    base = symbol.split("/")[0].upper()
    for grp, members in COIN_GROUPS.items():
        if base in members:
            return grp
    return "Other_Alt"

# === CHIA DỮ LIỆU 3 NĂM CHỐNG OVERFITTING ===
# Vùng 1: 18 tháng đầu (Discovery & Train ban đầu)
# Vùng 2: 12 tháng tiếp theo (4 quý Walk-Forward Validation cuốn chiếu)
# Vùng 3: 6 tháng gần nhất (Blind Vault - Két sắt mù kiểm định cuối cùng)
TRAIN_INIT_MONTHS = 18
WF_TEST_MONTHS = 3
WF_FOLDS = 4
BLIND_VAULT_MONTHS = 6

# === THAM SỐ CHIẾN THUẬT GỐC (KHỚP 1:1 Strategy.txt - ST+BOS Pro [v6]) ===
DEFAULT_STRATEGY_PARAMS = {
    # 1. Supertrend Settings
    "stAtrLen": 10,
    "stFactor": 3.0,

    # 2. Market Structure (BOS) Settings
    "swingLen": 5,
    "useBodyBreak": True,
    "maxBosPerTrend": 1,

    # 3. Entry Execution Mode
    "entryMode": "Pullback Retest",  # "Market on BOS" | "Pullback Retest"
    "retestRatio": 0.0,
    "pullbackMaxBars": 8,

    # 4. Bộ lọc nhiễu & Xu hướng
    "useHtfFilter": True,
    "htfTf": "60",
    "htfFilterType": "EMA",          # "EMA" | "Supertrend"
    "htfEmaLen": 200,
    "useAdxFilter": True,
    "adxLen": 14,
    "adxMin": 20.0,
    "useSlCap": True,
    "minSlAtr": 0.4,
    "maxSlAtr": 3.5,

    # 5. Quản trị vốn & Lệnh (Futures)
    "initial_capital": 10000.0,
    "riskPct": 1.0,
    "maxLeverage": 10.0,
    "rrRatio": 2.0,
    "slBufferAtr": 0.1,
    "slMode": "Fixed at Entry ST",   # "Fixed at Entry ST" | "Trailing ST"
    "useBE": False,
    "beTriggerRR": 1.0,
    "exitOnFlip": False,

    # Phí & Trượt giá
    "commission": 0.0005,            # 0.05% mỗi chiều
    "slippage_bps": 2.0,             # 2 bps (0.02%) mặc định thực chiến
    "mintick": 0.0,                  # Nếu > 0 và use_tick_slippage=True sẽ dùng 2*mintick như TradingView
    "use_tick_slippage": False,
    "pyramiding": 0,
}

# Cấu hình Wide Pool (mở rộng để thu 5,000 - 15,000 lệnh cho ML & LLM học)
WIDE_POOL_PARAMS = {
    **DEFAULT_STRATEGY_PARAMS,
    "useHtfFilter": False,
    "useAdxFilter": False,
    "useSlCap": False,
    "maxBosPerTrend": 3,
}

# === THAM SỐ LIGHTGBM CHỐNG OVERFITTING ===
LGBM_PARAMS = {
    "objective": "binary",
    "metric": "binary_logloss",
    "boosting_type": "gbdt",
    "max_depth": 4,
    "num_leaves": 12,
    "min_child_samples": 50,
    "learning_rate": 0.03,
    "n_estimators": 350,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.7,
    "reg_alpha": 1.0,
    "reg_lambda": 5.0,
    "random_state": 42,
    "n_jobs": -1,
    "verbose": -1,
}

# Danh sách 26+ đặc trưng chuẩn (không nhìn tương lai)
FEATURE_COLS = [
    # 1. Hình thái nến BOS (6)
    "body_ratio",
    "opp_wick_ratio",
    "dir_wick_ratio",
    "candle_range_atr",
    "bos_break_atr",
    "close_pos_in_bar",
    # 2. Khối lượng (4)
    "vol_ratio_20",
    "vol_zscore_50",
    "vol_x_opp_wick",
    "prev_3bar_vol_ratio",
    # 3. Hình học lệnh (6)
    "sl_dist_atr",
    "sl_dist_pct",
    "bos_count_in_trend",
    "bars_since_st_flip",
    "bars_since_pivot",
    "side",
    # 4. Xu hướng & Đa khung (7)
    "adx_14",
    "adx_slope_3",
    "rsi_14",
    "dist_ema200_h1_atr",
    "htf_ema_slope",
    "htf_aligned",
    "atr_pct",
    # 5. Bối cảnh BTC & Giờ (5)
    "btc_ret_1h",
    "btc_ret_4h",
    "btc_htf_aligned",
    "hour_sin",
    "hour_cos",
]

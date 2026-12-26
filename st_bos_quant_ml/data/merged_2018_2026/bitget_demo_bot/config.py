"""
Cấu hình 100% khớp từng thông số với Pine Script v6:
ST+BOS M15 Pro [v6 — K6-E5 | Khóa Kép 2H + Time-Decay 4h]
"""
import os
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()


def _env_bool(key: str, default: bool) -> bool:
    val = os.getenv(key)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class StrategyConfig:
    # --- 1. Xu hướng Lõi (M15 + 4H HOẶC 1H — K6) ---
    use_ema200_m15: bool = True
    ema200_m15_len: int = 200
    use_htf_4h: bool = True
    htf_4h_tf: str = "4h"
    use_htf_1h_or: bool = True
    htf_1h_tf: str = "1h"
    htf_ema_len: int = 200

    # --- 2. Lõi Supertrend + BOS (ATR 21 · Mở khóa BOS tiếp diễn) ---
    st_atr_len: int = 21
    st_factor: float = 3.0
    swing_len: int = 5
    use_body_break: bool = True
    max_trades_trend: int = 0  # 0 = Mở khóa BOS #2+

    # --- 3. Bộ lọc Chất lượng K6-E5 ---
    use_vol_confirm: bool = True
    vol_ma_len: int = 20
    min_vol_ratio: float = 1.20
    use_body_filter: bool = True
    min_body_ratio: float = 0.45
    use_opp_wick_flt: bool = True
    max_opp_wick_ratio: float = 0.35
    use_squeeze_cap: bool = True
    max_m15_vol_ratio: float = 1.35
    use_rsi_filter: bool = True
    rsi_len: int = 14
    rsi_long_max: float = 78.0
    rsi_short_min: float = 22.0
    use_r3_wknd: bool = True  # Bỏ tối T7–CN >= 18:00 UTC
    use_st_flip_filter: bool = False  # Lọc răng cưa: bỏ khi ST M15 lật >= max_st_flips_12h trong 12h
    st_flip_lookback: int = 48        # 48 nến M15 = 12 giờ
    max_st_flips_12h: int = 4         # Ngưỡng chặn số lần lật ST M15
    use_late_wall_filter: bool = False  # Lọc đuối sức sát tường Box 1H trong vùng xám (ST=3 & EMA>=4)
    use_s9_btc_ema_guard: bool = True   # S9: Chặn lệnh ngược BTC 4H EMA200 khi giá kéo xa EMA200 M15 > ngưỡng ATR14
    s9_max_ema_dist_atr: float = 4.0    # S9: Ngưỡng khoảng cách tối đa tới EMA200 M15 (x ATR14) khi ngược BTC 4H
    use_h2_short_4h_slope: bool = True  # H2: Chặn lệnh SHORT khi EMA200 khung 4H đang dốc lên (24h)
    use_lm_filter: bool = False  # Bật/tắt bộ lọc AI ML v4 Final (Dream 7 · 85f · Pure 0x/1x Fixed 1.0R)
    lm_boost_mult: float = 1.0   # 1.0 = Không phân bổ vốn (chỉ lọc thuần 0x chặn SL hoặc 1x đánh đủ 1R)

    # --- 4. Quản trị vốn (Fixed 1R), Khóa Kép 2H & Time-Decay 4h ---
    risk_pct: float = 0.5            # 0.5% Equity / lệnh
    margin_mode: str = "cross"       # Cross Margin (chung ký quỹ tài khoản, tránh thanh lý sớm trước SL)
    max_leverage: float = 10.0       # Trần đòn bẩy 10x
    sl_buffer_atr: float = 0.25      # Đệm SL gốc ngoài ST M15 (x ATR21)
    use_max_sl_pct: bool = True
    max_sl_long_pct: float = 2.20    # T1: SL tối đa Long thuận 4H (%) — nâng từ 1.8% lên 2.2%
    max_sl_short_pct: float = 2.20   # SL tối đa Short thuận 4H (%)
    use_e5_counter_4h_sl: bool = True
    max_sl_counter_4h_pct: float = 1.50  # E5: SL tối đa ngược 4H (%)
    use_min_sl_pct: bool = False
    min_sl_pct: float = 0.30

    use_trailing_st: bool = True
    be_trigger_rr: float = 1.4       # Chạm +1.4R khóa sàn & bật Trailing
    profit_floor_rr: float = 0.2     # Khóa sàn +0.2R
    trail_tf: str = "2h"
    trail_st_atr_len: int = 10
    trail_st_factor: float = 3.9
    trail_buf_atr: float = 0.10
    fixed_rr: float = 2.0

    use_donchian_dual: bool = True   # Khóa Kép 2H: ST 2H 3.9 + Donchian 2H 30
    donchian_len: int = 30
    use_time_decay_be: bool = True   # Time-Decay 4h
    td_bars: int = 16                # 16 nến M15 = 4 giờ
    td_peak_rr: float = 1.0          # Đã từng chạm >= +1.0R
    td_min_close_rr: float = 0.2     # Giá đóng cửa hiện tại >= +0.2R
    td_floor_rr: float = 0.1         # Khóa sàn +0.1R
    taker_fee_rate: float = 0.0006   # Phí Taker Bitget Futures mỗi chiều (0.06% -> 0.12% khứ hồi)


STRATEGY_SETTINGS_FILE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "strategy_settings.json"
)


def strategy_config_to_dict(cfg: StrategyConfig) -> dict:
    from dataclasses import asdict
    return asdict(cfg)


def strategy_config_from_dict(data: dict, base: StrategyConfig | None = None) -> StrategyConfig:
    from dataclasses import fields
    ref = base if base is not None else StrategyConfig()
    kwargs = strategy_config_to_dict(ref)
    for f in fields(StrategyConfig):
        if f.name not in data or data[f.name] is None:
            continue
        raw = data[f.name]
        cur = kwargs[f.name]
        try:
            if isinstance(cur, bool):
                if isinstance(raw, str):
                    kwargs[f.name] = raw.strip().lower() in ("1", "true", "yes", "on")
                else:
                    kwargs[f.name] = bool(raw)
            elif isinstance(cur, int):
                kwargs[f.name] = int(round(float(raw)))
            elif isinstance(cur, float):
                kwargs[f.name] = float(raw)
            else:
                kwargs[f.name] = str(raw)
        except Exception:
            pass
    return StrategyConfig(**kwargs)


def load_strategy_config(path: str = STRATEGY_SETTINGS_FILE) -> StrategyConfig:
    import json
    base = StrategyConfig()
    if not os.path.exists(path):
        return base
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return strategy_config_from_dict(data, base)
    except Exception:
        pass
    return base


def save_strategy_config(cfg: StrategyConfig, path: str = STRATEGY_SETTINGS_FILE) -> None:
    import json, time, threading
    payload = json.dumps(strategy_config_to_dict(cfg), ensure_ascii=False, indent=2)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


@dataclass
class BotRuntimeConfig:
    api_key: str = field(default_factory=lambda: os.getenv("BITGET_API_KEY", "").strip())
    api_secret: str = field(default_factory=lambda: os.getenv("BITGET_API_SECRET", "").strip())
    api_passphrase: str = field(default_factory=lambda: os.getenv("BITGET_API_PASSPHRASE", "").strip())
    demo_mode: bool = field(default_factory=lambda: _env_bool("DEMO_MODE", True))
    dry_run: bool = field(default_factory=lambda: _env_bool("DRY_RUN", False))
    virtual_equity_usdt: float = field(default_factory=lambda: float(os.getenv("VIRTUAL_EQUITY_USDT", "10000")))
    symbols: list[str] = field(default_factory=lambda: [
        s.strip() for s in os.getenv(
            "SYMBOLS",
            "BTC/USDT:USDT,ETH/USDT:USDT,SOL/USDT:USDT,BNB/USDT:USDT,"
            "XRP/USDT:USDT,ADA/USDT:USDT,DOGE/USDT:USDT,LINK/USDT:USDT"
        ).split(",") if s.strip()
    ])
    telegram_token: str = field(default_factory=lambda: os.getenv("TELEGRAM_BOT_TOKEN", "").strip())
    telegram_chat_id: str = field(default_factory=lambda: os.getenv("TELEGRAM_CHAT_ID", "").strip())
    state_file: str = "bot_state.json"
    log_file: str = "bot.log"
    bar_close_delay_sec: int = 3  # Đợi 3 giây sau khi nến M15 đóng để sàn chốt dữ liệu

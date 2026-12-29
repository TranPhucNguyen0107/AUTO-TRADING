"""
Bitget USDT-M Futures Demo/Live Trading Bot
Chạy đúng 100% logic & thông số Pine Script v6:
ST+BOS M15 Pro [v6 — K6-E5 | Khóa Kép 2H + Time-Decay 4h]

Cài đặt:
  1. Copy file .env.example thành .env và điền Bitget Demo API Key / Secret / Passphrase.
  2. Chạy: python bot_bitget_demo.py
"""
from __future__ import annotations

import json
import logging
from logging.handlers import RotatingFileHandler
import os
import re
import threading
import time
import webbrowser
from datetime import datetime, timezone
from typing import Any, Optional

import ccxt
import pandas as pd
import requests

_TG_SESSION = requests.Session()

from config import BotRuntimeConfig, StrategyConfig, load_strategy_config
from dashboard_server import DashboardContext, start_dashboard_server
from strategy_k6e5 import (
    compute_htf_trail_context,
    evaluate_entry_signal,
    update_position_sl,
)

TF_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}


def setup_logger(log_file: str) -> logging.Logger:
    logger = logging.getLogger("K6E5_BitgetBot")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S")

    ch = logging.StreamHandler()
    ch.setFormatter(fmt)
    logger.addHandler(ch)

    fh = RotatingFileHandler(log_file, maxBytes=5 * 1024 * 1024, backupCount=3, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def send_telegram(runtime: BotRuntimeConfig, text: str, logger: logging.Logger) -> None:
    if not runtime.telegram_token or not runtime.telegram_chat_id:
        return
    url = f"https://api.telegram.org/bot{runtime.telegram_token}/sendMessage"
    payload = {"chat_id": runtime.telegram_chat_id, "text": text}

    def _dispatch() -> None:
        try:
            _TG_SESSION.post(url, json=payload, timeout=8)
        except Exception as exc:
            logger.warning(f"Không gửi được Telegram: {exc}")

    threading.Thread(target=_dispatch, name="TelegramNotify", daemon=True).start()


def load_state(path: str) -> dict[str, Any]:
    base: dict[str, Any] = {
        "positions": {},
        "last_bar_ts": {},
        "watchlist": {},
        "history": [],
        "paused": False,
    }
    if os.path.exists(path):
        try:
            with open(path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                base.update(loaded)
        except Exception:
            pass
    return base


def save_state(path: str, state: dict[str, Any]) -> None:
    payload = json.dumps(state, indent=2, ensure_ascii=False)
    tmp = f"{path}.{os.getpid()}.{threading.get_ident()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(payload)
    for attempt in range(8):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            time.sleep(0.05 * (attempt + 1))
    # Fallback ghi trực tiếp nếu Windows đang khóa handle đọc ngắn hạn
    try:
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass


def build_exchange(runtime: BotRuntimeConfig) -> ccxt.bitget:
    params: dict[str, Any] = {
        "enableRateLimit": True,
        "options": {
            "defaultType": "swap",
        },
    }
    if runtime.api_key and runtime.api_secret and runtime.api_passphrase:
        params["apiKey"] = runtime.api_key
        params["secret"] = runtime.api_secret
        params["password"] = runtime.api_passphrase

    ex = ccxt.bitget(params)
    # Fix bug CCXT 4.5.5 thiếu khung '2h' trong maxRecentDaysPerTimeframe (gây lỗi NoneType - int)
    ex.options.setdefault("fetchOHLCV", {}).setdefault("maxRecentDaysPerTimeframe", {})["2h"] = 120
    if runtime.demo_mode:
        # Gửi header PAPTRADING=1 theo chuẩn Bitget Futures Demo API v2
        ex.set_sandbox_mode(True)
    return ex


def build_market_exchange() -> ccxt.bitget:
    """Kết nối public Bitget Futures LIVE (KHÔNG sandbox) để lấy nến USDT-FUTURES thật khớp TradingView."""
    ex_mkt = ccxt.bitget({
        "enableRateLimit": True,
        "timeout": 15000,
        "options": {
            "defaultType": "swap",
        },
    })
    ex_mkt.options.setdefault("fetchOHLCV", {}).setdefault("maxRecentDaysPerTimeframe", {})["2h"] = 120
    # Tăng kích thước connection pool cho 8 luồng tải nến song song, tránh nghẽn socket
    try:
        adapter = requests.adapters.HTTPAdapter(pool_connections=16, pool_maxsize=16)
        ex_mkt.session.mount("https://", adapter)
        ex_mkt.session.mount("http://", adapter)
    except Exception:
        pass
    return ex_mkt


def fetch_closed_df(ex: ccxt.bitget, symbol: str, tf: str, limit: int, retries: int = 3) -> pd.DataFrame:
    last_exc: Exception | None = None
    raw = None
    for attempt in range(retries):
        try:
            raw = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
            break
        except (ccxt.NetworkError, ccxt.ExchangeNotAvailable, ccxt.RateLimitExceeded, requests.RequestException) as exc:
            last_exc = exc
            if attempt < retries - 1:
                time.sleep(0.6 * (attempt + 1))
            else:
                raise
    if raw is None:
        if last_exc is not None:
            raise last_exc
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    now_ms = int(time.time() * 1000)
    tf_ms = TF_MS[tf]
    # Chỉ giữ các cây nến ĐÃ ĐÓNG hoàn toàn (timestamp + tf_ms <= now_ms)
    df = df[df["timestamp"] + tf_ms <= now_ms].copy()
    df.sort_values("timestamp", inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df


def get_equity_usdt(ex: ccxt.bitget, runtime: BotRuntimeConfig, logger: logging.Logger) -> float:
    if runtime.virtual_equity_usdt > 0:
        return runtime.virtual_equity_usdt
    try:
        bal = ex.fetch_balance({"type": "swap"})
        eq = float(bal.get("USDT", {}).get("total") or bal.get("total", {}).get("USDT") or 0.0)
        if eq > 0:
            return eq
    except Exception as exc:
        logger.warning(f"Không đọc được Equity từ Bitget, dùng fallback 10000 USDT: {exc}")
    return 10000.0


def get_live_position(ex: ccxt.bitget, symbol: str) -> Optional[dict[str, Any]]:
    positions = ex.fetch_positions([symbol])
    for p in positions:
        contracts = float(p.get("contracts") or 0.0)
        if contracts > 0:
            return {
                "side": str(p.get("side", "")).lower(),  # "long" or "short"
                "contracts": contracts,
                "entry_price": float(p.get("entryPrice") or 0.0),
                "unrealized_pnl": float(p.get("unrealizedPnl") or 0.0),
            }
    return None


def cancel_sl_orders(ex: ccxt.bitget, symbol: str, logger: logging.Logger) -> None:
    try:
        open_triggers = ex.fetch_open_orders(symbol, params={"trigger": True})
        for o in open_triggers:
            try:
                ex.cancel_order(o["id"], symbol, params={"trigger": True})
            except Exception as exc:
                logger.warning(f"[{symbol}] Lỗi hủy trigger order {o['id']}: {exc}")
    except Exception as exc:
        logger.warning(f"[{symbol}] Không tải được trigger orders để hủy: {exc}")


def place_sl_trigger_order(
    ex: ccxt.bitget,
    symbol: str,
    pos_side: str,
    qty: float,
    sl_price: float,
    logger: logging.Logger,
) -> Optional[str]:
    close_side = "sell" if pos_side == "long" else "buy"
    sl_px_str = ex.price_to_precision(symbol, sl_price)
    qty_str = ex.amount_to_precision(symbol, qty)
    try:
        order = ex.create_order(
            symbol=symbol,
            type="market",
            side=close_side,
            amount=float(qty_str),
            params={
                "triggerPrice": float(sl_px_str),
                "reduceOnly": True,
                "triggerType": "mark_price",
            },
        )
        return str(order.get("id", ""))
    except Exception as exc:
        logger.error(f"[{symbol}] LỖI ĐẶT LỆNH SL TRIGGER @ {sl_px_str}: {exc}")
        return None


def setup_symbol_margin_mode(
    ex: ccxt.bitget, symbol: str, max_lev: float, margin_mode: str, runtime: BotRuntimeConfig, logger: logging.Logger
) -> float:
    if runtime.dry_run:
        return float(max_lev)
    try:
        ex.set_position_mode(False, symbol)  # One-Way Mode (khớp pyramiding=0)
    except Exception:
        pass
    try:
        ex.set_margin_mode(margin_mode, symbol)
    except Exception as mm_exc:
        logger.warning(f"[{symbol}] Không chuyển được sang {margin_mode.upper()} (có thể đang có vị thế mở hoặc đã cài sẵn): {mm_exc}")
    try:
        ex.set_leverage(int(max_lev), symbol, params={"marginMode": margin_mode})
        return float(max_lev)
    except Exception as exc:
        err_str = str(exc)
        m = re.search(r"maximum available leverage is\s+(\d+)x", err_str, re.IGNORECASE)
        if m:
            allowed = max(1, int(m.group(1)))
            try:
                ex.set_leverage(allowed, symbol, params={"marginMode": margin_mode})
                logger.info(f"[{symbol}] Bitget giới hạn thanh khoản -> tự hạ đòn bẩy xuống {allowed}x.")
                return float(allowed)
            except Exception as exc2:
                logger.warning(f"[{symbol}] Không hạ được đòn bẩy xuống {allowed}x: {exc2}")
                return float(allowed)
        logger.warning(f"[{symbol}] Không cài được đòn bẩy {int(max_lev)}x (có thể đã cài sẵn): {exc}")
        return float(max_lev)


def calc_order_qty(
    entry_est: float,
    sl_price: float,
    equity: float,
    cfg: StrategyConfig,
    market: dict[str, Any],
    max_lev_override: Optional[float] = None,
) -> float:
    sl_dist = abs(entry_est - sl_price)
    if sl_dist <= 0 or entry_est <= 0 or equity <= 0:
        return 0.0
    risk_money = equity * (cfg.risk_pct / 100.0)
    raw_qty = risk_money / sl_dist
    eff_lev = max_lev_override if (max_lev_override and max_lev_override > 0) else cfg.max_leverage
    max_qty = (equity * eff_lev) / entry_est
    qty = min(raw_qty, max_qty)

    min_amt = float(market.get("limits", {}).get("amount", {}).get("min") or 0.0)
    min_cost = float(market.get("limits", {}).get("cost", {}).get("min") or 5.0)
    if qty < min_amt or (qty * entry_est) < min_cost:
        return 0.0
    return qty


def seconds_until_next_m15(delay_sec: int) -> float:
    now = time.time()
    period = 15 * 60
    next_close = ((int(now) // period) + 1) * period
    return max(1.0, (next_close + delay_sec) - now)


def _prefetch_symbol_candles(
    mkt_ex: ccxt.bitget,
    symbol: str,
    candle_cache: Any,
    last_processed_ts: int | None,
) -> tuple[str, tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame] | None]:
    """I/O-bound parallel fetcher (8 workers): fetches M15 + cached 1H/2H/4H closed candles."""
    df_15m = candle_cache.get_or_fetch(
        symbol, "15m", lambda: fetch_closed_df(mkt_ex, symbol, "15m", limit=1000)
    )
    if df_15m is None or df_15m.empty:
        return symbol, None
    latest_bar_ts = int(df_15m["timestamp"].iloc[-1])
    if last_processed_ts == latest_bar_ts:
        return symbol, None

    df_1h = candle_cache.get_or_fetch(symbol, "1h", lambda: fetch_closed_df(mkt_ex, symbol, "1h", limit=1000))
    df_2h = candle_cache.get_or_fetch(symbol, "2h", lambda: fetch_closed_df(mkt_ex, symbol, "2h", limit=300))
    df_4h = candle_cache.get_or_fetch(symbol, "4h", lambda: fetch_closed_df(mkt_ex, symbol, "4h", limit=1000))
    return symbol, (df_15m, df_1h, df_2h, df_4h)


def process_symbol(
    ex: ccxt.bitget,
    symbol: str,
    cfg: StrategyConfig,
    runtime: BotRuntimeConfig,
    state: dict[str, Any],
    logger: logging.Logger,
    max_lev_override: Optional[float] = None,
    ex_market: Optional[ccxt.bitget] = None,
    prefetched: Optional[tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]] = None,
    candle_cache: Any = None,
) -> None:
    mkt_ex = ex_market if ex_market is not None else ex
    market = ex.market(symbol)
    mintick = float(market.get("precision", {}).get("price") or 1e-6)

    if prefetched is not None:
        df_15m, df_1h, df_2h, df_4h = prefetched
        if df_15m is None or df_15m.empty:
            return
        latest_bar_ts = int(df_15m["timestamp"].iloc[-1])
        if state["last_bar_ts"].get(symbol) == latest_bar_ts:
            return
    else:
        df_15m = fetch_closed_df(mkt_ex, symbol, "15m", limit=1000)
        if df_15m.empty:
            return
        latest_bar_ts = int(df_15m["timestamp"].iloc[-1])

        # Bỏ qua nếu cây nến M15 này đã được xử lý rồi
        if state["last_bar_ts"].get(symbol) == latest_bar_ts:
            return

        df_1h = fetch_closed_df(mkt_ex, symbol, "1h", limit=1000)
        df_2h = fetch_closed_df(mkt_ex, symbol, "2h", limit=300)
        df_4h = fetch_closed_df(mkt_ex, symbol, "4h", limit=1000)

    # Khớp 100% Pine request.security(..., expr[1], lookahead_on):
    # chỉ lấy nến HTF đã đóng trước hoặc đúng thời điểm MỞ của cây nến M15 (latest_bar_ts)
    m15_close_ms = latest_bar_ts + TF_MS["15m"]
    df_1h = df_1h[df_1h["timestamp"] + TF_MS["1h"] <= latest_bar_ts]
    df_2h = df_2h[df_2h["timestamp"] + TF_MS["2h"] <= latest_bar_ts]
    df_4h = df_4h[df_4h["timestamp"] + TF_MS["4h"] <= latest_bar_ts]

    bar_hi = float(df_15m["high"].iloc[-1])
    bar_lo = float(df_15m["low"].iloc[-1])
    bar_cl = float(df_15m["close"].iloc[-1])

    from strategy_k6e5 import compute_radar_snapshot
    radar = compute_radar_snapshot(df_15m, df_1h, df_4h, cfg)
    state.setdefault("watchlist", {})[symbol] = {
        "last_close": bar_cl,
        "last_bar_time": datetime.fromtimestamp(m15_close_ms / 1000).strftime("%Y-%m-%d %H:%M"),
        **radar,
    }

    # 1. Kiểm tra vị thế đang mở (đồng bộ với Bitget)
    pos_state = state["positions"].get(symbol)
    is_virtual = bool(pos_state.get("virtual", False)) if pos_state is not None else False
    live_pos = None if (runtime.dry_run or is_virtual) else get_live_position(ex, symbol)

    if not runtime.dry_run and not is_virtual and pos_state is not None and live_pos is None:
        ru = float(pos_state.get("risk_unit") or 0.0)
        ep = float(pos_state.get("entry_price") or 0.0)
        sl_px = float(pos_state.get("active_sl") or 0.0)
        qty_pos = float(pos_state.get("qty") or 0.0)
        fee_rate = float(getattr(cfg, "taker_fee_rate", 0.0006))
        gross_r = ((sl_px - ep) / ru) if (ru > 0 and pos_state["side"] == "long") else (((ep - sl_px) / ru) if ru > 0 else 0.0)
        fee_r = ((ep + sl_px) * fee_rate / ru) if (ru > 0 and ep > 0 and sl_px > 0) else 0.0
        net_r = gross_r - fee_r
        gross_pnl = ((sl_px - ep) * qty_pos) if pos_state["side"] == "long" else ((ep - sl_px) * qty_pos)
        fee_usdt = (ep + sl_px) * qty_pos * fee_rate
        net_pnl = gross_pnl - fee_usdt
        reason = "Khóa Kép 2H" if pos_state.get("trail_on") else ("Time-Decay 4h" if pos_state.get("td_triggered") else "Chạm SL Gốc")
        state.setdefault("history", []).append({
            "symbol": symbol,
            "side": pos_state["side"],
            "qty": qty_pos,
            "entry_price": ep,
            "exit_price": sl_px,
            "gross_r": round(gross_r, 2),
            "fee_r": round(fee_r, 2),
            "r_multiple": round(net_r, 2),
            "fee_usdt": round(fee_usdt, 2),
            "net_pnl_usdt": round(net_pnl, 2),
            "fee_included": True,
            "reason": reason,
            "closed_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        })
        msg = f"[{symbol}] Vị thế {pos_state['side'].upper()} đã ĐÓNG trên Bitget ({reason} @ {sl_px:.6g}, ~{net_r:+.2f}R sau phí -{fee_r:.2f}R)."
        logger.info(msg)
        send_telegram(runtime, msg, logger)
        try:
            from lm_v4_live import append_closed_trade_to_memory
            ex_type = "trail" if (pos_state.get("trail_on") and gross_r >= 0.5) else ("be" if (pos_state.get("trail_on") or pos_state.get("td_triggered")) else "sl")
            append_closed_trade_to_memory(
                symbol, pos_state["side"],
                int(pos_state.get("entry_ts_ms") or latest_bar_ts), int(m15_close_ms),
                float(net_r), float(pos_state.get("max_r") or 0.0), ex_type, pos_state.get("lm_snapshot"),
            )
        except Exception:
            pass
        cancel_sl_orders(ex, symbol, logger)
        state["positions"].pop(symbol, None)
        pos_state = None

    # 2. Nếu đang giữ vị thế -> cập nhật BE 1.4R / Time-Decay 4h / Khóa Kép 2H
    if pos_state is not None:
        if runtime.dry_run or is_virtual:
            # Kiểm tra chạm SL trong chế độ Dry-Run hoặc lệnh ảo (không đặt sàn)
            hit = (bar_lo <= pos_state["active_sl"]) if pos_state["side"] == "long" else (bar_hi >= pos_state["active_sl"])
            if hit:
                ep = float(pos_state["entry_price"])
                sl_px = float(pos_state["active_sl"])
                ru = float(pos_state["risk_unit"])
                qty_pos = float(pos_state.get("qty") or 0.0)
                fee_rate = float(getattr(cfg, "taker_fee_rate", 0.0006))
                gross_r = ((sl_px - ep) / ru) if pos_state["side"] == "long" else ((ep - sl_px) / ru)
                fee_r = ((ep + sl_px) * fee_rate / ru) if (ru > 0 and ep > 0 and sl_px > 0) else 0.0
                net_r = gross_r - fee_r
                gross_pnl = ((sl_px - ep) * qty_pos) if pos_state["side"] == "long" else ((ep - sl_px) * qty_pos)
                fee_usdt = (ep + sl_px) * qty_pos * fee_rate
                net_pnl = gross_pnl - fee_usdt
                tag = "ẢO" if is_virtual else "DRY-RUN"
                reason = "Khóa Kép 2H" if pos_state.get("trail_on") else ("Time-Decay 4h" if pos_state.get("td_triggered") else "Chạm SL Gốc")
                state.setdefault("history", []).append({
                    "symbol": symbol,
                    "side": pos_state["side"],
                    "qty": qty_pos,
                    "entry_price": ep,
                    "exit_price": sl_px,
                    "gross_r": round(gross_r, 2),
                    "fee_r": round(fee_r, 2),
                    "r_multiple": round(net_r, 2),
                    "fee_usdt": round(fee_usdt, 2),
                    "net_pnl_usdt": round(net_pnl, 2),
                    "fee_included": True,
                    "reason": f"{reason} (Ảo)" if is_virtual else reason,
                    "closed_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                })
                msg = f"[{tag}][{symbol}] Đóng {pos_state['side'].upper()} @ {sl_px:.6g} ({net_r:+.2f}R sau phí -{fee_r:.2f}R)"
                logger.info(msg)
                send_telegram(runtime, msg, logger)
                try:
                    from lm_v4_live import append_closed_trade_to_memory
                    ex_type = "trail" if (pos_state.get("trail_on") and gross_r >= 0.5) else ("be" if (pos_state.get("trail_on") or pos_state.get("td_triggered")) else "sl")
                    append_closed_trade_to_memory(
                        symbol, pos_state["side"],
                        int(pos_state.get("entry_ts_ms") or latest_bar_ts), int(m15_close_ms),
                        float(net_r), float(pos_state.get("max_r") or 0.0), ex_type, pos_state.get("lm_snapshot"),
                    )
                except Exception:
                    pass
                state["positions"].pop(symbol, None)
                state["last_bar_ts"][symbol] = latest_bar_ts
                return

        # Đồng bộ giá khớp thật (entryPrice) từ sàn Bitget để tránh trượt giá Market làm sai lệch mốc BE/TD
        synced_floor_changed = False
        if not runtime.dry_run and not is_virtual and live_pos is not None:
            live_ep = float(live_pos.get("entry_price") or 0.0)
            old_ep = float(pos_state.get("entry_price") or 0.0)
            init_sl_val = float(pos_state.get("init_sl") or 0.0)
            if live_ep > 0 and old_ep > 0 and abs(live_ep - old_ep) / live_ep > 1e-5:
                pos_state["entry_price"] = live_ep
                new_ru = abs(live_ep - init_sl_val)
                if new_ru > 0:
                    pos_state["risk_unit"] = new_ru
                logger.info(
                    f"[{symbol}] Đồng bộ giá khớp thật từ Bitget: {old_ep:.6g} -> {live_ep:.6g} "
                    f"(1R mới: {pos_state['risk_unit']:.6g})"
                )

            # Nếu lệnh đã bật BE/Trailing mà SL hiện tại chưa đạt đủ sàn +0.2R/+0.1R (hoặc +0.18R khi bật ML) -> kéo chặt lại
            if pos_state.get("trail_on") and float(pos_state.get("risk_unit") or 0.0) > 0:
                ru_now = float(pos_state["risk_unit"])
                ep_now = float(pos_state["entry_price"])
                eff_td_fl = max(cfg.td_floor_rr, 0.18) if getattr(cfg, "use_lm_filter", False) else cfg.td_floor_rr
                floor_rr = eff_td_fl if pos_state.get("td_triggered") else cfg.profit_floor_rr
                if pos_state["side"] == "long":
                    floor_px = min(ep_now + ru_now * floor_rr, bar_cl)
                    if floor_px > float(pos_state["active_sl"]) + 1e-12:
                        pos_state["active_sl"] = floor_px
                        synced_floor_changed = True
                else:
                    floor_px = max(ep_now - ru_now * floor_rr, bar_cl)
                    if floor_px < float(pos_state["active_sl"]) - 1e-12:
                        pos_state["active_sl"] = floor_px
                        synced_floor_changed = True

        trail_ctx = compute_htf_trail_context(df_2h, cfg)
        wide_trail_ctx = None
        ml_trail_decider = None
        if getattr(cfg, "use_lm_filter", False):
            try:
                from dataclasses import replace as _dc_replace
                from lm_v4_live import evaluate_live_trailing_mode
                wide_cfg = _dc_replace(cfg, trail_st_factor=4.8, use_donchian_dual=False)
                wide_trail_ctx = compute_htf_trail_context(df_2h, wide_cfg)
                btc_2h_df = None
                if candle_cache is not None:
                    btc_2h_df = candle_cache.get_cached("BTC/USDT:USDT", "2h")
                ml_trail_decider = lambda: evaluate_live_trailing_mode(symbol, pos_state, df_15m, df_2h, btc_df_2h=btc_2h_df)
            except Exception as _mt_err:
                logger.warning(f"[{symbol}] Lỗi ML Trailing (fallback Base): {_mt_err}")

        new_sl, sl_changed, note = update_position_sl(
            pos_state, bar_hi, bar_lo, bar_cl, trail_ctx, cfg,
            wide_trail_ctx=wide_trail_ctx, ml_trail_decider=ml_trail_decider,
        )
        if synced_floor_changed and not sl_changed:
            sl_changed = True
            new_sl = float(pos_state["active_sl"])
            note = "Hiệu chỉnh sàn BE/TD theo giá khớp thật trên sàn"
        if sl_changed:
            prefix = "[ẢO]" if is_virtual else ""
            msg = f"{prefix}[{symbol}] {note} -> SL mới: {new_sl:.6g} (Peak {pos_state['max_r']:.2f}R, {pos_state['bars_held']} nến)"
            logger.info(msg)
            send_telegram(runtime, msg, logger)
            if not runtime.dry_run and not is_virtual and live_pos is not None:
                cancel_sl_orders(ex, symbol, logger)
                oid = place_sl_trigger_order(ex, symbol, pos_state["side"], live_pos["contracts"], new_sl, logger)
                pos_state["sl_order_id"] = oid
        state["last_bar_ts"][symbol] = latest_bar_ts
        return

    # 3. Đang đứng ngoài -> quét tín hiệu vào lệnh K6-E5
    if state.get("paused", False):
        state["last_bar_ts"][symbol] = latest_bar_ts
        return

    if not runtime.dry_run and live_pos is not None:
        logger.warning(f"[{symbol}] Đang có vị thế mở thủ công trên Bitget, bỏ qua quét vào lệnh mới.")
        state["last_bar_ts"][symbol] = latest_bar_ts
        return

    btc_df_4h = df_4h if symbol == "BTC/USDT:USDT" else (
        candle_cache.get_cached("BTC/USDT:USDT", "4h") if candle_cache is not None else None
    )
    sig = evaluate_entry_signal(df_15m, df_1h, df_4h, cfg, mintick=mintick, btc_df_4h_closed=btc_df_4h)
    if sig is not None:
        lm_mult = 1.0
        lm_note = ""
        lm_snapshot = None
        if getattr(cfg, "use_lm_filter", False):
            try:
                from lm_v4_live import evaluate_live_signal
                lm_res = evaluate_live_signal(symbol, sig.side, sig, df_15m, df_1h, df_4h, cfg, state=state, candle_cache=candle_cache)
                lm_mult = float(lm_res.get("size_mult", 1.0))
                lm_note = f" | {lm_res.get('reason', '')}"
                lm_snapshot = lm_res.get("feature_snapshot")
                r_log = lm_res.get("reasoning_log")
                if r_log:
                    state.setdefault("lm_reasoning_logs", []).append(r_log)
                    state["lm_reasoning_logs"] = state["lm_reasoning_logs"][-60:]
                if lm_mult <= 0.0:
                    block_msg = f"[LM v4 CHẶN][{symbol}] Bỏ qua tín hiệu {sig.side.upper()}: {lm_res.get('reason', '')}"
                    logger.info(block_msg)
                    send_telegram(runtime, block_msg, logger)
                    state.setdefault("lm_blocked", []).append({
                        "symbol": symbol,
                        "side": sig.side,
                        "time": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        "reason": lm_res.get("reason", ""),
                        "p_sl": lm_res.get("p_sl", 0.0),
                        "utility": lm_res.get("utility", 0.0),
                    })
                    state["lm_blocked"] = state["lm_blocked"][-50:]
                    state["last_bar_ts"][symbol] = latest_bar_ts
                    return
            except Exception as lm_err:
                logger.warning(f"[{symbol}] Lỗi chấm điểm LM v4 (fallback 1.0x): {lm_err}")
                lm_mult = 1.0

        equity = get_equity_usdt(ex, runtime, logger)
        qty = calc_order_qty(sig.signal_close, sig.init_sl, equity, cfg, market, max_lev_override=max_lev_override) * lm_mult
        if qty <= 0:
            logger.warning(
                f"[{symbol}] Có tín hiệu {sig.side.upper()} nhưng khối lượng quá nhỏ (< minNotional 5 USDT) với vốn {equity:.2f} USDT."
            )
            state["last_bar_ts"][symbol] = latest_bar_ts
            return

        qty_rounded = float(ex.amount_to_precision(symbol, qty))
        sl_rounded = float(ex.price_to_precision(symbol, sig.init_sl))

        if runtime.dry_run:
            entry_px = sig.signal_close
            oid = "DRY_RUN"
            sl_oid = "DRY_RUN_SL"
        else:
            order_side = "buy" if sig.side == "long" else "sell"
            order = ex.create_order(
                symbol=symbol,
                type="market",
                side=order_side,
                amount=qty_rounded,
                params={"marginMode": cfg.margin_mode},
            )
            entry_px = float(order.get("average") or order.get("price") or 0.0)
            if entry_px <= 0:
                time.sleep(0.4)
                filled_pos = get_live_position(ex, symbol)
                if filled_pos and float(filled_pos.get("entry_price") or 0.0) > 0:
                    entry_px = float(filled_pos["entry_price"])
                else:
                    entry_px = sig.signal_close
            oid = str(order.get("id", ""))
            # Nếu chạy Bitget Demo mà giá sổ lệnh Demo lệch >0.3% so với nến Mainnet,
            # tự căn chỉnh SL gốc theo đúng % SL của tín hiệu quanh entry_px thật để giữ chuẩn 1R (~$50).
            if runtime.demo_mode and sig.signal_close > 0 and entry_px > 0:
                basis_diff = abs(entry_px - sig.signal_close) / sig.signal_close
                if basis_diff > 0.003:
                    sig_sl_pct = abs(sig.signal_close - sig.init_sl) / sig.signal_close
                    adj_sl = entry_px * (1.0 - sig_sl_pct) if sig.side == "long" else entry_px * (1.0 + sig_sl_pct)
                    sl_rounded = float(ex.price_to_precision(symbol, adj_sl))
                    logger.warning(
                        f"[{symbol}] Giá Demo ({entry_px:.6g}) lệch Mainnet ({sig.signal_close:.6g}) {basis_diff*100:.2f}% "
                        f"-> Căn chỉnh SL gốc theo đúng {sig_sl_pct*100:.2f}% để giữ chuẩn 1R: {sl_rounded:.6g}"
                    )
            cancel_sl_orders(ex, symbol, logger)
            sl_oid = place_sl_trigger_order(ex, symbol, sig.side, qty_rounded, sl_rounded, logger)

        real_risk_unit = abs(entry_px - sl_rounded)
        if real_risk_unit <= 0:
            real_risk_unit = sig.risk_unit

        state["positions"][symbol] = {
            "side": sig.side,
            "entry_price": entry_px,
            "init_sl": sl_rounded,
            "active_sl": sl_rounded,
            "risk_unit": real_risk_unit,
            "qty": qty_rounded,
            "lm_mult": lm_mult,
            "lm_snapshot": lm_snapshot,
            "entry_ts_ms": int(m15_close_ms),
            "trail_on": False,
            "td_triggered": False,
            "max_r": 0.0,
            "bars_held": 0,
            "entry_order_id": oid,
            "sl_order_id": sl_oid,
            "opened_at_utc": datetime.now(timezone.utc).isoformat(),
        }

        mode_tag = "DRY-RUN" if runtime.dry_run else ("DEMO" if runtime.demo_mode else "LIVE")
        msg = (
            f"[{mode_tag}][{symbol}] VÀO LỆNH {sig.summary}{lm_note}\n"
            f"Entry ~ {entry_px:.6g} | SL gốc: {sl_rounded:.6g} | Qty: {qty_rounded} (x{lm_mult:.2f}) | Vốn tính R: {equity:.2f} USDT"
        )
        logger.info(msg)
        send_telegram(runtime, msg, logger)

    state["last_bar_ts"][symbol] = latest_bar_ts


def main() -> None:
    cfg = load_strategy_config()
    runtime = BotRuntimeConfig()
    logger = setup_logger(runtime.log_file)

    mode_str = "DRY-RUN (Chỉ log)" if runtime.dry_run else ("BITGET FUTURES DEMO (Sandbox)" if runtime.demo_mode else "BITGET FUTURES LIVE (TIỀN THẬT)")
    logger.info("=" * 72)
    logger.info(f"KHỞI ĐỘNG BOT K6-E5 | Chế độ: {mode_str} | Ký quỹ: {cfg.margin_mode.upper()}")
    logger.info(f"Cấu hình: ATR {cfg.st_atr_len} | Nén <= {cfg.max_m15_vol_ratio} | SL {cfg.max_sl_long_pct}/{cfg.max_sl_short_pct}% (E5 {cfg.max_sl_counter_4h_pct}%)")
    logger.info(f"Trailing: Khóa Kép 2H (ST {cfg.trail_st_factor} + DC {cfg.donchian_len}) | BE {cfg.be_trigger_rr}R (+{cfg.profit_floor_rr}R) | TD {cfg.td_bars}n (>={cfg.td_peak_rr}R -> +{cfg.td_floor_rr}R)")
    logger.info("=" * 72)

    if not runtime.dry_run and (not runtime.api_key or not runtime.api_secret or not runtime.api_passphrase):
        logger.error("Thiếu BITGET_API_KEY / BITGET_API_SECRET / BITGET_API_PASSPHRASE trong file .env!")
        return

    ex = build_exchange(runtime)
    ex.load_markets()
    if runtime.demo_mode:
        ex_market = build_market_exchange()
        ex_market.load_markets()
        logger.info("Nguồn nến tín hiệu: BITGET FUTURES LIVE (USDT-FUTURES, limit=1000) — tách riêng khỏi sổ lệnh Demo.")
    else:
        ex_market = ex

    if not runtime.dry_run:
        try:
            bal = ex.fetch_balance({"type": "swap"})
            usdt_eq = float(bal.get("USDT", {}).get("total") or bal.get("total", {}).get("USDT") or 0.0)
            logger.info(f"Kết nối API thành công! Số dư Futures USDT: {usdt_eq:,.2f} USDT")
        except Exception as auth_err:
            err_txt = str(auth_err)
            if "40099" in err_txt or "exchange environment is incorrect" in err_txt:
                logger.error(
                    "LỖI 40099 (Sai môi trường API): Key trong file .env đang là API Key của tài khoản THẬT (Live), "
                    "không phải Demo API Key! Hãy vào Bitget Web -> bật chế độ Demo Trading (Giao dịch thử) TRƯỚC -> "
                    "sau đó mới vào Quản lý API để tạo Demo API Key rồi dán lại vào .env."
                )
                return
            logger.warning(f"Cảnh báo khi kiểm tra số dư ban đầu: {auth_err}")

    valid_symbols: list[str] = []
    symbol_max_lev: dict[str, float] = {}
    for s in runtime.symbols:
        if s in ex.markets:
            valid_symbols.append(s)
            symbol_max_lev[s] = setup_symbol_margin_mode(ex, s, cfg.max_leverage, cfg.margin_mode, runtime, logger)
        else:
            logger.warning(f"Cặp {s} không có trên Bitget {'Demo' if runtime.demo_mode else 'Live'} — bỏ qua.")

    if not valid_symbols:
        logger.error("Không có cặp coin hợp lệ nào để chạy!")
        return

    logger.info(f"Đang theo dõi {len(valid_symbols)} cặp: {', '.join(valid_symbols)}")
    state = load_state(runtime.state_file)
    lock = threading.RLock()

    # 1. Khởi chạy Bitget Live WebSocket Price Feed & Smart Closed-Bar Candle Cache
    from concurrent.futures import ThreadPoolExecutor, as_completed
    from live_market_feed import BitgetLivePriceFeed, SmartCandleCache
    from auto_retrain_scheduler import AutoRetrainScheduler
    from lm_v4_live import reload_lm_v4_models

    ws_feed = BitgetLivePriceFeed(valid_symbols, logger=logger)
    ws_feed.start()
    candle_cache = SmartCandleCache()

    # 2. Khởi chạy bộ lập lịch Tự động cập nhật dữ liệu & Retrain Sniper S9b hàng tháng (100% tự động)
    retrain_sched = AutoRetrainScheduler(
        logger=logger,
        notify_fn=lambda m: send_telegram(runtime, m, logger),
        on_reload_fn=reload_lm_v4_models,
        interval_days=30,
    )
    retrain_sched.start()
    logger.info("[SYSTEM] Đã bật: Quét song song 8 luồng + Bitget WebSocket Live + Smart Candle Cache + Auto-Retrain hàng tháng.")

    ui_host = "127.0.0.1"
    ui_port = int(os.getenv("UI_PORT", "8765"))
    ui_ctx = DashboardContext(
        ex=ex,
        cfg=cfg,
        runtime=runtime,
        state=state,
        valid_symbols=valid_symbols,
        lock=lock,
        logger=logger,
        save_state_fn=save_state,
        cancel_sl_fn=cancel_sl_orders,
        place_sl_fn=place_sl_trigger_order,
        next_m15_fn=seconds_until_next_m15,
        ex_market=ex_market,
        ws_feed=ws_feed,
        candle_cache=candle_cache,
        retrain_scheduler=retrain_sched,
    )
    try:
        start_dashboard_server(ui_ctx, host=ui_host, port=ui_port)
        ui_url = f"http://{ui_host}:{ui_port}"
        logger.info(f"Màn hình UI Quản lý lệnh đã mở tại: {ui_url}")
        webbrowser.open(ui_url)
    except Exception as ui_err:
        logger.warning(f"Không khởi động được màn hình UI (cổng {ui_port}): {ui_err}")

    scan_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="M15Scan")
    while True:
        try:
            t_scan = time.time()
            # Bước A: Tải song song 8 luồng (M15 + Smart Candle Cache cho 1H/2H/4H -> chỉ ~2-3 giây!)
            futs = {
                scan_pool.submit(
                    _prefetch_symbol_candles, ex_market, sym, candle_cache, state["last_bar_ts"].get(sym)
                ): sym
                for sym in valid_symbols
            }
            fetched_map: dict[str, Any] = {}
            for fut in as_completed(futs):
                sym_k = futs[fut]
                try:
                    _, dfs = fut.result()
                    if dfs is not None:
                        fetched_map[sym_k] = dfs
                except Exception as f_err:
                    logger.error(f"[{sym_k}] Lỗi tải nến song song: {f_err}")

            # Bước B: Xử lý tín hiệu & đặt lệnh tuần tự an toàn dưới lock
            any_processed = False
            for sym in valid_symbols:
                dfs = fetched_map.get(sym)
                if dfs is None:
                    continue
                any_processed = True
                with lock:
                    pos_before = (
                        len(state.get("positions", {})),
                        len(state.get("history", [])),
                        (state.get("positions", {}).get(sym) or {}).get("active_sl"),
                    )
                    try:
                        process_symbol(
                            ex, sym, ui_ctx.cfg, runtime, state, logger,
                            max_lev_override=symbol_max_lev.get(sym),
                            ex_market=ex_market,
                            prefetched=dfs,
                            candle_cache=candle_cache,
                        )
                    except Exception as sym_err:
                        logger.error(f"[{sym}] Lỗi xử lý: {sym_err}")
                    pos_after = (
                        len(state.get("positions", {})),
                        len(state.get("history", [])),
                        (state.get("positions", {}).get(sym) or {}).get("active_sl"),
                    )
                    # Chỉ ghi đĩa ngay lập tức khi có thay đổi vị thế/SL/lịch sử; watchlist lưu 1 lần cuối vòng lặp
                    if pos_after != pos_before:
                        save_state(runtime.state_file, state)
            if any_processed:
                with lock:
                    save_state(runtime.state_file, state)

            scan_dt = time.time() - t_scan
            wait_s = seconds_until_next_m15(runtime.bar_close_delay_sec)
            c_st = candle_cache.stats()
            logger.info(
                f"Quét song song {len(valid_symbols)} coin xong trong {scan_dt:.2f}s "
                f"(Cache hit={c_st['hits']}/miss={c_st['misses']}, WS={'ON' if ws_feed.is_connected else 'OFF'}). "
                f"Đợi {wait_s:.0f}s tới nến M15 kế tiếp..."
            )
            time.sleep(wait_s)
        except KeyboardInterrupt:
            logger.info("Đã dừng bot theo yêu cầu người dùng (Ctrl+C).")
            ws_feed.stop()
            if retrain_sched is not None:
                retrain_sched.stop()
            scan_pool.shutdown(wait=False)
            break
        except Exception as loop_err:
            logger.error(f"Lỗi vòng lặp chính: {loop_err}")
            time.sleep(15)


if __name__ == "__main__":
    main()

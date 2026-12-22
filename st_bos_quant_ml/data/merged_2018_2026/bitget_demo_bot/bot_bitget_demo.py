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

from config import BotRuntimeConfig, StrategyConfig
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

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    return logger


def send_telegram(runtime: BotRuntimeConfig, text: str, logger: logging.Logger) -> None:
    if not runtime.telegram_token or not runtime.telegram_chat_id:
        return
    try:
        url = f"https://api.telegram.org/bot{runtime.telegram_token}/sendMessage"
        requests.post(url, json={"chat_id": runtime.telegram_chat_id, "text": text}, timeout=8)
    except Exception as exc:
        logger.warning(f"Không gửi được Telegram: {exc}")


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
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp, path)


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


def fetch_closed_df(ex: ccxt.bitget, symbol: str, tf: str, limit: int) -> pd.DataFrame:
    raw = ex.fetch_ohlcv(symbol, timeframe=tf, limit=limit)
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


def process_symbol(
    ex: ccxt.bitget,
    symbol: str,
    cfg: StrategyConfig,
    runtime: BotRuntimeConfig,
    state: dict[str, Any],
    logger: logging.Logger,
    max_lev_override: Optional[float] = None,
) -> None:
    market = ex.market(symbol)
    mintick = float(market.get("precision", {}).get("price") or 1e-6)

    df_15m = fetch_closed_df(ex, symbol, "15m", limit=350)
    if df_15m.empty:
        return
    latest_bar_ts = int(df_15m["timestamp"].iloc[-1])

    # Bỏ qua nếu cây nến M15 này đã được xử lý rồi
    if state["last_bar_ts"].get(symbol) == latest_bar_ts:
        return

    df_1h = fetch_closed_df(ex, symbol, "1h", limit=300)
    df_2h = fetch_closed_df(ex, symbol, "2h", limit=150)
    df_4h = fetch_closed_df(ex, symbol, "4h", limit=300)

    # Khớp 100% Pine request.security(..., expr[1], lookahead_on):
    # chỉ lấy nến HTF đã đóng trước hoặc đúng thời điểm MỞ của cây nến M15 (latest_bar_ts)
    m15_close_ms = latest_bar_ts + TF_MS["15m"]
    df_1h = df_1h[df_1h["timestamp"] + TF_MS["1h"] <= latest_bar_ts]
    df_2h = df_2h[df_2h["timestamp"] + TF_MS["2h"] <= latest_bar_ts]
    df_4h = df_4h[df_4h["timestamp"] + TF_MS["4h"] <= latest_bar_ts]

    bar_hi = float(df_15m["high"].iloc[-1])
    bar_lo = float(df_15m["low"].iloc[-1])
    bar_cl = float(df_15m["close"].iloc[-1])

    state.setdefault("watchlist", {})[symbol] = {
        "last_close": bar_cl,
        "last_bar_time": datetime.fromtimestamp(m15_close_ms / 1000).strftime("%Y-%m-%d %H:%M"),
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

            # Nếu lệnh đã bật BE/Trailing mà SL hiện tại chưa đạt đủ sàn +0.2R/+0.1R theo giá khớp thật -> kéo chặt lại
            if pos_state.get("trail_on") and float(pos_state.get("risk_unit") or 0.0) > 0:
                ru_now = float(pos_state["risk_unit"])
                ep_now = float(pos_state["entry_price"])
                floor_rr = cfg.td_floor_rr if pos_state.get("td_triggered") else cfg.profit_floor_rr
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
        new_sl, sl_changed, note = update_position_sl(pos_state, bar_hi, bar_lo, bar_cl, trail_ctx, cfg)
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

    sig = evaluate_entry_signal(df_15m, df_1h, df_4h, cfg, mintick=mintick)
    if sig is not None:
        equity = get_equity_usdt(ex, runtime, logger)
        qty = calc_order_qty(sig.signal_close, sig.init_sl, equity, cfg, market, max_lev_override=max_lev_override)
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
            f"[{mode_tag}][{symbol}] VÀO LỆNH {sig.summary}\n"
            f"Entry ~ {entry_px:.6g} | SL gốc: {sl_rounded:.6g} | Qty: {qty_rounded} | Vốn tính R: {equity:.2f} USDT"
        )
        logger.info(msg)
        send_telegram(runtime, msg, logger)

    state["last_bar_ts"][symbol] = latest_bar_ts


def main() -> None:
    cfg = StrategyConfig()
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
    )
    try:
        start_dashboard_server(ui_ctx, host=ui_host, port=ui_port)
        ui_url = f"http://{ui_host}:{ui_port}"
        logger.info(f"Màn hình UI Quản lý lệnh đã mở tại: {ui_url}")
        webbrowser.open(ui_url)
    except Exception as ui_err:
        logger.warning(f"Không khởi động được màn hình UI (cổng {ui_port}): {ui_err}")

    while True:
        try:
            for sym in valid_symbols:
                with lock:
                    try:
                        process_symbol(ex, sym, cfg, runtime, state, logger, max_lev_override=symbol_max_lev.get(sym))
                    except Exception as sym_err:
                        logger.error(f"[{sym}] Lỗi xử lý: {sym_err}")
                    save_state(runtime.state_file, state)

            wait_s = seconds_until_next_m15(runtime.bar_close_delay_sec)
            logger.info(f"Quét xong. Đợi {wait_s:.0f}s tới nến M15 kế tiếp...")
            time.sleep(wait_s)
        except KeyboardInterrupt:
            logger.info("Đã dừng bot theo yêu cầu người dùng (Ctrl+C).")
            break
        except Exception as loop_err:
            logger.error(f"Lỗi vòng lặp chính: {loop_err}")
            time.sleep(15)


if __name__ == "__main__":
    main()

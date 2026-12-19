"""
Local Web Dashboard Server cho Bot K6-E5 Bitget Futures Demo/Live.
Chạy song song trên luồng nền (ThreadingHTTPServer) — không cần cài thêm thư viện ngoài.
Mặc định chạy trên cổng 8765 (localhost).
"""
from __future__ import annotations

import json
import logging
import os
import threading
import time
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

import ccxt

from config import BotRuntimeConfig, StrategyConfig


class DashboardContext:
    def __init__(
        self,
        ex: ccxt.bitget,
        cfg: StrategyConfig,
        runtime: BotRuntimeConfig,
        state: dict[str, Any],
        valid_symbols: list[str],
        lock: threading.RLock,
        logger: logging.Logger,
        save_state_fn: Callable[[str, dict[str, Any]], None],
        cancel_sl_fn: Callable[[ccxt.bitget, str, logging.Logger], None],
        place_sl_fn: Callable[[ccxt.bitget, str, str, float, float, logging.Logger], Any],
        next_m15_fn: Callable[[int], float],
    ) -> None:
        self.ex = ex
        self.cfg = cfg
        self.runtime = runtime
        self.state = state
        self.valid_symbols = valid_symbols
        self.lock = lock
        self.logger = logger
        self.save_state_fn = save_state_fn
        self.cancel_sl_fn = cancel_sl_fn
        self.place_sl_fn = place_sl_fn
        self.next_m15_fn = next_m15_fn
        self._cache_ts = 0.0
        self._cache_account: dict[str, Any] = {"equity": 0.0, "free": 0.0, "used": 0.0}
        self._cache_live_pos: dict[str, dict[str, Any]] = {}


def _read_tail_logs(log_file: str, max_lines: int = 80) -> list[str]:
    if not os.path.exists(log_file):
        return []
    try:
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            lines = f.read().splitlines()
        return lines[-max_lines:]
    except Exception:
        return []


def _refresh_exchange_snapshot(ctx: DashboardContext, force: bool = False) -> None:
    now = time.time()
    if not force and (now - ctx._cache_ts) < 3.0:
        return
    if ctx.runtime.dry_run:
        ctx._cache_account = {
            "equity": ctx.runtime.virtual_equity_usdt,
            "free": ctx.runtime.virtual_equity_usdt,
            "used": 0.0,
        }
        ctx._cache_live_pos = {}
        ctx._cache_ts = now
        return

    with ctx.lock:
        try:
            bal = ctx.ex.fetch_balance({"type": "swap"})
            usdt = bal.get("USDT", {}) or {}
            total = float(usdt.get("total") or bal.get("total", {}).get("USDT") or 0.0)
            free = float(usdt.get("free") or bal.get("free", {}).get("USDT") or 0.0)
            used = float(usdt.get("used") or bal.get("used", {}).get("USDT") or 0.0)
            ctx._cache_account = {"equity": total, "free": free, "used": used}
        except Exception as exc:
            ctx.logger.warning(f"[UI] Không đọc được số dư Bitget: {exc}")

        live_map: dict[str, dict[str, Any]] = {}
        try:
            positions = ctx.ex.fetch_positions(ctx.valid_symbols)
            for p in positions:
                contracts = float(p.get("contracts") or 0.0)
                if contracts > 0:
                    sym = str(p.get("symbol", ""))
                    mark_px = float(p.get("markPrice") or p.get("entryPrice") or 0.0)
                    entry_px = float(p.get("entryPrice") or 0.0)
                    notional = float(p.get("notional") or (contracts * mark_px))
                    live_map[sym] = {
                        "symbol": sym,
                        "side": str(p.get("side", "")).lower(),
                        "contracts": contracts,
                        "entry_price": entry_px,
                        "mark_price": mark_px,
                        "notional": abs(notional),
                        "unrealized_pnl": float(p.get("unrealizedPnl") or 0.0),
                    }
        except Exception as exc:
            ctx.logger.warning(f"[UI] Không đọc được danh sách vị thế Bitget: {exc}")

        ctx._cache_live_pos = live_map
        ctx._cache_ts = now


def _build_status_payload(ctx: DashboardContext) -> dict[str, Any]:
    _refresh_exchange_snapshot(ctx, force=False)

    with ctx.lock:
        bot_positions = dict(ctx.state.get("positions", {}))
        watchlist_map = dict(ctx.state.get("watchlist", {}))
        history = list(ctx.state.get("history", []))
        paused = bool(ctx.state.get("paused", False))

    merged_positions: list[dict[str, Any]] = []
    seen_syms: set[str] = set()
    total_upnl = 0.0

    all_syms = list(ctx._cache_live_pos.keys()) + [
        s for s in bot_positions.keys() if s not in ctx._cache_live_pos
    ]
    for sym in all_syms:
        if sym in seen_syms:
            continue
        seen_syms.add(sym)
        lp = ctx._cache_live_pos.get(sym)
        bp = bot_positions.get(sym)

        if not ctx.runtime.dry_run and lp is None:
            continue

        side = (lp["side"] if lp else bp["side"]).lower()
        entry_px = float(lp["entry_price"] if lp and lp["entry_price"] > 0 else (bp["entry_price"] if bp else 0.0))
        mark_px = float(lp["mark_price"] if lp else watchlist_map.get(sym, {}).get("last_close", entry_px))
        contracts = float(lp["contracts"] if lp else (bp["qty"] if bp else 0.0))
        notional = float(lp["notional"] if lp else contracts * mark_px)
        upnl = float(lp["unrealized_pnl"] if lp else 0.0)
        total_upnl += upnl

        risk_unit = float(bp.get("risk_unit", 0.0)) if bp else 0.0
        current_r = None
        if risk_unit > 0 and entry_px > 0 and mark_px > 0:
            current_r = ((mark_px - entry_px) / risk_unit) if side == "long" else ((entry_px - mark_px) / risk_unit)

        merged_positions.append({
            "symbol": sym,
            "side": side,
            "contracts": contracts,
            "notional": notional,
            "entry_price": entry_px,
            "mark_price": mark_px,
            "unrealized_pnl": upnl,
            "current_r": current_r,
            "init_sl": float(bp["init_sl"]) if bp else None,
            "active_sl": float(bp["active_sl"]) if bp else None,
            "trail_on": bool(bp.get("trail_on", False)) if bp else False,
            "td_triggered": bool(bp.get("td_triggered", False)) if bp else False,
            "max_r": float(bp.get("max_r", 0.0)) if bp else 0.0,
            "bars_held": int(bp.get("bars_held", 0)) if bp else 0,
            "managed_by_bot": bp is not None,
        })

    watchlist_rows: list[dict[str, Any]] = []
    open_by_sym = {p["symbol"]: p for p in merged_positions}
    for sym in ctx.valid_symbols:
        w = watchlist_map.get(sym, {})
        op = open_by_sym.get(sym)
        watchlist_rows.append({
            "symbol": sym,
            "last_close": w.get("last_close"),
            "last_bar_time": w.get("last_bar_time"),
            "in_position": op is not None,
            "pos_side": op["side"] if op else "",
        })

    eq = float(ctx._cache_account.get("equity", 0.0))
    risk_eq = ctx.runtime.virtual_equity_usdt if ctx.runtime.virtual_equity_usdt > 0 else eq

    mode_label = (
        "DRY-RUN" if ctx.runtime.dry_run
        else ("BITGET DEMO" if ctx.runtime.demo_mode else "BITGET LIVE")
    )

    return {
        "mode_label": mode_label,
        "demo_mode": ctx.runtime.demo_mode,
        "dry_run": ctx.runtime.dry_run,
        "paused": paused,
        "symbols": ctx.valid_symbols,
        "next_m15_sec": ctx.next_m15_fn(ctx.runtime.bar_close_delay_sec),
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "strategy": {
            "risk_pct": ctx.cfg.risk_pct,
            "max_leverage": ctx.cfg.max_leverage,
            "profit_floor_rr": ctx.cfg.profit_floor_rr,
        },
        "account": {
            "equity": eq,
            "free": float(ctx._cache_account.get("free", 0.0)),
            "used": float(ctx._cache_account.get("used", 0.0)),
            "unrealized_pnl": total_upnl,
            "risk_equity": risk_eq,
        },
        "positions": merged_positions,
        "watchlist": watchlist_rows,
        "history": history[-50:],
        "logs": _read_tail_logs(ctx.runtime.log_file, 80),
    }


def start_dashboard_server(ctx: DashboardContext, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                try:
                    with open(html_path, "rb") as f:
                        data = f.read()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                except Exception as exc:
                    self._send_json(500, {"error": f"Không đọc được dashboard.html: {exc}"})
                return

            if self.path == "/api/status":
                try:
                    payload = _build_status_payload(ctx)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "JSON không hợp lệ"})
                return

            if self.path == "/api/toggle_pause":
                paused = bool(body.get("paused", False))
                with ctx.lock:
                    ctx.state["paused"] = paused
                    ctx.save_state_fn(ctx.runtime.state_file, ctx.state)
                msg = (
                    "Đã TẠM DỪNG mở lệnh mới (vẫn giữ Trailing SL cho lệnh đang mở)."
                    if paused
                    else "Đã TIẾP TỤC quét và tự động vào lệnh K6-E5."
                )
                ctx.logger.info(f"[UI] {msg}")
                self._send_json(200, {"ok": True, "paused": paused, "message": msg})
                return

            if self.path == "/api/close_position":
                sym = str(body.get("symbol", "")).strip()
                if not sym:
                    self._send_json(400, {"error": "Thiếu symbol"})
                    return
                with ctx.lock:
                    bp = ctx.state.get("positions", {}).get(sym)
                    exit_px = 0.0
                    side = bp["side"] if bp else ""
                    if not ctx.runtime.dry_run:
                        positions = ctx.ex.fetch_positions([sym])
                        lp = next((p for p in positions if float(p.get("contracts") or 0.0) > 0), None)
                        if lp is None:
                            ctx.state.get("positions", {}).pop(sym, None)
                            ctx.save_state_fn(ctx.runtime.state_file, ctx.state)
                            self._send_json(200, {"ok": True, "message": f"Vị thế {sym} đã đóng trước đó."})
                            return
                        side = str(lp.get("side", "")).lower()
                        qty = float(lp["contracts"])
                        close_side = "sell" if side == "long" else "buy"
                        order = ctx.ex.create_order(
                            symbol=sym,
                            type="market",
                            side=close_side,
                            amount=qty,
                            params={"reduceOnly": True},
                        )
                        exit_px = float(order.get("average") or order.get("price") or lp.get("markPrice") or 0.0)
                        ctx.cancel_sl_fn(ctx.ex, sym, ctx.logger)
                    else:
                        exit_px = float(ctx.state.get("watchlist", {}).get(sym, {}).get("last_close") or (bp["entry_price"] if bp else 0.0))

                    if bp is not None:
                        ru = float(bp.get("risk_unit") or 0.0)
                        ep = float(bp.get("entry_price") or 0.0)
                        r_mult = ((exit_px - ep) / ru) if (ru > 0 and side == "long") else (((ep - exit_px) / ru) if ru > 0 else 0.0)
                        ctx.state.setdefault("history", []).append({
                            "symbol": sym,
                            "side": side,
                            "entry_price": ep,
                            "exit_price": exit_px,
                            "r_multiple": round(r_mult, 2),
                            "reason": "Đóng thủ công từ UI",
                            "closed_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
                        })
                        ctx.state.get("positions", {}).pop(sym, None)
                    ctx.save_state_fn(ctx.runtime.state_file, ctx.state)
                _refresh_exchange_snapshot(ctx, force=True)
                msg = f"Đã đóng Market {side.upper()} {sym} @ {exit_px:.6g}"
                ctx.logger.info(f"[UI] {msg}")
                self._send_json(200, {"ok": True, "message": msg})
                return

            if self.path == "/api/move_sl":
                sym = str(body.get("symbol", "")).strip()
                mode = str(body.get("mode", "")).strip()
                sl_price = body.get("sl_price")
                if not sym:
                    self._send_json(400, {"error": "Thiếu symbol"})
                    return
                with ctx.lock:
                    bp = ctx.state.get("positions", {}).get(sym)
                    lp = None
                    if not ctx.runtime.dry_run:
                        positions = ctx.ex.fetch_positions([sym])
                        lp = next((p for p in positions if float(p.get("contracts") or 0.0) > 0), None)
                        if lp is None:
                            self._send_json(400, {"error": f"Không tìm thấy vị thế đang mở cho {sym}"})
                            return

                    side = (lp["side"] if lp else bp["side"]).lower()
                    qty = float(lp["contracts"] if lp else bp["qty"])

                    if mode == "be":
                        if bp is None:
                            self._send_json(400, {"error": "Lệnh mở thủ công không có thông số 1R để khóa BE tự động"})
                            return
                        ep = float(bp["entry_price"])
                        ru = float(bp["risk_unit"])
                        floor_rr = ctx.cfg.profit_floor_rr
                        new_sl = (ep + ru * floor_rr) if side == "long" else (ep - ru * floor_rr)
                    else:
                        new_sl = float(sl_price)

                    sl_rounded = float(ctx.ex.price_to_precision(sym, new_sl))
                    sl_oid = "DRY_RUN_SL"
                    if not ctx.runtime.dry_run:
                        ctx.cancel_sl_fn(ctx.ex, sym, ctx.logger)
                        sl_oid = ctx.place_sl_fn(ctx.ex, sym, side, qty, sl_rounded, ctx.logger)
                        if not sl_oid:
                            self._send_json(500, {"error": "Không đặt được lệnh SL Trigger mới trên Bitget (xem log)."})
                            return

                    if bp is not None:
                        bp["active_sl"] = sl_rounded
                        bp["sl_order_id"] = sl_oid
                        if mode == "be":
                            bp["trail_on"] = True
                    ctx.save_state_fn(ctx.runtime.state_file, ctx.state)
                _refresh_exchange_snapshot(ctx, force=True)
                msg = f"Đã dời SL {sym} -> {sl_rounded:.6g}"
                ctx.logger.info(f"[UI] {msg}")
                self._send_json(200, {"ok": True, "message": msg})
                return

            self._send_json(404, {"error": "Not found"})

    server = ThreadingHTTPServer((host, port), Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server

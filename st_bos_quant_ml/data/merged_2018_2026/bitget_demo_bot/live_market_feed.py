"""
Bitget Public Futures WebSocket Live Price Feed & Smart Closed-Bar Candle Cache.
- WebSocket (wss://ws.bitget.com/v2/ws/public): nhận giá ticker/markPrice realtime từng giây cho 16 coin
  -> Dashboard PnL cập nhật mượt 1-2s/lần mà không tốn 1 request REST nào.
- Smart Candle Cache: lưu nến đã đóng theo mốc thời gian (15m, 1h, 2h, 4h).
  Các khung 1h / 2h / 4h chỉ gọi REST đúng lúc vừa đóng nến mới -> giảm ~65% API calls!
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Callable

import pandas as pd

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

TF_MS = {
    "15m": 15 * 60 * 1000,
    "1h": 60 * 60 * 1000,
    "2h": 2 * 60 * 60 * 1000,
    "4h": 4 * 60 * 60 * 1000,
}


def symbol_to_bitget_inst(sym: str) -> str:
    # "BTC/USDT:USDT" -> "BTCUSDT"
    base = sym.split("/")[0].strip().upper()
    return f"{base}USDT"


class BitgetLivePriceFeed:
    """Thread-safe Bitget USDT-FUTURES public WebSocket ticker feed with auto-reconnect."""

    WS_URL = "wss://ws.bitget.com/v2/ws/public"

    def __init__(self, symbols: list[str], logger: logging.Logger | None = None) -> None:
        self.symbols = list(symbols)
        self.inst_to_sym = {symbol_to_bitget_inst(s): s for s in self.symbols}
        self.logger = logger
        self._lock = threading.RLock()
        self._prices: dict[str, dict[str, float]] = {}
        self._connected = False
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run_loop, name="BitgetWSFeed", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    @property
    def is_connected(self) -> bool:
        with self._lock:
            return self._connected

    def get_price(self, symbol: str, max_age_sec: float = 30.0) -> float | None:
        now = time.time()
        with self._lock:
            rec = self._prices.get(symbol)
            if rec and (now - rec["ts"]) <= max_age_sec:
                return rec["mark_price"] or rec["last_price"]
        return None

    def get_snapshot(self) -> dict[str, dict[str, float]]:
        with self._lock:
            return {k: dict(v) for k, v in self._prices.items()}

    def _run_loop(self) -> None:
        try:
            import websocket  # websocket-client
        except Exception as exc:
            if self.logger:
                self.logger.warning(f"[WS] Thiếu thư viện websocket-client ({exc}), dùng REST fallback.")
            return

        backoff = 2.0
        while not self._stop.is_set():
            ws_app = None
            try:
                args = [
                    {"instType": "USDT-FUTURES", "channel": "ticker", "instId": inst}
                    for inst in self.inst_to_sym.keys()
                ]

                def on_open(ws):
                    with self._lock:
                        self._connected = True
                    ws.send(json.dumps({"op": "subscribe", "args": args}))
                    if self.logger:
                        self.logger.info(f"[WS] Đã kết nối Bitget Live Price Feed ({len(args)} coin).")

                def on_message(ws, message):
                    if message == "pong":
                        return
                    try:
                        obj = _orjson.loads(message) if _orjson is not None else json.loads(message)
                    except Exception:
                        return
                    data = obj.get("data")
                    if not isinstance(data, list):
                        return
                    now = time.time()
                    with self._lock:
                        for item in data:
                            inst = str(item.get("instId", ""))
                            sym = self.inst_to_sym.get(inst)
                            if not sym:
                                continue
                            last_p = float(item.get("lastPr") or 0.0)
                            mark_p = float(item.get("markPrice") or last_p)
                            if mark_p > 0 or last_p > 0:
                                self._prices[sym] = {
                                    "mark_price": mark_p if mark_p > 0 else last_p,
                                    "last_price": last_p if last_p > 0 else mark_p,
                                    "ts": now,
                                }

                def on_error(ws, err):
                    with self._lock:
                        self._connected = False

                def on_close(ws, code, msg):
                    with self._lock:
                        self._connected = False

                ws_app = websocket.WebSocketApp(
                    self.WS_URL,
                    on_open=on_open,
                    on_message=on_message,
                    on_error=on_error,
                    on_close=on_close,
                )

                # Ping keepalive thread for Bitget v2 WS ("ping" text frame every 20s)
                ping_stop = threading.Event()

                def pinger():
                    while not ping_stop.wait(20.0):
                        try:
                            if ws_app and ws_app.sock and ws_app.sock.connected:
                                ws_app.send("ping")
                        except Exception:
                            break

                pth = threading.Thread(target=pinger, daemon=True)
                pth.start()
                ws_app.run_forever(ping_interval=0, sslopt={})
                ping_stop.set()
            except Exception as exc:
                with self._lock:
                    self._connected = False
                if self.logger:
                    self.logger.warning(f"[WS] Mất kết nối Bitget WS ({exc}), thử lại sau {backoff:.0f}s...")

            if self._stop.wait(backoff):
                break
            backoff = min(backoff * 1.5, 30.0)


class SmartCandleCache:
    """
    Thread-safe closed-bar OHLCV cache.
    Avoids redundant REST calls for 1h/2h/4h bars when the latest closed bar timestamp hasn't advanced.
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        # key: (symbol, tf) -> (expected_last_closed_open_ms, df)
        self._store: dict[tuple[str, str], tuple[int, pd.DataFrame]] = {}
        self.hits = 0
        self.misses = 0

    def get_or_fetch(
        self,
        symbol: str,
        tf: str,
        fetch_fn: Callable[[], pd.DataFrame],
        now_ms: int | None = None,
    ) -> pd.DataFrame:
        step = TF_MS.get(tf, 900_000)
        t_now = int(now_ms if now_ms is not None else time.time() * 1000)
        # Open timestamp of the most recently closed bar for timeframe `tf`
        cur_open = (t_now // step) * step
        last_closed_open = cur_open - step

        key = (symbol, tf)
        with self._lock:
            cached = self._store.get(key)
            if cached is not None and cached[0] >= last_closed_open and not cached[1].empty:
                self.hits += 1
                return cached[1]

        df = fetch_fn()
        if df is not None and not df.empty:
            actual_last = int(df["timestamp"].iloc[-1])
            with self._lock:
                self._store[key] = (actual_last, df)
                self.misses += 1
        return df

    def get_cached(self, symbol: str, tf: str) -> pd.DataFrame | None:
        with self._lock:
            cached = self._store.get((symbol, tf))
            return cached[1] if (cached is not None and not cached[1].empty) else None

    def stats(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self.hits, "misses": self.misses, "entries": len(self._store)}

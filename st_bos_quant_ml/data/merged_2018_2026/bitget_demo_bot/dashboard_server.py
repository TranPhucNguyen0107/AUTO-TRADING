"""
Local Web Dashboard Server cho Bot K6-E5 Bitget Futures Demo/Live.
Chạy song song trên luồng nền (ThreadingHTTPServer) — không cần cài thêm thư viện ngoài.
Mặc định chạy trên cổng 8765 (localhost).
"""
from __future__ import annotations

import gzip
import json
import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

try:
    import orjson as _orjson
except ImportError:
    _orjson = None

import ccxt
import numpy as np
import pandas as pd

from backtest_engine import DEFAULT_COINS_16, run_interactive_backtest
from config import (
    BotRuntimeConfig,
    StrategyConfig,
    save_strategy_config,
    strategy_config_from_dict,
    strategy_config_to_dict,
)
from strategy_k6e5 import (
    compute_htf_trail_context,
    pine_atr,
    pine_bos_series,
    pine_ema,
    pine_rsi,
    pine_sma,
    pine_supertrend,
)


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
        ex_market: ccxt.bitget | None = None,
        ws_feed: Any = None,
        candle_cache: Any = None,
        retrain_scheduler: Any = None,
    ) -> None:
        self.ex = ex
        self.ex_market = ex_market if ex_market is not None else ex
        self.ws_feed = ws_feed
        self.candle_cache = candle_cache
        self.retrain_scheduler = retrain_scheduler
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
        self._chart_cache: dict[str, tuple[float, dict[str, Any]]] = {}
        self._mini_batch_cache: tuple[float, dict[str, Any]] | None = None
        self._pq_15m_cache: dict[str, tuple[float, pd.DataFrame]] = {}
        self._refresh_lock = threading.Lock()
        self._chart_pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="UIChart")
        self._preview_hist_cache: tuple[float, list[dict[str, Any]]] = (-1.0, [])
        self._hist_stats_cache_key: tuple[Any, ...] | None = None
        self._hist_stats_cache_val: tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None
        self._static_file_cache: dict[str, tuple[float, bytes, bytes]] = {}


def _json_dumps_bytes(payload: Any) -> bytes:
    if _orjson is not None:
        try:
            return _orjson.dumps(payload)
        except Exception:
            pass
    return json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _read_tail_logs(log_file: str, max_lines: int = 80) -> list[str]:
    if not os.path.exists(log_file):
        return []
    try:
        size = os.path.getsize(log_file)
        read_bytes = min(size, max(32768, max_lines * 320))
        with open(log_file, "rb") as f:
            if size > read_bytes:
                f.seek(size - read_bytes)
                raw = f.read()
                nl = raw.find(b"\n")
                if nl != -1:
                    raw = raw[nl + 1 :]
            else:
                raw = f.read()
        lines = raw.decode("utf-8", errors="replace").splitlines()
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

    # Prevent thundering herd without holding ctx.lock during slow network I/O
    if not ctx._refresh_lock.acquire(blocking=force):
        return
    try:
        now = time.time()
        if not force and (now - ctx._cache_ts) < 3.0:
            return
        new_account = dict(ctx._cache_account)
        try:
            bal = ctx.ex.fetch_balance({"type": "swap"})
            usdt = bal.get("USDT", {}) or {}
            total = float(usdt.get("total") or bal.get("total", {}).get("USDT") or 0.0)
            free = float(usdt.get("free") or bal.get("free", {}).get("USDT") or 0.0)
            used = float(usdt.get("used") or bal.get("used", {}).get("USDT") or 0.0)
            new_account = {"equity": total, "free": free, "used": used}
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

        ctx._cache_account = new_account
        ctx._cache_live_pos = live_map
        ctx._cache_ts = time.time()
    finally:
        ctx._refresh_lock.release()


def _parse_closed_dt(raw: Any) -> datetime | None:
    s = str(raw or "").strip()
    if not s:
        return None
    for fmt in ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(s[:len(fmt.replace("%Y", "YYYY").replace("%m", "MM").replace("%d", "DD").replace("%H", "HH").replace("%M", "MM").replace("%S", "SS"))], fmt)
        except Exception:
            continue
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).replace(tzinfo=None)
    except Exception:
        return None


def _build_period_rows(buckets: dict[str, list[float]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for period, vals in sorted(buckets.items(), key=lambda kv: kv[0], reverse=True):
        n = len(vals)
        if n == 0:
            continue
        wins = [v for v in vals if v > 0]
        losses = [v for v in vals if v <= 0]
        trail = sum(1 for v in vals if v >= 0.5)
        be = sum(1 for v in vals if 0 < v < 0.5)
        sl = len(losses)
        gp = sum(wins)
        gl = abs(sum(losses))
        pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
        tot = sum(vals)
        cum_p = peak_p = mdd_p = 0.0
        for v in vals:
            cum_p += v
            if cum_p > peak_p:
                peak_p = cum_p
            dd_p = peak_p - cum_p
            if dd_p > mdd_p:
                mdd_p = dd_p
        rows.append({
            "period": period,
            "n": n,
            "wr": round(len(wins) / n * 100.0, 1),
            "sl": sl,
            "be": be,
            "trail": trail,
            "pf": round(pf, 2),
            "total_r": round(tot, 2),
            "avg_r": round(tot / n, 2),
            "max_dd_r": round(mdd_p, 2),
            "max_r": round(max(vals), 2),
            "min_r": round(min(vals), 2),
        })
    return rows


def _aggregate_history_stats(trades: list[dict[str, Any]]) -> dict[str, Any]:
    r_vals: list[float] = []
    wins: list[float] = []
    losses: list[float] = []
    true_wins = 0
    be_wins = 0
    sl_count = 0
    max_ws = 0
    max_ls = 0
    cur_ws = 0
    cur_ls = 0
    cum_r = 0.0
    peak_r = 0.0
    max_dd_r = 0.0
    equity_curve: list[dict[str, Any]] = [{"idx": 0, "label": "Start", "r": 0.0, "cum_r": 0.0}]

    by_side: dict[str, dict[str, Any]] = {
        "long": {"n": 0, "w": 0, "r": 0.0},
        "short": {"n": 0, "w": 0, "r": 0.0},
    }
    by_exit: dict[str, dict[str, Any]] = {
        "sl": {"n": 0, "r": 0.0},
        "be": {"n": 0, "r": 0.0},
        "trail": {"n": 0, "r": 0.0},
    }
    yr_buckets: dict[str, list[float]] = {}
    mo_buckets: dict[str, list[float]] = {}
    wk_buckets: dict[str, list[float]] = {}
    day_buckets: dict[str, list[float]] = {}

    total_gross_r = 0.0
    total_fee_r = 0.0
    total_fee_usdt = 0.0
    total_net_pnl_usdt = 0.0
    for i, h in enumerate(trades, start=1):
        rv = float(h.get("r_multiple") or 0.0)
        fv = float(h.get("fee_r") or 0.0)
        gv = float(h.get("gross_r") if h.get("gross_r") is not None else (rv + fv))
        total_gross_r += gv
        total_fee_r += fv
        total_fee_usdt += float(h.get("fee_usdt") or 0.0)
        total_net_pnl_usdt += float(h.get("net_pnl_usdt") or 0.0)
        r_vals.append(rv)
        cum_r += rv
        if cum_r > peak_r:
            peak_r = cum_r
        dd = peak_r - cum_r
        if dd > max_dd_r:
            max_dd_r = dd

        if rv > 0:
            wins.append(rv)
            cur_ws += 1
            cur_ls = 0
            max_ws = max(max_ws, cur_ws)
            if rv >= 0.5:
                true_wins += 1
                by_exit["trail"]["n"] += 1
                by_exit["trail"]["r"] += rv
            else:
                be_wins += 1
                by_exit["be"]["n"] += 1
                by_exit["be"]["r"] += rv
        else:
            losses.append(rv)
            sl_count += 1
            cur_ls += 1
            cur_ws = 0
            max_ls = max(max_ls, cur_ls)
            by_exit["sl"]["n"] += 1
            by_exit["sl"]["r"] += rv

        sd = str(h.get("side") or "").lower()
        if sd in by_side:
            by_side[sd]["n"] += 1
            if rv > 0:
                by_side[sd]["w"] += 1
            by_side[sd]["r"] += rv

        dt = _parse_closed_dt(h.get("closed_at"))
        if dt is not None:
            yr_buckets.setdefault(f"{dt.year:04d}", []).append(rv)
            mo_buckets.setdefault(f"{dt.year:04d}-{dt.month:02d}", []).append(rv)
            iso_y, iso_w, _ = dt.isocalendar()
            wk_buckets.setdefault(f"{iso_y:04d}-W{iso_w:02d}", []).append(rv)
            day_buckets.setdefault(f"{dt.year:04d}-{dt.month:02d}-{dt.day:02d}", []).append(rv)

        sym = str(h.get("symbol") or "UNKNOWN")
        equity_curve.append({
            "idx": i,
            "label": f"{sym.split('/')[0]} ({str(h.get('closed_at', ''))[-5:]})",
            "r": round(rv, 2),
            "cum_r": round(cum_r, 2),
        })

    n = len(r_vals)
    gp = sum(wins)
    gl = abs(sum(losses))
    pf = (gp / gl) if gl > 0 else (99.9 if gp > 0 else 0.0)
    avg_win = (gp / len(wins)) if wins else 0.0
    avg_loss = (gl / len(losses)) if losses else 0.0
    payoff = (avg_win / avg_loss) if avg_loss > 0 else 0.0
    cur_dd_r = max(0.0, peak_r - cum_r)
    recov = (cum_r / max_dd_r) if max_dd_r > 0 else 0.0

    return {
        "total_trades": n,
        "wins": len(wins),
        "losses": sl_count,
        "true_wins": true_wins,
        "be_wins": be_wins,
        "win_rate": round(len(wins) / n * 100.0, 1) if n else 0.0,
        "true_win_rate": round(true_wins / n * 100.0, 1) if n else 0.0,
        "be_rate": round(be_wins / n * 100.0, 1) if n else 0.0,
        "sl_rate": round(sl_count / n * 100.0, 1) if n else 0.0,
        "total_r": round(cum_r, 2),
        "total_gross_r": round(total_gross_r, 2),
        "total_fee_r": round(total_fee_r, 2),
        "total_fee_usdt": round(total_fee_usdt, 2),
        "total_net_pnl_usdt": round(total_net_pnl_usdt, 2),
        "expectancy_r": round(cum_r / n, 2) if n else 0.0,
        "profit_factor": round(pf, 2),
        "payoff_ratio": round(payoff, 2),
        "avg_win_r": round(avg_win, 2),
        "avg_loss_r": round(avg_loss, 2),
        "best_r": round(max(r_vals), 2) if r_vals else 0.0,
        "worst_r": round(min(r_vals), 2) if r_vals else 0.0,
        "max_dd_r": round(max_dd_r, 2),
        "cur_dd_r": round(cur_dd_r, 2),
        "recovery_factor": round(recov, 2),
        "max_win_streak": max_ws,
        "max_loss_streak": max_ls,
        "by_side": {
            "long": {
                "n": by_side["long"]["n"],
                "wr": round(by_side["long"]["w"] / by_side["long"]["n"] * 100.0, 1) if by_side["long"]["n"] else 0.0,
                "r": round(by_side["long"]["r"], 2),
            },
            "short": {
                "n": by_side["short"]["n"],
                "wr": round(by_side["short"]["w"] / by_side["short"]["n"] * 100.0, 1) if by_side["short"]["n"] else 0.0,
                "r": round(by_side["short"]["r"], 2),
            },
        },
        "by_exit": {
            "sl": {"n": by_exit["sl"]["n"], "r": round(by_exit["sl"]["r"], 2)},
            "be": {"n": by_exit["be"]["n"], "r": round(by_exit["be"]["r"], 2)},
            "trail": {"n": by_exit["trail"]["n"], "r": round(by_exit["trail"]["r"], 2)},
        },
        "by_year": _build_period_rows(yr_buckets),
        "by_month": _build_period_rows(mo_buckets),
        "by_week": _build_period_rows(wk_buckets),
        "by_day": _build_period_rows(day_buckets),
        "equity_curve": equity_curve,
    }


def _enrich_history_with_fee(
    history: list[dict[str, Any]],
    fee_rate: float = 0.0006,
    risk_1r_usdt: float = 50.0,
) -> list[dict[str, Any]]:
    enriched: list[dict[str, Any]] = []
    for raw in history:
        h = dict(raw)
        if h.get("fee_included"):
            enriched.append(h)
            continue
        ep = float(h.get("entry_price") or 0.0)
        ex_px = float(h.get("exit_price") or 0.0)
        gross_r = float(h.get("r_multiple") or 0.0)
        fee_r = 0.0
        if ep > 0 and ex_px > 0 and abs(gross_r) > 1e-6:
            ru = abs(ex_px - ep) / abs(gross_r)
            if ru > 0:
                fee_r = ((ep + ex_px) * fee_rate) / ru
        elif ep > 0 and ex_px > 0:
            fee_r = 0.08  # fallback ước tính 0.12% / ~1.5% SL
        net_r = gross_r - fee_r
        qty_pos = float(h.get("qty") or 0.0)
        if qty_pos > 0 and ep > 0 and ex_px > 0:
            fee_usdt = (ep + ex_px) * qty_pos * fee_rate
            side = str(h.get("side") or "").lower()
            gross_pnl = ((ex_px - ep) * qty_pos) if side == "long" else ((ep - ex_px) * qty_pos)
            net_pnl = gross_pnl - fee_usdt
        else:
            fee_usdt = fee_r * risk_1r_usdt
            net_pnl = net_r * risk_1r_usdt
        h["gross_r"] = round(gross_r, 2)
        h["fee_r"] = round(fee_r, 2)
        h["r_multiple"] = round(net_r, 2)
        h["fee_usdt"] = round(fee_usdt, 2)
        h["net_pnl_usdt"] = round(net_pnl, 2)
        h["fee_included"] = True
        enriched.append(h)
    return enriched


def _compute_stats_payload(
    history: list[dict[str, Any]],
    merged_positions: list[dict[str, Any]],
    account: dict[str, Any],
    precomputed_hist: tuple[dict[str, Any], list[dict[str, Any]], dict[str, dict[str, Any]]] | None = None,
) -> dict[str, Any]:
    eq = float(account.get("equity") or 0.0)
    used = float(account.get("used") or 0.0)
    total_notional = sum(float(p.get("notional") or 0.0) for p in merged_positions)
    margin_used_pct = (used / eq * 100.0) if eq > 0 else 0.0
    eff_leverage = (total_notional / eq) if eq > 0 else 0.0

    # Open risk (sum of max downside to active SL in R; capped at 0 if SL is already in profit)
    total_open_risk_r = 0.0
    for p in merged_positions:
        ep = float(p.get("entry_price") or 0.0)
        asl = p.get("active_sl")
        isl = p.get("init_sl")
        side = str(p.get("side") or "").lower()
        if ep > 0 and isl is not None and asl is not None:
            init_dist = abs(ep - float(isl))
            if init_dist > 0:
                if side == "long":
                    rem_loss = max(0.0, ep - float(asl))
                else:
                    rem_loss = max(0.0, float(asl) - ep)
                total_open_risk_r += rem_loss / init_dist
        else:
            total_open_risk_r += 1.0

    if precomputed_hist is not None:
        agg, coin_rows, by_coin_detail = precomputed_hist
    else:
        agg = _aggregate_history_stats(history)
        by_coin_trades: dict[str, list[dict[str, Any]]] = {}
        for h in history:
            sym = str(h.get("symbol") or "UNKNOWN")
            by_coin_trades.setdefault(sym, []).append(h)

        coin_rows = []
        by_coin_detail = {}
        for sym, sym_trades in by_coin_trades.items():
            st_c = _aggregate_history_stats(sym_trades)
            by_coin_detail[sym] = st_c
            coin_rows.append({
                "symbol": sym,
                "n": st_c["total_trades"],
                "wr": st_c["win_rate"],
                "pf": st_c["profit_factor"],
                "total_r": st_c["total_r"],
                "avg_r": st_c["expectancy_r"],
                "best_r": st_c["best_r"],
                "worst_r": st_c["worst_r"],
            })
        coin_rows.sort(key=lambda x: x["total_r"], reverse=True)

    total_open_fee_usdt = sum(float(p.get("est_fee_usdt") or 0.0) for p in merged_positions)
    return {
        "open_risk_r": round(total_open_risk_r, 2),
        "total_notional": round(total_notional, 2),
        "margin_used_pct": round(margin_used_pct, 1),
        "eff_leverage": round(eff_leverage, 2),
        "total_open_fee_usdt": round(total_open_fee_usdt, 2),
        **agg,
        "by_coin": coin_rows,
        "by_coin_detail": by_coin_detail,
    }


def _load_preview_history_cached(ctx: DashboardContext) -> tuple[float, list[dict[str, Any]]]:
    preview_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "preview_month_history.json")
    if not os.path.exists(preview_path):
        if ctx._preview_hist_cache[0] != 0.0:
            ctx._preview_hist_cache = (0.0, [])
        return 0.0, []
    try:
        mtime = os.path.getmtime(preview_path)
        if ctx._preview_hist_cache[0] == mtime:
            return mtime, ctx._preview_hist_cache[1]
        with open(preview_path, "rb") as f:
            raw = f.read()
        loaded = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
        out = loaded if isinstance(loaded, list) else []
        ctx._preview_hist_cache = (mtime, out)
        return mtime, out
    except Exception as exc:
        ctx.logger.warning(f"[UI] Không đọc được preview_month_history.json: {exc}")
        return ctx._preview_hist_cache


def _build_status_payload(ctx: DashboardContext) -> dict[str, Any]:
    _refresh_exchange_snapshot(ctx, force=False)

    active_syms = set(ctx.valid_symbols)
    def _is_active_sym(s: Any) -> bool:
        return (not active_syms) or (str(s or "") in active_syms)

    with ctx.lock:
        bot_positions = dict(ctx.state.get("positions", {}))
        watchlist_map = dict(ctx.state.get("watchlist", {}))
        live_history = [h for h in ctx.state.get("history", []) if _is_active_sym(h.get("symbol"))]
        paused = bool(ctx.state.get("paused", False))
        lm_blocked_tail = [x for x in ctx.state.get("lm_blocked", []) if _is_active_sym(x.get("symbol"))][-20:]
        lm_reason_tail = [x for x in ctx.state.get("lm_reasoning_logs", []) if _is_active_sym(x.get("symbol"))][-50:]

    # Gộp tạm dữ liệu mô phỏng tháng này (nếu có file preview_month_history.json) chỉ để hiển thị,
    # tuyệt đối không ghi đè vào bot_state.json. Xóa file này để quay lại 100% lịch sử thật.
    preview_mtime, preview_history_raw = _load_preview_history_cached(ctx)
    preview_history = [h for h in preview_history_raw if _is_active_sym(h.get("symbol"))]
    live_last_key = (
        len(live_history),
        str(live_history[-1].get("closed_at") or "") if live_history else "",
        float(live_history[-1].get("r_multiple") or 0.0) if live_history else 0.0,
    )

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
        is_virtual = bool(bp.get("virtual", False)) if bp else False

        if not ctx.runtime.dry_run and not is_virtual and lp is None:
            continue

        side = (lp["side"] if lp else bp["side"]).lower()
        entry_px = float(lp["entry_price"] if lp and lp["entry_price"] > 0 else (bp["entry_price"] if bp else 0.0))
        ws_px = ctx.ws_feed.get_price(sym) if ctx.ws_feed is not None else None
        # Trên Bitget Demo (SUSDT-FUTURES), giá đánh dấu & PnL trên sàn có thể lệch với Mainnet WS (USDT-FUTURES).
        # Khi ở chế độ Demo và có vị thế thật (lp), luôn dùng trực tiếp mark_price & unrealized_pnl từ API Bitget để khớp 100%.
        use_ws_for_pos = (ws_px is not None) and (is_virtual or (lp is None) or (not ctx.runtime.demo_mode))
        wl_px = watchlist_map.get(sym, {}).get("last_close")
        if is_virtual and (ws_px is None) and (not wl_px):
            try:
                tk_v = ctx.ex_market.fetch_ticker(sym)
                wl_px = float(tk_v.get("last") or tk_v.get("close") or entry_px)
                watchlist_map.setdefault(sym, {})["last_close"] = wl_px
            except Exception:
                wl_px = entry_px
        mark_px = float(ws_px if use_ws_for_pos else (lp["mark_price"] if (lp and lp.get("mark_price", 0) > 0) else (wl_px or entry_px)))
        contracts = float(lp["contracts"] if lp else (bp["qty"] if bp else 0.0))
        notional = float(contracts * mark_px if (use_ws_for_pos and contracts > 0) else (lp["notional"] if lp else contracts * mark_px))
        if lp is not None and not use_ws_for_pos:
            upnl = float(lp["unrealized_pnl"])
            total_upnl += upnl
        elif contracts > 0 and entry_px > 0 and mark_px > 0 and (use_ws_for_pos or is_virtual):
            upnl = ((mark_px - entry_px) * contracts) if side == "long" else ((entry_px - mark_px) * contracts)
            total_upnl += upnl
        elif lp is not None:
            upnl = float(lp["unrealized_pnl"])
            total_upnl += upnl
        else:
            upnl = 0.0

        risk_unit = float(bp.get("risk_unit", 0.0)) if bp else 0.0
        current_r = None
        if risk_unit > 0 and entry_px > 0 and mark_px > 0:
            current_r = ((mark_px - entry_px) / risk_unit) if side == "long" else ((entry_px - mark_px) / risk_unit)

        init_sl = float(bp["init_sl"]) if bp else None
        sl_dist_pct = (abs(entry_px - init_sl) / entry_px * 100.0) if (entry_px > 0 and init_sl is not None) else None

        merged_positions.append({
            "symbol": sym,
            "side": side,
            "contracts": contracts,
            "notional": notional,
            "entry_price": entry_px,
            "mark_price": mark_px,
            "unrealized_pnl": round(upnl, 4),
            "current_r": round(current_r, 3) if current_r is not None else None,
            "init_sl": init_sl,
            "active_sl": float(bp["active_sl"]) if bp else None,
            "sl_dist_pct": round(sl_dist_pct, 2) if sl_dist_pct is not None else None,
            "trail_on": bool(bp.get("trail_on", False)) if bp else False,
            "td_triggered": bool(bp.get("td_triggered", False)) if bp else False,
            "max_r": float(bp.get("max_r", 0.0)) if bp else 0.0,
            "bars_held": int(bp.get("bars_held", 0)) if bp else 0,
            "managed_by_bot": bp is not None,
            "virtual": is_virtual,
        })

    watchlist_rows: list[dict[str, Any]] = []
    open_by_sym = {p["symbol"]: p for p in merged_positions}
    for sym in ctx.valid_symbols:
        w = watchlist_map.get(sym, {})
        op = open_by_sym.get(sym)
        ws_px = ctx.ws_feed.get_price(sym) if ctx.ws_feed is not None else None
        watchlist_rows.append({
            "symbol": sym,
            "last_close": ws_px if ws_px else w.get("last_close"),
            "last_bar_time": w.get("last_bar_time"),
            "in_position": op is not None,
            "pos_side": op["side"] if op else "",
            "bias": w.get("bias", ""),
            "dir_4h": w.get("dir_4h", "flat"),
            "dir_1h": w.get("dir_1h", "flat"),
            "dir_m15": w.get("dir_m15", "flat"),
            "radar_score": int(w.get("radar_score") or 0),
            "radar_max": int(w.get("radar_max") or 5),
            "radar_label": w.get("radar_label", "Đang quét..."),
            "radar_level": w.get("radar_level", "muted"),
            "bos_price": w.get("bos_price"),
            "bos_dist_pct": w.get("bos_dist_pct"),
            "sl_pct": w.get("sl_pct"),
        })
    # Sắp xếp ưu tiên: đang mở lệnh -> điểm radar cao nhất -> khoảng cách tới BOS gần nhất
    watchlist_rows.sort(
        key=lambda r: (
            0 if r["in_position"] else 1,
            -r["radar_score"],
            r["bos_dist_pct"] if r["bos_dist_pct"] is not None else 999.0,
        )
    )

    eq = float(ctx._cache_account.get("equity", 0.0))
    risk_eq = ctx.runtime.virtual_equity_usdt if ctx.runtime.virtual_equity_usdt > 0 else eq
    risk_1r_usdt = risk_eq * float(ctx.cfg.risk_pct) / 100.0
    fee_rate = float(getattr(ctx.cfg, "taker_fee_rate", 0.0006))

    hist_cache_key = (preview_mtime, live_last_key, round(fee_rate, 6), round(risk_1r_usdt, 2))
    if ctx._hist_stats_cache_key == hist_cache_key and ctx._hist_stats_cache_val is not None:
        enriched_history, cached_agg, cached_coin_rows, cached_by_coin_detail = ctx._hist_stats_cache_val
    else:
        history = sorted(preview_history + live_history, key=lambda h: str(h.get("closed_at") or ""))
        enriched_history = _enrich_history_with_fee(history, fee_rate, risk_1r_usdt)
        cached_agg = _aggregate_history_stats(enriched_history)
        by_coin_trades: dict[str, list[dict[str, Any]]] = {}
        for h in enriched_history:
            s_c = str(h.get("symbol") or "UNKNOWN")
            by_coin_trades.setdefault(s_c, []).append(h)
        cached_coin_rows = []
        cached_by_coin_detail = {}
        for s_c, sym_trades in by_coin_trades.items():
            st_c = _aggregate_history_stats(sym_trades)
            cached_by_coin_detail[s_c] = st_c
            cached_coin_rows.append({
                "symbol": s_c,
                "n": st_c["total_trades"],
                "wr": st_c["win_rate"],
                "pf": st_c["profit_factor"],
                "total_r": st_c["total_r"],
                "avg_r": st_c["expectancy_r"],
                "best_r": st_c["best_r"],
                "worst_r": st_c["worst_r"],
            })
        cached_coin_rows.sort(key=lambda x: x["total_r"], reverse=True)
        ctx._hist_stats_cache_key = hist_cache_key
        ctx._hist_stats_cache_val = (enriched_history, cached_agg, cached_coin_rows, cached_by_coin_detail)

    total_open_fee_usdt = sum(float(p.get("est_fee_usdt") or 0.0) for p in merged_positions if not p.get("virtual"))

    account_payload = {
        "equity": eq,
        "free": float(ctx._cache_account.get("free", 0.0)),
        "used": float(ctx._cache_account.get("used", 0.0)),
        "unrealized_pnl": round(total_upnl, 4),
        "est_open_fee_usdt": round(total_open_fee_usdt, 2),
        "risk_equity": risk_eq,
    }
    stats_payload = _compute_stats_payload(
        enriched_history,
        merged_positions,
        account_payload,
        precomputed_hist=(cached_agg, cached_coin_rows, cached_by_coin_detail),
    )

    mode_label = (
        "DRY-RUN" if ctx.runtime.dry_run
        else ("BITGET DEMO" if ctx.runtime.demo_mode else "BITGET LIVE")
    )

    return {
        "mode_label": mode_label,
        "demo_mode": ctx.runtime.demo_mode,
        "dry_run": ctx.runtime.dry_run,
        "paused": paused,
        "use_lm_filter": bool(getattr(ctx.cfg, "use_lm_filter", False)),
        "lm_boost_mult": float(getattr(ctx.cfg, "lm_boost_mult", 1.25)),
        "lm_blocked": lm_blocked_tail,
        "lm_reasoning_logs": lm_reason_tail,
        "ws_connected": bool(ctx.ws_feed.is_connected) if ctx.ws_feed is not None else False,
        "ws_prices": {
            sym: float(ctx.ws_feed.get_price(sym))
            for sym in ctx.valid_symbols
            if ctx.ws_feed is not None and ctx.ws_feed.get_price(sym) is not None
        },
        "candle_cache": ctx.candle_cache.stats() if ctx.candle_cache is not None else {},
        "auto_retrain": ctx.retrain_scheduler.status() if ctx.retrain_scheduler is not None else {},
        "symbols": ctx.valid_symbols,
        "next_m15_sec": ctx.next_m15_fn(ctx.runtime.bar_close_delay_sec),
        "updated_at": datetime.now().strftime("%H:%M:%S"),
        "strategy": {
            "risk_pct": ctx.cfg.risk_pct,
            "max_leverage": ctx.cfg.max_leverage,
            "profit_floor_rr": ctx.cfg.profit_floor_rr,
            "be_trigger_rr": ctx.cfg.be_trigger_rr,
            "use_time_decay": ctx.cfg.use_time_decay_be,
            "td_bars": ctx.cfg.td_bars,
            "max_sl_long_pct": ctx.cfg.max_sl_long_pct,
            "max_sl_short_pct": ctx.cfg.max_sl_short_pct,
            "max_sl_e5_pct": ctx.cfg.max_sl_counter_4h_pct,
            "trail_st_factor": ctx.cfg.trail_st_factor,
            "donchian_len": ctx.cfg.donchian_len,
            "fee_rt_pct": round(fee_rate * 200.0, 2),
        },
        "account": account_payload,
        "stats": stats_payload,
        "positions": merged_positions,
        "watchlist": watchlist_rows,
        "history": enriched_history[-100:],
        "logs": _read_tail_logs(ctx.runtime.log_file, 100),
    }


def _price_precision(px: float) -> tuple[int, float]:
    ap = abs(float(px or 0.0))
    if ap == 0:
        return 4, 0.0001
    if ap < 0.01:
        return 6, 0.000001
    if ap < 1.0:
        return 5, 0.00001
    if ap < 10.0:
        return 4, 0.0001
    if ap < 100.0:
        return 3, 0.001
    return 2, 0.01


def _fetch_ohlcv_df(ex: ccxt.bitget, symbol: str, timeframe: str, limit: int, include_open: bool = False, retries: int = 3) -> pd.DataFrame:
    raw = None
    for attempt in range(retries):
        try:
            raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
            break
        except Exception:
            if attempt < retries - 1:
                time.sleep(0.5 * (attempt + 1))
            else:
                raise
    if not raw:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = pd.DataFrame(raw, columns=["timestamp", "open", "high", "low", "close", "volume"])
    df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
    if not include_open and len(df) > 1:
        tf_ms = int(ex.parse_timeframe(timeframe) * 1000)
        now_ms = int(time.time() * 1000)
        if int(df.iloc[-1]["timestamp"]) + tf_ms > now_ms:
            df = df.iloc[:-1].reset_index(drop=True)
    return df


def _load_local_15m_df(ctx: DashboardContext, symbol: str) -> pd.DataFrame:
    """Loads & caches 8-year local 15m parquet for instant deep TradingView scrolling."""
    base = symbol.split("/")[0].split(":")[0].upper()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pq_path = os.path.normpath(os.path.join(base_dir, "..", f"{base}_USDT_15m.parquet"))
    if not os.path.exists(pq_path):
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])
    mtime = os.path.getmtime(pq_path)
    hit = ctx._pq_15m_cache.get(base)
    if hit is not None and hit[0] == mtime:
        return hit[1]
    try:
        df = pd.read_parquet(pq_path, columns=["timestamp", "open", "high", "low", "close", "volume"])
        df["timestamp"] = df["timestamp"].astype(np.int64)
        df = df.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        ctx._pq_15m_cache[base] = (mtime, df)
        return df
    except Exception:
        return pd.DataFrame(columns=["timestamp", "open", "high", "low", "close", "volume"])


def _resample_from_15m(df15: pd.DataFrame, tf: str) -> pd.DataFrame:
    if tf == "15m" or df15.empty:
        return df15
    rule = {"1h": "1h", "2h": "2h", "4h": "4h"}.get(tf)
    if not rule:
        return df15
    dt = pd.to_datetime(df15["timestamp"], unit="ms", utc=True)
    g = df15.assign(_dt=dt).set_index("_dt").resample(rule, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"
    }).dropna(subset=["close"])
    g["timestamp"] = (g.index.view("int64") // 10**6).astype(np.int64)
    return g[["timestamp", "open", "high", "low", "close", "volume"]].reset_index(drop=True)


def _fetch_stitched_live_15m(ctx: DashboardContext, symbol: str, tail_bars: int = 2400) -> pd.DataFrame:
    """Stitches local 8Y parquet + live Bitget API 15m candles (paginating if needed) for gap-free deep history."""
    df_live = _fetch_ohlcv_df(ctx.ex_market, symbol, "15m", limit=1000, include_open=True)
    df_loc = _load_local_15m_df(ctx, symbol)
    if df_loc.empty:
        return df_live
    if df_live.empty:
        return df_loc.tail(tail_bars).reset_index(drop=True)
    # If there's a small gap between local parquet end and Bitget live start, fetch 1 extra page
    live_min_ts = int(df_live["timestamp"].iloc[0])
    loc_max_ts = int(df_loc["timestamp"].iloc[-1])
    parts = [df_loc.tail(max(tail_bars + 600, 3000))]
    if live_min_ts > loc_max_ts + 15 * 60 * 1000:
        try:
            extra = ctx.ex_market.fetch_ohlcv(symbol, timeframe="15m", limit=1000, params={"endTime": live_min_ts - 1})
            if extra:
                parts.append(pd.DataFrame(extra, columns=["timestamp", "open", "high", "low", "close", "volume"]))
        except Exception:
            pass
    parts.append(df_live)
    merged = pd.concat(parts, ignore_index=True)
    merged["timestamp"] = merged["timestamp"].astype(np.int64)
    merged = merged.drop_duplicates(subset=["timestamp"], keep="last").sort_values("timestamp").reset_index(drop=True)
    return merged.tail(tail_bars).reset_index(drop=True)


def _build_chart_series_chunk(
    disp_df: pd.DataFrame,
    cfg: StrategyConfig,
    tf: str,
    keep_last: int,
    include_bos_markers: bool = True,
) -> dict[str, Any]:
    """Computes OHLCV + Volume + EMA200 + Supertrend (+ BOS markers on 15m) over disp_df, returning last keep_last bars."""
    ts_arr = disp_df["timestamp"].to_numpy(dtype=np.int64)
    op = disp_df["open"].to_numpy(dtype=np.float64)
    hi = disp_df["high"].to_numpy(dtype=np.float64)
    lo = disp_df["low"].to_numpy(dtype=np.float64)
    cl = disp_df["close"].to_numpy(dtype=np.float64)
    vol = disp_df["volume"].to_numpy(dtype=np.float64)

    st_factor = cfg.trail_st_factor if tf == "2h" else cfg.st_factor
    st_len = cfg.trail_st_atr_len if tf == "2h" else cfg.st_atr_len
    ema_len = cfg.ema200_m15_len if tf == "15m" else cfg.htf_ema_len

    st_val, st_dir, _ = pine_supertrend(hi, lo, cl, st_factor, st_len)
    ema200 = pine_ema(cl, ema_len) if len(cl) >= ema_len else np.full(len(cl), np.nan)

    bull_bos = bear_bos = atr14 = atr50 = vol_ma = rsi14 = None
    if tf == "15m" and include_bos_markers:
        atr14 = pine_atr(hi, lo, cl, 14)
        atr50 = pine_atr(hi, lo, cl, 50)
        vol_ma = pine_sma(vol, cfg.vol_ma_len)
        rsi14 = pine_rsi(cl, cfg.rsi_len)
        bull_bos, bear_bos, _, _ = pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)

    tz_shift = 7 * 3600
    now_ms = int(time.time() * 1000)
    tf_ms = {"15m": 900_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000}.get(tf, 900_000)
    has_forming = len(ts_arr) > 0 and (int(ts_arr[-1]) + tf_ms > now_ms)
    closed_idx = len(cl) - 2 if (has_forming and len(cl) >= 2) else len(cl) - 1

    start_i = max(0, len(cl) - keep_last)
    candles, volumes, ema_pts, st_bull_pts, st_bear_pts, markers = [], [], [], [], [], []
    for i in range(start_i, len(cl)):
        t = int(ts_arr[i] // 1000) + tz_shift
        candles.append({"time": t, "open": float(op[i]), "high": float(hi[i]), "low": float(lo[i]), "close": float(cl[i])})
        is_up = cl[i] >= op[i]
        volumes.append({
            "time": t,
            "value": float(vol[i]),
            "color": "rgba(5, 150, 105, 0.32)" if is_up else "rgba(220, 38, 38, 0.32)",
        })
        if not np.isnan(ema200[i]):
            ema_pts.append({"time": t, "value": float(ema200[i])})
        if not np.isnan(st_val[i]):
            if st_dir[i] < 0:
                st_bull_pts.append({"time": t, "value": float(st_val[i])})
                st_bear_pts.append({"time": t})
            else:
                st_bear_pts.append({"time": t, "value": float(st_val[i])})
                st_bull_pts.append({"time": t})

        if bull_bos is not None and i <= closed_idx and (bull_bos[i] or bear_bos[i]):
            rng = max(hi[i] - lo[i], 1e-12)
            vr = (vol[i] / vol_ma[i]) if (not np.isnan(vol_ma[i]) and vol_ma[i] > 0) else 1.0
            br = abs(cl[i] - op[i]) / rng
            sqz = (atr14[i] / atr50[i]) if (not np.isnan(atr50[i]) and atr50[i] > 0) else 9.9
            ow = ((hi[i] - cl[i]) / rng) if bull_bos[i] else ((cl[i] - lo[i]) / rng)
            rsi_v = float(rsi14[i]) if not np.isnan(rsi14[i]) else 50.0
            if bull_bos[i] and st_dir[i] < 0:
                passed = (cl[i] > ema200[i]) and (vr >= cfg.min_vol_ratio) and (br >= cfg.min_body_ratio) and (ow <= cfg.max_opp_wick_ratio) and (sqz <= cfg.max_m15_vol_ratio) and (rsi_v <= cfg.rsi_long_max)
                markers.append({
                    "time": t, "position": "belowBar",
                    "color": "#059669" if passed else "#0ea5e9",
                    "shape": "arrowUp", "text": "★ XN LONG" if passed else "BOS↑",
                })
            elif bear_bos[i] and st_dir[i] > 0:
                passed = (cl[i] < ema200[i]) and (vr >= cfg.min_vol_ratio) and (br >= cfg.min_body_ratio) and (ow <= cfg.max_opp_wick_ratio) and (sqz <= cfg.max_m15_vol_ratio) and (rsi_v >= cfg.rsi_short_min)
                markers.append({
                    "time": t, "position": "aboveBar",
                    "color": "#dc2626" if passed else "#d97706",
                    "shape": "arrowDown", "text": "★ XN SHORT" if passed else "BOS↓",
                })

    return {
        "candles": candles,
        "volumes": volumes,
        "ema200": ema_pts,
        "st_bull": st_bull_pts,
        "st_bear": st_bear_pts,
        "markers": markers,
        "oldest_ts_ms": int(ts_arr[start_i]) if len(ts_arr) > start_i else 0,
    }


def _build_chart_history_payload(ctx: DashboardContext, symbol: str, tf: str, before_ts_ms: int, bars: int = 1200) -> dict[str, Any]:
    """Lazy infinite-scroll-left loader: returns up to `bars` older candles strictly before `before_ts_ms`."""
    tf = tf if tf in ("15m", "1h", "2h", "4h") else "15m"
    df_loc = _load_local_15m_df(ctx, symbol)
    if df_loc.empty:
        return {"candles": [], "volumes": [], "ema200": [], "st_bull": [], "st_bear": [], "markers": [], "has_more": False, "oldest_ts_ms": before_ts_ms}
    df_tf = _resample_from_15m(df_loc, tf)
    sub = df_tf[df_tf["timestamp"] < before_ts_ms]
    if sub.empty:
        return {"candles": [], "volumes": [], "ema200": [], "st_bull": [], "st_bear": [], "markers": [], "has_more": False, "oldest_ts_ms": before_ts_ms}
    # Keep 260 warmup bars before the requested chunk so EMA200 & ST are 100% seamless
    take_n = min(len(sub), bars)
    warm_start = max(0, len(sub) - take_n - 260)
    win = sub.iloc[warm_start:].reset_index(drop=True)
    with ctx.lock:
        cfg = ctx.cfg
    chunk = _build_chart_series_chunk(win, cfg, tf, keep_last=take_n, include_bos_markers=(tf == "15m"))
    chunk["has_more"] = bool(len(sub) > take_n)
    return chunk


def _build_chart_payload(ctx: DashboardContext, symbol: str, tf: str = "15m", force: bool = False) -> dict[str, Any]:
    tf = tf if tf in ("15m", "1h", "2h", "4h") else "15m"
    cache_key = f"{symbol}|{tf}"
    now = time.time()
    cached = ctx._chart_cache.get(cache_key)
    if not force and cached and (now - cached[0]) < 12.0:
        return cached[1]

    t0 = time.time()
    with ctx.lock:
        cfg = ctx.cfg
        bp = dict(ctx.state.get("positions", {}).get(symbol, {})) or None
        lp = dict(ctx._cache_live_pos.get(symbol, {})) or None

    # Fetch stitched 15m (local 8Y parquet + live Bitget API!) -> supports 1,500+ bars on EVERY timeframe!
    tf_mult = {"15m": 1, "1h": 4, "2h": 8, "4h": 16}.get(tf, 1)
    need_15m = max(2400, (1500 + 260) * tf_mult)
    df_15m_full = _fetch_stitched_live_15m(ctx, symbol, tail_bars=need_15m)
    if len(df_15m_full) < 50:
        raise ValueError(f"Không đủ dữ liệu nến M15 cho {symbol}")

    # Closed HTFs resampled cleanly from stitched 15m (zero extra Bitget rate-limit waits + 100% consistent!)
    df_1h = _resample_from_15m(df_15m_full, "1h")
    df_2h = _resample_from_15m(df_15m_full, "2h")
    df_4h = _resample_from_15m(df_15m_full, "4h")
    df_15m_all = df_15m_full.tail(2000).reset_index(drop=True)

    tf_ms = 15 * 60 * 1000
    now_ms = int(time.time() * 1000)
    has_forming = int(df_15m_all.iloc[-1]["timestamp"]) + tf_ms > now_ms
    closed_idx = len(df_15m_all) - 2 if (has_forming and len(df_15m_all) >= 2) else len(df_15m_all) - 1

    ts_arr = df_15m_all["timestamp"].to_numpy(dtype=np.int64)
    op = df_15m_all["open"].to_numpy(dtype=np.float64)
    hi = df_15m_all["high"].to_numpy(dtype=np.float64)
    lo = df_15m_all["low"].to_numpy(dtype=np.float64)
    cl = df_15m_all["close"].to_numpy(dtype=np.float64)
    vol = df_15m_all["volume"].to_numpy(dtype=np.float64)

    st_val, st_dir, atr_core = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    atr14 = pine_atr(hi, lo, cl, 14)
    atr50 = pine_atr(hi, lo, cl, 50)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)
    vol_ma = pine_sma(vol, cfg.vol_ma_len)
    rsi14 = pine_rsi(cl, cfg.rsi_len)
    bull_bos, bear_bos, last_sh, last_sl = pine_bos_series(hi, lo, cl, cfg.swing_len, cfg.use_body_break)

    # HTF 4H & 1H EMA200 (closed bars only)
    df_4h_c = df_4h[df_4h["timestamp"] + 14_400_000 <= now_ms] if len(df_4h) else df_4h
    df_1h_c = df_1h[df_1h["timestamp"] + 3_600_000 <= now_ms] if len(df_1h) else df_1h
    df_2h_c = df_2h[df_2h["timestamp"] + 7_200_000 <= now_ms] if len(df_2h) else df_2h

    cl_4h = df_4h_c["close"].to_numpy(dtype=np.float64) if len(df_4h_c) else np.array([])
    ema_4h = pine_ema(cl_4h, cfg.htf_ema_len) if len(cl_4h) >= cfg.htf_ema_len else np.array([np.nan])
    cl_1h = df_1h_c["close"].to_numpy(dtype=np.float64) if len(df_1h_c) else np.array([])
    ema_1h = pine_ema(cl_1h, cfg.htf_ema_len) if len(cl_1h) >= cfg.htf_ema_len else np.array([np.nan])

    h4_close = float(cl_4h[-1]) if len(cl_4h) else None
    h4_ema = float(ema_4h[-1]) if len(ema_4h) and not np.isnan(ema_4h[-1]) else None
    h1_close = float(cl_1h[-1]) if len(cl_1h) else None
    h1_ema = float(ema_1h[-1]) if len(ema_1h) and not np.isnan(ema_1h[-1]) else None

    ok4_bull = bool(h4_close is not None and h4_ema is not None and h4_close > h4_ema)
    ok4_bear = bool(h4_close is not None and h4_ema is not None and h4_close < h4_ema)
    ok1_bull = bool(h1_close is not None and h1_ema is not None and h1_close > h1_ema)
    ok1_bear = bool(h1_close is not None and h1_ema is not None and h1_close < h1_ema)

    # HTF 2H Khóa Kép
    kep_long = None
    kep_short = None
    if len(df_2h_c) >= max(cfg.donchian_len, cfg.trail_st_atr_len) + 5:
        tc = compute_htf_trail_context(df_2h_c, cfg)
        st_l = (tc.st_val - tc.st_atr * cfg.trail_buf_atr) if (tc.st_dir < 0 and not np.isnan(tc.st_val)) else None
        st_s = (tc.st_val + tc.st_atr * cfg.trail_buf_atr) if (tc.st_dir > 0 and not np.isnan(tc.st_val)) else None
        dc_l = tc.dc_lo if (cfg.use_donchian_dual and not np.isnan(tc.dc_lo)) else None
        dc_s = tc.dc_hi if (cfg.use_donchian_dual and not np.isnan(tc.dc_hi)) else None
        cand_l = [v for v in (st_l, dc_l) if v is not None]
        cand_s = [v for v in (st_s, dc_s) if v is not None]
        kep_long = max(cand_l) if cand_l else None
        kep_short = min(cand_s) if cand_s else None

    # Build display chunk (1,500 candles!) for active TF
    disp_df = df_15m_all if tf == "15m" else (df_1h if tf == "1h" else (df_2h if tf == "2h" else df_4h))
    chunk = _build_chart_series_chunk(disp_df, cfg, tf, keep_last=1500, include_bos_markers=(tf == "15m"))
    candles = chunk["candles"]
    volumes = chunk["volumes"]
    ema_pts = chunk["ema200"]
    st_bull_pts = chunk["st_bull"]
    st_bear_pts = chunk["st_bear"]
    markers = chunk["markers"]
    oldest_ts_ms = chunk["oldest_ts_ms"]
    df_loc_check = _load_local_15m_df(ctx, symbol)
    has_more = bool(len(df_loc_check) > 0 and int(df_loc_check["timestamp"].iloc[0]) < oldest_ts_ms)

    # Diagnostics on latest CLOSED M15 candle
    ci = closed_idx
    c_rng = max(hi[ci] - lo[ci], 1e-12)
    c_vr = (vol[ci] / vol_ma[ci]) if (not np.isnan(vol_ma[ci]) and vol_ma[ci] > 0) else 0.0
    c_br = abs(cl[ci] - op[ci]) / c_rng
    c_is_bull = bool(st_dir[ci] < 0)
    c_ow = ((hi[ci] - cl[ci]) / c_rng) if c_is_bull else ((cl[ci] - lo[ci]) / c_rng)
    c_sqz = (atr14[ci] / atr50[ci]) if (not np.isnan(atr50[ci]) and atr50[ci] > 0) else None
    c_rsi = float(rsi14[ci]) if not np.isnan(rsi14[ci]) else None
    c_sl_est = float(st_val[ci] - atr_core[ci] * cfg.sl_buffer_atr) if c_is_bull else float(st_val[ci] + atr_core[ci] * cfg.sl_buffer_atr)
    c_sl_pct = abs(cl[ci] - c_sl_est) / cl[ci] * 100.0 if cl[ci] > 0 else 0.0
    c_dt_vn = datetime.fromtimestamp(int(ts_arr[ci] // 1000), tz=timezone(timedelta(hours=7))).strftime("%d/%m %H:%M")

    pos_info = None
    if bp is not None or lp is not None:
        side = (lp["side"] if lp else bp["side"]).lower()
        ep = float(lp["entry_price"] if (lp and lp.get("entry_price", 0) > 0) else (bp["entry_price"] if bp else 0.0))
        mark_px = float(lp["mark_price"] if lp else cl[-1])
        ru = float(bp.get("risk_unit", 0.0)) if bp else 0.0
        be_trig_px = ((ep + ru * cfg.be_trigger_rr) if side == "long" else (ep - ru * cfg.be_trigger_rr)) if ru > 0 else None
        cur_r = (((mark_px - ep) / ru) if side == "long" else ((ep - mark_px) / ru)) if ru > 0 else None
        pos_info = {
            "side": side,
            "entry_price": ep,
            "mark_price": mark_px,
            "entry_ts_ms": int(bp.get("entry_ts_ms") or 0) if bp else 0,
            "qty": float(lp.get("contracts") or (bp.get("qty", 0.0) if bp else 0.0)) if lp else (float(bp.get("qty", 0.0)) if bp else 0.0),
            "risk_unit": ru,
            "init_sl": float(bp["init_sl"]) if bp else None,
            "active_sl": float(bp["active_sl"]) if bp else None,
            "be_trigger_price": be_trig_px,
            "current_r": cur_r,
            "max_r": float(bp.get("max_r", 0.0)) if bp else 0.0,
            "trail_on": bool(bp.get("trail_on", False)) if bp else False,
            "td_triggered": bool(bp.get("td_triggered", False)) if bp else False,
            "bars_held": int(bp.get("bars_held", 0)) if bp else 0,
        }

    latency_ms = int((time.time() - t0) * 1000)
    tf_ms_map = {"15m": 900_000, "1h": 3_600_000, "2h": 7_200_000, "4h": 14_400_000}
    cur_tf_ms = tf_ms_map.get(tf, 900_000)
    last_bar_open_ms = int(disp_df["timestamp"].iloc[-1]) if len(disp_df) else int(ts_arr[-1])
    bar_close_ms = last_bar_open_ms + cur_tf_ms
    prec, min_move = _price_precision(float(candles[-1]["close"]) if candles else float(cl[-1]))

    payload = {
        "symbol": symbol,
        "tf": tf,
        "meta": {
            "bars": len(candles),
            "latency_ms": latency_ms,
            "source": "LIVE · BITGET + 8Y HISTORY",
            "bar_close_ms": bar_close_ms,
            "tf_ms": cur_tf_ms,
            "oldest_ts_ms": oldest_ts_ms,
            "has_more": has_more,
            "precision": prec,
            "min_move": min_move,
        },
        "candles": candles,
        "volumes": volumes,
        "ema200": ema_pts,
        "st_bull": st_bull_pts,
        "st_bear": st_bear_pts,
        "markers": markers,
        "levels": {
            "last_sh": None if np.isnan(last_sh[ci]) else float(last_sh[ci]),
            "last_sl": None if np.isnan(last_sl[ci]) else float(last_sl[ci]),
            "ema200_4h": h4_ema,
            "ema200_1h": h1_ema,
            "kep2h_long": kep_long,
            "kep2h_short": kep_short,
        },
        "position": pos_info,
        "diagnostics": {
            "bar_time_vn": c_dt_vn,
            "close": float(cl[ci]),
            "st_dir": "BULL" if c_is_bull else "BEAR",
            "ema200_m15": None if np.isnan(ema200[ci]) else float(ema200[ci]),
            "ok4_bull": ok4_bull,
            "ok4_bear": ok4_bear,
            "ok1_bull": ok1_bull,
            "ok1_bear": ok1_bear,
            "vol_ratio": round(float(c_vr), 2),
            "body_pct": round(float(c_br * 100.0), 1),
            "opp_wick_pct": round(float(c_ow * 100.0), 1),
            "squeeze": None if c_sqz is None else round(float(c_sqz), 2),
            "rsi14": None if c_rsi is None else round(float(c_rsi), 1),
            "sl_pct": round(float(c_sl_pct), 2),
            "bos": "BULL" if bull_bos[ci] else ("BEAR" if bear_bos[ci] else "NONE"),
        },
    }
    ctx._chart_cache[cache_key] = (now, payload)
    return payload


def _build_chart_replay_payload(
    ctx: DashboardContext,
    symbol: str,
    entry_ts_ms: int,
    exit_ts_ms: int | None = None,
) -> dict[str, Any]:
    """Loads real 15m candles around any historical or live trade for instant Trade Replay."""
    t0 = time.time()
    base = symbol.split("/")[0].split(":")[0].upper()
    norm_sym = f"{base}/USDT:USDT"
    tf_ms = 15 * 60 * 1000
    exit_ms = int(exit_ts_ms) if (exit_ts_ms and exit_ts_ms > entry_ts_ms) else (entry_ts_ms + 24 * tf_ms)
    # Warmup 240 bars before entry for EMA200 & ST, display 70 bars before entry -> 45 bars after exit
    win_start_ms = entry_ts_ms - 260 * tf_ms
    win_end_ms = exit_ms + 50 * tf_ms

    df_win = pd.DataFrame()
    base_dir = os.path.dirname(os.path.abspath(__file__))
    pq_path = os.path.normpath(os.path.join(base_dir, "..", f"{base}_USDT_15m.parquet"))
    if os.path.exists(pq_path):
        try:
            df_pq = pd.read_parquet(pq_path, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df_pq["timestamp"] = df_pq["timestamp"].astype(np.int64)
            sub = df_pq[(df_pq["timestamp"] >= win_start_ms) & (df_pq["timestamp"] <= win_end_ms)]
            if len(sub) >= 30 and int(sub["timestamp"].max()) >= entry_ts_ms:
                df_win = sub.drop_duplicates(subset=["timestamp"]).sort_values("timestamp").reset_index(drop=True)
        except Exception:
            df_win = pd.DataFrame()

    # Fallback to live Bitget API for very recent trades beyond local parquet
    if len(df_win) < 30:
        df_live = _fetch_ohlcv_df(ctx.ex_market, norm_sym, "15m", limit=1000, include_open=True)
        if len(df_live):
            sub = df_live[(df_live["timestamp"] >= win_start_ms) & (df_live["timestamp"] <= win_end_ms)]
            df_win = (sub if len(sub) >= 20 else df_live.tail(220)).reset_index(drop=True)

    if len(df_win) < 15:
        raise ValueError(f"Không tìm thấy dữ liệu nến M15 quanh thời điểm lệnh cho {base}")

    with ctx.lock:
        cfg = ctx.cfg

    ts_arr = df_win["timestamp"].to_numpy(dtype=np.int64)
    op = df_win["open"].to_numpy(dtype=np.float64)
    hi = df_win["high"].to_numpy(dtype=np.float64)
    lo = df_win["low"].to_numpy(dtype=np.float64)
    cl = df_win["close"].to_numpy(dtype=np.float64)
    vol = df_win["volume"].to_numpy(dtype=np.float64)

    st_val, st_dir, _ = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
    ema200 = pine_ema(cl, cfg.ema200_m15_len)

    tz_shift = 7 * 3600
    disp_start_ms = entry_ts_ms - 70 * tf_ms
    start_i = int(np.searchsorted(ts_arr, disp_start_ms))
    start_i = max(0, min(start_i, max(0, len(cl) - 40)))

    candles, volumes, ema_pts, st_bull_pts, st_bear_pts = [], [], [], [], []
    for i in range(start_i, len(cl)):
        t = int(ts_arr[i] // 1000) + tz_shift
        candles.append({"time": t, "open": float(op[i]), "high": float(hi[i]), "low": float(lo[i]), "close": float(cl[i])})
        is_up = cl[i] >= op[i]
        volumes.append({"time": t, "value": float(vol[i]), "color": "rgba(0, 200, 150, 0.35)" if is_up else "rgba(255, 77, 106, 0.35)"})
        if not np.isnan(ema200[i]):
            ema_pts.append({"time": t, "value": float(ema200[i])})
        if not np.isnan(st_val[i]):
            if st_dir[i] < 0:
                st_bull_pts.append({"time": t, "value": float(st_val[i])})
                st_bear_pts.append({"time": t})
            else:
                st_bear_pts.append({"time": t, "value": float(st_val[i])})
                st_bull_pts.append({"time": t})

    # Snap entry & exit timestamps to nearest candle time in display window
    disp_ts = ts_arr[start_i:]
    ent_snap_i = int(np.argmin(np.abs(disp_ts - entry_ts_ms)))
    ext_snap_i = int(np.argmin(np.abs(disp_ts - exit_ms))) if exit_ts_ms else None
    entry_time = int(disp_ts[ent_snap_i] // 1000) + tz_shift
    exit_time = (int(disp_ts[ext_snap_i] // 1000) + tz_shift) if ext_snap_i is not None else None
    prec, min_move = _price_precision(float(cl[-1]))

    return {
        "symbol": norm_sym,
        "tf": "15m",
        "replay": True,
        "entry_time": entry_time,
        "exit_time": exit_time,
        "meta": {
            "bars": len(candles),
            "latency_ms": int((time.time() - t0) * 1000),
            "source": "TRADE REPLAY · 15M",
            "precision": prec,
            "min_move": min_move,
        },
        "candles": candles,
        "volumes": volumes,
        "ema200": ema_pts,
        "st_bull": st_bull_pts,
        "st_bear": st_bear_pts,
    }


def _build_chart_mini_batch(ctx: DashboardContext, force: bool = False) -> dict[str, Any]:
    """Parallel lightweight M15 batch for 2x2 / 4x2 Multi-Chart Grid across all 8 coins."""
    now = time.time()
    if not force and ctx._mini_batch_cache and (now - ctx._mini_batch_cache[0]) < 15.0:
        return ctx._mini_batch_cache[1]
    t0 = time.time()
    with ctx.lock:
        cfg = ctx.cfg
        syms = list(ctx.valid_symbols) if ctx.valid_symbols else []
        pos_map = {k: dict(v) for k, v in (ctx.state.get("positions") or {}).items()}
        wl_map = {k: dict(v) for k, v in (ctx.state.get("watchlist") or {}).items()}

    tz_shift = 7 * 3600

    def _one(sym: str) -> dict[str, Any]:
        df = _fetch_ohlcv_df(ctx.ex_market, sym, "15m", limit=130, include_open=True)
        if len(df) < 25:
            return {"symbol": sym, "error": "no_data"}
        ts_arr = df["timestamp"].to_numpy(dtype=np.int64)
        op = df["open"].to_numpy(dtype=np.float64)
        hi = df["high"].to_numpy(dtype=np.float64)
        lo = df["low"].to_numpy(dtype=np.float64)
        cl = df["close"].to_numpy(dtype=np.float64)
        st_val, st_dir, _ = pine_supertrend(hi, lo, cl, cfg.st_factor, cfg.st_atr_len)
        start_i = max(0, len(cl) - 96)
        candles, st_bull, st_bear = [], [], []
        for i in range(start_i, len(cl)):
            t = int(ts_arr[i] // 1000) + tz_shift
            candles.append({"time": t, "open": float(op[i]), "high": float(hi[i]), "low": float(lo[i]), "close": float(cl[i])})
            if not np.isnan(st_val[i]):
                if st_dir[i] < 0:
                    st_bull.append({"time": t, "value": float(st_val[i])})
                    st_bear.append({"time": t})
                else:
                    st_bear.append({"time": t, "value": float(st_val[i])})
                    st_bull.append({"time": t})
        chg24 = ((cl[-1] / cl[max(0, len(cl) - 96)]) - 1.0) * 100.0 if cl[max(0, len(cl) - 96)] > 0 else 0.0
        prec, min_move = _price_precision(float(cl[-1]))
        bp = pos_map.get(sym)
        wl = wl_map.get(sym) or {}
        return {
            "symbol": sym,
            "close": float(cl[-1]),
            "chg24_pct": round(float(chg24), 2),
            "st_dir": "BULL" if st_dir[-1] < 0 else "BEAR",
            "precision": prec,
            "min_move": min_move,
            "position": {"side": bp.get("side"), "entry_price": bp.get("entry_price"), "active_sl": bp.get("active_sl")} if bp else None,
            "readiness": wl.get("readiness") or wl.get("score") or None,
            "candles": candles,
            "st_bull": st_bull,
            "st_bear": st_bear,
        }

    futs = [ctx._chart_pool.submit(_one, s) for s in syms]
    items = []
    for f in futs:
        try:
            items.append(f.result())
        except Exception as exc:
            items.append({"error": str(exc)})
    payload = {"items": items, "latency_ms": int((time.time() - t0) * 1000)}
    ctx._mini_batch_cache = (now, payload)
    return payload


def start_dashboard_server(ctx: DashboardContext, host: str = "127.0.0.1", port: int = 8765) -> ThreadingHTTPServer:
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "dashboard.html")

    def _get_cached_static_bytes(path: str, extra_json_patch: dict[str, Any] | None = None) -> tuple[bytes, bytes]:
        mtime = os.path.getmtime(path)
        cache_key = f"{path}|{extra_json_patch}"
        hit = ctx._static_file_cache.get(cache_key)
        if hit is not None and hit[0] == mtime:
            return hit[1], hit[2]
        with open(path, "rb") as f:
            raw = f.read()
        if extra_json_patch is not None:
            data = _orjson.loads(raw) if _orjson is not None else json.loads(raw.decode("utf-8"))
            data.update(extra_json_patch)
            raw = _json_dumps_bytes(data)
        gz = gzip.compress(raw, compresslevel=5)
        ctx._static_file_cache[cache_key] = (mtime, raw, gz)
        return raw, gz

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def _accepts_gzip(self) -> bool:
            return "gzip" in (self.headers.get("Accept-Encoding") or "").lower()

        def _send_bytes(self, code: int, content_type: str, raw: bytes, gz: bytes | None = None) -> None:
            use_gz = self._accepts_gzip() and (gz is not None or len(raw) >= 1024)
            body = (gz if gz is not None else gzip.compress(raw, compresslevel=5)) if use_gz else raw
            try:
                self.send_response(code)
                self.send_header("Content-Type", content_type)
                if use_gz:
                    self.send_header("Content-Encoding", "gzip")
                    self.send_header("Vary", "Accept-Encoding")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            raw = _json_dumps_bytes(payload)
            self._send_bytes(code, "application/json; charset=utf-8", raw)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length", "0") or 0)
            if length <= 0:
                return {}
            body = self.rfile.read(length)
            return _orjson.loads(body) if _orjson is not None else json.loads(body.decode("utf-8"))

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                try:
                    raw, gz = _get_cached_static_bytes(html_path)
                    self._send_bytes(200, "text/html; charset=utf-8", raw, gz)
                except Exception as exc:
                    self._send_json(500, {"error": f"Không đọc được dashboard.html: {exc}"})
                return

            parsed = urlparse(self.path)
            if parsed.path == "/api/status":
                try:
                    payload = _build_status_payload(ctx)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/chart":
                qs = parse_qs(parsed.query)
                sym = (qs.get("symbol", [""])[0] or "").strip()
                tf = (qs.get("tf", ["15m"])[0] or "15m").strip()
                force = (qs.get("force", ["0"])[0] == "1")
                if not sym:
                    sym = ctx.valid_symbols[0] if ctx.valid_symbols else "BTC/USDT:USDT"
                try:
                    payload = _build_chart_payload(ctx, sym, tf=tf, force=force)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/chart_history":
                qs = parse_qs(parsed.query)
                sym = (qs.get("symbol", [""])[0] or "").strip()
                tf = (qs.get("tf", ["15m"])[0] or "15m").strip()
                before_ts = int(float(qs.get("before_ts", ["0"])[0] or 0))
                if not sym or before_ts <= 0:
                    self._send_json(400, {"error": "Thiếu symbol hoặc before_ts"})
                    return
                try:
                    payload = _build_chart_history_payload(ctx, sym, tf, before_ts, bars=1200)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/chart_replay":
                qs = parse_qs(parsed.query)
                sym = (qs.get("symbol", [""])[0] or "").strip()
                try:
                    ent_ms = int(float(qs.get("entry_ts", ["0"])[0] or 0))
                    ext_raw = qs.get("exit_ts", [""])[0]
                    ext_ms = int(float(ext_raw)) if ext_raw else None
                    if not sym or ent_ms <= 0:
                        self._send_json(400, {"error": "Thiếu symbol hoặc entry_ts hợp lệ"})
                        return
                    payload = _build_chart_replay_payload(ctx, sym, ent_ms, ext_ms)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/chart_mini_batch":
                qs = parse_qs(parsed.query)
                force = (qs.get("force", ["0"])[0] == "1")
                try:
                    payload = _build_chart_mini_batch(ctx, force=force)
                    self._send_json(200, payload)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/stats_8y":
                qs = parse_qs(parsed.query)
                lm_q = (qs.get("lm", [""])[0] or "").strip().lower()
                with ctx.lock:
                    cur_lm = bool(getattr(ctx.cfg, "use_lm_filter", False))
                use_lm = (lm_q in ("1", "true", "on")) if lm_q != "" else cur_lm
                base_dir = os.path.dirname(os.path.abspath(__file__))
                p8y_lm = os.path.join(base_dir, "preview_8y_stats_lm.json")
                p8y = p8y_lm if (use_lm and os.path.exists(p8y_lm)) else os.path.join(base_dir, "preview_8y_stats.json")
                if not os.path.exists(p8y):
                    self._send_json(404, {"error": "Chưa có file preview_8y_stats.json"})
                    return
                try:
                    lm_flag = bool(use_lm and os.path.exists(p8y_lm))
                    raw, gz = _get_cached_static_bytes(p8y, extra_json_patch={"lm_enabled": lm_flag})
                    self._send_bytes(200, "application/json; charset=utf-8", raw, gz)
                except Exception as exc:
                    self._send_json(500, {"error": str(exc)})
                return

            if parsed.path == "/api/settings":
                with ctx.lock:
                    cur = strategy_config_to_dict(ctx.cfg)
                self._send_json(200, {
                    "current": cur,
                    "defaults": strategy_config_to_dict(StrategyConfig()),
                    "symbols": ctx.valid_symbols if ctx.valid_symbols else DEFAULT_COINS_16,
                })
                return

            self._send_json(404, {"error": "Not found"})

        def do_POST(self) -> None:
            try:
                body = self._read_json()
            except Exception:
                self._send_json(400, {"error": "JSON không hợp lệ"})
                return

            if self.path == "/api/toggle_lm":
                enabled = bool(body.get("enabled", False))
                try:
                    with ctx.lock:
                        new_cfg = strategy_config_from_dict({"use_lm_filter": enabled}, ctx.cfg)
                        ctx.cfg = new_cfg
                        ctx._chart_cache.clear()
                        save_strategy_config(new_cfg)
                    msg = (
                        "Đã BẬT lọc AI Sniper S9b + TD0.18 (1m + Spot/Perp + Breadth + Funding Cờ Đỏ + sàn TD +0.18R & thống kê chuyển sang chế độ ML)."
                        if enabled
                        else "Đã TẮT lọc AI Sniper S9b (Bot Live & thống kê quay về K6-E5 gốc nguyên trạng TD +0.10R)."
                    )
                    ctx.logger.info(f"[UI] {msg}")
                    self._send_json(200, {
                        "ok": True,
                        "use_lm_filter": enabled,
                        "current": strategy_config_to_dict(new_cfg),
                        "message": msg,
                    })
                except Exception as exc:
                    self._send_json(500, {"error": f"Không đổi được trạng thái ML: {exc}"})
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
                    is_virtual = bool(bp.get("virtual", False)) if bp else False
                    exit_px = 0.0
                    side = bp["side"] if bp else ""
                    if not ctx.runtime.dry_run and not is_virtual:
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
                        qty_pos = float(bp.get("qty") or (qty if not ctx.runtime.dry_run and not is_virtual else 0.0))
                        fee_rate = float(getattr(ctx.cfg, "taker_fee_rate", 0.0006))
                        gross_r = ((exit_px - ep) / ru) if (ru > 0 and side == "long") else (((ep - exit_px) / ru) if ru > 0 else 0.0)
                        fee_r = ((ep + exit_px) * fee_rate / ru) if (ru > 0 and ep > 0 and exit_px > 0) else 0.0
                        net_r = gross_r - fee_r
                        gross_pnl = ((exit_px - ep) * qty_pos) if side == "long" else ((ep - exit_px) * qty_pos)
                        fee_usdt = (ep + exit_px) * qty_pos * fee_rate
                        net_pnl = gross_pnl - fee_usdt
                        ctx.state.setdefault("history", []).append({
                            "symbol": sym,
                            "side": side,
                            "qty": qty_pos,
                            "entry_price": ep,
                            "exit_price": exit_px,
                            "gross_r": round(gross_r, 2),
                            "fee_r": round(fee_r, 2),
                            "r_multiple": round(net_r, 2),
                            "fee_usdt": round(fee_usdt, 2),
                            "net_pnl_usdt": round(net_pnl, 2),
                            "fee_included": True,
                            "reason": "Đóng thủ công từ UI (Ảo)" if is_virtual else "Đóng thủ công từ UI",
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
                    is_virtual = bool(bp.get("virtual", False)) if bp else False
                    lp = None
                    if not ctx.runtime.dry_run and not is_virtual:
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
                    sl_oid = "VIRTUAL_SL" if is_virtual else "DRY_RUN_SL"
                    if not ctx.runtime.dry_run and not is_virtual:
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

            if self.path == "/api/backtest":
                cfg_in = body.get("config") or {}
                only_sym = str(body.get("symbol") or "ALL").strip()
                try:
                    with ctx.lock:
                        base_cfg = ctx.cfg
                    test_cfg = strategy_config_from_dict(cfg_in, base_cfg)
                    syms = ctx.valid_symbols if ctx.valid_symbols else DEFAULT_COINS_16
                    res = run_interactive_backtest(test_cfg, symbols=syms, only_symbol=only_sym)
                    self._send_json(200, res)
                except Exception as exc:
                    ctx.logger.error(f"[UI] Lỗi chạy backtest: {exc}")
                    self._send_json(500, {"error": f"Lỗi chạy backtest: {exc}"})
                return

            if self.path == "/api/settings/apply":
                cfg_in = body.get("config") or {}
                reset = bool(body.get("reset", False))
                try:
                    with ctx.lock:
                        new_cfg = StrategyConfig() if reset else strategy_config_from_dict(cfg_in, ctx.cfg)
                        ctx.cfg = new_cfg
                        ctx._chart_cache.clear()
                        save_strategy_config(new_cfg)
                    msg = "Đã khôi phục thông số mặc định K6-E5 và áp dụng cho Bot Live." if reset else "Đã lưu & áp dụng thông số chiến lược mới cho Bot Live."
                    ctx.logger.info(f"[UI] {msg}")
                    self._send_json(200, {"ok": True, "message": msg, "current": strategy_config_to_dict(new_cfg)})
                except Exception as exc:
                    self._send_json(500, {"error": f"Không lưu được cài đặt: {exc}"})
                return

            self._send_json(404, {"error": "Not found"})

    class _FastHTTPServer(ThreadingHTTPServer):
        allow_reuse_address = True
        daemon_threads = True

    server = _FastHTTPServer((host, port), Handler)
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    return server

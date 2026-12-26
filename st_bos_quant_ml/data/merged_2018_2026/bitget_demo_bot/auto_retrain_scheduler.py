"""
Tự động cập nhật dữ liệu mới & Retrain LM v4 Champion định kỳ hàng tháng (100% Tự động).
- Chạy trên daemon thread nền trong bot_bitget_demo.py, không chặn vòng quét M15.
- Cứ sang tháng mới (từ ngày mùng 2 trở đi) hoặc sau >= 30 ngày kể từ lần retrain gần nhất:
    1. Tải Derivatives + Microflow (Futures CVD + Spot Basis) mới nhất cho 80 coin
    2. Trích xuất lại dataset LM v3/v4 + 32-bar tensor + Cross-Sectional Ranks
    3. Huấn luyện lại LM v4 Champion (Expanding Walk-Forward) + tái tạo preview_8y_stats_lm.json
    4. Hot-reload model mới vào lm_v4_live.py & gửi thông báo Telegram.
"""
from __future__ import annotations

import json
import logging
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

BOT_DIR = Path(__file__).resolve().parent
DATA_DIR = BOT_DIR.parent
DERIV_DIR = DATA_DIR / "derivatives"
SL_AI_DIR = DATA_DIR / "sl_filter_ai"
STATE_PATH = BOT_DIR / "auto_retrain_state.json"
RETRAIN_LOG = BOT_DIR / "auto_retrain.log"


class AutoRetrainScheduler:
    def __init__(
        self,
        logger: logging.Logger,
        notify_fn: Callable[[str], None] | None = None,
        on_reload_fn: Callable[[], None] | None = None,
        interval_days: int = 30,
    ) -> None:
        self.logger = logger
        self.notify_fn = notify_fn
        self.on_reload_fn = on_reload_fn
        self.interval_days = int(interval_days)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._running_job = False
        self._state = self._load_state()

    def _load_state(self) -> dict[str, Any]:
        if STATE_PATH.exists():
            try:
                return json.loads(STATE_PATH.read_text(encoding="utf-8"))
            except Exception:
                pass
        # Initialize baseline to today so it doesn't immediately retrain right after initial setup
        now_utc = datetime.now(timezone.utc)
        st = {
            "last_retrain_utc": now_utc.isoformat(),
            "last_retrain_ym": now_utc.strftime("%Y-%m"),
            "last_status": "READY (Đã huấn luyện LM v4 Champion)",
            "runs": 0,
        }
        self._save_state(st)
        return st

    def _save_state(self, st: dict[str, Any]) -> None:
        try:
            tmp = STATE_PATH.with_suffix(".tmp")
            tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(STATE_PATH)
        except Exception:
            pass

    def status(self) -> dict[str, Any]:
        with self._lock:
            return {
                "running": self._running_job,
                "last_retrain_utc": self._state.get("last_retrain_utc", ""),
                "last_retrain_ym": self._state.get("last_retrain_ym", ""),
                "last_status": self._state.get("last_status", ""),
                "runs": int(self._state.get("runs", 0)),
                "interval_days": self.interval_days,
            }

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._loop, name="AutoRetrainScheduler", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _is_due(self) -> bool:
        now = datetime.now(timezone.utc)
        last_ym = str(self._state.get("last_retrain_ym") or "")
        cur_ym = now.strftime("%Y-%m")
        # Trigger automatically when a new month starts (from day >= 2 so Binance Vision monthly zips are ready)
        if cur_ym != last_ym and now.day >= 2:
            return True
        # Or if >= interval_days since last run
        last_iso = self._state.get("last_retrain_utc")
        if last_iso:
            try:
                last_dt = datetime.fromisoformat(last_iso)
                if (now - last_dt).total_seconds() >= self.interval_days * 86400:
                    return True
            except Exception:
                pass
        return False

    def _run_pipeline(self) -> None:
        with self._lock:
            if self._running_job:
                return
            self._running_job = True
            self._state["last_status"] = "RUNNING (Đang cập nhật dữ liệu & Retrain LM v4...)"
            self._save_state(self._state)

        steps = [
            ("Cập nhật Derivatives 80 coin", DERIV_DIR / "download_derivatives_all80.py"),
            ("Cập nhật External Alpha (Bybit/Deribit)", DERIV_DIR / "download_v5_external_alpha.py"),
            ("Trích xuất Dataset v3 (8Y Memory)", SL_AI_DIR / "extract_80coins_v3.py"),
            ("Trích xuất Dataset v4", SL_AI_DIR / "extract_80coins_v4.py"),
            ("Trích xuất Dataset v5 (Bybit Spread)", SL_AI_DIR / "extract_80coins_v5.py"),
            ("Cập nhật 5m Taker Buy 16 coin Bot", DERIV_DIR / "download_5m_micro_16coins.py"),
            ("Cập nhật 1m Taker Buy 16 coin Bot", DERIV_DIR / "download_1m_micro_16coins.py"),
            ("Huấn luyện ML Surgical Sniper S9b (1m + Spot/Perp + Breadth + TD0.18)", SL_AI_DIR / "train_ml_sniper_s9b.py"),
            ("Huấn luyện ML Trailing Cách 1 (BASE->WIDE)", SL_AI_DIR / "train_ml_dynamic_trail_c1.py"),
        ]

        t0 = time.time()
        self.logger.info("[AUTO-RETRAIN] Bắt đầu chu kỳ tự động cập nhật dữ liệu & huấn luyện lại LM v4...")
        if self.notify_fn:
            self.notify_fn("[AUTO-RETRAIN] Bắt đầu cập nhật dữ liệu tháng mới & retrain LM v4 Champion (chạy nền, bot vẫn giao dịch bình thường).")

        ok_all = True
        failed_step = ""
        try:
            with open(RETRAIN_LOG, "a", encoding="utf-8") as lf:
                lf.write(f"\n=== AUTO-RETRAIN {datetime.now(timezone.utc).isoformat()} ===\n")
                for title, script in steps:
                    if not script.exists():
                        continue
                    lf.write(f"\n--- {title}: {script.name} ---\n")
                    lf.flush()
                    proc = subprocess.run(
                        [sys.executable, str(script)],
                        stdout=lf,
                        stderr=subprocess.STDOUT,
                        timeout=3600,
                    )
                    if proc.returncode != 0:
                        ok_all = False
                        failed_step = f"{title} (exit={proc.returncode})"
                        break
        except Exception as exc:
            ok_all = False
            failed_step = str(exc)

        elapsed_min = (time.time() - t0) / 60.0
        now_utc = datetime.now(timezone.utc)
        with self._lock:
            self._running_job = False
            if ok_all:
                self._state["last_retrain_utc"] = now_utc.isoformat()
                self._state["last_retrain_ym"] = now_utc.strftime("%Y-%m")
                self._state["runs"] = int(self._state.get("runs", 0)) + 1
                self._state["last_status"] = f"OK ({now_utc.strftime('%d/%m/%Y %H:%M')} UTC · {elapsed_min:.1f}p)"
            else:
                self._state["last_status"] = f"ERR tại {failed_step}"
            self._save_state(self._state)

        if ok_all:
            if self.on_reload_fn:
                try:
                    self.on_reload_fn()
                except Exception as exc:
                    self.logger.warning(f"[AUTO-RETRAIN] Lỗi hot-reload model: {exc}")
            msg = f"[AUTO-RETRAIN] Hoàn tất cập nhật dữ liệu & hot-reload LM v4 Champion sau {elapsed_min:.1f} phút!"
            self.logger.info(msg)
            if self.notify_fn:
                self.notify_fn(msg)
        else:
            msg = f"[AUTO-RETRAIN] Thất bại ở bước: {failed_step} (xem auto_retrain.log). Bot vẫn giữ nguyên model cũ."
            self.logger.error(msg)
            if self.notify_fn:
                self.notify_fn(msg)

    def _loop(self) -> None:
        # Check every 60 minutes without blocking the bot
        while not self._stop.wait(3600.0):
            try:
                if self._is_due():
                    self._run_pipeline()
            except Exception as exc:
                self.logger.warning(f"[AUTO-RETRAIN] Lỗi kiểm tra lịch: {exc}")

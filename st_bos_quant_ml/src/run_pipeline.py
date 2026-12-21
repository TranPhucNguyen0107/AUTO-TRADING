"""
Chạy toàn bộ Pipeline 3 năm (Giai đoạn 1 -> 6) chỉ bằng 1 lệnh:
  python src/run_pipeline.py [--skip-download]
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

STEPS = [
    ("Giai đoạn 1: Tải dữ liệu 3 năm 15m (Top 20 Bitget Futures)", "01_download_data.py"),
    ("Giai đoạn 2: Kiểm định Engine 1:1 & Baseline BTC", "02_parity_check.py"),
    ("Giai đoạn 3: Backtest 20 coin & 28 Đặc trưng (Wide + Baseline)", "03_build_dataset.py"),
    ("Giai đoạn 4: Huấn luyện LightGBM Purged Walk-Forward & TreeSHAP", "04_train_walkforward.py"),
    ("Giai đoạn 5–6: Tự học, Chẩn đoán lỗi, Chưng cất Pine v6 & Độ bền", "05_self_learning_loop.py"),
]


def main() -> None:
    skip_dl = "--skip-download" in sys.argv
    for title, script in STEPS:
        if skip_dl and script == "01_download_data.py":
            print(f"[SKIP] {title}")
            continue
        print(f"\n{'='*70}\n>>> {title}\n{'='*70}", flush=True)
        res = subprocess.run([sys.executable, str(SRC / script)], cwd=str(ROOT))
        if res.returncode != 0:
            print(f"[ERROR] Thất bại tại {script} (exit code {res.returncode}).")
            sys.exit(res.returncode)
    print("\n✅ HOÀN TẤT TOÀN BỘ PIPELINE! Khởi động giao diện bằng: streamlit run app.py")


if __name__ == "__main__":
    main()

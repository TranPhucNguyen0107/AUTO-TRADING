# ĐẶC TẢ CHIẾN THUẬT: ST+BOS M15 PRO — CƠ CHẾ F (ALL-WEATHER)

- **Thị trường / Khung:** Crypto USDT-M Futures (Top 20 Bitget) · Khung vào lệnh **M15** · Khóa xu hướng **4H**.
- **Triết lý cốt lõi:** Đánh thuận xu hướng đa khung (không phụ thuộc lọc BTC để khỏi bỏ sót sóng Altcoin), chỉ vào khi phá vỡ cấu trúc có dòng tiền thật từ vùng nén, và gồng sóng lớn không giới hạn TP bằng Trailing Supertrend.

---

## Quy trình Giao dịch (5 Bước)

### Bước 1 — Xác nhận Xu hướng Đa khung (100% Non-Repainting)
- **LONG:** Giá đóng cửa M15 `> EMA(200) M15`, nến 4H đã đóng `> EMA(200) 4H`, và `Supertrend(10, 3.0)` màu **Xanh**.
- **SHORT:** Giá đóng cửa M15 `< EMA(200) M15`, nến 4H đã đóng `< EMA(200) 4H`, và `Supertrend(10, 3.0)` màu **Đỏ**.
- **Đứng ngoài:** Khi M15 và 4H ngược chiều nhau (vùng kẹt giữa 2 đường EMA200).

### Bước 2 — Tín hiệu Phá vỡ Cấu trúc (BOS)
- Xác định đỉnh/đáy cấu trúc bằng **Pivot `(5, 5)`** (5 nến trái / 5 nến phải).
- Chỉ công nhận phá vỡ bằng **giá đóng cửa nến M15** vượt đỉnh/đáy Pivot gần nhất (`Body Break`, chống quét râu).
- Mở khóa giao dịch cả các nhịp BOS tiếp diễn trong cùng pha Supertrend.

### Bước 3 — Bộ lọc Chất lượng Nến & Vùng Nén (3 Điều kiện)
- **Dòng tiền xác nhận:** `Volume >= 1.2x SMA(Volume, 20)` (loại bỏ phá vỡ giả thanh khoản mỏng).
- **Thân nến quyết đoán:** `Thân nến >= 45%` tổng biên độ nến (loại bỏ Doji / nến rút râu từ chối).
- **Không đuổi sóng đã giãn:** `ATR(14) / ATR(50) <= 1.15` (ưu tiên điểm bứt phá thoát vùng nén).

### Bước 4 — Đặt Stop Loss & Giới hạn Rủi ro
- **SL ban đầu:** Đặt ngoài đường `Supertrend(10, 3.0)` cộng thêm đệm `0.10 × ATR(10)`.
- **Trần SL tối đa:** Bỏ qua lệnh nếu khoảng cách SL `> 2.20%` giá coin (chống đu đỉnh/đáy xa Supertrend).
- **Khớp lệnh:** Vào **Market** tại giá mở cửa nến M15 kế tiếp ngay khi nến xác nhận đóng cửa.

### Bước 5 — Quản trị Vị thế & Thoát lệnh (BE + Trailing ST @ 2.0R)
- **Không đặt TP cố định:** Giữ nguyên SL gốc cho tới khi giá đạt mức lãi **`+2.0R`** (tránh bị nhịp hồi sớm quét hòa vốn).
- **Kích hoạt tại `+2.0R`:** Tự động dời SL về hòa vốn (**`Entry`**) và bật **Trailing bám đường Supertrend**.
- **Đóng lệnh:** Tự động chốt lời khi giá đảo chiều cắt qua đường Trailing Supertrend để khai thác trọn sóng lớn (`3R – 10R+`).

---

## Quản trị Vốn & Hiệu suất Kiểm định (8 Năm: 2018 – 2026)

- **Quản trị danh mục chuẩn:** Rủi ro **`0.5% Equity / lệnh`** (thận trọng: `0.25%`), đòn bẩy trần `<= 10x`, tối đa **3 lệnh mở đồng thời** và tối đa **2 lệnh cùng chiều** trên toàn ví.
- **Kết quả Backtest 20 Coin (đã trừ phí `0.04%`/chiều + `2 bps` slippage):**
  - **Tổng 8 năm:** `14.261` lệnh · Win Rate `35.2%` · Profit Factor **`1.126`** · Tổng **`+1.248,8R`**.
  - **Độ ổn định:** **`9/9` năm dương liên tiếp (2018–2026)** — Bull `+418.7R` · Bear `+498.0R` · Sideway `+332.1R`.
  - **Ví chung `$10,000` (`0.5%` Risk, Max 3 lệnh):** Tăng lên **`$207,499`** (CAGR **`+41.0%/năm`**) · Max Drawdown thực tế **`23.9%`**.

---

## Tài liệu Đính kèm
- **Mã nguồn Pine Script v6:** `reports/Strategy_v6_Mechanism_F_AllWeather.pine`
- **Báo cáo chi tiết từng tháng (HTML):** `reports/mechanism_f_monthly_report_2018_2026.html`
- **Bảng số liệu Excel (CSV):** `reports/mechanism_f_monthly_2018_2026.csv`

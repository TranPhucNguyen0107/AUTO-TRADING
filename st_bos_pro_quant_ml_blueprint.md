# BLUEPRINT KỸ THUẬT: BACKTEST ĐA COIN 2 NĂM & ML META-LABELING (ST+BOS PRO)

Tài liệu này là đặc tả kỹ thuật chuẩn định lượng (Quant Blueprint) để triển khai hệ thống **Backtest 24 tháng đa coin (M15/H1)**, **tái tạo 1:1 logic TradingView Pine Script v6 (`Supertrend + BOS Pro [v6]`)**, huấn luyện **Machine Learning (Meta-Labeling + Purged Walk-Forward)** để học từ các lệnh Thắng/Thua, và **chưng cất luật lọc tối ưu** đưa ngược về Pine Script v6.

---

## 1. Kiến trúc thư mục dự án & Quy chuẩn dữ liệu

```text
st_bos_quant_ml/
├── ST_BOS_PRO_ML_BLUEPRINT.md   # File đặc tả gốc này
├── config.py                    # Toàn bộ tham số chiến thuật (khớp 1:1 Pine v6) & danh sách coin
├── requirements.txt             # ccxt, pandas, numpy, pyarrow, lightgbm, scikit-learn, shap, optuna, matplotlib
├── data/
│   ├── raw/                     # Dữ liệu nến 15m gốc 24 tháng dạng .parquet (float32, mỗi coin 1 file)
│   └── processed/               # Bảng lệnh đã gán nhãn Thắng/Thua + 26 cột Feature (.parquet)
├── src/
│   ├── 01_download_data.py      # Tải 24 tháng M15 Futures qua ccxt + làm sạch nến thiếu
│   ├── indicators.py            # Chuẩn hóa toán học TradingView (Wilder RMA ATR/ADX, Supertrend, HTF, Pivot)
│   ├── backtest_engine.py       # Bộ máy khớp lệnh từng nến giống TradingView 1:1
│   ├── 02_parity_check.py       # So khớp lệnh Python với file CSV xuất từ TradingView Strategy Tester
│   ├── 03_build_dataset.py      # Chạy backtest đa coin (chế độ mở rộng) + trích xuất 26 đặc trưng bối cảnh
│   ├── 04_train_walkforward.py  # Huấn luyện LightGBM Meta-Labeling theo Purged Walk-Forward
│   ├── 05_extract_rules.py      # Phân tích SHAP + Cây quyết định nông -> xuất luật lọc cho Pine Script v6
│   └── 06_optuna_robustness.py  # (Tùy chọn) Kiểm tra độ bền tham số (slBufferAtr, retestRatio, swingLen)
└── reports/
    ├── parity_diff.csv          # Báo cáo độ lệch giữa Python và TradingView
    ├── oos_equity_curve.png     # Đường cong vốn Kiểm định mù (Out-of-Sample)
    ├── shap_summary.png         # Biểu đồ Top yếu tố gây thắng/thua
    └── pine_v6_rules.txt        # Luật lọc tối ưu để ghép ngược vào Pine Script v6
```

### Danh sách 16 cặp USDT-M Perpetual đề xuất (Chia 4 nhóm chống thiên lệch)
* **Nhóm Vốn hóa lớn (Xu hướng chuẩn):** `BTC/USDT:USDT`, `ETH/USDT:USDT`, `BNB/USDT:USDT`, `SOL/USDT:USDT`
* **Nhóm Layer 1/2 (Biến động mạnh):** `AVAX/USDT:USDT`, `NEAR/USDT:USDT`, `SUI/USDT:USDT`, `ARB/USDT:USDT`, `OP/USDT:USDT`, `LINK/USDT:USDT`
* **Nhóm Hay đi ngang (Ép ML học cách né Sideway):** `XRP/USDT:USDT`, `ADA/USDT:USDT`, `DOT/USDT:USDT`
* **Nhóm Rút râu / Quét thanh khoản gắt:** `DOGE/USDT:USDT`, `PEPE/USDT:USDT`, `WIF/USDT:USDT` *(nếu cặp nào thiếu lịch sử 2 năm trên Bitget thì tự động fallback sang Binance hoặc thay thế bằng cặp tương đương đủ 24 tháng)*

---

## 2. Tham số chiến thuật nền tảng (`ST+BOS Pro [v6]`)

Toàn bộ cấu hình mặc định trong `config.py` phải khớp tuyệt đối với bản Pine Script v6 đang dùng:

* **Supertrend:** `stAtrLen = 10`, `stFactor = 3.0`
* **Market Structure (BOS):** `swingLen = 5`, `useBodyBreak = True`, `maxBosPerTrend = 1`
* **Entry Execution:** `entryMode = "Pullback Retest"` (tùy chọn `"Market on BOS"`), `retestRatio = 0.0`, `pullbackMaxBars = 8`
* **Bộ lọc nhiễu & Xu hướng:**
  * `useHtfFilter = True`, `htfTf = "60"`, `htfFilterType = "EMA"` (tùy chọn `"Supertrend"`), `htfEmaLen = 200`
  * `useAdxFilter = True`, `adxLen = 14`, `adxMin = 20.0`
  * `useSlCap = True`, `minSlAtr = 0.4`, `maxSlAtr = 3.5`
* **Quản trị vốn & Lệnh (Futures):**
  * `initial_capital = 10000.0`, `riskPct = 1.0`, `maxLeverage = 10.0`, `rrRatio = 2.0`
  * `slBufferAtr = 0.1`, `slMode = "Fixed at Entry ST"` (tùy chọn `"Trailing ST"`), `useBE = False`, `beTriggerRR = 1.0`, `exitOnFlip = False`
  * `commission = 0.0005` (0.05% mỗi chiều), `slippage_bps = 2`, `pyramiding = 0`

---

## 3. Lộ trình 6 Giai đoạn & Cổng kiểm duyệt (Quality Gates)

> **Nguyên tắc bắt buộc:** Triển khai tuần tự từng giai đoạn. Chỉ chuyển sang giai đoạn tiếp theo khi vượt qua **Cổng kiểm duyệt (Pass Gate)**.

| Giai đoạn | Mục tiêu cốt lõi | Cổng kiểm duyệt bắt buộc (Pass Gate) |
| :--- | :--- | :--- |
| **Giai đoạn 1: Data Pipeline** | Tải đúng **24 tháng nến M15** (~70.080 nến/coin) của 16 cặp Futures. Lưu `.parquet` dạng `float32`. | Không trùng timestamp, không có `NaN`, tỷ lệ thiếu nến `< 0.1%`. Mốc thời gian đồng bộ giữa BTC và Altcoin. |
| **Giai đoạn 2: Backtest 1:1 & Parity Check** | Tái tạo chính xác logic `ST+BOS Pro [v6]` trong Python. So khớp với file CSV xuất từ *List of Trades* của TradingView trên `BTCUSDT` 15m. | **Độ khớp số lượng lệnh $\ge 95\%$**, sai lệch giá Entry/SL/TP trung bình `< 0.05%`. *Chưa khớp thì KHÔNG sang Giai đoạn 3.* |
| **Giai đoạn 3: Dataset & Feature Engineering** | Chạy engine trên 16 coin × 24 tháng theo 2 cấu hình: **Baseline Pro** (mốc so sánh) và **Wide Pool** (tắt HTF/ADX/SL Cap, `maxBosPerTrend = 3`) để thu 3.000–8.000 lệnh mẫu + 26 đặc trưng. | Bảng dữ liệu sạch (mỗi dòng = 1 lệnh đã đóng), không `NaN`/`inf`, 26 feature tính tại đúng nến xác nhận (0% lookahead), nhãn `y = 1` nếu `pnl > 0`, ngược lại `0`. |
| **Giai đoạn 4: Huấn luyện ML (Purged Walk-Forward)** | Huấn luyện **LightGBM** dự đoán $P(\text{Win})$ cuốn chiếu: Train 12 tháng $\rightarrow$ Test mù 3 tháng (4 folds phủ kín năm thứ 2). **Purge** toàn bộ lệnh Train có `exit_time >= test_start`. | Trên 12 tháng kiểm định mù (OOS): **Profit Factor $\ge 1.40$** (cao hơn Baseline), **Max Drawdown giảm**, lãi dương ít nhất **3/4 quý**. |
| **Giai đoạn 5: Rút kinh nghiệm (SHAP + Distillation)** | Dùng **SHAP** tìm Top đặc trưng gây thắng/thua. Dùng **Decision Tree nông (`max_depth = 3`)** dịch thành 3–4 luật `if/else` tường minh. Kiểm tra độ bền tham số bằng Optuna. | Bộ 3–4 luật đơn giản vẫn giữ được **$\ge 75\%$ hiệu suất cải thiện** của LightGBM đầy đủ và chạy ổn định trên cả coin Top lẫn Altcoin. |
| **Giai đoạn 6: Đóng gói Pine Script v6 & Forward Test** | Ghép 3–4 luật lọc mới (có công tắc Bật/Tắt) vào `Supertrend + BOS Pro [v6]`. Chạy kiểm chứng TradingView và Paper Trading 30–50 lệnh. | Kết quả TradingView khớp kỳ vọng OOS; trượt giá thực tế không phá vỡ Profit Factor. |

---

## 4. Đặc tả kỹ thuật chính xác (Chống sai lệch với TradingView)

### 4.1. Công thức chỉ báo chuẩn TradingView (`src/indicators.py`)
1. **ATR (`stAtrLen = 10`) & ADX (`adxLen = 14`):**
   * Bắt buộc dùng **Wilder's RMA** (`alpha = 1 / length`, giá trị mồi là SMA của `length` nến đầu tiên). **Không dùng SMA hay EMA chuẩn (`2/(n+1)`).**
2. **Supertrend (`factor = 3.0`, `atrLen = 10`):**
   * `hl2 = (high + low) / 2`
   * `upper = hl2 + factor * atr`, `lower = hl2 - factor * atr`
   * Khóa dải băng:
     * `lower = lower if (lower > prev_lower or prev_close < prev_lower) else prev_lower`
     * `upper = upper if (upper < prev_upper or prev_close > prev_upper) else prev_upper`
   * Chiều xu hướng: `stDir = -1` (Xanh / Bull) khi `close > prev_upper`; `stDir = +1` (Đỏ / Bear) khi `close < prev_lower`.
3. **Lọc khung lớn HTF (`60m`, Non-Repainting):**
   * Resample M15 sang 1H (`label='left'`, `closed='left'`).
   * Tính `ema200` và `stDir` trên 1H, sau đó **`shift(1)` toàn bộ cột 1H** trước khi `merge_asof(..., direction='backward')` về M15.
   * Đảm bảo mọi nến M15 trong khung `14:00–14:45` chỉ đọc dữ liệu của cây nến 1H `13:00` đã đóng cửa hoàn toàn.
4. **Pivot High / Low (`swingLen = 5`):**
   * Đỉnh tại `p = i - 5` chỉ được **xác nhận tại thời điểm nến `i` đóng cửa** khi `high[p]` $\ge$ 5 nến trái (`p-5..p-1`) và $>$ 5 nến phải (`p+1..i`). Tương tự cho `pivotlow`.
   * Nếu tại nến `i` phát hiện Pivot mới, cập nhật `lastSwingHigh`/`lastSwingLow` và reset `swingBroken = False` **trước khi** kiểm tra điều kiện phá BOS của nến `i`.

### 4.2. Thứ tự khớp lệnh từng nến (`src/backtest_engine.py`)
Mô phỏng chính xác `process_orders_on_close = false`, `pyramiding = 0` tại mỗi nến `i`:
1. **Đầu nến & Trong nến `i`:**
   * Khớp lệnh `Market` chờ từ nến `i-1` tại `open[i]` (cộng/trừ slippage).
   * Khớp lệnh `Limit` chờ: Long khớp nếu `low[i] <= pendingEntry` (giá khớp `min(open[i], pendingEntry)`); Short khớp nếu `high[i] >= pendingEntry` (giá khớp `max(open[i], pendingEntry)`).
   * Kiểm tra chạm SL/TP trong nến `i`. **Quy tắc bảo thủ bắt buộc:** Nếu cùng 1 nến chạm cả SL lẫn TP $\rightarrow$ **luôn tính SL trước (thua)**.
   * Phí giao dịch: trừ `0.05%` giá trị danh nghĩa lúc mở và `0.05%` lúc đóng.
2. **Cuối nến `i` (Sau khi nến đóng cửa):**
   * Hủy lệnh Limit chưa khớp nếu: `(i - pendingBar >= 8)` OR Supertrend đảo màu OR giá đã chạm TP dự kiến (`high[i] >= pendingTP` với Long, `low[i] <= pendingTP` với Short).
   * Nếu đang giữ vị thế: cập nhật Breakeven / Trailing ST / Exit on Flip (nếu bật) cho nến `i+1`.
   * Nếu trống lệnh (`position == 0` và không có Limit chờ): kiểm tra tín hiệu `longSignal`/`shortSignal`, tính `_sl = stVal ∓ slBufferAtr * atr`, kiểm tra `SL Cap`, tính `qty = min((equity * riskPct/100) / slDist, (equity * maxLeverage) / plannedEntry)` và đặt lệnh cho nến `i+1`.

### 4.3. Danh sách 26 Đặc trưng (Features) tính tại nến xác nhận `i`
Toàn bộ đặc trưng chỉ sử dụng dữ liệu $\le$ nến `i`:

| Nhóm | Các cột Feature | Mục đích |
| :--- | :--- | :--- |
| **1. Hình thái nến BOS** *(6)* | `body_ratio`, `opp_wick_ratio`, `dir_wick_ratio`, `candle_range_atr`, `bos_break_atr`, `close_pos_in_bar` | Chặn nến rút chân quét thanh khoản (Fakeout/SFP). |
| **2. Khối lượng** *(4)* | `vol_ratio_20`, `vol_zscore_50`, `vol_x_opp_wick`, `prev_3bar_vol_ratio` | Phân biệt dòng tiền đẩy thật vs hấp thụ thanh khoản ngược chiều. |
| **3. Hình học lệnh** *(6)* | `sl_dist_atr`, `sl_dist_pct`, `bos_count_in_trend`, `bars_since_st_flip`, `bars_since_pivot`, `side` | Đo độ rộng SL tối ưu và độ trễ của nhịp sóng. |
| **4. Xu hướng & Đa khung** *(6)* | `adx_14`, `adx_slope_3`, `rsi_14`, `dist_ema200_h1_atr`, `htf_ema_slope`, `htf_aligned`, `atr_pct` | Phân biệt xu hướng khỏe vs ADX ảo trong vùng sideway. |
| **5. Bối cảnh BTC & Giờ** *(4)* | `btc_ret_1h`, `btc_ret_4h`, `btc_htf_aligned`, `hour_sin`, `hour_cos` | Tránh đánh ngược sóng BTC và khung giờ thanh khoản mỏng. |

---

## 5. Bộ 5 Prompt tuần tự cho Antigravity

> Chạy xong và kiểm tra kết quả của từng Prompt trước khi chuyển sang Prompt tiếp theo.

### Prompt 1 — Khởi tạo cấu trúc, Config & Tải dữ liệu 2 năm
```text
Đọc file ST_BOS_PRO_ML_BLUEPRINT.md và thực hiện Giai đoạn 1:
1. Tạo cấu trúc thư mục dự án gồm: config.py, requirements.txt, data/raw/, data/processed/, src/, reports/.
2. Viết config.py chứa danh sách 16 cặp USDT-M Perpetual và toàn bộ tham số mặc định khớp 100% Mục 2 trong Blueprint.
3. Viết src/01_download_data.py dùng ccxt tải đủ 24 tháng dữ liệu OHLCV khung 15m cho cả 16 coin (tự động phân trang, retry khi rate-limit, ép kiểu float32, loại trùng lặp, kiểm tra missing bars) và lưu về data/raw/{symbol}_15m.parquet.
4. Chạy script tải dữ liệu và in bảng kiểm tra chất lượng dữ liệu (số nến, ngày đầu, ngày cuối, % thiếu nến của từng coin).
```

### Prompt 2 — Tái tạo Engine Backtest 1:1 & Kiểm định Parity TradingView
```text
Đọc Mục 4.1 và 4.2 trong ST_BOS_PRO_ML_BLUEPRINT.md và thực hiện Giai đoạn 2:
1. Viết src/indicators.py tính chính xác ATR(10), ADX(14) bằng Wilder's RMA, Supertrend(10,3), HTF 1H Non-Repainting (shift(1) + merge_asof backward), và Pivot High/Low (swingLen=5).
2. Viết src/backtest_engine.py mô phỏng state-machine từng nến giống TradingView 1:1 (quy tắc bảo thủ SL trước TP nếu chạm cả hai, phí 0.05%/chiều, tính Qty theo riskPct & maxLeverage).
3. Viết src/02_parity_check.py để so khớp kết quả Python với file CSV xuất từ TradingView (data/tv_trades.csv) trên BTCUSDT 15m.
4. Chạy test trước trên dữ liệu BTC 15m đã tải ở Giai đoạn 1 và in báo cáo Baseline (Total Trades, Winrate, Profit Factor, Net Profit %, Max Drawdown %, Expectancy R).
```

### Prompt 3 — Tạo tập dữ liệu đa coin & 26 Đặc trưng cho ML
```text
Thực hiện Giai đoạn 3 (src/03_build_dataset.py) theo Mục 4.3 của ST_BOS_PRO_ML_BLUEPRINT.md:
1. Chạy backtest trên toàn bộ 16 coin trong 24 tháng với 2 kịch bản và so sánh kết quả tổng hợp:
   - Kịch bản A (Baseline Pro): Giữ nguyên config mặc định.
   - Kịch bản B (ML Candidate Pool): Tắt useHtfFilter, useAdxFilter, useSlCap và đặt maxBosPerTrend=3.
2. Tại đúng cây nến xác nhận (confirm_bar_idx) của từng lệnh trong Kịch bản B, tính đầy đủ 26 đặc trưng KHÔNG nhìn tương lai (bao gồm cả đồng bộ timestamp với BTC 15m/1H).
3. Gán nhãn y = 1 nếu pnl > 0 (thắng ròng sau phí), y = 0 nếu pnl <= 0.
4. Lưu ra data/processed/ml_trades_dataset.parquet và in báo cáo thống kê (tổng số lệnh, Winrate gốc, Profit Factor gốc, số lệnh theo từng coin/quý, kiểm tra 0 NaN/inf).
```

### Prompt 4 — Huấn luyện LightGBM theo Purged Walk-Forward
```text
Thực hiện Giai đoạn 4 (src/04_train_walkforward.py) theo ST_BOS_PRO_ML_BLUEPRINT.md:
1. Đọc data/processed/ml_trades_dataset.parquet, sắp xếp nghiêm ngặt theo confirm_time.
2. Chia Purged Walk-Forward cuốn chiếu trên tất cả các coin cùng lúc (Train 12 tháng -> Test mù 3 tháng, trượt 3 tháng qua toàn bộ năm thứ 2). Bắt buộc purge các lệnh Train có exit_time >= thời điểm bắt đầu tập Test.
3. Huấn luyện LightGBM Classifier kiểm soát Overfitting (max_depth=4, num_leaves=12, min_child_samples=50, learning_rate=0.03, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0, reg_lambda=5.0).
4. Trên 12 tháng Out-of-Sample (OOS): so sánh trực diện (1) Bản Wide Pool, (2) Bản Baseline Pro, và (3) Bản ML Filtered theo từng quý (Q1..Q4) và từng nhóm coin. Vẽ biểu đồ đường cong vốn lưu về reports/oos_equity_curve.png.
```

### Prompt 5 — Giải mã SHAP, Chưng cất luật cho Pine Script v6 & Kiểm tra độ bền
```text
Thực hiện Giai đoạn 5 (src/05_extract_rules.py và src/06_optuna_robustness.py) theo ST_BOS_PRO_ML_BLUEPRINT.md:
1. Trong src/05_extract_rules.py:
   - Tính SHAP trên LightGBM, lưu reports/shap_summary.png, in Top 10 đặc trưng ảnh hưởng mạnh nhất và chiều tác động.
   - Huấn luyện DecisionTreeClassifier nông (max_depth=3, min_samples_leaf=80) để chưng cất ra 3-4 điều kiện lọc if/else tường minh, lưu vào reports/pine_v6_rules.txt.
   - Kiểm chứng lại 3-4 luật if/else này trên 12 tháng OOS và so sánh với Baseline Pro và LightGBM đầy đủ.
2. Trong src/06_optuna_robustness.py:
   - Kiểm tra độ nhạy của slBufferAtr ([0.1..0.5]), retestRatio ([0.0, 0.2, 0.4]), swingLen ([3..6]) để tìm vùng tham số ổn định trên Walk-Forward.
3. Xuất báo cáo khuyến nghị cuối cùng bằng tiếng Việt để ghép ngược vào Pine Script v6.
```

---

## 6. Tiêu chí nghiệm thu trước khi đưa vào thực chiến

1. **Đủ mẫu thống kê:** Trên 12 tháng kiểm định mù (OOS) của 16 coin, sau khi lọc vẫn còn tối thiểu **300–500 lệnh**.
2. **Ổn định theo thời gian:** Có lãi dương ở ít nhất **3/4 quý** (quý còn lại nếu lỗ phải `< 5%`).
3. **Không phụ thuộc 1–2 coin ăn may:** Loại bỏ 2 coin lãi cao nhất trong rổ 16 coin, 14 coin còn lại vẫn giữ **Profit Factor $\ge 1.30$**.
4. **Ý nghĩa hành động giá rõ ràng:** Các luật SHAP/Decision Tree rút ra phải giải thích được bằng logic thị trường (râu rút chân, độ rộng SL, đồng pha BTC/HTF), loại bỏ hoàn toàn các luật vô nghĩa do nhiễu.
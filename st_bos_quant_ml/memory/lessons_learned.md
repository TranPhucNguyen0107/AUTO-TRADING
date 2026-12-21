# SỔ TAY KINH NGHIỆM TỰ HỌC (ST+BOS PRO - 3 NĂM)

## Gen 1: Đồng pha HTF 1H (EMA200) — `KEEP`
- **Cơ chế Price Action:** Loại bỏ các cú phá BOS ngược xu hướng khung lớn 1H (thường là nhịp hồi kỹ thuật).
- **Biểu thức Pine:** `htfBullOk / htfBearOk`
- **Kết quả Walk-Forward 12T:** 4212 lệnh | WR `34.4%` | PF `0.948` | DD `147.2%`
- **Bài học rút ra:** ĐẠT: Cải thiện PF thêm +0.021 (WR +0.58%) với 4212 lệnh OOS -> Giữ lại vào bộ luật.

## Gen 2: Chỉ đánh BOS đầu pha (maxBosPerTrend = 1) — `KEEP`
- **Cơ chế Price Action:** Tránh FOMO ở nhịp phá vỡ thứ 2–3 khi động lượng đã cạn.
- **Biểu thức Pine:** `bosCountInTrend <= 1`
- **Kết quả Walk-Forward 12T:** 5294 lệnh | WR `34.66%` | PF `0.955` | DD `128.36%`
- **Bài học rút ra:** ĐẠT: Cải thiện PF thêm +0.028 (WR +0.84%) với 5294 lệnh OOS -> Giữ lại vào bộ luật.

## Gen 3: Chặn nến rút râu ngược (opp_wick_ratio <= 0.35 & body_ratio >= 0.40) — `DISCARD`
- **Cơ chế Price Action:** Nến phá BOS có thân đặc, ít râu ngược thể hiện phe thắng kiểm soát hoàn toàn, né SFP/Fakeout.
- **Biểu thức Pine:** `oppWickRatio <= 0.35 and bodyRatio >= 0.40`
- **Kết quả Walk-Forward 12T:** 5888 lệnh | WR `33.03%` | PF `0.889` | DD `385.54%`
- **Bài học rút ra:** LOẠI: Thay đổi PF -0.038 (WR -0.79%, 5888 lệnh) chưa đủ tạo lợi thế bền vững -> Không thêm để tránh lọc thừa.

## Gen 4: Lọc xu hướng khỏe (ADX >= 20 & ADX đang dốc lên) — `DISCARD`
- **Cơ chế Price Action:** Tránh ADX ảo đang suy yếu sau khi sóng đã kết thúc.
- **Biểu thức Pine:** `adxVal >= 20 and adxVal >= adxVal[3]`
- **Kết quả Walk-Forward 12T:** 3000 lệnh | WR `33.93%` | PF `0.935` | DD `128.56%`
- **Bài học rút ra:** LOẠI: Thay đổi PF +0.008 (WR +0.11%, 3000 lệnh) chưa đủ tạo lợi thế bền vững -> Không thêm để tránh lọc thừa.

## Gen 5: Đồng pha xu hướng 1H của BTC — `KEEP`
- **Cơ chế Price Action:** Altcoin phá BOS nhưng ngược chiều BTC 1H rất dễ bị quét SL theo biến động BTC.
- **Biểu thức Pine:** `btcHtfAligned (BTC close[1] > BTC EMA200[1] cho Long)`
- **Kết quả Walk-Forward 12T:** 4210 lệnh | WR `34.73%` | PF `0.957` | DD `133.02%`
- **Bài học rút ra:** ĐẠT: Cải thiện PF thêm +0.030 (WR +0.91%) với 4210 lệnh OOS -> Giữ lại vào bộ luật.

## Gen 6: Chuẩn hóa độ rộng SL (0.6 <= sl_dist_atr <= 3.0) — `DISCARD`
- **Cơ chế Price Action:** SL < 0.6 ATR quá sát dễ bị nhiễu quét; SL > 3.0 ATR là đu đỉnh/đáy quá xa đường Supertrend.
- **Biểu thức Pine:** `slDist >= atr * 0.6 and slDist <= atr * 3.0`
- **Kết quả Walk-Forward 12T:** 3749 lệnh | WR `33.93%` | PF `0.934` | DD `165.51%`
- **Bài học rút ra:** LOẠI: Thay đổi PF +0.007 (WR +0.11%, 3749 lệnh) chưa đủ tạo lợi thế bền vững -> Không thêm để tránh lọc thừa.

## Gen 7: Khối lượng xác nhận (vol_ratio_20 >= 0.8 & vol_x_opp_wick <= 0.6) — `DISCARD`
- **Cơ chế Price Action:** Đảm bảo có dòng tiền đẩy thật khi phá BOS, không bị hấp thụ thanh khoản ngược chiều.
- **Biểu thức Pine:** `volRatio20 >= 0.8 and (volRatio20 * oppWickRatio) <= 0.6`
- **Kết quả Walk-Forward 12T:** 4273 lệnh | WR `33.75%` | PF `0.91` | DD `245.89%`
- **Bài học rút ra:** LOẠI: Thay đổi PF -0.017 (WR -0.07%, 4273 lệnh) chưa đủ tạo lợi thế bền vững -> Không thêm để tránh lọc thừa.

## Gen 8: Tổ hợp luật tự học (H5_BTC_REGIME_SYNC + H2_FIRST_BOS_ONLY + H1_HTF_ALIGNED) — `FINAL_CANDIDATE`
- **Cơ chế Price Action:** Kết hợp các luật lọc vượt qua cổng Walk-Forward OOS mà vẫn giữ đủ mẫu thống kê.
- **Biểu thức Pine:** `btcHtfAligned (BTC close[1] > BTC EMA200[1] cho Long) and bosCountInTrend <= 1 and htfBullOk / htfBearOk`
- **Kết quả Walk-Forward 12T:** 1918 lệnh | WR `34.93%` | PF `0.966` | DD `89.59%`
- **Bài học rút ra:** Tổ hợp 3 luật đạt PF=0.966 (WR=34.93%) trên 12T Walk-Forward và PF=1.016 (WR=36.65%) trên 6T Blind Vault.

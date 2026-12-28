# BÁO CÁO KỸ THUẬT HUẤN LUYỆN MÔ HÌNH
## Hệ thống giám sát và phân loại tiếng ồn đô thị (**UrbanNoise AI**)

> **Mục đích tài liệu:** Báo cáo tổng hợp quy trình, cơ sở lý thuyết, kỹ thuật huấn luyện, thiết kế thực nghiệm và kết quả đánh giá phục vụ **học phần Học máy (Machine Learning)**.

---

## 1. Phát biểu bài toán & Dữ liệu thực nghiệm

### 1.1. Bài toán
- **Loại bài toán:** Phân loại đa lớp có giám sát (*Supervised Multi-class Classification*) trên tín hiệu âm thanh môi trường đô thị.
- **Đầu vào:** Đoạn âm thanh môi trường dài tối đa 4 giây (chuẩn hóa về `22.050 Hz`, đơn kênh Mono, `88.200` mẫu).
- **Đầu ra:** Phân phối xác suất qua 10 lớp tiếng ồn đô thị (kèm nhãn từ chối `unknown` khi độ tin cậy thấp hơn ngưỡng hiệu chuẩn).

### 1.2. Bộ dữ liệu UrbanSound8K
| Thuộc tính | Giá trị |
|---|---|
| Tổng số mẫu | **8.732** đoạn âm thanh (0 file thiếu/lỗi) |
| Số lớp | **10 lớp** (`air_conditioner`, `car_horn`, `children_playing`, `dog_bark`, `drilling`, `engine_idling`, `gun_shot`, `jackhammer`, `siren`, `street_music`) |
| Mất cân bằng lớp | Có — 8 lớp ~929–1.000 mẫu; `car_horn` (429 mẫu), `gun_shot` (374 mẫu) |
| Thời lượng | Trung bình `3,61s`, trung vị `4,00s` |
| Tần số lấy mẫu gốc | Đa dạng: `44.100 Hz` (5.370), `48.000 Hz` (2.502), `96.000 Hz` (610), `24.000 Hz` (82), `16.000 Hz` (45), `22.050 Hz` (44), … |
| Cấu trúc chia dữ liệu | **10 Fold chính thức** (806–990 mẫu/fold) đảm bảo các lát cắt từ cùng 1 file ghi âm gốc **không nằm chung** giữa tập huấn luyện và tập kiểm thử |

### 1.3. Nguyên tắc chống rò rỉ dữ liệu (*Zero Data Leakage*)
1. **Tuân thủ nghiêm ngặt 10 Fold chính thức** (Group-based CV theo nguồn ghi âm gốc — tránh lỗi chia ngẫu nhiên `train_test_split` gây Acc ảo 95–98%).
2. **Chuẩn hóa chỉ tính trên tập `train` của từng fold**: `mean`/`std` của Log-Mel và `StandardScaler` của vector đặc trưng âm học không chạm vào `val`/`test`.
3. **Báo cáo cả 2 chỉ số tổng hợp:** `Mean ± Std` qua 10 fold và `Out-Of-Fold (OOF)` trên toàn bộ 8.732 mẫu.

---

## 2. Quy trình tiền xử lý & Trích xuất đặc trưng

- **Chuẩn hóa tín hiệu:** Mono → Resample về `22.050 Hz` bằng `scipy.signal.resample_poly` → cắt/zero-pad `4,0s` (`88.200` mẫu).
- **V1 — Log-Mel 1 kênh `(1, 128, 173)`:** `n_fft = 2048`, `hop_length = 512`, 128 Mel (`0–11.025 Hz`, `slaney`), `top_db = 80`.
- **V2 — Multi-Resolution Log-Mel 3 kênh `(3, 128, 173)`:** `n_fft = [512, 1024, 2048]`, `hop_length = 512`, **`pad_mode="reflect"`** (khớp Librosa vs GPU sai số tối đa **`0,00026 dB`**, giảm từ `23,14 dB` ở V1).
- **V2 — Vector 100 đặc trưng âm học (khôi phục độ lớn tuyệt đối):**
  - MFCC (40 × mean/std) = **80**
  - Spectral Centroid (mean/std) = **2**
  - Spectral Bandwidth (mean/std) = **2**
  - Spectral Rolloff 85% (mean/std) = **2**
  - Spectral Flatness (mean/std) = **2**
  - Zero-Crossing Rate (mean/std) = **2**
  - RMS Energy (mean, std, max, p90) = **4**
  - Band Log-Power không chuẩn hóa (Low <250Hz, Mid 250–2kHz, High ≥2kHz; mean/std) = **6**

---

## 3. Kiến trúc mô hình

| Phiên bản | Mô hình | Kiến trúc | Params | Checkpoint |
|---|---|---|---:|---:|
| V1 | `UrbanCNN` | 4 khối Conv2D + Dual Avg/Max Pooling | 1,31M | 5,01 MB |
| V1 | `UrbanCRNN` | Conv2D + BiGRU 2 lớp + Temporal Attention | 2,00M | 7,66 MB |
| V1 | `UrbanResNet18` | ResNet18 pretrained ImageNet (`conv1` 3→1 kênh) | 11,44M | 43,70 MB |
| V2 | `UrbanResNet18_V2` | ResNet18 (3-ch Multi-Res) + Acoustic MLP (100→256→192) | 11,65M | 44,51 MB |
| V2 | `UrbanEffNetB0_V2` | EfficientNet-B0 (3-ch Multi-Res) + Acoustic MLP (100→256→192) | **4,97M** | **19,24 MB** |
| V2 | `Ensemble_V2` | Soft Voting (`ResNet18_V2` + `EffNetB0_V2`) | 16,61M | 63,75 MB |

---

## 4. Kỹ thuật huấn luyện & Tối ưu hóa

- **Augmentation:**
  - V1: WaveNoise (SNR 10–25 dB) + Time Shift + Gain + SpecAugment + Mixup (`α=0.4, p=0.5`).
  - V2 (theo kết quả Ablation): **SpecAugment vectorized trên GPU** (2 freq mask ≤18, 2 time mask ≤22, `p=0.75`) + dịch vòng `±14` khung + Gaussian noise nhẹ (`σ=0.05`) trên nhánh âm học.
- **Chiến lược chia fold:** V1 `8 train / 1 val / 1 test` (early stop `patience=10`) → V2 `9 train / 1 test` (cố định `45 epoch` + **EMA `decay=0.992`**).
- **Optimizer & Regularization:** `AdamW`, Warmup + Cosine Annealing LR, Weight Decay (`1e-4` V1 / `2e-4` V2), Label Smoothing `0.05`, Gradient Clipping `2.0`, Mixed Precision AMP FP16.
- **Ngưỡng từ chối `unknown`:**
  - V1 `UrbanResNet18`: `τ = 0.55` (Coverage `85,55%`, Selective Acc `85,84%`).
  - V2 `Ensemble_V2`: `τ = 0.59` (Coverage `85,10%`, **Selective Acc `90,03%`**).

---

## 5. Bảng kết quả Benchmark (Official 10-Fold CV)

| Phiên bản | Mô hình | Params | Mean Acc (±Std) | **OOF Acc** | OOF Prec | OOF Rec | **OOF Macro-F1** | CPU (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| V1 | `UrbanCRNN` | 2,00M | 76,60% ± 4,51% | 76,56% | 78,46% | 78,48% | 78,10% | 25,01 |
| V1 | `UrbanCNN` | 1,31M | 78,33% ± 4,72% | 78,37% | 79,99% | 80,23% | 79,72% | 19,67 |
| V1 | `UrbanResNet18` | 11,44M | 79,19% ± 4,18% | 79,28% | 81,25% | 81,10% | 80,69% | 17,40 |
| V2 | `UrbanResNet18_V2` | 11,65M | 80,25% ± 4,54% | 80,30% | 81,94% | 82,24% | 81,65% | 18,57 |
| V2 | **`UrbanEffNetB0_V2`** | **4,97M** | 82,35% ± 4,78% | **82,43%** | 84,16% | 84,11% | **83,77%** | 20,14 |
| V2 | **`Ensemble_V2`** | 16,61M | **82,87% ± 4,71%** | **82,95%** | **84,60%** | **84,54%** | **84,21%** | 38,71 |

### Ablation Study (V1 — 3 fold `[1, 5, 10]`, `UrbanResNet18`)
- Hướng A (Augmentation): `A0_NoAug` `81,63%` | **`A1_SpecAugOnly` `82,86%`** | `A2_WaveNoiseShiftOnly` `81,30%` | `A3_FullAug_WaveSpecMixup` `81,30%`.
- Hướng B (Feature Fusion): `B0_MelOnly` `81,30%` | `B1_Mel_Plus_MFCC` `80,61%` | `B2_Mel_Plus_SpectralRMS` `83,42%` | **`B3_Mel_FullAcousticFusion` `85,94%` (+4,64% Acc / +4,06% F1)**.

---

## 6. Kết luận & Hướng phát triển (V3)
- Cải tiến V2 giúp tăng OOF Accuracy **`+3,67%`** (từ `79,28%` lên `82,95%`), đặc biệt mạnh ở các lớp khó (`jackhammer` **+8,61%**, `engine_idling` **+7,59%**, `children_playing` **+5,77%**, `drilling` **+4,66%**, `air_conditioner` **+3,90%**).
- **Hạn chế:** chưa đại diện đầy đủ âm thanh Việt Nam, backbone vẫn pretrain trên ImageNet thay vì AudioSet, bài toán đơn nhãn, và *confidence* không phải `dB(A)`.
- **Hướng V3:** Fine-tune backbone audio-pretrained trên **AudioSet** (`PANNs Cnn14`, `AST`, `BEATs`) kết hợp Acoustic Fusion.

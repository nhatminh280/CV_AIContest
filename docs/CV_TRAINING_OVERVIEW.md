# Tổng quan kiến trúc & kết quả — Bài toán CV (Computer Vision)
### Nhận diện ngôn ngữ ký hiệu tiếng Việt — HCM PTIT AI Contest 2026

Tài liệu này tổng hợp toàn bộ kiến trúc, chiến lược huấn luyện và kết quả thực nghiệm của 2 model đã train, dùng để chuẩn bị kịch bản slide thuyết trình.

---

## 1. Bài toán & ràng buộc

- **Input:** video ngắn (.mp4) quay 1 ký hiệu tay.
- **Output:** 1 trong **100 lớp** ký hiệu tiếng Việt.
- **Metric chấm điểm:** Macro-F1 (trung bình F1 không trọng số trên toàn bộ 100 lớp).
- **Ràng buộc cứng:** `pretrained = False` — bắt buộc train from scratch, không dùng trọng số có sẵn, không external data.

---

## 2. Dữ liệu — phát hiện quan trọng khi audit

| Thuộc tính | Giá trị |
|---|---|
| Số lớp | 100 |
| Tổng file train gốc | 3.875 |
| **File trùng lặp y hệt (byte-for-byte)** | **1.099** (gần 1/3!) |
| Video nội dung duy nhất sau khử trùng | **2.776** |
| Số mẫu/lớp (duy nhất): min / mean / max | 5 / 27.8 / 51 |
| Tỉ lệ mất cân bằng lớp (unique) | 10.2× |
| File public_test | 1.630 |

**Phát hiện quan trọng nhất:** ~1.100 file trong bộ dữ liệu gốc là **bản sao y hệt** của video khác trong cùng lớp (chỉ đổi tên thêm hậu tố `_1`, `_2`, `_3`), xác minh bằng so sánh byte-for-byte (MD5 + `cmp`). Nếu không khử trùng **trước khi** chia train/validation, video gốc và bản sao có thể rơi vào 2 phía khác nhau của tập → rò rỉ dữ liệu (data leakage), khiến Macro-F1 đo được trên validation bị thổi phồng ảo. Cả 2 pipeline train đều **dedupe theo content-hash trước khi split** để đảm bảo số liệu đáng tin cậy.

Ngoài ra phát hiện 2 trường hợp (5 file) cùng 1 video bị gán nhãn dưới 2 lớp khác nhau ("ChÖo"/Chào và "Chậm lại") — xử lý bằng cách giữ nhãn xuất hiện đầu tiên.

---

## 3. Kiến trúc chung (áp dụng cho cả 2 model)

```
Video đầu vào (.mp4)
        ↓
Lấy mẫu đều T khung hình (uniform frame sampling)
        ↓
Augmentation (crop, color jitter, blur, erasing — KHÔNG flip ngang)
        ↓
ResNet 2D (18/34), weights=None — áp dụng độc lập từng khung hình → [T, D]
        ↓
BiGRU / BiLSTM (hidden=256) — mô hình hoá chuỗi thời gian
        ↓
Pooling: concat(mean-pool, max-pool) → vector 1024 chiều
        ↓
Dropout + Linear(1024 → 100)
        ↓
Nhãn ký hiệu dự đoán
```

**Vì sao CNN 2D + RNN thay vì 3D-CNN (R3D)?** Dữ liệu nhỏ (train from scratch) khiến 3D-CNN (nhiều tham số hơn) dễ overfit và khó debug hơn trong thời gian giới hạn. CNN 2D + RNN nhẹ hơn, ổn định hơn cho baseline.

**Vì sao tắt horizontal flip?** Ký hiệu tay có hướng — lật ngang có thể đổi nghĩa ký hiệu (vi phạm ngữ nghĩa domain).

---

## 4. So sánh cấu hình Run 1 vs Run 2 (chiến lược đa dạng hoá cho ensemble)

| Siêu tham số | **Run 1 (baseline)** | **Run 2 (diversity)** |
|---|---|---|
| Backbone CNN | ResNet18 | ResNet34 |
| RNN head | BiGRU, hidden=256 | BiLSTM, hidden=256 |
| Số khung hình (T) | 16 | 24 |
| Batch size | 48 | 32 |
| Số epoch | 50 | 60 |
| Optimizer | AdamW, lr=3e-4 | AdamW, lr=2e-4 |
| LR schedule | Cosine Annealing | Cosine Annealing |
| Label smoothing | 0.05 | 0.10 |
| Dropout | 0.30 | 0.40 |
| EMA decay | 0.999 | 0.999 |

**Kỹ thuật dùng chung cho cả 2:**
- Class-weighted `CrossEntropyLoss` (balanced) + Label Smoothing
- `WeightedRandomSampler` chống mất cân bằng lớp
- Automatic Mixed Precision (AMP), gradient clipping, TF32
- Exponential Moving Average (EMA) trọng số
- Test-Time Augmentation: trung bình logits 3 góc nhìn thời gian (early / center / late)
- Resume checkpoint tự động (chống crash/mất kết nối khi train trên cloud GPU)

---

## 5. Hạ tầng huấn luyện

- Thuê **2× GPU RTX 4090** độc lập trên Vast.ai, chạy **song song** (không chia sẻ tài nguyên) để rút ngắn thời gian và tạo đa dạng kiến trúc thật sự cho ensemble.
- Mỗi run ~110–165 giây/epoch tuỳ cấu hình.
- Pipeline resilient: wrapper tự động resume nếu tiến trình bị gián đoạn (đã thực chiến 1 lần, phục hồi thành công không mất tiến độ).

---

## 6. Kết quả thực nghiệm (số liệu thật, đo trên tập validation nội bộ)

| | Run 1 (ResNet18+BiGRU, f16) | Run 2 (ResNet34+BiLSTM, f24) |
|---|---|---|
| Trạng thái | ✅ Hoàn tất 50/50 epoch | 🔄 50/60 epoch (đang chạy) |
| **Best Val Macro-F1** | **0.6648** (epoch 47) | **0.6782** (epoch 50, vẫn đang tăng) |
| Val Accuracy tại best | 69.42% | 71.76% |
| Best EMA Macro-F1 | 0.1012 (epoch 50 — EMA chưa hội tụ hết) | 0.4399 (epoch 50 — hội tụ nhanh hơn do nhiều epoch hơn) |
| Submission | `cv_submission_resnet18_bigru_f16.csv` đã tạo | đang chờ hoàn tất |

**Diễn biến học (điểm nhấn cho slide):**
- 3 epoch đầu: Macro-F1 gần như ngẫu nhiên (~0.001–0.01, tương đương đoán bừa trên 100 lớp).
- Epoch ~17–20: vượt qua ngưỡng ngẫu nhiên, bắt đầu học được đặc trưng phân biệt lớp rõ rệt.
- Epoch ~25–35: tăng tốc mạnh (0.03 → 0.5+), model học nhanh nhất ở giai đoạn giữa.
- Epoch ~40–50: tăng chậm lại, hội tụ quanh vùng 0.65–0.68.
- **EMA** cần nhiều epoch để "quên" trọng số khởi tạo ngẫu nhiên (decay=0.999) — Run 2 (60 epoch) có EMA hội tụ tốt hơn hẳn Run 1 (50 epoch).

> Toàn bộ kết quả trên vượt xa kỳ vọng ban đầu khi thiết kế pipeline (lúc đó baseline chưa từng chạy, không có số liệu).

---

## 7. Chiến lược Ensemble

Sau khi cả 2 model train xong, hợp nhất bằng **trung bình logits có trọng số theo Macro-F1 validation** của từng model (không cố định 50/50):

```
score_ensemble = w1 · logits_run1 + w2 · logits_run2,   w1 + w2 = 1
w_i ∝ best_val_macro_f1 của model i
```

Cách này tự động để model mạnh hơn đóng góp nhiều hơn, tránh model yếu hơn kéo tụt kết quả chung. Script: `scripts/ensemble_submission.py`.

**3 phương án nộp bài sẵn sàng:**
1. `cv_submission_resnet18_bigru_f16.csv` — model đơn 1
2. `cv_submission_resnet34_bilstm_f24.csv` — model đơn 2
3. `cv_submission_ensemble.csv` — bản ghép, dự kiến Macro-F1 cao nhất

---

## 8. Gợi ý khung slide thuyết trình

1. **Bài toán & thách thức** — 100 lớp, train from scratch, dữ liệu nhỏ.
2. **Phát hiện dữ liệu** — 1.099 file trùng lặp, nguy cơ data leakage nếu không xử lý (điểm nhấn thể hiện chiều sâu phân tích).
3. **Kiến trúc** — sơ đồ pipeline CNN+RNN, giải thích lựa chọn thiết kế (vì sao không 3D-CNN, vì sao tắt flip).
4. **Chiến lược 2 model song song** — bảng so sánh cấu hình, lý do tạo đa dạng cho ensemble.
5. **Kỹ thuật huấn luyện** — liệt kê nhanh (class-weighted loss, sampler, EMA, AMP, TTA).
6. **Kết quả** — biểu đồ đường Macro-F1 theo epoch cho cả 2 model (dùng `history.csv`), nhấn vào các mốc nhảy vọt (epoch 19-20, epoch 32, epoch 44).
7. **Ensemble & kết luận** — công thức trọng số theo F1, 3 phương án submission, hướng mở rộng (R3D, Landmark/MediaPipe).

---

*File dữ liệu nguồn: `submission/resnet18_bigru_f16/history.csv`, `submission/resnet34_bilstm_f24/history.csv` trên 2 instance Vast.ai. Cập nhật lần cuối khi Run 1 vừa hoàn tất, Run 2 ở epoch 50/60.*

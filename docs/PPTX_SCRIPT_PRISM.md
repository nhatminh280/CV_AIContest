# HCM PTIT AI Contest 2026 — Computer Vision
## Đội AI26-09 · ITMC_Alpha_version

---

# Bài toán

- Nhận diện ngôn ngữ ký hiệu tiếng Việt từ video
- Input: 1 video .mp4 → Output: 1/100 lớp
- Metric: Macro-F1
- Ràng buộc: train from scratch, không pretrained

---

# Phát hiện dữ liệu: trùng lặp

- 3.875 video train gốc
- 1.099 video (28%) là bản sao y hệt (content-hash)
- Còn lại 2.776 video thật, 100 lớp
- Khử trùng trước khi chia tập → tránh rò rỉ dữ liệu

---

# Kiến trúc mô hình

- ResNet (18/34), weights=None → đặc trưng từng khung hình
- BiGRU / BiLSTM → mô hình hoá chuỗi thời gian
- Pooling: mean + max → Linear → 100 lớp
- Tắt lật ngang: ký hiệu tay có hướng

---

# 2 mô hình đa dạng hoá

| Model | Backbone | RNN | Khung hình |
|---|---|---|---|
| 1 | ResNet18 | BiGRU | 16 |
| 2 | ResNet34 | BiLSTM | 24 |

- Khác kiến trúc → mắc lỗi khác nhau → ensemble mạnh hơn

---

# Kỹ thuật huấn luyện

- Class-weighted loss + Label Smoothing + WeightedRandomSampler
- AdamW + Cosine LR + EMA + AMP
- TTA: 3 góc nhìn thời gian (đầu/giữa/cuối)
- Warm-start fine-tune: nạp lại trọng số tốt + chu kỳ LR mới

---

# Ensemble

- Trung bình logits có trọng số theo Macro-F1 validation
- Model tốt hơn đóng góp nhiều hơn

---

# 2 lỗi kỹ thuật quyết định điểm số

**1. Chọn sai checkpoint**
- EMA chưa hội tụ (0.06) bị chọn thay vì gốc (0.66)
- Sửa: so Macro-F1 thật trước khi chọn

**2. Unicode NFC vs NFD**
- Ground-truth BTC lưu dạng NFD
- Nộp NFC → chỉ khớp 9/100 lớp không dấu → 9 điểm
- Chuẩn hoá NFD → 98 điểm

---

# Kết quả

| Model | Gốc | Sau fine-tune |
|---|---|---|
| ResNet18+BiGRU | 0.6648 | **0.7315** |
| ResNet34+BiLSTM | 0.7021 | **0.7162** |
| Ensemble | — | **98/100 điểm public** |

---

# Kết luận

- Train from scratch hoàn toàn, không pretrained
- Dữ liệu → kiến trúc → debug nghiêm túc bằng số liệu
- Hướng mở rộng: 3D-CNN, landmark bàn tay (MediaPipe)

Cảm ơn ban giám khảo

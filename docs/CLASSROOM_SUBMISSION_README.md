# PTIT HCM AI Contest 2026 — Computer Vision

**Đội:** AI26-09 · **ITMC_Alpha_version**

| Họ tên | MSSV | Lớp |
|---|---|---|
| Lâm Nhật Minh | N22DCCN052 | D22CQCN01-N |
| Mô Ha Mách Bu Ba Ka | N23DCCN164 | D23CQCN03-N |
| Trần Quốc Huy | N22DCAT026 | E22CQCNTT01-N |

Bài toán: phân loại video ngôn ngữ ký hiệu tiếng Việt, **100 lớp**, metric **Macro-F1**.
Ràng buộc: **train from scratch, không pretrained** (mọi backbone `weights=None`).

## Nội dung gói
```
CV_AIContest_ITMC_Alpha_version.ipynb   # pipeline đầy đủ: data → dedup → model from-scratch → train → TTA → submission (NFD)
models/
  ├── resnet18_bigru_f16_best_0.7315.pt   # ResNet18+BiGRU (T=16), val Macro-F1 0.7315
  ├── resnet34_bilstm_f24_best_0.7162.pt  # ResNet34+BiLSTM (T=24), val Macro-F1 0.7162
  └── class_mapping.json                  # classes / id2label / label_fix
cv_submission_98diem_NFD.csv            # file nộp đạt 98đ public (nhãn đã chuẩn hoá NFD)
README.md
```

## Phương pháp (tóm tắt)
- 2 nhánh **train từ đầu**: ResNet18+BiGRU (T=16) và ResNet34+BiLSTM (T=24); CNN theo khung hình → pooling mean+max → RNN thời gian → 100 lớp.
- **Khử trùng lặp theo content-hash** trước split (1099/3875 video train là bản sao byte-for-byte → tránh rò rỉ validation).
- WeightedRandomSampler + weighted CrossEntropy + label smoothing, AMP/TF32, gradient clipping, EMA.
- **TTA** 3 view thời gian (early/center/late) → trung bình logits.
- **Warm-start fine-tune** (nạp best checkpoint + chu kỳ LR Cosine mới).
- **Ensemble** 2 model theo trọng số Macro-F1 validation.

## Kết quả
| Model | Macro-F1 gốc | Sau warm-start |
|---|---|---|
| ResNet18 + BiGRU (T=16) | 0.6648 | **0.7315** |
| ResNet34 + BiLSTM (T=24) | 0.7021 | **0.7162** |
| Ensemble | — | cao nhất → **98đ public** |

## 2 phát hiện quyết định điểm số
1. **Chọn checkpoint:** EMA (decay=0.999) chưa hội tụ trong ngân sách epoch → phải so Macro-F1 thật trước khi chọn `best.pt` vs `best_ema.pt` (nếu không, dùng nhầm EMA → 0.10 thay vì 0.66).
2. **Unicode NFC vs NFD:** máy chấm so chuỗi thô với ground-truth **NFD**. Nộp nhãn NFC chỉ khớp 9/100 lớp không dấu → điểm phẳng 9.00; xuất nhãn **NFD** → **98đ**.

## Cách chạy lại (Colab/Kaggle, GPU)
1. Mở `CV_AIContest_ITMC_Alpha_version.ipynb`, bật GPU.
2. Đặt biến môi trường `CV_DATASET_ZIP` trỏ tới `archive.zip` (hoặc để notebook tự dò). Notebook tự giải nén + dựng manifest.
3. Chạy tuần tự: train from scratch → TTA inference → ghi submission → **chuẩn hoá NFD** (cell cuối).
4. Dùng lại model có sẵn: nạp `models/*.pt` + `class_mapping.json` để inference mà không cần train lại.

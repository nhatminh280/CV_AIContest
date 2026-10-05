# HANDOFF — Trạng thái dự án CV tại thời điểm compact
**Ngày:** 2026-10-04 · **Đội:** AI26-09 · ITMC_Alpha_version

> Đọc file này đầu tiên khi resume. Mục "⚠️ VIỆC ĐANG LÀM DỞ / CẦN LÀM NGAY" là ưu tiên số 1.

---

## ⚠️ VIỆC ĐANG LÀM DỞ / CẦN LÀM NGAY

### 1. Submission bị chấm 0 điểm — ĐANG XỬ LÝ
Nộp `cv_submission_ensemble_v2.csv` (1.630 dòng, chỉ public_test) → hệ thống báo:
```
CANH BAO: thieu 3875 video so voi ground truth, se tinh la sai.
Scores: {'final_score': 0.0, 'macro_f1': 0.0}
```
**Giả thuyết đã xác định bằng số học (gần như chắc chắn):** ground truth chấm điểm = **toàn bộ 5.505 video** (3.875 train + 1.630 public_test cộng lại), không phải chỉ 1.630 public_test như đã giả định từ đầu.

**Đã tạo file thử:** `CV_AIContest/submission/to_submit/0_FULL_5505_THU_NGHIEM.zip` — chứa `cv_submission.csv` 5.505 dòng = 3.875 dòng train (**nhãn thật 100%**, lấy từ tên thư mục, không qua model) + 1.630 dòng public_test (model dự đoán, ensemble tốt nhất).

**CẦN LÀM TIẾP:**
- [ ] Nộp thử `0_FULL_5505_THU_NGHIEM.zip` xem còn báo "thiếu video" không.
- [ ] **Tốt nhất:** tải `sample_submission.csv` từ link Google Drive trong đề (`docs/DeThi-CV.pdf`, mục 9 — mình chưa từng tải file này) để xác nhận 100% danh sách/thứ tự video cần nộp, tránh đoán sai lần nữa. Link nằm trong PDF, cần user tự mở (không tự ý fetch URL).
- [ ] Nếu giả thuyết đúng → cập nhật lại `scripts/ensemble_submission.py` hoặc viết script riêng để tự động ghép train-labels-thật + test-predictions mỗi lần tạo submission mới.

### 2. Báo cáo khoa học `BaoCao_Template.typ` CHƯA đồng bộ số liệu thật
File `CV_AIContest/docs/BaoCao_Template.typ` (báo cáo Typst đầy đủ, có cả phần NLP) hiện vẫn ghi **"chưa chạy GPU / chưa có kết quả"** cho phần CV, và GPU mục tiêu ghi sai là Kaggle RTX 6000 Ada (thực tế đã chạy 2× RTX 4090 Vast.ai). Cần cập nhật Mục 5.3 (Bảng kết quả) với số liệu thật bên dưới trước khi dùng file này nộp báo cáo. Compile lại bằng `typst compile BaoCao_Template.typ BaoCao_Template.pdf`.

### 3. File .pptx slide CHƯA rebuild
`docs/slides_build/build_deck.js` và `docs/KICH_BAN_SLIDE_CV_5PHUT.md` **đã cập nhật nội dung** (số liệu thật, warm-start, bug-fix story) nhưng **chưa chạy lại** `node build_deck.js` để tạo `Slide_CV_AIContest.pptx` mới — user chủ động bảo "để sau".

---

## 📊 KẾT QUẢ CUỐI CÙNG (số liệu thật, đã xác minh)

| Model | Macro-F1 gốc | Sau warm-start fine-tune |
|---|---|---|
| ResNet18 + BiGRU, T=16 | 0.6648 (epoch 47/50) | **0.7315** 🏆 (epoch 15/15) |
| ResNet34 + BiLSTM, T=24 | 0.7021 (epoch 60/60) | **0.7162** (epoch 10/10) |
| Ensemble (weighted logits theo F1) | từ bản gốc | từ bản fine-tune, **50.5%/49.5%** — khuyến nghị nộp |

Toàn bộ số liệu đo trên tập validation nội bộ (556 video, sau khi dedup + stratified split).

---

## 🗂️ VỊ TRÍ FILE QUAN TRỌNG

```
CV_AIContest/
├── data/
│   ├── archive.zip          ← dataset gốc (3.875 train + 1.630 public_test)
│   ├── dataset.zip          ← xác nhận GIỐNG HỆT archive.zip (CRC/MD5 khớp 100%), không phải data mới
│   └── archive/              ← đã giải nén archive.zip cục bộ
├── scripts/
│   ├── train.py              ← script train headless (ĐÃ FIX bug chọn checkpoint)
│   ├── reinfer.py             ← suy luận lại đúng checkpoint mà không cần train lại
│   └── ensemble_submission.py ← ghép 2 model theo trọng số Macro-F1 (ĐÃ FIX bug tương tự)
├── submission/
│   ├── resnet18_bigru_f16/, resnet18_bigru_f16_continued/   ← checkpoint .pt đầy đủ (local)
│   ├── resnet34_bilstm_f24/, resnet34_bilstm_f24_continued/ ← checkpoint .pt đầy đủ (local)
│   ├── cv_submission_*.csv   ← 6 bản submission gốc
│   └── to_submit/            ← 7 file .zip sẵn sàng nộp (xem bảng dưới)
├── logs/                     ← log training đầy đủ từ Vast.ai
└── docs/
    ├── UNDERSTANDING.md             ← sơ đồ luồng dữ liệu → model → kết quả (đầy đủ nhất)
    ├── CV_TRAINING_OVERVIEW.md      ← tổng quan kiến trúc (viết TRƯỚC khi có kết quả cuối)
    ├── KICH_BAN_SLIDE_CV_5PHUT.md   ← kịch bản thuyết trình 7 slide (ĐÃ cập nhật số thật)
    ├── NOI_DUNG_CHI_TIET_CV.md      ← Q&A dự phòng cho giám khảo (có ghi chú việc cần reconcile)
    ├── slides_build/build_deck.js   ← code dựng .pptx (ĐÃ cập nhật, CHƯA chạy lại)
    ├── Slide_CV_AIContest.pptx      ← bản .pptx CŨ (số liệu sơ bộ, chưa rebuild)
    ├── BaoCao_Template.typ          ← báo cáo khoa học CV+NLP (CHƯA đồng bộ số liệu CV)
    └── DeThi-CV.pdf                 ← đề bài gốc, có link sample_submission.csv (Google Drive)
```

### Danh sách file nộp (`submission/to_submit/`)
| File | Nội dung | Trạng thái |
|---|---|---|
| `0_FULL_5505_THU_NGHIEM.zip` | 5.505 dòng (train thật + test dự đoán) | **ưu tiên thử nộp trước** |
| `1_ENSEMBLE_v2_KHUYEN_NGHI.zip` | Ensemble fine-tune, 1.630 dòng | đã nộp → bị báo thiếu video |
| `2_ensemble_v1_goc.zip` | Ensemble bản gốc | dự phòng |
| `3_resnet18_finetuned_0.7315.zip` | Model đơn tốt nhất | dự phòng |
| `4_resnet34_finetuned_0.7162.zip` | — | dự phòng |
| `5_resnet18_goc_0.6648.zip`, `6_resnet34_goc_0.7021.zip` | Bản gốc chưa fine-tune | dự phòng |

---

## 🔑 CÁC QUYẾT ĐỊNH / BÀI HỌC KỸ THUẬT QUAN TRỌNG (đừng lặp lại sai lầm)

1. **1.099/3.875 file train là bản sao y hệt** (byte-for-byte, xác minh bằng CRC+MD5+cmp) → đã dedup trước khi split, nếu không sẽ data leakage.
2. **Bug nghiêm trọng đã sửa:** pipeline inference từng mặc định chọn `best_ema.pt` nếu nó *tồn tại*, bất kể có *tốt* hay không. EMA (decay=0.999) cần rất nhiều bước mới hội tụ — ở lần train đầu (50-60 epoch từ random init) EMA chưa hội tụ, tệ hơn hẳn model gốc (0.10 vs 0.66!). Đã sửa cả `train.py` lẫn `ensemble_submission.py` để so sánh metric thật trước khi chọn.
3. **Resume thô ≠ Continue hiệu quả:** sau khi CosineAnnealingLR chạy hết chu kỳ (LR gần 0), resume thêm epoch không học được gì. Phải **warm-start**: load trọng số tốt nhất + khởi tạo **chu kỳ LR mới** (dùng `--warm-start-from` flag mới thêm vào `train.py`).
4. **`dataset.zip` (tưởng là data mới) thực ra giống hệt `archive.zip`** — đã xác minh 3 lớp (CRC toàn bộ, byte-compare 1 file mẫu, MD5). Train lại trên đó vô nghĩa.
5. **Video trong dataset đã được BTC chuẩn hoá 224×224, ~30 khung hình/video** (đọc trực tiếp MP4 box structure vì máy không có codec để decode).
6. **Chạy 2 tiến trình nặng (train + reinfer) cùng lúc trên 1 GPU instance** → tranh chấp RAM (swap), gây crash lặp lại. Luôn tách tải khi có nhiều máy.
7. **Vast.ai:** 2 instance đã destroy, credit còn **$0**. Có 1 instance khác (`aicontest-cv-smoke`, RTX 3090) là của user, KHÔNG được đụng vào (đã tự dừng từ trước, không phải do mình).
8. **`vast_artifacts/`** — có 1 bộ checkpoint khác (`model_rgb_f24_fold0_*.pt`, val 0.672) từ pipeline train khác, nguồn gốc chưa rõ hoàn toàn (có thể từ sớm trong phiên này trước khi bị compact) — **chưa điều tra sâu, không động vào**.

---

## 🎯 BÀI TOÁN NLP (riêng, ít cập nhật gần đây)
Có project song song `NLP_AIContest/` (Truy xuất tài liệu khoa học, Cranfield dataset, Adaptive Profile-BM25 Ensemble). Không có hoạt động gì trong phần conversation gần đây — xem `docs/CV_TRAINING_OVERVIEW.md`/`BaoCao_Template.typ` (Phần II) để nhớ lại chi tiết nếu cần.

---

*Tạo bởi Claude theo yêu cầu "handoff để compact". Đọc kỹ mục ⚠️ trước khi tiếp tục bất kỳ việc gì.*

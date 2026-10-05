# Hiểu toàn bộ quy trình — Từ dữ liệu gốc đến kết quả cuối
### Bài toán CV: Nhận diện ngôn ngữ ký hiệu tiếng Việt — HCM PTIT AI Contest 2026

Tài liệu này mô tả đầy đủ luồng đi của dữ liệu và quyết định kỹ thuật, từ file `archive.zip` thô cho đến 6 file submission cuối cùng. Dùng để hiểu lại toàn bộ hệ thống hoặc giải trình khi cần.

---

## 0. Sơ đồ tổng quan toàn bộ pipeline

```
data/archive.zip (525MB, 5.505 file)
        │
        ▼
┌───────────────────────────────────────────────────┐
│  BƯỚC 1 — GIẢI NÉN & AUDIT DỮ LIỆU                 │
│  train/ (3.875 file, 100 lớp) + public_test/ (1.630)│
│  → Phát hiện 1.099 file trùng lặp byte-for-byte     │
│  → Phát hiện 2 video bị gán 2 nhãn khác nhau        │
│  → Dedup theo content-hash: 3.875 → 2.776 video     │
└───────────────────────────────────────────────────┘
        │
        ▼
┌───────────────────────────────────────────────────┐
│  BƯỚC 2 — MANIFEST & SPLIT                          │
│  LABEL_FIX (sửa lỗi encoding) → stratified split    │
│  Train: 2.220 video | Validation: 556 video         │
└───────────────────────────────────────────────────┘
        │
        ├─────────────────────────┬─────────────────────────┐
        ▼                         ▼                         │
┌──────────────────┐      ┌──────────────────┐              │
│ NHÁNH A           │      │ NHÁNH B           │              │
│ ResNet18 + BiGRU  │      │ ResNet34 + BiLSTM │              │
│ T=16 frames       │      │ T=24 frames       │              │
│ GPU #1 (Vast.ai)  │      │ GPU #2 (Vast.ai)  │   (chạy song song)
└──────────────────┘      └──────────────────┘              │
        │                         │                         │
        ▼                         ▼                         │
  Train 50 epoch              Train 60 epoch                │
  Best val_F1 = 0.6648        Best val_F1 = 0.7021           │
        │                         │                         │
        ▼                         ▼                         │
  ⚠ BUG: chọn nhầm best_ema.pt (F1=0.10) thay vì best.pt (0.66) cho inference
        │                         │                         │
        ▼                         ▼                         │
  🔧 FIX: reinfer.py — chọn checkpoint có điểm cao hơn thật sự
        │                         │                         │
        ▼                         ▼                         │
  Submission A (0.6648)       Submission B (0.7021)          │
        │                         │                         │
        ▼                         ▼                         │
  Warm-start fine-tune         Warm-start fine-tune          │
  +15 epoch, lr=1e-4           +10 epoch, lr=1e-4             │
        │                         │                         │
        ▼                         ▼                         │
  Best val_F1 = 0.7315 🏆      Best val_F1 = 0.7162           │
        │                         │                         │
        ▼                         ▼                         │
  Submission A' (0.7315)      Submission B' (0.7162)          │
        │                         │                         │
        └────────────┬────────────┘                         │
                      ▼                                      │
          ┌──────────────────────────┐                       │
          │  ENSEMBLE (weighted avg)  │                       │
          │  logits theo tỉ lệ F1     │                       │
          │  A'=50.5% / B'=49.5%      │                       │
          └──────────────────────────┘                       │
                      ▼
          cv_submission_ensemble_v2.csv  ← khuyến nghị nộp
```

---

## 1. Dữ liệu gốc → Dữ liệu sạch

### 1.1 Cấu trúc dữ liệu thô
```
archive.zip
├── train/
│   ├── <100 thư mục nhãn>/
│   │   └── *.mp4   (3.875 file tổng cộng)
└── public_test/
    └── *.mp4        (1.630 file, không nhãn)
```

### 1.2 Phát hiện quan trọng — kiểm tra bằng Python `zipfile` + `hashlib`
| Vấn đề | Chi tiết | Cách xử lý |
|---|---|---|
| File trùng lặp | 1.099 file là bản sao byte-for-byte (xác minh bằng CRC + MD5 + `cmp`) của video khác trong cùng lớp, chỉ đổi tên `_1/_2/_3` | Dedup theo content-hash, giữ bản đầu tiên |
| Nhãn mâu thuẫn | 2 video giống hệt nhau bị gán 2 lớp khác ("ChÖo"/Chào vs "Chậm lại") | Giữ nhãn xuất hiện trước |
| Lỗi encoding | 23 tên nhãn tiếng Việt bị lỗi font (`Gi£p` → `Giúp`, ...) | Bảng ánh xạ `LABEL_FIX` |
| Mất cân bằng lớp | Sau dedup: 5–51 video/lớp, tỉ lệ 10.2× | `WeightedRandomSampler` + class-weighted loss |

**Vì sao quan trọng:** nếu dedup SAU khi chia train/val thay vì TRƯỚC, một video và bản sao của nó có thể rơi vào 2 phía khác nhau → model "nhìn thấy" validation set trong lúc train (data leakage) → Macro-F1 đo được bị ảo cao. Toàn bộ pipeline dedup **trước** khi split.

### 1.3 Từ manifest tới tensor huấn luyện
```
video.mp4 → OpenCV đọc → lấy mẫu đều T khung hình
         → resize 224×224 → augmentation (crop/jitter/blur/erase, KHÔNG lật ngang)
         → chuẩn hoá (mean=std=0.5) → tensor [T, 3, 224, 224]
```
*Lý do không lật ngang:* ký hiệu tay có hướng, lật ngang đổi nghĩa ký hiệu.

---

## 2. Kiến trúc mô hình → vì sao chọn

```
[T, 3, 224, 224]
        │
        ▼
ResNet (18 hoặc 34), weights=None — áp dụng độc lập từng khung hình
        │  (reshape [B·T, C, H, W] → encode → reshape lại [B, T, D])
        ▼
BiGRU / BiLSTM, hidden=256 — mô hình hoá mối quan hệ thời gian giữa các khung hình
        │
        ▼
Pooling: concat(mean theo thời gian, max theo thời gian) → vector 1024 chiều
        │
        ▼
Dropout → Linear(1024 → 100) → logits 100 lớp
```

**Quyết định thiết kế chính:**
- **CNN 2D + RNN thay vì 3D-CNN (R3D):** dữ liệu nhỏ, train from scratch — 3D-CNN có nhiều tham số hơn, dễ overfit và khó debug hơn trong thời gian giới hạn.
- **2 kiến trúc song song (ResNet18/BiGRU/T16 vs ResNet34/BiLSTM/T24):** cố ý tạo đa dạng (diversity) cho bước ensemble sau này — khác backbone, khác RNN cell, khác số khung hình lấy mẫu.
- **`weights=None` bắt buộc:** đúng ràng buộc đề bài (không pretrained).

---

## 3. Vòng đời huấn luyện một model (áp dụng cho cả 2 nhánh)

```
seed_everything(42)
  │
  ▼
Resolve dataset path (Kaggle/Vast.ai/local, tự giải nén nếu cần)
  │
  ▼
Đọc 100 lớp tự động từ thư mục (không hard-code)
  │
  ▼
Build manifest → Hash dedup → Stratified split (80/20)
  │
  ▼
┌─────────────── vòng lặp epoch ───────────────┐
│  train_one_epoch()                            │
│    forward (AMP) → loss (class-weighted CE    │
│    + label smoothing) → backward → clip grad  │
│    → optimizer.step() → EMA.update()          │
│                                                │
│  validate()  → tính Macro-F1 trên 556 video   │
│    - với trọng số gốc (raw model)             │
│    - với trọng số EMA (nếu bật)               │
│                                                │
│  Lưu last.pt mỗi epoch (phục vụ resume)       │
│  Lưu best.pt nếu val_f1 raw tăng              │
│  Lưu best_ema.pt nếu val_f1 EMA tăng          │
└────────────────────────────────────────────────┘
  │
  ▼
Chọn checkpoint TỐT NHẤT THẬT SỰ (so sánh metric, không mặc định ưu tiên EMA)
  │
  ▼
TTA Inference (3 góc nhìn thời gian: early/center/late) → trung bình logits
  │
  ▼
cv_submission_<tên_model>.csv + public_test_logits.npy
```

### 3.1 Vai trò của EMA (Exponential Moving Average)
EMA giữ một bản sao trọng số là trung bình trượt (decay=0.999) của model qua các bước huấn luyện. Vấn đề: với decay cao như vậy, EMA cần **rất nhiều bước** mới "quên" được trọng số khởi tạo ngẫu nhiên ban đầu. Hệ quả quan sát được:
- Lần train đầu (từ random init, 50-60 epoch): EMA **chưa kịp hội tụ**, đôi khi còn tệ hơn hẳn model gốc (0.10 so với 0.66!).
- Lần fine-tune (warm-start từ checkpoint tốt có sẵn): EMA hội tụ **gần như ngay lập tức** vì đã bắt đầu từ một điểm tốt, nhanh chóng vượt qua cả model gốc.

### 3.2 🐛 Lỗi thực tế đã gặp và cách sửa
**Lỗi:** code gốc chọn checkpoint suy luận bằng `best_ema_ckpt if exists else best_ckpt` — sai vì "tồn tại" không có nghĩa là "tốt hơn". Do `best_ema.pt` hầu như luôn được tạo (chỉ cần tốt hơn -1.0 lúc khởi đầu), nó luôn được ưu tiên dù chất lượng thực tế có thể rất tệ (như mục 3.1 giải thích).

**Hậu quả:** cả 2 model lần đầu đều vô tình xuất submission từ checkpoint kém (Run1: dùng 0.10 thay vì 0.66; Run2: dùng 0.61 thay vì 0.70).

**Cách phát hiện:** so sánh thủ công `metrics['macro_f1']` lưu trong từng file `.pt`.

**Cách sửa:** viết lại logic chọn checkpoint — load cả 2, so sánh `metrics['macro_f1']`, chọn cái cao hơn. Áp dụng cho cả `train.py` (lần train tiếp theo) và một script độc lập `reinfer.py` (sửa lại kết quả đã train mà không cần train lại).

---

## 4. Warm-start fine-tune — tại sao resume thường không hiệu quả bằng

```
Train gốc: CosineAnnealingLR(T_max=50)  →  LR giảm dần về ~0 tại epoch 50
                                              │
                          Model đã "ổn định" tại một điểm cực tiểu
                                              │
          ┌───────────────────────────────────┴───────────────────────────┐
          │                                                                │
   Resume thô (không nên)                                      Warm-start (đã áp dụng)
   - Load lại optimizer+scheduler cũ                            - CHỈ load trọng số model
   - Scheduler vẫn nghĩ T_max=50 (đã xong)                      - Optimizer/scheduler/EMA làm mới hoàn toàn
   - LR tiếp tục ở mức ~0 → không học thêm được gì              - Cosine cycle MỚI, LR mới (1e-4)
                                                                 - "Hâm nóng" lại model để tìm cực tiểu tốt hơn
```

Kết quả thực tế: cả 2 model đều cải thiện rõ rệt sau warm-start (+0.067 và +0.014 Macro-F1), xác nhận hướng tiếp cận đúng. Điểm đặc biệt: 2-4 epoch đầu của warm-start luôn có `val_f1` dao động/tụt do LR "hâm nóng" làm xáo trộn điểm hội tụ cũ — đây là hiện tượng bình thường, không phải lỗi, và EMA giúp làm mượt giai đoạn nhiễu này.

---

## 5. Hạ tầng: 2 GPU Vast.ai song song

```
Local machine (điều phối)
      │
      ├── SSH ──► GPU #1 (RTX 4090, Vast.ai) ──► ResNet18 + BiGRU (+ fine-tune)
      │               tmux session "train" → wrapper tự resume nếu crash
      │
      └── SSH ──► GPU #2 (RTX 4090, Vast.ai) ──► ResNet34 + BiLSTM (+ fine-tune)
                      tmux session "train2" → wrapper tự resume nếu crash
```
- Mỗi instance chạy độc lập, không chia sẻ tài nguyên → tạo đa dạng kiến trúc thật (không chỉ đa dạng seed).
- Wrapper resilient (`until ... do sleep 10 ...`) tự khởi động lại nếu tiến trình Python crash, dựa vào cơ chế `--resume` đọc `last.pt`.
- Lưu ý thực chiến: chạy 2 tiến trình nặng (vd. training + reinfer) **cùng lúc trên cùng 1 instance** gây tranh chấp RAM (swap), dẫn tới crash lặp lại — bài học: tách biệt tải nặng theo từng máy khi có thể.

---

## 6. Kết quả cuối & Ensemble

| Model | Macro-F1 (validation, 556 video) | File submission |
|---|---|---|
| ResNet18+BiGRU, 50 epoch (gốc) | 0.6648 | `cv_submission_resnet18_bigru_f16.csv` |
| ResNet18+BiGRU, +15 epoch fine-tune | **0.7315** 🏆 | `cv_submission_resnet18_bigru_f16_continued.csv` |
| ResNet34+BiLSTM, 60 epoch (gốc) | 0.7021 | `cv_submission_resnet34_bilstm_f24.csv` |
| ResNet34+BiLSTM, +10 epoch fine-tune | 0.7162 | `cv_submission_resnet34_bilstm_f24_continued.csv` |
| Ensemble (2 bản gốc) | — | `cv_submission_ensemble.csv` |
| **Ensemble (2 bản fine-tune, 50.5%/49.5%)** | dự kiến cao nhất | `cv_submission_ensemble_v2.csv` ← **khuyến nghị nộp** |

### Công thức ensemble
```
score_ensemble = w_A' · logits(A') + w_B' · logits(B')
w_i ∝ best_val_macro_f1 của model i   (không cố định 50/50)
```

---

## 7. Tổng kết bài học kỹ thuật

1. **Luôn audit dữ liệu thô trước khi tin vào số liệu** — 28% dữ liệu train tưởng là thật ra là bản sao.
2. **"Checkpoint tồn tại" ≠ "checkpoint tốt"** — luôn so sánh metric thật trước khi chọn, đặc biệt với EMA decay cao.
3. **Resume ≠ Continue hiệu quả** khi LR schedule đã chạy hết chu kỳ — cần warm-start với schedule mới để thực sự học thêm.
4. **Chạy đa tiến trình nặng trên cùng 1 máy** dễ gây OOM/crash — tách tải khi có nhiều GPU.
5. **EMA cần đủ bước mới đáng tin** — đừng mặc định nó luôn tốt hơn model gốc.

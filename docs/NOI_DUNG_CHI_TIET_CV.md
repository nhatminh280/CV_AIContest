# Nội dung chi tiết — Bài toán CV (tài liệu bổ trợ kịch bản thuyết trình)
### Nhận diện ngôn ngữ ký hiệu tiếng Việt — HCM PTIT AI Contest 2026
**Đội AI26-09 · ITMC_Alpha_version**

> **Mục đích:** file này đi sâu vào kiến trúc, xử lý dữ liệu, kỹ thuật huấn luyện và lý do thiết kế — dùng để **chuẩn bị trả lời câu hỏi của ban giám khảo tại chung kết**, bổ trợ cho `KICH_BAN_SLIDE_CV_5PHUT.md`.
>
> **Nguồn chân lý:** toàn bộ thông số trong file bám theo code đã chạy thật `scripts/train.py` và `CV_TRAINING_OVERVIEW.md`.
> ⚠️ **Lưu ý số liệu:** kết quả Macro-F1 là **sơ bộ, chưa chốt** (Run 2 còn đang train). Mọi con số kết quả cần được xác nhận lại trước khi công bố.
> ⚠️ **Điểm cần reconcile:** báo cáo `BaoCao_Template.typ` hiện vẫn ghi "chưa chạy GPU / chưa có kết quả" và GPU mục tiêu là *Kaggle RTX 6000 Ada*; thực tế đã chạy trên *2× RTX 4090 (Vast.ai)* và có kết quả. Cần đồng bộ lại báo cáo chính thức.

---

## Mục lục
1. [Bài toán & ràng buộc](#1-bài-toán--ràng-buộc)
2. [Xử lý dữ liệu — chi tiết](#2-xử-lý-dữ-liệu--chi-tiết)
3. [Tiền xử lý & Augmentation](#3-tiền-xử-lý--augmentation)
4. [Kiến trúc mô hình — chi tiết](#4-kiến-trúc-mô-hình--chi-tiết)
5. [Lý do lựa chọn thiết kế (design rationale)](#5-lý-do-lựa-chọn-thiết-kế-design-rationale)
6. [Kỹ thuật huấn luyện](#6-kỹ-thuật-huấn-luyện)
7. [Chiến lược 2 model & cấu hình](#7-chiến-lược-2-model--cấu-hình)
8. [Suy luận (TTA) & Ensemble](#8-suy-luận-tta--ensemble)
9. [Hạ tầng huấn luyện](#9-hạ-tầng-huấn-luyện)
10. [Kết quả (sơ bộ) & diễn biến học](#10-kết-quả-sơ-bộ--diễn-biến-học)
11. [Chuẩn bị Q&A — câu hỏi khó & cách trả lời](#11-chuẩn-bị-qa--câu-hỏi-khó--cách-trả-lời)
12. [Hạn chế & hướng phát triển](#12-hạn-chế--hướng-phát-triển)

---

## 1. Bài toán & ràng buộc

| Thuộc tính | Giá trị |
|---|---|
| Loại bài toán | Video classification (phân loại video) |
| Input | 1 video ngắn `.mp4`, quay 1 lượt thực hiện ký hiệu tay |
| Output | 1 nhãn trong **100 lớp** ngôn ngữ ký hiệu tiếng Việt |
| Metric chấm điểm | **Macro-F1** = trung bình **không trọng số** của F1 trên cả 100 lớp |
| Ràng buộc cứng | `pretrained = False` (train from scratch), **không external data** |
| Định dạng nộp | `cv_submission.csv` — 2 cột `video_name, label`, UTF-8, đủ dòng, mỗi video đúng 1 lần |

**Vì sao Macro-F1 chi phối thiết kế?** Macro-F1 lấy trung bình đều trên mọi lớp bất kể số mẫu → một lớp thiểu số làm sai sẽ kéo điểm xuống y như một lớp lớn. Do đó mọi kỹ thuật chống mất cân bằng (class weight, sampler, stratified split) đều nhắm trực tiếp vào metric này.

**Lưu ý nhất quán đề bài:** đề minh hoạ (`DeThi-CV.pdf`) nêu ví dụ 7 lớp cảm xúc, nhưng **dữ liệu thật là 100 lớp sign language**. Nhóm đọc nhãn tự động từ cấu trúc thư mục `train/<nhãn>/`, **tuyệt đối không hard-code** 7 lớp cảm xúc.

---

## 2. Xử lý dữ liệu — chi tiết

### 2.1 Cấu trúc & quy mô
- Thư mục: `train/<nhãn>/*.mp4`, `public_test/*.mp4` — 100 thư mục con = 100 lớp.
- **3.875** file train gốc → sau khử trùng còn **2.776** video nội dung duy nhất.
- Số mẫu/lớp (sau dedup): min **5** / mean **27.8** / max **51** → tỉ lệ mất cân bằng **~10.2×**.
- Public test: **1.630** file.
- Điều kiện thu: đa dạng tuổi, giới, góc quay, ánh sáng, có người đeo kính/khẩu trang, nền phức tạp → **phương sai nội lớp lớn**.

### 2.2 Khử trùng lặp (dedup) — xử lý quan trọng nhất
- **Phát hiện:** 1.099 file (~28%) là bản sao **byte-for-byte** của video khác cùng lớp (tên thêm hậu tố `_1`, `_2`, `_3`).
- **Cách làm:** băm nội dung từng file bằng `blake2b` (trong `train.py`; MD5 + `cmp` để kiểm chứng), gom theo `content_hash`, **drop duplicate giữ bản đầu tiên** — thực hiện **trước khi** chia train/val.
- **Vì sao bắt buộc:** nếu split trước dedup, bản gốc và bản sao có thể rơi về 2 phía train/val → **data leakage** → Macro-F1 validation bị **thổi phồng ảo**, đánh giá sai năng lực model.
- **Xung đột nhãn:** phát hiện 2 trường hợp (5 file) cùng 1 video bị gán 2 nhãn khác nhau (vd. "ChÖo"/Chào vs "Chậm lại") → giữ nhãn xuất hiện đầu tiên, có log cảnh báo.

### 2.3 Sửa lỗi mã hoá nhãn (LABEL_FIX)
- Một số tên thư mục tiếng Việt có dấu bị lỗi encoding (vd. `Gi£p` → `Giúp`, `NhÖ` → `Nhà`, `Xe m†y` → `Xe máy`). Bảng `LABEL_FIX` gồm **23 cặp** ánh xạ.
- **Nguyên tắc:** giữ `raw_label` để đọc đúng đường dẫn thư mục (input read-only, không sửa dữ liệu gốc), chỉ chuẩn hoá sang `clean_label` khi hiển thị/nộp bài.

### 2.4 Chia tập & chống mất cân bằng
- **Stratified split**, tỉ lệ validation **20%**, `random_state=42` → giữ phân bố lớp đồng đều giữa train/val.
- **Fallback:** nếu lớp nào quá ít mẫu không stratify được → tự chuyển sang split ngẫu nhiên (tránh crash). Điều kiện bật stratify: mỗi lớp ≥ 2 mẫu.
- Mất cân bằng được xử lý **đồng thời 2 khâu**: (i) `WeightedRandomSampler` (trọng số = nghịch đảo tần suất lớp), (ii) class-weighted loss (xem Mục 6).

---

## 3. Tiền xử lý & Augmentation

### 3.1 Lấy mẫu khung hình (frame sampling)
- **Uniform sampling** T khung hình trên toàn độ dài video (T = 16 hoặc 24).
- **Khi train:** chia video thành T đoạn đều, lấy **ngẫu nhiên 1 khung trong mỗi đoạn** → *temporal jitter* (tăng đa dạng thời gian).
- **Khi val/test:** lấy xác định theo cửa sổ (đầu/giữa/cuối), phục vụ TTA.
- Video < T khung: lặp khung cuối để đệm đủ T. Video lỗi/không mở được: thay bằng tensor 0 để **không vỡ pipeline**.
- Resize `224×224`.

### 3.2 Augmentation (áp dụng theo code `train.py`)

| Kỹ thuật | Tham số | Ghi chú |
|---|---|---|
| RandomResizedCrop | scale `(0.75, 1.0)`, ratio `(0.90, 1.10)` | đồng nhất crop cho cả T khung |
| ColorJitter | brightness/contrast 0.15, saturation 0.10, hue 0.02 | thứ tự phép ngẫu nhiên |
| GaussianBlur | p = 0.10, kernel 5, sigma (0.1, 1.5) | |
| RandomErasing | p = 0.15, scale (0.02, 0.08) | che ngẫu nhiên vùng ảnh |
| Temporal jitter | lấy mẫu ngẫu nhiên trong đoạn (khi train) | đa dạng theo thời gian |
| Normalize | mean = std = 0.5 | |
| **Horizontal Flip** | **p = 0.0 (TẮT)** | **quyết định domain quan trọng** (xem Mục 5) |

> **Lưu ý khác biệt tài liệu:** roadmap sơ khởi (`GPU2_Roadmap`) từng đề xuất flip p=0.4 và mean/std ImageNet; **code chạy thật `train.py` tắt flip (p=0.0) và dùng mean=std=0.5**. Khi bị hỏi, lấy `train.py` làm chuẩn.

---

## 4. Kiến trúc mô hình — chi tiết

Class `ResNetRNNClassifier` (trong `train.py`). Luồng dữ liệu & hình dạng tensor:

```
Input x: [B, T, C, H, W]           # B=batch, T=số khung, C=3, H=W=224
  │  reshape → [B*T, C, H, W]
  ▼
ResNet18/34 (weights=None, bỏ lớp fc → Identity)
  │  → đặc trưng mỗi khung: [B*T, D]   (D = 512 cho cả ResNet18 và ResNet34)
  │  reshape → [B, T, D]
  ▼
BiRNN (GRU hoặc LSTM, hidden=256, 1 lớp, bidirectional=True)
  │  → chuỗi trạng thái ẩn: [B, T, 512]   (256 × 2 chiều)
  ▼
Pooling theo thời gian = concat( mean_t , max_t )
  │  → [B, 1024]    (512 từ mean-pool + 512 từ max-pool)
  ▼
Head: Dropout(0.3/0.4) → Linear(1024 → 100)
  ▼
Output logits: [B, 100]
```

**Chi tiết quan trọng:**
- **Backbone** `weights=None` — khởi tạo ngẫu nhiên, tuân thủ `pretrained=False`. Bỏ lớp `fc` cuối, dùng làm feature extractor; `feature_dim = 512`.
- **RNN head**: `hidden_size=256`, `num_layers=1`, `bidirectional=True`. Vì 1 lớp nên dropout *bên trong* RNN = 0; dropout đặt ở head.
- **Pooling**: nối **mean-pool** (xu hướng chung toàn chuỗi) với **max-pool** (khoảnh khắc đặc trưng nhất) → vector 1024 chiều. *Đây là điểm mạnh hơn so với chỉ lấy hidden state cuối cùng* — giữ được cả thông tin toàn cục lẫn đỉnh điểm chuyển động.
- **Head**: `Dropout` (0.30 ở Run 1, 0.40 ở Run 2) + `Linear(1024 → 100)`.

> ⚠️ Roadmap `GPU2` mô tả head dùng `out[:, -1, :]` (hidden cuối). **Code thật dùng concat(mean, max) pooling** — nếu giám khảo soi, bám theo `train.py`.

---

## 5. Lý do lựa chọn thiết kế (design rationale)

### 5.1 Vì sao CNN 2D + RNN, không phải 3D-CNN (R3D)?
| Tiêu chí | CNN 2D + BiRNN (đã chọn) | 3D-CNN / R3D |
|---|---|---|
| Số tham số | Ít hơn | Nhiều hơn → **dễ overfit** khi data nhỏ + from scratch |
| Tốc độ train/debug | Nhanh, dễ cô lập lỗi | Chậm, khó debug trong thời gian thi |
| Tách không gian/thời gian | Rõ ràng (CNN↔RNN) | Trộn lẫn, khó kiểm soát |
| Phù hợp data ~2.776 video | ✅ | Rủi ro cao |

→ Với dữ liệu ít và ràng buộc from scratch, **model nhẹ ổn định hơn model mạnh dễ overfit**. R3D để dành cho hướng mở rộng (Mục 12).

### 5.2 Vì sao tắt Horizontal Flip?
Ngôn ngữ ký hiệu **có tính hướng** (tay trái/phải, chiều chuyển động mang nghĩa). Lật ngang có thể biến ký hiệu A thành ký hiệu B → **tạo nhãn sai**, làm hỏng học. Đây là chỗ **hiểu biết domain thắng thói quen kỹ thuật** — flip là augmentation mặc định nhưng ở đây *phản tác dụng*.

### 5.3 Vì sao GRU ở Run 1, LSTM ở Run 2?
- GRU ít tham số, nhanh, tốt cho chuỗi ngắn/vừa → baseline ổn định.
- LSTM nhiều cổng hơn, dung lượng lớn hơn → ghép với ResNet34 + T=24 tạo *nhánh mạnh/khác biệt*.
- Khác loại RNN = một trục **diversity** cho ensemble (xem 5.4).

### 5.4 Vì sao 2 model, và vì sao khác nhau ở nhiều trục?
Ensemble chỉ hiệu quả khi các model **mắc lỗi khác nhau** (lỗi không tương quan). Nhóm chủ ý tạo khác biệt trên **nhiều trục cùng lúc** — backbone (18 vs 34), RNN (GRU vs LSTM), số khung (16 vs 24), lr, dropout, label smoothing — để hai model "nhìn" bài toán theo hai cách, khi ghép logits sẽ bù khuyết nhau.

### 5.5 Vì sao mean+max pooling thay vì hidden cuối?
Hidden cuối dễ mất thông tin ở đầu/giữa chuỗi. Mean giữ xu hướng tổng thể, max giữ khung "đắt giá" nhất (đỉnh chuyển động) — nối lại cho biểu diễn giàu hơn, ổn định hơn cho video ngắn.

---

## 6. Kỹ thuật huấn luyện

**Nhóm chống mất cân bằng (nhắm Macro-F1):**
- `CrossEntropyLoss` với **balanced class weights** (nghịch đảo tần suất lớp).
- **Label Smoothing** (ε = 0.05 ở Run 1, 0.10 ở Run 2) — giảm overconfidence, tốt khi train from scratch.
- **WeightedRandomSampler** — mỗi epoch lấy mẫu gần đều giữa các lớp bất kể số lượng gốc.

**Nhóm ổn định & tổng quát hoá:**
- **AdamW** (tách weight decay) + **Cosine Annealing LR**.
- **EMA** (decay 0.999) — giữ bản trọng số trung bình trượt, thường tổng quát tốt hơn trọng số bước cuối; lưu riêng `best_ema.pt`.
- **AMP** (mixed precision FP16/FP32) + **TF32** — tăng tốc, tiết kiệm VRAM.
- **Gradient clipping** ngưỡng 1.0 — chống bùng gradient.
- `seed=42` — tái lập được.
- **Resume checkpoint tự động** (`last.pt`) — chống mất tiến độ khi train trên cloud (đã thực chiến phục hồi 1 lần thành công).

**Theo dõi:** mỗi epoch ghi `history.csv` (train_loss, val_macro_f1, val_accuracy, ema_macro_f1, thời gian). Chọn checkpoint theo **val Macro-F1 cao nhất**. Cuối train xuất `per_class_report.csv` để soi lớp yếu.

---

## 7. Chiến lược 2 model & cấu hình

| Siêu tham số | **Run 1 (baseline ổn định)** | **Run 2 (diversity)** |
|---|---|---|
| Backbone CNN | ResNet18 | ResNet34 |
| RNN head | BiGRU, hidden=256 | BiLSTM, hidden=256 |
| Số khung hình T | 16 | 24 |
| Batch size | 48 | 32 |
| Epochs | 50 | 60 |
| Optimizer | AdamW, lr=3e-4, wd=1e-4 | AdamW, lr=2e-4, wd=1e-4 |
| LR schedule | Cosine Annealing | Cosine Annealing (eta_min=1e-6) |
| Label smoothing | 0.05 | 0.10 |
| Dropout | 0.30 | 0.40 |
| EMA decay | 0.999 | 0.999 |

> Run 2 tăng label smoothing & dropout vì ResNet34 nhiều tham số hơn → cần regularize mạnh hơn trên data nhỏ.
> **Thông số có thể còn điều chỉnh — chưa chốt cuối.**

---

## 8. Suy luận (TTA) & Ensemble

**TTA (Test-Time Augmentation):** mỗi model dự đoán video ở **3 góc nhìn thời gian** — *early / center / late* (cửa sổ ~75% độ dài video) — rồi **trung bình logits** 3 lượt trước khi argmax. Giảm phương sai dự đoán.

**Ensemble 2 model:** trung bình **logits** (không phải nhãn cứng — giữ được thông tin độ tin cậy), **có trọng số theo Macro-F1 validation**:
```
score_ensemble = w₁ · logits_run1 + w₂ · logits_run2 ,  w₁ + w₂ = 1
wᵢ ∝ best_val_macro_f1 của model i
```
Model mạnh hơn đóng góp nhiều hơn một cách tự động. Script: `scripts/ensemble_submission.py`.

**3 phương án nộp:** (1) model đơn Run 1, (2) model đơn Run 2, (3) **ensemble** — kỳ vọng Macro-F1 cao nhất.

---

## 9. Hạ tầng huấn luyện
- **2× GPU RTX 4090** độc lập trên **Vast.ai**, chạy **song song** (mỗi run 1 GPU) → vừa rút ngắn thời gian, vừa tạo diversity kiến trúc thật cho ensemble.
- ~110–165 giây/epoch tuỳ cấu hình.
- `train.py` chạy headless (nohup/tmux), sống sót qua mất kết nối SSH, auto-resume.

---

## 10. Kết quả (sơ bộ) & diễn biến học

> ⚠️ **SƠ BỘ — CHƯA CHỐT.** Run 2 còn đang train tại thời điểm ghi nhận.

| | Run 1 (R18+BiGRU, T=16) | Run 2 (R34+BiLSTM, T=24) |
|---|---|---|
| Trạng thái | ✅ xong 50/50 epoch | 🔄 ~50/60 epoch (đang chạy) |
| **Best Val Macro-F1** | **~0.6648** (epoch 47) | **~0.6782** (epoch 50, còn tăng) |
| Val Accuracy tại best | ~69.4% | ~71.8% |
| Submission | đã tạo | đang chờ |

**Diễn biến học (để kể chuyện trên slide):**
- Epoch 1–3: Macro-F1 ~0.001–0.01 (≈ đoán bừa trên 100 lớp).
- Epoch ~17–20: vượt ngưỡng ngẫu nhiên, bắt đầu học đặc trưng phân biệt.
- Epoch ~25–35: tăng tốc mạnh (0.03 → 0.5+).
- Epoch ~40–50: chậm lại, hội tụ quanh 0.65–0.68.
- **EMA** cần nhiều epoch để "quên" khởi tạo ngẫu nhiên (decay 0.999) → Run 2 (60 epoch) có EMA hội tụ tốt hơn Run 1.

---

## 11. Chuẩn bị Q&A — câu hỏi khó & cách trả lời

**Q1. Train from scratch mà Macro-F1 ~0.66 có đáng tin không? Có bị leakage không?**
> Không. Nhóm đã **khử trùng theo content-hash trước khi split**, loại 1.099 bản sao byte-for-byte, nên gốc và bản sao không thể nằm 2 phía train/val. Validation là stratified, seed cố định. Con số đo trên tập val *sạch*.

**Q2. Vì sao không dùng mô hình pretrained / dùng model mạnh hơn như Transformer, R3D?**
> Đề **cấm pretrained**. Với data chỉ ~2.776 video, model nhiều tham số (R3D, ViT) train from scratch sẽ overfit nặng. CNN2D+BiRNN là điểm cân bằng tốt nhất giữa năng lực và rủi ro overfit trong khung thời gian thi. R3D/landmark là hướng mở rộng nếu còn thời gian.

**Q3. Tắt flip có làm mất augmentation quan trọng không?**
> Flip bị tắt *có chủ đích* vì ký hiệu có tính hướng — lật ngang đổi nghĩa, tạo nhãn sai. Nhóm bù lại bằng crop, color jitter, blur, erasing, temporal jitter — những phép **không phá vỡ ngữ nghĩa** ký hiệu.

**Q4. Vì sao chọn Macro-F1 làm kim chỉ nam thay vì accuracy?**
> Vì đề chấm bằng Macro-F1, và data mất cân bằng ~10×. Accuracy sẽ che giấu việc model bỏ rơi lớp thiểu số. Macro-F1 ép model học đều mọi lớp → nhóm thiết kế class weight + sampler + stratified đúng theo đó.

**Q5. Ensemble chỉ 2 model, có thực sự tăng điểm không? Vì sao không vote?**
> Hai model khác nhau ở backbone/RNN/số khung → lỗi ít tương quan, điều kiện cần để ensemble có lợi. Nhóm **trung bình logits** (không vote) để giữ thông tin độ tin cậy, và **đánh trọng số theo val F1** để model mạnh đóng góp nhiều hơn.

**Q6. Xử lý video lỗi/hỏng thế nào?**
> Trong dataloader, video không mở được được thay bằng tensor 0 và ghi log, để **một file hỏng không làm sập cả epoch**. Số lượng này nhỏ, không ảnh hưởng đáng kể.

**Q7. Vì sao mean+max pooling mà không lấy hidden state cuối của RNN?**
> Hidden cuối dễ mất thông tin đầu chuỗi. Mean giữ xu hướng tổng thể, max giữ khung đỉnh chuyển động — nối lại cho biểu diễn giàu và ổn định hơn cho video ngắn.

**Q8. EMA Macro-F1 ở Run 1 rất thấp (~0.10) — có phải lỗi?**
> Không. EMA decay 0.999 cần nhiều bước để "quên" trọng số khởi tạo ngẫu nhiên; 50 epoch là chưa đủ cho EMA hội tụ. Run 2 (60 epoch) EMA đã tốt hơn hẳn. Nhóm vẫn chọn checkpoint theo **best val F1 của model chính**, không phụ thuộc EMA.

**Q9. Làm sao biết model không chỉ học "người quay" hay "nền" thay vì ký hiệu?**
> Data thu đa dạng người/nền/ánh sáng (phương sai nội lớp lớn), cộng augmentation mạnh (crop/color/erasing) buộc model học đặc trưng bất biến với nhiễu nền. Đây là lý do augmentation được đặt nặng.

**Q10. Nếu số liệu thay đổi trước chung kết thì sao?**
> Nhóm công bố rõ đây là **kết quả sơ bộ, Run 2 đang train**; pipeline cố định seed và quy trình đánh giá nhất quán, nên con số cuối chỉ dao động nhẹ và được cập nhật minh bạch.

---

## 12. Hạn chế & hướng phát triển
- **Hạn chế:** data ít + mất cân bằng mạnh → trần hiệu năng bị giới hạn; from scratch nên không tận dụng được tri thức thị giác sẵn có.
- **Hướng mở rộng (nếu còn thời gian):**
  1. **Nhánh 3D-CNN (R3D-18)** train from scratch, 32 khung → thêm trục diversity cho ensemble.
  2. **Nhánh landmark bàn tay/cơ thể (MediaPipe)** → Transformer/GRU trên toạ độ khớp: gọn, bất biến với nền/ánh sáng, bổ trợ mạnh cho nhánh ảnh.
  3. Tinh chỉnh trọng số ensemble theo per-class F1 (lớp nào model nào mạnh thì tin model đó hơn ở lớp đó).

---

*Tài liệu bổ trợ cho `KICH_BAN_SLIDE_CV_5PHUT.md`. Nguồn: `scripts/train.py`, `CV_TRAINING_OVERVIEW.md`, roadmap GPU1/GPU2. Số liệu kết quả: sơ bộ, cập nhật sau khi hoàn tất huấn luyện.*

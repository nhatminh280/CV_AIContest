# Revised Baseline — PTIT HCM AI Contest 2026 CV

**Task:** Video classification cho ngôn ngữ ký hiệu tiếng Việt  
**Dataset thực tế:** 100 classes, `train/<label>/*.mp4`, `public_test/*.mp4`  
**Metric:** Macro-F1  
**Constraint:** `pretrained = False`, train from scratch  
**GPU mục tiêu:** RTX 6000 Ada 48GB

---

## 0. Kết luận chọn baseline

Không dùng ngay pipeline quá phức tạp kiểu Landmark + R3D ensemble làm baseline đầu tiên.

Baseline chính nên là:

```text
Video
  -> sample 16/24 frames
  -> ResNet18 or ResNet34, weights=None
  -> BiLSTM/GRU temporal head
  -> classifier 100 classes
```

Lý do:

- Dataset chỉ khoảng vài chục video mỗi class.
- Có class rất ít mẫu nên model lớn from scratch dễ overfit.
- ResNet18/34 + temporal head dễ debug, dễ chạy full pipeline.
- Phù hợp với Macro-F1 nếu có WeightedRandomSampler, class weight, EMA, TTA.

---

## 1. Path Kaggle đúng

Dataset của bạn đang nằm ở:

```python
from pathlib import Path

DATASET_ROOT = Path("/kaggle/input/datasets/mgriffe2004/cv-aicontest")
TRAIN_DIR = DATASET_ROOT / "train"
TEST_DIR = DATASET_ROOT / "public_test"
OUT_DIR = Path("/kaggle/working")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

print("Root:", DATASET_ROOT, DATASET_ROOT.exists())
print("Train:", TRAIN_DIR, TRAIN_DIR.exists())
print("Test:", TEST_DIR, TEST_DIR.exists())
```

Output đúng:

```text
Root: .../cv-aicontest True
Train: .../cv-aicontest/train True
Test: .../cv-aicontest/public_test True
```

Không để `DATASET_ROOT` trỏ vào `.../train`, vì nếu vậy code sẽ thành sai kiểu:

```text
.../train/train
.../train/public_test
```

---

## 2. Không hard-code 7 class cảm xúc

Đề có phần nhãn cảm xúc nhưng dataset thật là 100 class sign language. Vì vậy không dùng:

```python
CLASSES = ["Vui vẻ", "Buồn", "Tức giận", ...]
```

Dùng auto-read từ folder:

```python
CLASSES_RAW = sorted([p.name for p in TRAIN_DIR.iterdir() if p.is_dir()])

print("Num classes:", len(CLASSES_RAW))
print(CLASSES_RAW[:20])
```

---

## 3. LABEL_FIX cho lỗi encoding

Không đổi tên folder trong `/kaggle/input` vì input là read-only và dễ lệch nhãn.

Giữ `raw_label` để đọc data. Khi submission, có thể map sang label tiếng Việt chuẩn.

```python
LABEL_FIX = {
    "Ban ngÖy": "Ban ngày",
    "BÖn tay": "Bàn tay",
    "Ch£ng ta": "Chúng ta",
    "ChÉn": "Chán",
    "ChÖo": "Chào",
    "C†": "Cô",
    "C†ch ly": "Cách ly",
    "GhÇt": "Ghét",
    "Gi£p": "Giúp",
    "Hìm nay": "Hôm nay",
    "Khai b†o": "Khai báo",
    "Khu c†ch ly": "Khu cách ly",
    "Kh¢c": "Khóc",
    "Ng¢n tay": "Ngón tay",
    "NhÖ": "Nhà",
    "Nhçn": "Nhìn",
    "N¢i": "Nói",
    "Nìn ¢i": "Nôn ói",
    "Ph°a sau": "Phía sau",
    "Th°ch": "Thích",
    "Tìi": "Tôi",
    "Xe m†y": "Xe máy",
    "Xin phÇp": "Xin phép",
}
```

Khuyến nghị:

- Trong train: dùng `raw_label` hoặc `clean_label` đều được, miễn mapping nhất quán.
- Trong submission: kiểm tra `sample_submission.csv` nếu có.
  - Nếu sample dùng label chuẩn như `Giúp`, `Nhà`, `Xe máy` → xuất `clean_label`.
  - Nếu sample dùng label lỗi như `Gi£p`, `NhÖ`, `Xe m†y` → xuất `raw_label`.

---

## 4. Tạo manifest train/test nhẹ

Cell này chỉ đọc tên file/folder, không mở video nên nhanh.

```python
import pandas as pd
import json

rows = []

# Train
for class_dir in TRAIN_DIR.iterdir():
    if not class_dir.is_dir():
        continue

    raw_label = class_dir.name
    clean_label = LABEL_FIX.get(raw_label, raw_label)

    for video_path in class_dir.rglob("*"):
        if video_path.suffix.lower() in VIDEO_EXTS:
            rows.append({
                "path": str(video_path),
                "video_name": video_path.name,
                "raw_label": raw_label,
                "label": clean_label,
                "split": "train",
            })

# Test
for video_path in TEST_DIR.rglob("*"):
    if video_path.suffix.lower() in VIDEO_EXTS:
        rows.append({
            "path": str(video_path),
            "video_name": video_path.name,
            "raw_label": None,
            "label": None,
            "split": "test",
        })

df = pd.DataFrame(rows)
train_df = df[df["split"] == "train"].copy()
test_df = df[df["split"] == "test"].copy()

classes = sorted(train_df["label"].unique())
label2id = {label: i for i, label in enumerate(classes)}
id2label = {i: label for label, i in label2id.items()}

train_df["label_id"] = train_df["label"].map(label2id)

print("Train:", len(train_df))
print("Test:", len(test_df))
print("Num classes:", len(classes))

display(train_df.head())
display(test_df.head())

train_df.to_csv(OUT_DIR / "train_manifest.csv", index=False, encoding="utf-8")
test_df.to_csv(OUT_DIR / "test_manifest.csv", index=False, encoding="utf-8")

with open(OUT_DIR / "class_mapping.json", "w", encoding="utf-8") as f:
    json.dump({
        "classes": classes,
        "label2id": label2id,
        "id2label": id2label,
        "label_fix": LABEL_FIX,
    }, f, ensure_ascii=False, indent=2)
```

---

## 5. EDA tối thiểu cần xem

Không cần đọc metadata toàn bộ video. Chỉ cần class distribution trước.

```python
class_counts = train_df["label"].value_counts()

print(class_counts.describe())
print("Imbalance ratio:", class_counts.max() / class_counts.min())
display(class_counts.head(30))
display(class_counts.tail(30))
```

Plot:

```python
import matplotlib.pyplot as plt

top_counts = class_counts.head(40)

plt.figure(figsize=(18, 5))
plt.bar(top_counts.index, top_counts.values)
plt.title("Top 40 class distribution")
plt.xlabel("Label")
plt.ylabel("Number of videos")
plt.xticks(rotation=75, ha="right")
plt.tight_layout()
plt.savefig(OUT_DIR / "fig_class_distribution.png", dpi=160)
plt.show()
```

---

## 6. Baseline chính: ResNet18 + BiLSTM/GRU

### Kiến trúc

```text
Input video
  -> sample T frames, T=16 or 24
  -> frame encoder ResNet18/34, weights=None
  -> feature sequence [B, T, D]
  -> BiLSTM/GRU
  -> dropout
  -> linear 100 classes
```

### Model nên chạy đầu tiên

```text
model       = resnet18_lstm
num_frames  = 16
img_size    = 224
batch_size  = 48 hoặc 64 trên RTX 6000 Ada
lr          = 3e-4
epochs      = 40 đến 60
weight_decay= 1e-4
label_smoothing = 0.05
ema_decay   = 0.999
```

Nếu CUDA OOM:

```text
batch_size: 64 -> 48 -> 32 -> 24
num_frames: 24 -> 16 -> 8
```

---

## 7. Split validation

Bắt buộc dùng stratified split vì metric là Macro-F1 và class bị lệch.

```python
from sklearn.model_selection import train_test_split

train_items, val_items = train_test_split(
    train_df,
    test_size=0.2,
    random_state=42,
    stratify=train_df["label_id"]
)
```

Nếu một số class quá ít và split lỗi, dùng `test_size=0.15` hoặc fallback:

```python
try:
    train_items, val_items = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=train_df["label_id"]
    )
except ValueError:
    train_items, val_items = train_test_split(
        train_df,
        test_size=0.2,
        random_state=42,
        stratify=None
    )
```

---

## 8. Loss và sampler cho Macro-F1

### Class weights

```python
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight

labels = train_df["label_id"].values
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=labels
)
class_weights = torch.tensor(class_weights, dtype=torch.float32).to(device)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights,
    label_smoothing=0.05
)
```

### WeightedRandomSampler

```python
from torch.utils.data import WeightedRandomSampler

class_count = train_df["label_id"].value_counts().to_dict()
sample_weights = train_items["label_id"].map(lambda x: 1.0 / class_count[x]).values
sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True,
)
```

Dataloader train nên dùng `sampler=sampler`, không dùng `shuffle=True` cùng lúc.

---

## 9. Augmentation nên dùng

Vì train from scratch, augmentation rất quan trọng.

Nên có:

```text
RandomResizedCrop(224, scale=0.75-1.0)
HorizontalFlip(p=0.5)
ColorJitter nhẹ
GaussianBlur nhẹ
RandomErasing(p=0.2)
Temporal jitter
```

Lưu ý với sign language:

- Horizontal flip có thể gây đổi nghĩa với một số ký hiệu.
- Nếu validation giảm khi bật flip, giảm `p=0.2` hoặc tắt flip.
- ColorJitter/Blur/Crop thường an toàn hơn flip.

---

## 10. EMA checkpoint

Nên lưu cả `best.pt` và `best_ema.pt`.

Khi infer, ưu tiên:

```text
best_ema.pt
```

EMA thường giúp model ổn định hơn khi data ít và train scratch.

---

## 11. TTA inference

TTA khuyến nghị:

```text
TTA 1: center temporal crop 16 frames
TTA 2: early temporal crop 16 frames
TTA 3: late temporal crop 16 frames
TTA 4: uniform sample 24 frames
TTA 5: center crop + horizontal flip nếu flip không gây hại
```

Average logits/probabilities rồi argmax.

---

## 12. Submission

Submission đúng format:

```python
submission = pd.DataFrame({
    "video_name": test_video_names,
    "label": pred_labels,
})

submission.to_csv(
    OUT_DIR / "cv_submission.csv",
    index=False,
    encoding="utf-8",
)
```

Checklist:

```python
sub = pd.read_csv(OUT_DIR / "cv_submission.csv")
print(sub.head())
print(sub.columns.tolist())
print(sub.shape)
print(sub.isna().sum())
print("Duplicate video_name:", sub["video_name"].duplicated().sum())
```

Yêu cầu:

```text
columns = video_name,label
không thiếu dòng test
không NaN
label là text, không phải label_id
UTF-8
```

---

## 13. Thứ tự chạy trong 5-8 giờ

### 0-30 phút: debug pipeline

```bash
python train.py \
  --epochs 2 \
  --batch_size 8 \
  --num_frames 8 \
  --img_size 160 \
  --model resnet18_lstm \
  --out_dir /kaggle/working/debug_run
```

Mục tiêu:

```text
Đọc video được
Loss giảm
Val chạy được
Save checkpoint được
Infer tạo submission được
```

### 30 phút - 2 giờ: baseline chính

```bash
python train.py \
  --epochs 50 \
  --batch_size 48 \
  --num_frames 16 \
  --img_size 224 \
  --model resnet18_lstm \
  --out_dir /kaggle/working/exp_r18_lstm_f16
```

Infer:

```bash
python infer.py \
  --checkpoint /kaggle/working/exp_r18_lstm_f16/best_ema.pt \
  --batch_size 32 \
  --tta 5 \
  --out_csv /kaggle/working/sub_r18_lstm_f16.csv
```

### 2-5 giờ: variant thứ hai

```bash
python train.py \
  --epochs 50 \
  --batch_size 32 \
  --num_frames 24 \
  --img_size 224 \
  --model resnet18_gru \
  --out_dir /kaggle/working/exp_r18_gru_f24
```

hoặc:

```bash
python train.py \
  --epochs 50 \
  --batch_size 32 \
  --num_frames 16 \
  --img_size 224 \
  --model resnet34_lstm \
  --out_dir /kaggle/working/exp_r34_lstm_f16
```

### 5-8 giờ: ensemble

Ensemble 2-3 checkpoint bằng average logits:

```text
0.5 * r18_lstm_f16 + 0.5 * r18_gru_f24
```

Nếu không có logits ensemble thì majority vote cũng được, nhưng average logits tốt hơn.

---

## 14. Không nên dùng ngay từ đầu

### Landmark Transformer

Chỉ dùng nếu có sẵn `extract_landmarks.py` chạy ổn. Nếu chưa có, không nên ưu tiên vì pipeline phụ thuộc MediaPipe, cache landmarks và xử lý lỗi landmark missing.

### R3D-18/R3D-50 64 frames

Không nên làm baseline đầu tiên vì:

- 100 class nhưng data nhỏ.
- Train scratch 3D-CNN dễ overfit.
- 64 frames không chắc lợi hơn vì video thường ngắn.
- Debug lâu hơn ResNet2D + temporal head.

Nếu muốn thử R3D sau baseline chính:

```text
R3D-18 scratch
frames = 32
batch = 16 hoặc 24
label_smoothing = 0.1
dropout = 0.3
```

---

## 15. Config cuối khuyến nghị

```text
Main run:
  model = resnet18_lstm
  frames = 16
  img = 224
  batch = 48
  epochs = 50
  lr = 3e-4
  optimizer = AdamW
  weight_decay = 1e-4
  label_smoothing = 0.05
  sampler = WeightedRandomSampler
  loss_weight = balanced class weights
  ema = True
  tta = 5

Second run:
  model = resnet18_gru or resnet34_lstm
  frames = 24 or 16
  batch = 32
  epochs = 50

Final:
  use best_ema.pt
  TTA 5
  ensemble logits if possible
```

---

## 16. Ưu tiên tối ưu điểm

```text
1. Sửa path dataset đúng
2. Auto-read 100 classes, không hard-code 7 class
3. LABEL_FIX cho lỗi encoding khi submission
4. Stratified validation split
5. WeightedRandomSampler + class-weighted CE
6. EMA checkpoint
7. TTA inference
8. Run thêm variant frames=24 hoặc ResNet34
9. Ensemble logits
10. Sau cùng mới thử R3D/Landmark nếu còn thời gian
```

---

## 17. Kết luận

Baseline đã chỉnh nên đi theo hướng:

```text
ResNet18/34 scratch + BiLSTM/GRU + augmentation mạnh + balancing + EMA + TTA
```

Đây là hướng an toàn nhất cho dataset 100 classes, data ít, metric Macro-F1 và constraint không dùng pretrained weight.

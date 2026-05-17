# GPU 2 Roadmap — ResNet34 + LSTM, frames=24
**PTIT HCM AI Contest 2026 — CV Track**
**Task:** Video classification, 100 class Sign Language  
**Metric:** Macro-F1  
**Constraint:** `pretrained=False`, train from scratch  
**GPU:** RTX 6000 Ada 48GB (hoặc tương đương)

---

## Mục tiêu của GPU 2

GPU 2 **không phải chạy lại baseline**. Mục tiêu là tạo ra một checkpoint có **diversity tối đa** so với GPU 1 (ResNet18+LSTM, frames=16) để ensemble logits sau cùng mạnh hơn.

Diversity đến từ:
- Backbone lớn hơn: ResNet34 vs ResNet18
- Temporal window dài hơn: 24 frames vs 16 frames
- Learning rate và label smoothing khác nhau

---

## 0. Cấu hình chính

```text
model           = resnet34_lstm
num_frames      = 24
img_size        = 224
batch_size      = 32
epochs          = 60
lr              = 2e-4
optimizer       = AdamW
weight_decay    = 1e-4
label_smoothing = 0.1
ema_decay       = 0.999
sampler         = WeightedRandomSampler
loss_weight     = balanced class weights
tta             = 5
```

Lý do tăng `label_smoothing` từ 0.05 lên 0.1: ResNet34 nhiều tham số hơn, dễ overfit hơn trên dataset nhỏ 100 class.

---

## 1. Path dataset

Giống hệt GPU 1, không thay đổi:

```python
from pathlib import Path

DATASET_ROOT = Path("/kaggle/input/datasets/mgriffe2004/cv-aicontest")
TRAIN_DIR    = DATASET_ROOT / "train"
TEST_DIR     = DATASET_ROOT / "public_test"
OUT_DIR      = Path("/kaggle/working")

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

print("Root:", DATASET_ROOT, DATASET_ROOT.exists())
print("Train:", TRAIN_DIR, TRAIN_DIR.exists())
print("Test:", TEST_DIR, TEST_DIR.exists())
```

---

## 2. LABEL_FIX và class loading

Copy nguyên từ baseline, không thay đổi. Dùng `auto-read` từ folder:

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

CLASSES_RAW = sorted([p.name for p in TRAIN_DIR.iterdir() if p.is_dir()])
print("Num classes:", len(CLASSES_RAW))
```

---

## 3. Kiến trúc model

```text
Input video
  -> sample 24 frames (uniform temporal sampling)
  -> frame encoder ResNet34, weights=None
  -> feature sequence [B, 24, 512]
  -> BiLSTM (hidden=512, num_layers=2)
  -> dropout(0.4)
  -> linear(1024 -> 100)
```

Khác GPU 1 ở:
- ResNet34 output dim = 512 (ResNet18 = 512 cũng, nhưng depth khác)
- frames = 24 thay vì 16
- dropout cao hơn: 0.4 vs 0.3 để regularize mạnh hơn

```python
import torch
import torch.nn as nn
from torchvision.models import resnet34

class ResNet34_LSTM(nn.Module):
    def __init__(self, num_classes=100, hidden_size=512, num_layers=2, dropout=0.4):
        super().__init__()
        backbone = resnet34(weights=None)
        self.encoder = nn.Sequential(*list(backbone.children())[:-1])  # remove fc
        self.lstm = nn.LSTM(
            input_size=512,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0,
        )
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_size * 2, num_classes)

    def forward(self, x):
        # x: [B, T, C, H, W]
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)
        feat = self.encoder(x).squeeze(-1).squeeze(-1)  # [B*T, 512]
        feat = feat.view(B, T, -1)                       # [B, T, 512]
        out, _ = self.lstm(feat)                          # [B, T, 1024]
        out = out[:, -1, :]                               # last timestep
        out = self.dropout(out)
        return self.classifier(out)
```

---

## 4. Augmentation

Vì frames=24, mỗi video sample nhiều frame hơn → cần augmentation đủ mạnh để tránh overfitting.

```python
import torchvision.transforms as T

train_transform = T.Compose([
    T.RandomResizedCrop(224, scale=(0.7, 1.0)),   # mạnh hơn baseline (0.75)
    T.RandomHorizontalFlip(p=0.4),                  # giảm nhẹ vì sign language
    T.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2, hue=0.05),
    T.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
    T.RandomErasing(p=0.25, scale=(0.02, 0.15)),
])

val_transform = T.Compose([
    T.Resize(256),
    T.CenterCrop(224),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]),
])
```

---

## 5. Loss và Sampler

```python
import numpy as np
import torch
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import WeightedRandomSampler

# Class weights
labels = train_df["label_id"].values
class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.arange(len(classes)),
    y=labels
)
class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)

criterion = torch.nn.CrossEntropyLoss(
    weight=class_weights_tensor,
    label_smoothing=0.1       # tăng so với GPU1 (0.05)
)

# WeightedRandomSampler
class_count = train_df["label_id"].value_counts().to_dict()
sample_weights = train_items["label_id"].map(lambda x: 1.0 / class_count[x]).values
sampler = WeightedRandomSampler(
    weights=torch.DoubleTensor(sample_weights),
    num_samples=len(sample_weights),
    replacement=True,
)
# DataLoader train: dùng sampler=sampler, KHÔNG dùng shuffle=True
```

---

## 6. Scheduler

Dùng **CosineAnnealingLR** thay vì StepLR để phù hợp 60 epochs:

```python
from torch.optim.lr_scheduler import CosineAnnealingLR

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=2e-4,
    weight_decay=1e-4,
)

scheduler = CosineAnnealingLR(
    optimizer,
    T_max=60,
    eta_min=1e-6,
)
```

---

## 7. EMA

```python
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn

ema_model = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(decay=0.999))

# Sau mỗi optimizer.step():
ema_model.update_parameters(model)
```

Lưu cả 2 checkpoint:

```python
# Cuối mỗi epoch nếu val_f1 tốt nhất
torch.save(model.state_dict(),     OUT_DIR / "best_r34_lstm_f24.pt")
torch.save(ema_model.state_dict(), OUT_DIR / "best_ema_r34_lstm_f24.pt")
```

---

## 8. Stratified validation split

```python
from sklearn.model_selection import train_test_split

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

## 9. Debug run trước (0–30 phút)

```bash
python train.py \
  --epochs 2 \
  --batch_size 8 \
  --num_frames 8 \
  --img_size 160 \
  --model resnet34_lstm \
  --out_dir /kaggle/working/debug_r34
```

Checklist debug:
```text
✓ Video đọc được
✓ Loss giảm epoch 1 → epoch 2
✓ Val chạy không lỗi
✓ Checkpoint save được
✓ Infer tạo ra submission.csv được
```

Nếu CUDA OOM ở debug:
```text
batch_size: 8 → 4
num_frames: 8 → 4
img_size: 160 → 128
```

---

## 10. Main training run (30 phút – 6 giờ)

```bash
python train.py \
  --epochs 60 \
  --batch_size 32 \
  --num_frames 24 \
  --img_size 224 \
  --model resnet34_lstm \
  --label_smoothing 0.1 \
  --lr 2e-4 \
  --ema_decay 0.999 \
  --out_dir /kaggle/working/exp_r34_lstm_f24
```

Nếu CUDA OOM trong main run:
```text
batch_size: 32 → 24 → 16
num_frames: 24 → 16  (nếu vẫn OOM, mất diversity một chút nhưng chấp nhận được)
```

Monitor:
```text
- Val Macro-F1 tăng đều → bình thường
- Val Macro-F1 không tăng sau epoch 20 → thử giảm lr thủ công
- Train loss thấp nhưng Val F1 thấp → overfit, tăng dropout lên 0.5
```

---

## 11. TTA Inference

```bash
python infer.py \
  --checkpoint /kaggle/working/exp_r34_lstm_f24/best_ema_r34_lstm_f24.pt \
  --model resnet34_lstm \
  --num_frames 24 \
  --batch_size 16 \
  --tta 5 \
  --out_csv /kaggle/working/sub_r34_lstm_f24.csv
```

5 TTA views:
```text
TTA 1: uniform sample 24 frames, center crop
TTA 2: early temporal crop 24 frames
TTA 3: late temporal crop 24 frames
TTA 4: uniform sample 16 frames (cross-frame count với GPU1)
TTA 5: center crop + horizontal flip (nếu flip không hại)
```

Average logits (không phải softmax) rồi argmax.

---

## 12. Ensemble với GPU 1

Sau khi cả 2 GPU xong:

```python
import torch
import numpy as np

# Load logits đã lưu từ infer (trước argmax)
logits_gpu1 = torch.load("logits_r18_lstm_f16.pt")   # [N, 100]
logits_gpu2 = torch.load("logits_r34_lstm_f24.pt")   # [N, 100]

# Kiểm tra val F1 của từng model để quyết định weight
# Nếu gần bằng nhau: 50/50
# Nếu GPU2 tốt hơn: 0.4 * gpu1 + 0.6 * gpu2
ensemble_logits = 0.5 * logits_gpu1 + 0.5 * logits_gpu2
preds = ensemble_logits.argmax(dim=-1)

# Map id → label
pred_labels = [id2label[p.item()] for p in preds]
```

---

## 13. Submission checklist

```python
import pandas as pd

sub = pd.read_csv("/kaggle/working/sub_ensemble.csv")

assert list(sub.columns) == ["video_name", "label"], "Sai tên cột"
assert sub.isna().sum().sum() == 0, "Có NaN"
assert sub["video_name"].duplicated().sum() == 0, "Duplicate video"
assert sub["label"].dtype == object, "Label phải là text, không phải int"

print("Shape:", sub.shape)
print("Sample:")
print(sub.head(10))
```

---

## 14. Timeline GPU 2

```text
0h00  → Bắt đầu debug run (epochs=2, frames=8, img=160)
0h30  → Debug pass → bắt đầu main run (epochs=60, frames=24, img=224)
5h00  → ~50 epochs xong, theo dõi val F1 curve
6h00  → 60 epochs xong → infer TTA5 → sub_r34_lstm_f24.csv
6h30  → Ensemble với GPU1 output → sub_ensemble.csv
7h00  → Verify submission checklist → nộp
```

---

## 15. So sánh GPU 1 vs GPU 2

| | GPU 1 (đang chạy) | GPU 2 (roadmap này) |
|---|---|---|
| Model | ResNet18 + LSTM | ResNet34 + LSTM |
| Frames | 16 | 24 |
| Batch size | 48 | 32 |
| Epochs | 50 | 60 |
| LR | 3e-4 | 2e-4 |
| Label smoothing | 0.05 | 0.1 |
| Dropout | 0.3 | 0.4 |
| Mục đích | Baseline ổn định | Diversity cho ensemble |

---

## 16. Không nên làm trên GPU 2

- Không thay LSTM bằng GRU — ít diversity hơn thay frames/backbone
- Không dùng frames=16 giống GPU1 — mất lý do chạy GPU2
- Không bật pretrained weight — vi phạm constraint đề
- Không chạy R3D-18 scratch ngay — debug lâu, không kịp timeline
- Không ensemble bằng majority vote — average logits luôn tốt hơn

---

*Generated for PTIT HCM AI Contest 2026 — CV Track*

"""Headless training script for the optimized CV baseline, meant to run
non-interactively on a remote GPU instance (e.g. Vast.ai) via SSH.

Mirrors notebooks/CV_Baseline_Optimized.ipynb: same dedup fix, same
model/augmentation/training logic, same resume support. Config is driven by
CLI flags instead of notebook cells so it can be launched in the background
(nohup/tmux) and survive an SSH disconnect.

Example:
    python train.py --exp-name resnet18_bigru_f16 --model resnet18 \\
        --temporal-head gru --num-frames 16 --batch-size 48 --epochs 50

    # second, architecturally different run for the logit-averaging ensemble
    python train.py --exp-name resnet34_bilstm_f24 --model resnet34 \\
        --temporal-head lstm --num-frames 24 --batch-size 32 --epochs 50 \\
        --lr 2e-4 --label-smoothing 0.10 --dropout 0.40
"""
import argparse
import hashlib
import json
import math
import os
import random
import time
import warnings
import zipfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from torchvision import models, transforms
from torchvision.transforms import functional as TF
from tqdm import tqdm

warnings.filterwarnings("ignore")
cv2.setNumThreads(0)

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

VIDEO_EXTS = (".mp4", ".avi", ".mov", ".mkv", ".webm")


@dataclass
class Config:
    dataset_root: Path
    out_dir: Path
    exp_name: str
    seed: int = 42
    val_size: float = 0.20
    num_classes: int = 100
    warm_start_from: str = None

    img_size: int = 224
    num_frames: int = 16
    batch_size: int = 48
    val_batch_size: int = 64
    num_workers: int = min(8, os.cpu_count() or 2)

    model_name: str = "resnet18"
    temporal_head: str = "gru"
    hidden_size: int = 256
    rnn_layers: int = 1
    bidirectional: bool = True
    dropout: float = 0.30

    epochs: int = 50
    lr: float = 3e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.05
    max_grad_norm: float = 1.0
    use_amp: bool = True
    use_ema: bool = True
    ema_decay: float = 0.999
    resume: bool = True

    horizontal_flip_p: float = 0.0
    rrc_scale: tuple = (0.75, 1.0)
    rrc_ratio: tuple = (0.90, 1.10)
    color_jitter: tuple = (0.15, 0.15, 0.10, 0.02)
    gaussian_blur_p: float = 0.10
    random_erasing_p: float = 0.15
    erase_scale: tuple = (0.02, 0.08)
    mean: tuple = (0.5, 0.5, 0.5)
    std: tuple = (0.5, 0.5, 0.5)
    tta_views: tuple = ("early", "center", "late")
    submission_label_source: str = "auto"


def parse_args() -> Config:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset-root", default=os.environ.get("CV_DATASET_ROOT", "data/cv-aicontest"))
    p.add_argument("--dataset-zip", default=os.environ.get("CV_DATASET_ZIP", "data/archive.zip"))
    p.add_argument("--out-dir", default="submission")
    p.add_argument("--exp-name", required=True)
    p.add_argument("--model", dest="model_name", default="resnet18", choices=["resnet18", "resnet34"])
    p.add_argument("--temporal-head", default="gru", choices=["gru", "lstm"])
    p.add_argument("--num-frames", type=int, default=16)
    p.add_argument("--img-size", type=int, default=224)
    p.add_argument("--batch-size", type=int, default=48)
    p.add_argument("--val-batch-size", type=int, default=64)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--label-smoothing", type=float, default=0.05)
    p.add_argument("--dropout", type=float, default=0.30)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--val-size", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--horizontal-flip-p", type=float, default=0.0)
    p.add_argument("--no-resume", action="store_true", help="Ignore an existing last.pt and start fresh.")
    p.add_argument("--warm-start-from", default=None,
                   help="Path to a checkpoint (e.g. another run's best.pt) to load ONLY model weights from, "
                        "then train a fresh optimizer/scheduler/EMA for --epochs more epochs under this "
                        "exp_name. Use this to keep fine-tuning a converged model with a new (lower) LR "
                        "cosine cycle, instead of naively resuming past a schedule that already decayed to ~0.")
    p.add_argument("--no-ema", action="store_true")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--num-workers", type=int, default=min(8, os.cpu_count() or 2))
    args = p.parse_args()

    cfg = Config(
        dataset_root=Path(args.dataset_root),
        out_dir=Path(args.out_dir),
        exp_name=args.exp_name,
        seed=args.seed,
        val_size=args.val_size,
        img_size=args.img_size,
        num_frames=args.num_frames,
        batch_size=args.batch_size,
        val_batch_size=args.val_batch_size,
        num_workers=args.num_workers,
        model_name=args.model_name,
        temporal_head=args.temporal_head,
        dropout=args.dropout,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        label_smoothing=args.label_smoothing,
        use_amp=not args.no_amp,
        use_ema=not args.no_ema,
        ema_decay=args.ema_decay,
        resume=not args.no_resume,
        horizontal_flip_p=args.horizontal_flip_p,
        warm_start_from=args.warm_start_from,
    )
    cfg._dataset_zip = Path(args.dataset_zip)  # type: ignore[attr-defined]
    return cfg


def seed_everything(seed: int):
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def resolve_dataset_root(cfg: Config) -> Path:
    candidates = [
        cfg.dataset_root,
        Path("/workspace/data/cv-aicontest"),
        Path("data/cv-aicontest"),
    ]
    for c in candidates:
        if c and (c / "train").exists() and (c / "public_test").exists():
            return c

    zip_candidates = [getattr(cfg, "_dataset_zip", None), Path("data/archive.zip"), Path("/workspace/data/archive.zip")]
    for z in zip_candidates:
        if z and Path(z).exists():
            extract_to = cfg.dataset_root
            extract_to.mkdir(parents=True, exist_ok=True)
            print(f"Extracting {z} -> {extract_to} ...", flush=True)
            with zipfile.ZipFile(z) as zf:
                zf.extractall(extract_to)
            if (extract_to / "train").exists():
                return extract_to

    raise FileNotFoundError(
        "Could not locate the dataset. Pass --dataset-root pointing at an extracted "
        "folder with train/ and public_test/, or --dataset-zip pointing at archive.zip."
    )


def file_hash(path: str, chunk_size: int = 1 << 20) -> str:
    h = hashlib.blake2b(digest_size=16)
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifests(cfg: Config):
    class_dirs = sorted([p for p in cfg.train_dir.iterdir() if p.is_dir()], key=lambda p: p.name)
    rows = []
    for class_dir in class_dirs:
        raw_label = class_dir.name
        clean_label = LABEL_FIX.get(raw_label, raw_label)
        for video_path in sorted(class_dir.rglob("*")):
            if video_path.suffix.lower() in VIDEO_EXTS:
                rows.append({
                    "path": str(video_path), "video_name": video_path.name,
                    "raw_label": raw_label, "label": clean_label, "split": "train",
                })
    for video_path in sorted(cfg.test_dir.rglob("*")):
        if video_path.suffix.lower() in VIDEO_EXTS:
            rows.append({
                "path": str(video_path), "video_name": video_path.name,
                "raw_label": None, "label": None, "split": "test",
            })

    df = pd.DataFrame(rows)
    train_df = df[df["split"] == "train"].copy().reset_index(drop=True)
    test_df = df[df["split"] == "test"].copy().reset_index(drop=True)

    classes = sorted(train_df["label"].unique())
    label2id = {label: idx for idx, label in enumerate(classes)}
    id2label = {idx: label for label, idx in label2id.items()}
    raw_by_clean = train_df.drop_duplicates("label").set_index("label")["raw_label"].to_dict()
    train_df["label_id"] = train_df["label"].map(label2id).astype(int)

    print(f"Train videos (before dedup): {len(train_df)} | Test videos: {len(test_df)} | Classes: {len(classes)}", flush=True)

    print("Hashing train videos to find exact duplicates...", flush=True)
    train_df["content_hash"] = [file_hash(p) for p in tqdm(train_df["path"])]
    dup_mask = train_df.duplicated(subset="content_hash", keep=False)
    conflict_counts = train_df[dup_mask].groupby("content_hash")["label"].nunique()
    conflicting = conflict_counts[conflict_counts > 1].index.tolist()
    if conflicting:
        print(f"WARNING: {len(conflicting)} duplicate video(s) labeled under >1 class "
              f"(keeping first-seen label):", flush=True)
        print(train_df[train_df["content_hash"].isin(conflicting)][["path", "label"]].to_string(), flush=True)

    before = len(train_df)
    train_df = train_df.drop_duplicates(subset="content_hash", keep="first").reset_index(drop=True)
    print(f"Dropped {before - len(train_df)} exact-duplicate files ({before} -> {len(train_df)}).", flush=True)

    return train_df, test_df, classes, label2id, id2label, raw_by_clean


def frame_indices(total_frames: int, clip_len: int, mode: str = "center") -> np.ndarray:
    if total_frames <= 0:
        return np.zeros(clip_len, dtype=np.int64)
    if total_frames < clip_len:
        base = np.arange(total_frames, dtype=np.int64)
        pad = np.full(clip_len - total_frames, total_frames - 1, dtype=np.int64)
        return np.concatenate([base, pad])
    if mode == "train":
        edges = np.linspace(0, total_frames, clip_len + 1).astype(np.int64)
        picks = []
        for left, right in zip(edges[:-1], edges[1:]):
            right = max(right, left + 1)
            picks.append(np.random.randint(left, min(right, total_frames)))
        return np.array(picks, dtype=np.int64)
    if mode in {"early", "center", "late"} and total_frames > clip_len:
        window = max(clip_len, int(round(total_frames * 0.75)))
        start = 0 if mode == "early" else (total_frames - window if mode == "late" else (total_frames - window) // 2)
        end = start + window - 1
        return np.linspace(start, end, clip_len).round().astype(np.int64)
    return np.linspace(0, total_frames - 1, clip_len).round().astype(np.int64)


def read_video_cv2(path: str, clip_len: int, mode: str, img_size: int) -> np.ndarray:
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {path}")
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    indices = frame_indices(total, clip_len, mode)
    frames, last = [], None
    for idx in indices:
        if total > 0:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
        ok, frame = cap.read()
        if not ok or frame is None:
            frame = np.zeros((img_size, img_size, 3), dtype=np.uint8) if last is None else last.copy()
        else:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            last = frame
        frames.append(frame)
    cap.release()
    return np.stack(frames, axis=0)


class VideoTransform:
    def __init__(self, cfg: Config, train: bool):
        self.cfg = cfg
        self.train = train
        self.mean = torch.tensor(cfg.mean).view(1, 3, 1, 1)
        self.std = torch.tensor(cfg.std).view(1, 3, 1, 1)

    def _resize_crop(self, x: torch.Tensor) -> torch.Tensor:
        size = self.cfg.img_size
        if self.train:
            i, j, h, w = transforms.RandomResizedCrop.get_params(x[0], scale=self.cfg.rrc_scale, ratio=self.cfg.rrc_ratio)
            return torch.stack([TF.resized_crop(frame, i, j, h, w, [size, size]) for frame in x])
        x = torch.stack([TF.resize(frame, [size, size]) for frame in x])
        return torch.stack([TF.center_crop(frame, [size, size]) for frame in x])

    def _color_jitter(self, x: torch.Tensor) -> torch.Tensor:
        brightness, contrast, saturation, hue = self.cfg.color_jitter
        ops = []
        if brightness > 0:
            ops.append(lambda img: TF.adjust_brightness(img, random.uniform(max(0, 1 - brightness), 1 + brightness)))
        if contrast > 0:
            ops.append(lambda img: TF.adjust_contrast(img, random.uniform(max(0, 1 - contrast), 1 + contrast)))
        if saturation > 0:
            ops.append(lambda img: TF.adjust_saturation(img, random.uniform(max(0, 1 - saturation), 1 + saturation)))
        if hue > 0:
            ops.append(lambda img: TF.adjust_hue(img, random.uniform(-hue, hue)))
        random.shuffle(ops)
        for op in ops:
            x = torch.stack([op(frame) for frame in x])
        return x

    def _erase(self, x: torch.Tensor) -> torch.Tensor:
        if random.random() > self.cfg.random_erasing_p:
            return x
        _, _, h, w = x.shape
        area = h * w
        for _ in range(10):
            erase_area = random.uniform(*self.cfg.erase_scale) * area
            aspect = random.uniform(0.3, 3.3)
            eh, ew = int(round(math.sqrt(erase_area * aspect))), int(round(math.sqrt(erase_area / aspect)))
            if 0 < eh < h and 0 < ew < w:
                top, left = random.randint(0, h - eh), random.randint(0, w - ew)
                x[:, :, top:top + eh, left:left + ew] = 0.0
                break
        return x

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        x = self._resize_crop(x)
        if self.train:
            if self.cfg.horizontal_flip_p > 0 and random.random() < self.cfg.horizontal_flip_p:
                x = torch.flip(x, dims=[3])
            x = self._color_jitter(x)
            if self.cfg.gaussian_blur_p > 0 and random.random() < self.cfg.gaussian_blur_p:
                x = torch.stack([TF.gaussian_blur(frame, kernel_size=[5, 5], sigma=[0.1, 1.5]) for frame in x])
        x = (x - self.mean) / self.std
        if self.train:
            x = self._erase(x)
        return x


class VideoDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, cfg: Config, train: bool, temporal_mode: str = "center"):
        self.frame = frame.reset_index(drop=True)
        self.cfg = cfg
        self.train = train
        self.temporal_mode = temporal_mode
        self.transform = VideoTransform(cfg, train=train)

    def __len__(self):
        return len(self.frame)

    def __getitem__(self, idx):
        row = self.frame.iloc[idx]
        mode = "train" if self.train else self.temporal_mode
        try:
            frames = read_video_cv2(row["path"], self.cfg.num_frames, mode, self.cfg.img_size)
        except Exception as exc:
            print("Video read failure:", row["path"], exc, flush=True)
            frames = np.zeros((self.cfg.num_frames, self.cfg.img_size, self.cfg.img_size, 3), dtype=np.uint8)
        x = torch.from_numpy(frames).permute(0, 3, 1, 2).float().div(255.0)
        x = self.transform(x)
        if "label_id" in self.frame.columns and not pd.isna(row.get("label_id", np.nan)):
            return x, int(row["label_id"])
        return x, row["video_name"]


class ResNetRNNClassifier(nn.Module):
    def __init__(self, cfg: Config, num_classes: int):
        super().__init__()
        backbone = models.resnet18(weights=None) if cfg.model_name == "resnet18" else models.resnet34(weights=None)
        feature_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.backbone = backbone
        rnn_cls = nn.GRU if cfg.temporal_head.lower() == "gru" else nn.LSTM
        self.rnn = rnn_cls(feature_dim, cfg.hidden_size, num_layers=cfg.rnn_layers, batch_first=True,
                            bidirectional=cfg.bidirectional, dropout=cfg.dropout if cfg.rnn_layers > 1 else 0.0)
        directions = 2 if cfg.bidirectional else 1
        pooled_dim = cfg.hidden_size * directions * 2
        self.head = nn.Sequential(nn.Dropout(cfg.dropout), nn.Linear(pooled_dim, num_classes))

    def forward(self, x):
        b, t, c, h, w = x.shape
        x = x.reshape(b * t, c, h, w)
        feat = self.backbone(x).reshape(b, t, -1)
        seq, _ = self.rnn(feat)
        pooled = torch.cat([seq.mean(dim=1), seq.max(dim=1).values], dim=1)
        return self.head(pooled)


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}
        self.backup = None

    @torch.no_grad()
    def update(self, model: nn.Module):
        state = model.state_dict()
        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(state[k].detach(), alpha=1.0 - self.decay)

    def store(self, model: nn.Module):
        self.backup = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}

    def copy_to(self, model: nn.Module):
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v)

    def restore(self, model: nn.Module):
        if self.backup is None:
            return
        state = model.state_dict()
        for k, v in self.backup.items():
            state[k].copy_(v)
        self.backup = None

    def load(self, shadow_state: dict):
        for k, v in shadow_state.items():
            if k in self.shadow:
                self.shadow[k].copy_(v.to(self.shadow[k].device))

    def state_dict(self):
        return {k: v.cpu() for k, v in self.shadow.items()}


def main():
    cfg = parse_args()
    seed_everything(cfg.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print("Device:", device, "|", torch.cuda.get_device_name(0) if device.type == "cuda" else "CPU", flush=True)

    cfg.dataset_root = resolve_dataset_root(cfg)
    cfg.train_dir = cfg.dataset_root / "train"
    cfg.test_dir = cfg.dataset_root / "public_test"
    cfg.work_dir = cfg.out_dir / cfg.exp_name
    cfg.best_ckpt = cfg.work_dir / "best.pt"
    cfg.best_ema_ckpt = cfg.work_dir / "best_ema.pt"
    cfg.last_ckpt = cfg.work_dir / "last.pt"
    cfg.submission_path = cfg.out_dir / f"cv_submission_{cfg.exp_name}.csv"
    cfg.work_dir.mkdir(parents=True, exist_ok=True)
    print(f"dataset_root={cfg.dataset_root} work_dir={cfg.work_dir}", flush=True)

    train_df, test_df, classes, label2id, id2label, raw_by_clean = build_manifests(cfg)
    train_df.to_csv(cfg.work_dir / "train_manifest_dedup.csv", index=False, encoding="utf-8")
    with open(cfg.work_dir / "class_mapping.json", "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "label2id": label2id, "id2label": id2label, "label_fix": LABEL_FIX},
                   f, ensure_ascii=False, indent=2)

    split_counts = train_df["label_id"].value_counts()
    can_stratify = split_counts.min() >= 2
    try:
        train_items, val_items = train_test_split(train_df, test_size=cfg.val_size, random_state=cfg.seed,
                                                    stratify=train_df["label_id"] if can_stratify else None)
    except ValueError:
        train_items, val_items = train_test_split(train_df, test_size=cfg.val_size, random_state=cfg.seed, stratify=None)
    train_items, val_items = train_items.reset_index(drop=True), val_items.reset_index(drop=True)
    print(f"Train split: {train_items.shape} | Val split: {val_items.shape}", flush=True)

    model = ResNetRNNClassifier(cfg, num_classes=len(classes)).to(device)
    print(cfg.model_name, cfg.temporal_head, "params:", sum(p.numel() for p in model.parameters()), flush=True)

    train_ds = VideoDataset(train_items, cfg, train=True, temporal_mode="train")
    val_ds = VideoDataset(val_items, cfg, train=False, temporal_mode="center")

    train_class_counts = train_items["label_id"].value_counts().sort_index()
    sample_weights = train_items["label_id"].map(lambda y: 1.0 / train_class_counts.loc[y]).values
    sampler = WeightedRandomSampler(torch.as_tensor(sample_weights, dtype=torch.double), len(sample_weights), replacement=True)

    class_weights = compute_class_weight("balanced", classes=np.arange(len(classes)), y=train_items["label_id"].values)
    class_weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=cfg.label_smoothing)

    loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                          persistent_workers=cfg.num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, sampler=sampler, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(val_ds, batch_size=cfg.val_batch_size, shuffle=False, drop_last=False, **loader_kwargs)

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)
    amp_enabled = cfg.use_amp and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler(enabled=amp_enabled)

    def train_one_epoch():
        model.train()
        running_loss, seen = 0.0, 0
        for x, y in tqdm(train_loader, desc="train", leave=False):
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if cfg.max_grad_norm:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            if ema is not None:
                ema.update(model)
            bs = y.size(0)
            running_loss += loss.item() * bs
            seen += bs
        return running_loss / max(1, seen)

    @torch.no_grad()
    def validate():
        model.eval()
        running_loss, seen = 0.0, 0
        all_preds, all_targets = [], []
        for x, y in tqdm(val_loader, desc="valid", leave=False):
            x = x.to(device, non_blocking=True)
            y = torch.as_tensor(y, device=device)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(x)
                loss = criterion(logits, y)
            preds = logits.argmax(dim=1)
            bs = y.size(0)
            running_loss += loss.item() * bs
            seen += bs
            all_preds.extend(preds.cpu().numpy().tolist())
            all_targets.extend(y.cpu().numpy().tolist())
        macro_f1 = f1_score(all_targets, all_preds, average="macro", labels=list(range(len(classes))), zero_division=0)
        accuracy = float(np.mean(np.array(all_targets) == np.array(all_preds)))
        return {"loss": running_loss / max(1, seen), "macro_f1": macro_f1, "accuracy": accuracy}

    def save_checkpoint(path, epoch, metrics, ema_obj=None):
        payload = {"epoch": epoch, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                   "scheduler": scheduler.state_dict(), "metrics": metrics, "classes": classes,
                   "label2id": label2id, "id2label": id2label}
        if ema_obj is not None:
            payload["ema"] = ema_obj.state_dict()
        torch.save(payload, path)

    ema = ModelEMA(model, cfg.ema_decay) if cfg.use_ema else None
    start_epoch, history, best_f1, best_ema_f1 = 1, [], -1.0, -1.0

    if cfg.warm_start_from:
        print(f"Warm-starting model weights from {cfg.warm_start_from} "
              f"(fresh optimizer/scheduler/EMA, new {cfg.epochs}-epoch cosine cycle at lr={cfg.lr})", flush=True)
        ws_ckpt = torch.load(cfg.warm_start_from, map_location=device)
        model.load_state_dict(ws_ckpt["model"])
        if ema is not None:
            ema.shadow = {k: v.detach().clone() for k, v in model.state_dict().items() if v.dtype.is_floating_point}

    if cfg.resume and cfg.last_ckpt.exists():
        print("Resuming from", cfg.last_ckpt, flush=True)
        ckpt = torch.load(cfg.last_ckpt, map_location=device)
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if ema is not None and "ema" in ckpt:
            ema.load(ckpt["ema"])
        start_epoch = ckpt["epoch"] + 1
        hist_path = cfg.work_dir / "history.csv"
        if hist_path.exists():
            history = pd.read_csv(hist_path).to_dict("records")
            best_f1 = max([h.get("val_macro_f1", -1.0) for h in history], default=-1.0)
            best_ema_f1 = max([h.get("ema_macro_f1", -1.0) for h in history if not pd.isna(h.get("ema_macro_f1"))], default=-1.0)
        print(f"Resumed at epoch {start_epoch}/{cfg.epochs}, best_f1={best_f1:.4f}", flush=True)

    for epoch in range(start_epoch, cfg.epochs + 1):
        t0 = time.time()
        train_loss = train_one_epoch()
        val_metrics = validate()
        ema_metrics = None
        if ema is not None:
            ema.store(model)
            ema.copy_to(model)
            ema_metrics = validate()
            ema.restore(model)
        scheduler.step()
        row = {"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()},
               "seconds": time.time() - t0}
        if ema_metrics:
            row.update({f"ema_{k}": v for k, v in ema_metrics.items()})
        history.append(row)
        pd.DataFrame(history).to_csv(cfg.work_dir / "history.csv", index=False)
        print(f"Epoch {epoch:03d}/{cfg.epochs} | loss={train_loss:.4f} | val_f1={val_metrics['macro_f1']:.4f} | "
              f"val_acc={val_metrics['accuracy']:.4f} | ema_f1={(ema_metrics or {}).get('macro_f1', float('nan')):.4f} | "
              f"{row['seconds']:.1f}s", flush=True)

        save_checkpoint(cfg.last_ckpt, epoch, val_metrics, ema)
        if val_metrics["macro_f1"] > best_f1:
            best_f1 = val_metrics["macro_f1"]
            save_checkpoint(cfg.best_ckpt, epoch, val_metrics, ema)
            print("Saved", cfg.best_ckpt, flush=True)
        if ema_metrics and ema_metrics["macro_f1"] > best_ema_f1:
            best_ema_f1 = ema_metrics["macro_f1"]
            ema.store(model)
            ema.copy_to(model)
            save_checkpoint(cfg.best_ema_ckpt, epoch, ema_metrics, ema)
            ema.restore(model)
            print("Saved", cfg.best_ema_ckpt, flush=True)

    print(f"DONE. Best val Macro-F1={best_f1:.4f} | Best EMA Macro-F1={best_ema_f1:.4f}", flush=True)

    # Per-class diagnostic report + final inference use whichever checkpoint
    # actually scored higher val macro_f1 -- best_ema.pt is NOT automatically
    # better (EMA with decay=0.999 may not have converged within this run's
    # epoch budget), so compare recorded metrics instead of just existence.
    ckpt_candidates = []
    if cfg.best_ckpt.exists():
        ckpt_candidates.append(torch.load(cfg.best_ckpt, map_location=device))
    if cfg.best_ema_ckpt.exists():
        ckpt_candidates.append(torch.load(cfg.best_ema_ckpt, map_location=device))
    ckpt = max(ckpt_candidates, key=lambda c: c["metrics"]["macro_f1"])
    print(f"Selected checkpoint for inference: val_macro_f1={ckpt['metrics']['macro_f1']:.4f} "
          f"(epoch {ckpt['epoch']})", flush=True)
    model.load_state_dict(ckpt["model"])
    model.eval()
    val_targets, val_preds = [], []
    with torch.no_grad():
        for x, y in val_loader:
            x = x.to(device, non_blocking=True)
            with torch.cuda.amp.autocast(enabled=amp_enabled):
                logits = model(x)
            val_preds.extend(logits.argmax(dim=1).cpu().numpy().tolist())
            val_targets.extend([int(v) for v in y])
    report = classification_report(val_targets, val_preds, labels=list(range(len(classes))),
                                    target_names=classes, output_dict=True, zero_division=0)
    pd.DataFrame(report).T.to_csv(cfg.work_dir / "per_class_report.csv", encoding="utf-8")

    # TTA inference + submission for this single model's logits (for later ensembling).
    def predict_logits(view):
        ds = VideoDataset(test_df, cfg, train=False, temporal_mode=view)
        loader = DataLoader(ds, batch_size=cfg.val_batch_size, shuffle=False, drop_last=False, **loader_kwargs)
        logits_all, names_all = [], []
        with torch.no_grad():
            for x, names in tqdm(loader, desc=f"infer:{view}"):
                x = x.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp_enabled):
                    logits = model(x)
                logits_all.append(logits.float().cpu().numpy())
                names_all.extend(list(names))
        return names_all, np.concatenate(logits_all, axis=0)

    view_logits, video_names = [], None
    for view in cfg.tta_views:
        names, logits = predict_logits(view)
        video_names = video_names or names
        assert video_names == names
        view_logits.append(logits)
    mean_logits = np.mean(view_logits, axis=0)
    np.save(cfg.work_dir / "public_test_logits.npy", mean_logits)
    pred_ids = mean_logits.argmax(axis=1)
    pred_clean_labels = [id2label[int(i)] for i in pred_ids]

    submission = pd.DataFrame({"video_name": video_names, "label": pred_clean_labels})
    submission.to_csv(cfg.submission_path, index=False, encoding="utf-8")
    print("Saved submission:", cfg.submission_path, flush=True)


if __name__ == "__main__":
    main()

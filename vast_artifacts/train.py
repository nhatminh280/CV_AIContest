"""
PTIT HCM AI Contest 2026 - CV (Vietnamese Sign Language, 100 classes)
Main model: ResNet-18 (from scratch) + BiGRU temporal head.
Two-stream ready: --modality {rgb,flow} (flow swaps conv1 to 2-ch input).

Locked config (see MainConfig). From scratch only (weights=None), no pretrained.
Metric: Macro-F1. Designed to run on Kaggle/Colab (<=16GB) and Vast.ai.

Trial usage (smoke test on 1 fold, few epochs):
    python train.py --data_root ./cv-aicontest --fold 0 --epochs 3 --trial
Full fold:
    python train.py --data_root ./cv-aicontest --fold 0 --epochs 60
"""
import os, json, math, time, random, argparse, warnings, re, hashlib
from dataclasses import dataclass, field, asdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold

warnings.filterwarnings("ignore")

# ------------------------- video backend -------------------------
_BACKEND = None
try:
    import decord
    decord.bridge.set_bridge("native")
    _BACKEND = "decord"
except Exception:
    import cv2
    cv2.setNumThreads(0)
    _BACKEND = "cv2"


# ------------------------- config -------------------------
LABEL_FIX = {
    "Ban ngÖy": "Ban ngày", "BÖn tay": "Bàn tay", "Ch£ng ta": "Chúng ta",
    "ChÉn": "Chán", "ChÖo": "Chào", "C†": "Cô", "C†ch ly": "Cách ly",
    "GhÇt": "Ghét", "Gi£p": "Giúp", "Hìm nay": "Hôm nay", "Khai b†o": "Khai báo",
    "Khu c†ch ly": "Khu cách ly", "Kh¢c": "Khóc", "Ng¢n tay": "Ngón tay",
    "NhÖ": "Nhà", "Nhçn": "Nhìn", "N¢i": "Nói", "Nìn ¢i": "Nôn ói",
    "Ph°a sau": "Phía sau", "Th°ch": "Thích", "Tìi": "Tôi", "Xe m†y": "Xe máy",
    "Xin phÇp": "Xin phép",
}
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


@dataclass
class MainConfig:
    modality: str = "rgb"          # rgb | flow
    img_size: int = 224
    num_frames: int = 24
    # backbone
    model_name: str = "resnet18"
    hidden_size: int = 256
    rnn_layers: int = 2
    rnn_dropout: float = 0.30
    head_dropout: float = 0.50
    # loss / imbalance (single-correction: sampler^0.5 + logit-adjust, no class-weight)
    label_smoothing: float = 0.10
    sampler_power: float = 0.5
    mixup_alpha: float = 0.20
    mixup_p: float = 0.50
    logit_adjust_tau: float = 1.0
    # optim
    lr: float = 3e-4
    weight_decay: float = 1e-4
    warmup_epochs: int = 4
    epochs: int = 60
    max_grad_norm: float = 1.0
    ema_decay: float = 0.9995
    # aug
    rrc_scale: tuple = (0.70, 1.00)
    rrc_ratio: tuple = (0.80, 1.20)
    color_jitter: tuple = (0.3, 0.3, 0.3, 0.1)
    gaussian_blur_p: float = 0.20
    random_erasing_p: float = 0.25
    horizontal_flip_p: float = 0.0
    temporal_speed: tuple = (0.8, 1.2)
    # cv
    n_folds: int = 5
    seed: int = 42


def seed_all(s=42):
    random.seed(s); os.environ["PYTHONHASHSEED"] = str(s)
    np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.benchmark = True  # was missing -> slow cudnn algos


# ------------------------- data -------------------------
def build_manifest(data_root: Path, dedup=True):
    train_dir, test_dir = data_root / "train", data_root / "public_test"
    rows = []
    for cdir in sorted([p for p in train_dir.iterdir() if p.is_dir()]):
        raw = cdir.name; clean = LABEL_FIX.get(raw, raw)
        for v in sorted(cdir.rglob("*")):
            if v.suffix.lower() in VIDEO_EXTS:
                rows.append(dict(path=str(v), video_name=v.name, raw_label=raw, label=clean, split="train"))
    for v in sorted(test_dir.rglob("*")):
        if v.suffix.lower() in VIDEO_EXTS:
            rows.append(dict(path=str(v), video_name=v.name, raw_label=None, label=None, split="test"))
    df = pd.DataFrame(rows)
    tr = df[df.split == "train"].reset_index(drop=True)
    te = df[df.split == "test"].reset_index(drop=True)
    # group id = base before _suffix (123, 123_1, 123_2 -> "123"); prevents CV leakage
    tr["base_id"] = tr.video_name.map(lambda n: re.split(r"[_.]", n)[0])
    if dedup:  # drop exact byte-duplicate videos (md5) so they can't leak train->val
        def _md5(p):
            with open(p, "rb") as fh:
                return hashlib.md5(fh.read()).hexdigest()
        tr["md5"] = tr.path.map(_md5)
        before = len(tr)
        tr = tr.drop_duplicates("md5").reset_index(drop=True)
        print(f"dedup: {before} -> {len(tr)} unique train videos "
              f"({tr['base_id'].nunique()} base-id groups)")
    classes = sorted(tr.label.unique())
    l2i = {c: i for i, c in enumerate(classes)}
    tr["label_id"] = tr.label.map(l2i).astype(int)
    return tr, te, classes, l2i


def sample_indices(total, clip, mode, speed=(0.8, 1.2)):
    if total <= 0:
        return np.zeros(clip, dtype=np.int64)
    if total < clip:
        return np.clip(np.concatenate([np.arange(total), np.full(clip - total, total - 1)]), 0, total - 1)
    if mode == "train":
        # random segment sampling (TSN) with speed jitter
        span = total
        sp = random.uniform(*speed)
        span = min(total, max(clip, int(total / sp)))
        start = random.randint(0, total - span)
        edges = np.linspace(start, start + span, clip + 1).astype(np.int64)
        picks = [random.randint(l, max(l, r - 1)) for l, r in zip(edges[:-1], edges[1:])]
        return np.clip(np.array(picks), 0, total - 1)
    # center / early / late (0.75 window)
    win = max(clip, int(round(total * 0.75)))
    if mode == "early": s = 0
    elif mode == "late": s = total - win
    else: s = (total - win) // 2
    return np.clip(np.linspace(s, s + win - 1, clip).round().astype(np.int64), 0, total - 1)


def read_frames(path, clip, mode, size, speed):
    if _BACKEND == "decord":
        vr = decord.VideoReader(path, num_threads=1)
        total = len(vr)
        idx = sample_indices(total, clip, mode, speed)
        frames = vr.get_batch(list(idx)).asnumpy()  # [T,H,W,3] RGB uint8
    else:
        cap = cv2.VideoCapture(path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        idx = sample_indices(total, clip, mode, speed)
        want = set(int(i) for i in idx)
        cache = {}
        i = 0
        while True:
            ok, fr = cap.read()
            if not ok: break
            if i in want:
                cache[i] = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            i += 1
            if len(cache) == len(want): break
        cap.release()
        last = np.zeros((size, size, 3), np.uint8)
        frames = []
        for j in idx:
            j = int(j)
            if j in cache: last = cache[j]
            frames.append(last)
        frames = np.stack(frames)
    return frames  # [T,H,W,3] uint8


class VideoDS(Dataset):
    def __init__(self, df, cfg: MainConfig, train, tmode="center"):
        self.df = df.reset_index(drop=True); self.cfg = cfg; self.train = train; self.tmode = tmode
        self.mean = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)
        self.std = torch.tensor([0.5, 0.5, 0.5]).view(1, 3, 1, 1)

    def __len__(self): return len(self.df)

    def _aug_geo(self, x):
        from torchvision.transforms import RandomResizedCrop
        from torchvision.transforms import functional as TF
        c = self.cfg; size = c.img_size
        if self.train:
            i, j, h, w = RandomResizedCrop.get_params(x[0], scale=c.rrc_scale, ratio=c.rrc_ratio)
            x = torch.stack([TF.resized_crop(f, i, j, h, w, [size, size]) for f in x])
            if c.horizontal_flip_p > 0 and random.random() < c.horizontal_flip_p:
                x = torch.flip(x, dims=[3])
        else:
            x = torch.stack([TF.resize(f, [size, size]) for f in x])
        return x

    def _aug_photo(self, x):
        from torchvision.transforms import functional as TF
        c = self.cfg
        if not self.train or self.cfg.modality == "flow":
            return x
        b, ct, s, hue = c.color_jitter
        for op, val in [(TF.adjust_brightness, b), (TF.adjust_contrast, ct), (TF.adjust_saturation, s)]:
            if val > 0:
                f = random.uniform(max(0, 1 - val), 1 + val)
                x = torch.stack([op(fr, f) for fr in x])
        if hue > 0:
            hf = random.uniform(-hue, hue); x = torch.stack([TF.adjust_hue(fr, hf) for fr in x])
        if c.gaussian_blur_p > 0 and random.random() < c.gaussian_blur_p:
            x = torch.stack([TF.gaussian_blur(fr, [5, 5], [0.1, 1.5]) for fr in x])
        return x

    def _erase(self, x):
        c = self.cfg
        if not self.train or random.random() > c.random_erasing_p: return x
        _, _, h, w = x.shape; area = h * w
        for _ in range(10):
            ea = random.uniform(0.02, 0.08) * area; ar = random.uniform(0.3, 3.3)
            eh, ew = int((ea * ar) ** .5), int((ea / ar) ** .5)
            if 0 < eh < h and 0 < ew < w:
                t, l = random.randint(0, h - eh), random.randint(0, w - ew)
                x[:, :, t:t + eh, l:l + ew] = 0.0; break
        return x

    def __getitem__(self, i):
        r = self.df.iloc[i]; c = self.cfg
        mode = "train" if self.train else self.tmode
        try:
            fr = read_frames(r["path"], c.num_frames, mode, c.img_size, c.temporal_speed)
        except Exception as e:
            print("read fail", r["path"], e)
            fr = np.zeros((c.num_frames, c.img_size, c.img_size, 3), np.uint8)
        x = torch.from_numpy(fr).permute(0, 3, 1, 2).float().div(255.0)  # [T,3,H,W]
        x = self._aug_geo(x); x = self._aug_photo(x)
        x = (x - self.mean) / self.std
        x = self._erase(x)
        if "label_id" in self.df.columns and not pd.isna(r.get("label_id", np.nan)):
            return x, int(r["label_id"])
        return x, r["video_name"]


# ------------------------- model -------------------------
class ResNetRNN(nn.Module):
    def __init__(self, cfg: MainConfig, num_classes, in_ch=3):
        super().__init__()
        from torchvision import models
        bb = models.resnet18(weights=None) if cfg.model_name == "resnet18" else models.resnet34(weights=None)
        if in_ch != 3:
            bb.conv1 = nn.Conv2d(in_ch, 64, 7, 2, 3, bias=False)
        fd = bb.fc.in_features; bb.fc = nn.Identity(); self.bb = bb
        self.rnn = nn.GRU(fd, cfg.hidden_size, cfg.rnn_layers, batch_first=True,
                          bidirectional=True, dropout=cfg.rnn_dropout if cfg.rnn_layers > 1 else 0.0)
        pooled = cfg.hidden_size * 2 * 2
        self.head = nn.Sequential(nn.Dropout(cfg.head_dropout), nn.Linear(pooled, num_classes))

    def forward(self, x):
        b, t, c, h, w = x.shape
        f = self.bb(x.reshape(b * t, c, h, w)).reshape(b, t, -1)
        s, _ = self.rnn(f)
        return self.head(torch.cat([s.mean(1), s.max(1).values], 1))


class EMA:
    def __init__(self, m, d):
        self.d = d; self.step = 0; self.backup = None
        self.sh = {k: v.detach().clone() for k, v in m.state_dict().items() if v.dtype.is_floating_point}
    @torch.no_grad()
    def update(self, m):
        self.step += 1
        d = min(self.d, (1 + self.step) / (10 + self.step))  # warmup: early EMA tracks model (fixes dead-EMA)
        st = m.state_dict()
        for k, v in self.sh.items(): v.mul_(d).add_(st[k].detach(), alpha=1 - d)
    def store(self, m):
        self.backup = {k: v.detach().clone() for k, v in m.state_dict().items() if k in self.sh}
    def copy_to(self, m):
        st = m.state_dict()
        for k, v in self.sh.items(): st[k].copy_(v)
    def restore(self, m):
        if self.backup is None: return
        st = m.state_dict()
        for k, v in self.backup.items(): st[k].copy_(v)
        self.backup = None
    def state_dict(self): return {k: v.cpu() for k, v in self.sh.items()}


def mixup(x, y, n_cls, alpha):
    lam = np.random.beta(alpha, alpha)
    idx = torch.randperm(x.size(0), device=x.device)
    xm = lam * x + (1 - lam) * x[idx]
    yo = F.one_hot(y, n_cls).float()
    ym = lam * yo + (1 - lam) * yo[idx]
    return xm, ym


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--out_dir", default="./out")
    ap.add_argument("--modality", default="rgb", choices=["rgb", "flow"])
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--num_workers", type=int, default=8)
    ap.add_argument("--num_frames", type=int, default=None)
    ap.add_argument("--img_size", type=int, default=None)
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--trial", action="store_true", help="subset+few epochs smoke test")
    args = ap.parse_args()

    cfg = MainConfig(modality=args.modality)
    if args.epochs: cfg.epochs = args.epochs
    if args.num_frames: cfg.num_frames = args.num_frames
    if args.img_size: cfg.img_size = args.img_size
    seed_all(cfg.seed)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    print(f"backend={_BACKEND} device={dev} modality={cfg.modality} fold={args.fold} epochs={cfg.epochs}")

    tr, te, classes, l2i = build_manifest(Path(args.data_root))
    ncls = len(classes)
    print(f"train={len(tr)} test={len(te)} classes={ncls}")

    skf = StratifiedGroupKFold(n_splits=cfg.n_folds, shuffle=True, random_state=cfg.seed)
    folds = list(skf.split(tr, tr.label_id, groups=tr.base_id))
    tri, vai = folds[args.fold]
    tr_df, va_df = tr.iloc[tri].reset_index(drop=True), tr.iloc[vai].reset_index(drop=True)
    leak = set(tr_df.base_id) & set(va_df.base_id)  # must be empty (no video shared across split)
    assert not leak, f"base_id leak across split: {list(leak)[:5]}"
    print(f"fold {args.fold}: train={len(tr_df)} val={len(va_df)} "
          f"val_base_groups={va_df.base_id.nunique()} leak={len(leak)}")

    if args.trial:  # smoke: subset for speed
        tr_df = tr_df.groupby("label_id", group_keys=False).head(4).reset_index(drop=True)
        va_df = va_df.groupby("label_id", group_keys=False).head(2).reset_index(drop=True)
        print(f"[TRIAL] tr={len(tr_df)} va={len(va_df)}")

    in_ch = 3 if cfg.modality == "rgb" else 2
    model = ResNetRNN(cfg, ncls, in_ch).to(dev)
    print("params:", sum(p.numel() for p in model.parameters()))

    cnt = tr_df.label_id.value_counts().sort_index()
    w = tr_df.label_id.map(lambda y: 1.0 / (cnt.loc[y] ** cfg.sampler_power)).values
    sampler = WeightedRandomSampler(torch.as_tensor(w, dtype=torch.double), len(w), replacement=True)

    lk = dict(num_workers=args.num_workers, pin_memory=True, persistent_workers=args.num_workers > 0)
    tl = DataLoader(VideoDS(tr_df, cfg, True, "train"), batch_size=args.batch_size, sampler=sampler, drop_last=True, **lk)
    vl = DataLoader(VideoDS(va_df, cfg, False, "center"), batch_size=args.batch_size * 2, shuffle=False, **lk)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    warm = torch.optim.lr_scheduler.LinearLR(opt, 0.1, 1.0, total_iters=cfg.warmup_epochs)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs - cfg.warmup_epochs))
    sched = torch.optim.lr_scheduler.SequentialLR(opt, [warm, cos], milestones=[cfg.warmup_epochs])
    scaler = torch.cuda.amp.GradScaler()
    ema = EMA(model, cfg.ema_decay)

    def run_val():
        model.eval(); P, T = [], []
        with torch.no_grad():
            for x, y in vl:
                x = x.to(dev, non_blocking=True)
                with torch.cuda.amp.autocast():
                    lo = model(x)
                P += lo.argmax(1).cpu().tolist(); T += y.tolist()
        return f1_score(T, P, average="macro", labels=list(range(ncls)), zero_division=0)

    nsteps = len(tl)
    print(f"steps/epoch={nsteps} batch={args.batch_size} frames={cfg.num_frames} img={cfg.img_size}", flush=True)
    best = -1; best_ema = -1
    for ep in range(1, cfg.epochs + 1):
        model.train(); t0 = time.time(); rl = 0; n = 0; tstep = time.time()
        for si, (x, y) in enumerate(tl):
            x = x.to(dev, non_blocking=True); y = y.to(dev)
            opt.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast():
                if cfg.mixup_alpha > 0 and random.random() < cfg.mixup_p:
                    xm, ym = mixup(x, y, ncls, cfg.mixup_alpha)
                    lo = model(xm); loss = torch.sum(-ym * F.log_softmax(lo, 1), 1).mean()
                else:
                    lo = model(x); loss = F.cross_entropy(lo, y, label_smoothing=cfg.label_smoothing)
            scaler.scale(loss).backward()
            scaler.unscale_(opt); nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt); scaler.update(); ema.update(model)
            rl += loss.item() * x.size(0); n += x.size(0)
            if (si + 1) % args.log_every == 0:
                dt = time.time() - tstep; ips = args.log_every * x.size(0) / max(dt, 1e-6)
                print(f"  ep{ep} step {si+1}/{nsteps} loss={rl/max(1,n):.3f} {ips:.1f} img/s {dt/args.log_every:.2f}s/step", flush=True)
                tstep = time.time()
        sched.step()
        tv = time.time(); f1 = run_val(); vt = time.time() - tv
        ema.store(model); ema.copy_to(model); ema_f1 = run_val(); ema.restore(model)  # EMA-infer eval
        print(f"ep {ep:03d}/{cfg.epochs} loss={rl/max(1,n):.4f} val_f1={f1:.4f} ema_f1={ema_f1:.4f} "
              f"train={tv-t0:.1f}s val={vt:.1f}s", flush=True)
        if f1 > best:
            best = f1
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "classes": classes, "cfg": asdict(cfg), "fold": args.fold, "f1": f1},
                       out / f"best_{cfg.modality}_fold{args.fold}.pt")
        if ema_f1 > best_ema:
            best_ema = ema_f1
            ema.store(model); ema.copy_to(model)
            torch.save({"model": model.state_dict(), "ema": ema.state_dict(),
                        "classes": classes, "cfg": asdict(cfg), "fold": args.fold, "f1": ema_f1},
                       out / f"best_ema_{cfg.modality}_fold{args.fold}.pt")
            ema.restore(model)
    print(f"DONE best_val_macroF1={best:.4f} best_ema_val_macroF1={best_ema:.4f}")

    # ---- FINAL: TTA (temporal views) + logit-adjustment sweep on the best checkpoint ----
    print("=== FINAL TTA + logit-adjust eval ===", flush=True)
    best_path = (out / f"best_ema_{cfg.modality}_fold{args.fold}.pt") if best_ema >= best \
        else (out / f"best_{cfg.modality}_fold{args.fold}.pt")
    print("using", best_path.name, flush=True)
    ck = torch.load(best_path, map_location=dev); model.load_state_dict(ck["model"]); model.eval()
    prior = np.bincount(tr_df.label_id.values, minlength=ncls).astype(np.float64)
    logp = np.log(prior / prior.sum() + 1e-12)
    agg = None; yv = None
    for v in ("early", "center", "late"):
        dl = DataLoader(VideoDS(va_df, cfg, False, v), batch_size=args.batch_size * 2,
                        shuffle=False, num_workers=args.num_workers)
        lg, ys = [], []
        with torch.no_grad():
            for x, y in dl:
                x = x.to(dev, non_blocking=True)
                with torch.cuda.amp.autocast():
                    lo = model(x)
                lg.append(F.softmax(lo.float(), 1).cpu().numpy()); ys.append(np.asarray(y))
        lg = np.concatenate(lg); ys = np.concatenate(ys)
        agg = lg if agg is None else agg + lg; yv = ys
    agg /= 3.0
    f1_tta = f1_score(yv, agg.argmax(1), average="macro", labels=list(range(ncls)), zero_division=0)
    print(f"TTA(3-view) val_macroF1={f1_tta:.4f}", flush=True)
    best_combo = (0.0, f1_tta)
    for tau in (0.5, 1.0, 1.5, 2.0):
        pred = (np.log(agg + 1e-12) - tau * logp).argmax(1)  # subtract tau*log(prior) -> boost rare classes
        f = f1_score(yv, pred, average="macro", labels=list(range(ncls)), zero_division=0)
        print(f"  tau={tau} TTA+logit-adj val_macroF1={f:.4f}", flush=True)
        if f > best_combo[1]: best_combo = (tau, f)
    print(f"BEST single-model: TTA + logit-adj(tau={best_combo[0]}) val_macroF1={best_combo[1]:.4f}", flush=True)


if __name__ == "__main__":
    main()

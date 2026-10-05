"""Re-run TTA inference + submission generation using whichever checkpoint
(best.pt vs best_ema.pt) actually has the higher recorded val macro_f1 —
fixing a bug where train.py's original inference step always preferred
best_ema.pt if it existed, even when best.pt was clearly better (EMA with
decay=0.999 may not have converged within the run's epoch budget).

This does NOT retrain anything — it just reloads the better checkpoint and
redoes TTA inference on public_test, overwriting the (possibly wrong)
logits.npy / submission CSV from the original run.

Usage:
    python reinfer.py --work-dir submission/resnet18_bigru_f16 \
        --model resnet18 --temporal-head gru --num-frames 16 \
        --dataset-root /workspace/data/cv-aicontest --dataset-zip /workspace/data/archive.zip \
        --out-dir /workspace/submission --exp-name resnet18_bigru_f16
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import models
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from train import Config, VideoDataset, ResNetRNNClassifier, resolve_dataset_root, build_manifests  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", required=True)
    ap.add_argument("--out-dir", default="submission")
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--dataset-zip", required=True)
    ap.add_argument("--model", dest="model_name", required=True, choices=["resnet18", "resnet34"])
    ap.add_argument("--temporal-head", required=True, choices=["gru", "lstm"])
    ap.add_argument("--num-frames", type=int, required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--val-batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    args = ap.parse_args()

    cfg = Config(dataset_root=Path(args.dataset_root), out_dir=Path(args.out_dir), exp_name=args.exp_name,
                 model_name=args.model_name, temporal_head=args.temporal_head, num_frames=args.num_frames,
                 img_size=args.img_size, val_batch_size=args.val_batch_size, num_workers=args.num_workers)
    cfg._dataset_zip = Path(args.dataset_zip)
    cfg.dataset_root = resolve_dataset_root(cfg)
    cfg.train_dir = cfg.dataset_root / "train"
    cfg.test_dir = cfg.dataset_root / "public_test"
    cfg.work_dir = cfg.out_dir / cfg.exp_name
    cfg.best_ckpt = cfg.work_dir / "best.pt"
    cfg.best_ema_ckpt = cfg.work_dir / "best_ema.pt"
    cfg.submission_path = cfg.out_dir / f"cv_submission_{cfg.exp_name}.csv"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    _, test_df, classes, label2id, id2label, raw_by_clean = build_manifests(cfg)

    model = ResNetRNNClassifier(cfg, num_classes=len(classes)).to(device)

    best_ckpt = torch.load(cfg.best_ckpt, map_location=device) if cfg.best_ckpt.exists() else None
    best_ema_ckpt = torch.load(cfg.best_ema_ckpt, map_location=device) if cfg.best_ema_ckpt.exists() else None

    candidates = []
    if best_ckpt is not None:
        candidates.append(("best.pt", best_ckpt))
    if best_ema_ckpt is not None:
        candidates.append(("best_ema.pt", best_ema_ckpt))
    assert candidates, "No checkpoint found"

    name, ckpt = max(candidates, key=lambda nc: nc[1]["metrics"]["macro_f1"])
    print(f"Checkpoint comparison: " + ", ".join(f"{n}={c['metrics']['macro_f1']:.4f}" for n, c in candidates))
    print(f"Using BETTER checkpoint: {name} (val_macro_f1={ckpt['metrics']['macro_f1']:.4f}, epoch={ckpt['epoch']})")

    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    amp_enabled = device.type == "cuda"
    loader_kwargs = dict(num_workers=cfg.num_workers, pin_memory=device.type == "cuda",
                          persistent_workers=cfg.num_workers > 0)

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
    print("Saved corrected submission:", cfg.submission_path)

    # Update class_mapping.json's implicit "best" record isn't needed; history.csv
    # already has the correct per-epoch values, only the checkpoint CHOICE was wrong.
    print("Done.")


if __name__ == "__main__":
    main()

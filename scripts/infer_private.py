"""Run TTA inference on the PRIVATE test videos and build an NFD submission.

Works on any machine with a GPU + torch (Colab / Kaggle / Vast). It does NOT
need the train dir: class order comes from each run's class_mapping.json.

For each model work-dir it picks the better of best.pt / best_ema.pt by recorded
val macro_f1 (same fix as reinfer.py), runs 3-view TTA, then ensembles the two
models' logits weighted by their best val macro_f1. Output labels are
Unicode-NFD normalised (the contest grader compares raw strings against an
NFD ground truth -> NFC scored a flat 9.00, NFD scored 98).

Example:
  python infer_private.py \
    --private-dir data/private_test \
    --run submission/resnet18_bigru_f16:resnet18:gru:16 \
    --run submission/resnet34_bilstm_f24:resnet34:lstm:24 \
    --out submission/cv_private_predictions.csv
"""
import argparse
import json
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parent))
from train import Config, VideoDataset, ResNetRNNClassifier  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def load_run_logits(spec, private_dir, device, img_size, batch_size, num_workers):
    work_dir_s, model_name, head, frames = spec.split(":")
    work_dir = Path(work_dir_s)
    frames = int(frames)

    with open(work_dir / "class_mapping.json", encoding="utf-8") as f:
        mapping = json.load(f)
    id2label = {int(k): v for k, v in mapping["id2label"].items()}
    num_classes = len(mapping["classes"])

    # test_df: one row per private video (path + video_name), no labels
    rows = [{"path": str(p), "video_name": p.name}
            for p in sorted(private_dir.rglob("*")) if p.suffix.lower() in VIDEO_EXTS]
    test_df = pd.DataFrame(rows)
    print(f"[{work_dir.name}] {len(test_df)} private videos | classes={num_classes}")

    cfg = Config(dataset_root=Path("."), out_dir=Path("."), exp_name=work_dir.name,
                 model_name=model_name, temporal_head=head, num_frames=frames,
                 img_size=img_size, val_batch_size=batch_size, num_workers=num_workers)

    # pick better checkpoint by recorded val macro_f1
    cands = []
    for fn in ["best.pt", "best_ema.pt"]:
        if (work_dir / fn).exists():
            cands.append((fn, torch.load(work_dir / fn, map_location=device)))
    assert cands, f"no checkpoint in {work_dir}"
    name, ckpt = max(cands, key=lambda nc: nc[1]["metrics"]["macro_f1"])
    best_f1 = float(ckpt["metrics"]["macro_f1"])
    print(f"[{work_dir.name}] using {name} (val_macro_f1={best_f1:.4f}, epoch={ckpt['epoch']})")

    model = ResNetRNNClassifier(cfg, num_classes=num_classes).to(device)
    model.load_state_dict(ckpt["model"], strict=True)
    model.eval()

    amp = device.type == "cuda"
    lk = dict(num_workers=num_workers, pin_memory=amp, persistent_workers=num_workers > 0)

    def one_view(view):
        ds = VideoDataset(test_df, cfg, train=False, temporal_mode=view)
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, drop_last=False, **lk)
        lg, nm = [], []
        with torch.no_grad():
            for x, names in tqdm(loader, desc=f"{work_dir.name}:{view}"):
                x = x.to(device, non_blocking=True)
                with torch.cuda.amp.autocast(enabled=amp):
                    out = model(x)
                lg.append(out.float().cpu().numpy()); nm.extend(list(names))
        return nm, np.concatenate(lg, 0)

    names_ref, views = None, []
    for v in cfg.tta_views:
        nm, lg = one_view(v)
        names_ref = names_ref or nm
        assert names_ref == nm
        views.append(lg)
    mean_logits = np.mean(views, 0)
    np.save(work_dir / "private_test_logits.npy", mean_logits)
    return names_ref, mean_logits, id2label, best_f1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-dir", required=True)
    ap.add_argument("--run", action="append", required=True, dest="runs",
                    help="work_dir:model:head:frames  (repeat per model)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--normalize", default="NFD", choices=["NFD", "NFC", "none"])
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    private_dir = Path(args.private_dir)
    out = Path(args.out); out.parent.mkdir(parents=True, exist_ok=True)

    def write_sub(names, logits, id2label, path, tag):
        ids = logits.argmax(1)
        labels = [id2label[int(i)] for i in ids]
        if args.normalize != "none":
            labels = [unicodedata.normalize(args.normalize, l) for l in labels]
        sub = pd.DataFrame({"video_name": names, "label": labels})
        sub.to_csv(path, index=False, encoding="utf-8")
        print(f"\n[{tag}] SAVED {len(sub)} preds -> {path}  (normalize={args.normalize})", flush=True)
        print(f"[{tag}] top labels: " + ", ".join(f"{k}:{v}" for k, v in sub['label'].value_counts().head(5).items()), flush=True)

    # Run each model and WRITE ITS CSV IMMEDIATELY when it finishes
    # (so you can download it from /content/cvwork while the next model runs).
    results = []
    for spec in args.runs:
        r = load_run_logits(spec, private_dir, device, args.img_size, args.batch_size, args.num_workers)
        results.append(r)
        name = Path(spec.split(":")[0]).name
        write_sub(r[0], r[1], r[2], out.parent / f"cv_private_pred_{name}.csv", name)

    ref_names = results[0][0]
    for nm, _, _, _ in results:
        assert nm == ref_names, "video order mismatch between models"

    # Ensemble (needs all models) -> written last
    f1s = np.array([r[3] for r in results], dtype=np.float64)
    weights = f1s / f1s.sum()
    print("\nensemble weights:", {Path(s.split(':')[0]).name: round(float(w), 4) for s, w in zip(args.runs, weights)}, flush=True)
    ens = sum(w * r[1] for w, r in zip(weights, results))
    write_sub(ref_names, ens, results[0][2], out, "ENSEMBLE")


if __name__ == "__main__":
    main()

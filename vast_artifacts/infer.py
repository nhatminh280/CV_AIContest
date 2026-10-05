"""
Inference + submission for PTIT CV. Reuses train.py components.
TTA over temporal views, averages softmax. Auto-detects clean vs raw label
format from sample_submission.csv.

    python infer.py --data_root ./cv-aicontest --ckpt ./out/best_rgb_fold0.pt \
        --sample sample_submission.csv --out cv_submission.csv --views early,center,late
"""
import argparse
from pathlib import Path
import unicodedata as ud
import numpy as np, pandas as pd, torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from train import MainConfig, build_manifest, VideoDS, ResNetRNN, LABEL_FIX


def recover_label(s):
    """Undo zipfile CP437 mojibake, fix TCVN3/VNI-corrupted folders, normalize NFC."""
    try:
        s = s.encode("cp437").decode("utf-8")   # zipfile wrote UTF-8 names decoded as cp437
    except Exception:
        pass
    s = LABEL_FIX.get(s, s)                      # 23 genuinely-corrupted folder names
    return ud.normalize("NFC", s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="cv_submission.csv")
    ap.add_argument("--sample", default=None)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--num_workers", type=int, default=16)
    ap.add_argument("--views", default="early,center,late")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.ckpt, map_location=dev)
    classes = ckpt["classes"]; ncls = len(classes)
    fields = MainConfig.__dataclass_fields__
    cfg = MainConfig(**{k: v for k, v in ckpt["cfg"].items()
                        if k in fields and not isinstance(v, str) or k in ("modality", "model_name", "rnn")})
    # robust: force the scalars actually used in inference
    cfg.modality = ckpt["cfg"].get("modality", "rgb")
    cfg.img_size = int(ckpt["cfg"].get("img_size", 224))
    cfg.num_frames = int(ckpt["cfg"].get("num_frames", 16))
    cfg.model_name = ckpt["cfg"].get("model_name", "resnet18")
    cfg.hidden_size = int(ckpt["cfg"].get("hidden_size", 256))
    cfg.rnn_layers = int(ckpt["cfg"].get("rnn_layers", 2))
    print(f"ckpt f1={ckpt.get('f1')} modality={cfg.modality} frames={cfg.num_frames} img={cfg.img_size}")

    id2label = {i: c for i, c in enumerate(classes)}
    tr, te, _, _ = build_manifest(Path(args.data_root))
    raw_by_clean = tr.drop_duplicates("label").set_index("label")["raw_label"].to_dict()
    print(f"test videos: {len(te)}")

    in_ch = 3 if cfg.modality == "rgb" else 2
    model = ResNetRNN(cfg, ncls, in_ch).to(dev)
    model.load_state_dict(ckpt["model"]); model.eval()

    views = args.views.split(",")
    probs = None; names = None
    for v in views:
        ds = VideoDS(te, cfg, train=False, tmode=v)
        dl = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
        vp, vn = [], []
        with torch.no_grad():
            for x, nm in dl:
                x = x.to(dev, non_blocking=True)
                with torch.cuda.amp.autocast():
                    lo = model(x)
                vp.append(F.softmax(lo.float(), 1).cpu().numpy()); vn += list(nm)
        vp = np.concatenate(vp)
        if names is None:
            names = vn
        else:
            assert names == vn, "view order mismatch"
        probs = vp if probs is None else probs + vp
        print(f"view {v} done")
    probs /= len(views)
    pred = probs.argmax(1)
    clean_labels = [id2label[int(i)] for i in pred]

    labels = [recover_label(c) for c in clean_labels]   # fix encoding -> clean NFC Vietnamese
    if args.sample and Path(args.sample).exists():
        s = pd.read_csv(args.sample)
        samp_nfc = {ud.normalize("NFC", str(x)): str(x) for x in s["label"].dropna().unique()}
        matched = sum(1 for l in set(labels) if l in samp_nfc)
        print(f"unique labels matching sample vocab: {matched}/{len(set(labels))}")
        labels = [samp_nfc.get(l, l) for l in labels]   # use exact sample_submission spelling
        if "video_name" in s.columns and set(s["video_name"].astype(str)) == set(names):
            m = dict(zip(names, labels)); order = list(s["video_name"].astype(str))
            labels = [m[n] for n in order]; names = order
            print("reordered to sample_submission order")

    sub = pd.DataFrame({"video_name": names, "label": labels})
    sub.to_csv(args.out, index=False, encoding="utf-8")
    print("saved", args.out, "rows", len(sub))
    print(sub.head(8).to_string())
    assert sub["video_name"].duplicated().sum() == 0, "duplicate video_name"
    assert sub["label"].isna().sum() == 0, "NaN label"
    assert len(sub) == len(te), f"row count {len(sub)} != test {len(te)}"
    print("label value counts (top 5):"); print(sub["label"].value_counts().head())
    print("SANITY_OK")


if __name__ == "__main__":
    main()

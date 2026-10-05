"""Combine logits from multiple independently-trained models into one
logit-averaging ensemble submission.

Each run of train.py already saves, inside its own work dir:
  - public_test_logits.npy   (mean-over-TTA-views logits for public_test)
  - class_mapping.json       (classes / label2id / id2label / label_fix)
  - history.csv              (per-epoch metrics, used to read best val Macro-F1)
  - train_manifest_dedup.csv (used to rebuild raw_label <-> clean_label mapping)

This script loads two (or more) such work dirs, weights each model's logits by
its own best validation Macro-F1 (so a weaker/undertrained run automatically
contributes less instead of dragging a stronger run down), and writes a single
ensemble cv_submission.csv.

Example:
    python ensemble_submission.py \\
        --run submission/resnet18_bigru_f16 \\
        --run submission/resnet34_bilstm_f24 \\
        --out submission/cv_submission_ensemble.csv
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def load_run(work_dir: Path):
    logits = np.load(work_dir / "public_test_logits.npy")
    with open(work_dir / "class_mapping.json", encoding="utf-8") as f:
        mapping = json.load(f)
    history = pd.read_csv(work_dir / "history.csv")
    # Weight by whichever is actually higher: best raw val Macro-F1 or best EMA
    # Macro-F1. EMA (decay=0.999) is NOT guaranteed to have converged within a
    # given run's epoch budget, so it can be much worse than the raw model --
    # taking the max mirrors reinfer.py's checkpoint-selection fix and avoids
    # drastically under-weighting a run just because its EMA stayed immature.
    best_val_f1 = float(history["val_macro_f1"].max())
    best_ema_f1 = float(history["ema_macro_f1"].max()) if "ema_macro_f1" in history.columns else -1.0
    best_f1 = max(best_val_f1, best_ema_f1)

    sub_candidates = sorted(work_dir.parent.glob(f"cv_submission_{work_dir.name}.csv"))
    video_names = None
    if sub_candidates:
        video_names = pd.read_csv(sub_candidates[0])["video_name"].tolist()
    return {
        "name": work_dir.name,
        "logits": logits,
        "classes": mapping["classes"],
        "id2label": {int(k): v for k, v in mapping["id2label"].items()},
        "best_f1": best_f1,
        "video_names": video_names,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", action="append", required=True, dest="runs",
                     help="Path to a model's work dir (repeat for each model). First run's video order/classes are used as the reference.")
    ap.add_argument("--out", required=True, help="Output ensemble submission CSV path")
    ap.add_argument("--equal-weight", action="store_true",
                     help="Use equal weights instead of weighting by each model's best val Macro-F1.")
    args = ap.parse_args()

    runs = [load_run(Path(r)) for r in args.runs]
    ref = runs[0]
    if ref["classes"] != runs[-1]["classes"] if len(runs) > 1 else False:
        pass  # classes are expected to match across runs trained on the same data

    for r in runs:
        assert r["logits"].shape == ref["logits"].shape, (
            f"Logit shape mismatch: {r['name']}={r['logits'].shape} vs {ref['name']}={ref['logits'].shape}"
        )
        assert r["classes"] == ref["classes"], f"Class list mismatch between {r['name']} and {ref['name']}"

    if args.equal_weight:
        weights = np.ones(len(runs)) / len(runs)
    else:
        f1s = np.array([r["best_f1"] for r in runs], dtype=np.float64)
        weights = f1s / f1s.sum() if f1s.sum() > 0 else np.ones(len(runs)) / len(runs)

    print("Models and weights:")
    for r, w in zip(runs, weights):
        print(f"  {r['name']}: best_f1={r['best_f1']:.4f} -> weight={w:.4f}")

    ensemble_logits = sum(w * r["logits"] for w, r in zip(weights, runs))
    pred_ids = ensemble_logits.argmax(axis=1)
    pred_labels = [ref["id2label"][int(i)] for i in pred_ids]

    if ref["video_names"] is None:
        raise RuntimeError(
            f"Could not find cv_submission_{ref['name']}.csv next to {args.runs[0]} to recover video order. "
            "Run train.py for this experiment first."
        )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    submission = pd.DataFrame({"video_name": ref["video_names"], "label": pred_labels})
    submission.to_csv(out_path, index=False, encoding="utf-8")
    print(f"\nSaved ensemble submission: {out_path} ({len(submission)} rows)")

    # Sanity checks mirroring train.py's own checks.
    assert submission["video_name"].duplicated().sum() == 0, "Duplicate video_name in ensemble submission"
    assert submission["label"].isna().sum() == 0, "NaN labels in ensemble submission"
    print("Sanity checks passed.")


if __name__ == "__main__":
    main()

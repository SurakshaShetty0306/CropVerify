"""Secondary Optional Sensitivity Check for Task 6 (Strictly Separate from Primary Baseline).

Evaluates Task 4's uniform JPEG preprocessing (B_uniform_Q85, C_multi_Q75) at fixed threshold=0.5
and temperature=1.3 across full Task 3 test & unseen cross-dataset cohorts (never using test labels
to tune thresholds and never overwriting primary baseline metrics).
"""
import csv
import io
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CROPVERIFY_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CROPVERIFY_ROOT)
sys.path.insert(0, HERE)

from core import cnn_detector
from scripts import train_advanced_forensics as T
import evaluate_frozen_cnn as base_eval

OUT_DIR = os.path.join(HERE, "output")


def _recompress_jpeg(im: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    im.convert("RGB").save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as j:
        return j.convert("RGB")


def run_secondary_sensitivity(batch_size: int = 48):
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 4)))

    model, meta, err = cnn_detector._load_cached()
    if model is None or err:
        raise RuntimeError(f"Failed loading frozen CNN: {err}")
    arch = meta.get("arch", "unet_resnet18_6ch")
    size = int(meta.get("input_size", 224))
    ela_q = int(meta.get("ela_quality", 90))
    thresh = float(meta.get("decision_threshold", 0.5))
    temp = float((meta.get("calibration") or {}).get("temperature") or 1.0)

    cohorts = [c for c in base_eval.build_evaluation_cohorts() if c["role"] in ("TEST", "UNSEEN_CROSS")]
    reader = T.ArchiveReader()

    strategies = (
        ("SECONDARY_B_uniform_Q85", 85),
        ("SECONDARY_C_uniform_Q75", 75),
    )

    rows = []
    t0 = time.time()
    for strat_name, q in strategies:
        for c in cohorts:
            bx, labels = [], []
            pcal_all, praw_all = [], []
            for r in c["records"]:
                raw = reader.read_bytes(r, "img_member")
                with Image.open(io.BytesIO(raw)) as im:
                    im_q = _recompress_jpeg(im, q)
                    arr = cnn_detector.compute_rgb_ela_array(im_q, size=size, ela_quality=ela_q, arch=arch)
                bx.append(arr)
                labels.append(int(r["label"]))
                if len(bx) >= batch_size:
                    with torch.no_grad():
                        cls_lg, _ = model(torch.from_numpy(np.stack(bx)))
                    lg_np = cls_lg.cpu().numpy().astype(np.float64)
                    praw_all.extend((1.0 / (1.0 + np.exp(-np.clip(lg_np, -20.0, 20.0)))).tolist())
                    pcal_all.extend((1.0 / (1.0 + np.exp(-np.clip(lg_np / max(0.05, temp), -20.0, 20.0)))).tolist())
                    bx.clear()
            if bx:
                with torch.no_grad():
                    cls_lg, _ = model(torch.from_numpy(np.stack(bx)))
                lg_np = cls_lg.cpu().numpy().astype(np.float64)
                praw_all.extend((1.0 / (1.0 + np.exp(-np.clip(lg_np, -20.0, 20.0)))).tolist())
                pcal_all.extend((1.0 / (1.0 + np.exp(-np.clip(lg_np / max(0.05, temp), -20.0, 20.0)))).tolist())

            yt = np.array(labels, dtype=np.int64)
            pc = np.array(pcal_all, dtype=np.float64)
            pr = np.array(praw_all, dtype=np.float64)
            cm = base_eval.compute_detailed_classification(yt, pc, pr, thresh, temp)
            row = {
                "analysis_type": "SECONDARY_SENSITIVITY_ONLY",
                "strategy": strat_name,
                "jpeg_quality": q,
                "cohort": c["cohort"],
                "role": c["role"],
                "n": cm["n"],
                "authentic_n": cm["authentic_n"],
                "manipulated_n": cm["manipulated_n"],
                "threshold": cm["threshold"],
                "temperature": cm["temperature"],
                "accuracy": cm["accuracy"],
                "balanced_accuracy": cm["balanced_accuracy"],
                "precision": cm["precision"],
                "recall": cm["recall"],
                "specificity": cm["specificity"],
                "f1_score": cm["f1_score"],
                "roc_auc": cm["roc_auc"],
                "fpr_authentic": cm["fpr_authentic"],
                "fnr_manipulated": cm["fnr_manipulated"],
                "mean_prob_auth": cm["mean_prob_auth"],
                "mean_prob_manip": cm["mean_prob_manip"],
            }
            rows.append(row)
            print(
                f"  [{strat_name}] {c['cohort']:20s} bal_acc={cm['balanced_accuracy']:.4f} "
                f"spec={cm['specificity']:.4f} rec={cm['recall']:.4f} auc={cm['roc_auc']}",
                flush=True,
            )
    reader.close()

    out_csv = os.path.join(OUT_DIR, "secondary_format_sensitivity.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Secondary sensitivity finished in {time.time() - t0:.1f}s -> {out_csv}", flush=True)


if __name__ == "__main__":
    run_secondary_sensitivity()

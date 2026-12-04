"""Train and evaluate 6-channel ForensicResNet18 (RGB + Native-Resolution ELA) on scene-split IMD2020.

Usage:
    python scripts/train_forensics_cnn.py --zip "C:\\Users\\HP\\Downloads\\IMD2020.zip"
"""
import argparse
import io
import json
import os
import random
import sys
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from PIL import Image, ImageChops
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import cnn_detector

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]


def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _extract_native_rgb_ela_uint8(raw_bytes: bytes, size: int = 224, ela_quality: int = 90) -> np.ndarray:
    """Compute ELA at native resolution FIRST, then resize both RGB and ELA cleanly to (6, size, size)."""
    with Image.open(io.BytesIO(raw_bytes)) as im:
        rgb_full = im.convert("RGB")
    buf = io.BytesIO()
    rgb_full.save(buf, "JPEG", quality=ela_quality)
    buf.seek(0)
    with Image.open(buf) as resaved:
        diff_full = ImageChops.difference(rgb_full, resaved.convert("RGB"))

    rgb_res = rgb_full.resize((size, size), Image.Resampling.BILINEAR)
    ela_res = diff_full.resize((size, size), Image.Resampling.BILINEAR)
    rgb_u8 = np.asarray(rgb_res, dtype=np.uint8)
    ela_f = np.clip((np.asarray(ela_res, dtype=np.float32) / 255.0) * 10.0, 0.0, 1.0)
    ela_u8 = np.clip(ela_f * 255.0, 0, 255).astype(np.uint8)
    stacked = np.concatenate([rgb_u8, ela_u8], axis=-1)
    return np.transpose(stacked, (2, 0, 1))


def build_scene_splits(zip_path: str, seed: int = 42):
    """Group all IMD2020 images by scene folder ID so zero scenes leak across train/val/test."""
    by_scene = defaultdict(list)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            bn = os.path.basename(info.filename).lower()
            ext = os.path.splitext(bn)[1]
            if ext not in (".jpg", ".jpeg", ".png") or "_mask" in bn:
                continue
            scene_id = info.filename.split("/")[0]
            label = 0 if "_orig" in bn else 1
            by_scene[scene_id].append((info.filename, label, ext))

    rng = random.Random(seed)
    scenes_meta = sorted(
        [(sc, sum(1 for _, y, _ in rows if y == 1)) for sc, rows in by_scene.items()],
        key=lambda x: (x[1], x[0]),
    )
    train_sc, val_sc, test_sc = [], [], []
    for i in range(0, len(scenes_meta), 20):
        chunk = [x[0] for x in scenes_meta[i : i + 20]]
        rng.shuffle(chunk)
        n = len(chunk)
        n_test = max(1, round(n * 0.15)) if n >= 5 else 0
        n_val = max(1, round(n * 0.15)) if n >= 7 else 0
        test_sc.extend(chunk[:n_test])
        val_sc.extend(chunk[n_test : n_test + n_val])
        train_sc.extend(chunk[n_test + n_val :])

    assert not (set(train_sc) & set(val_sc))
    assert not (set(train_sc) & set(test_sc))
    assert not (set(val_sc) & set(test_sc))
    return by_scene, set(train_sc), set(val_sc), set(test_sc)


class CachedForensicDataset(Dataset):
    def __init__(self, arrays, labels, augment=False):
        self.arrays = arrays
        self.labels = labels
        self.augment = augment

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        arr = self.arrays[idx]
        if self.augment and random.random() < 0.5:
            arr = arr[:, :, ::-1]
        rgb = arr[:3].astype(np.float32) / 255.0
        rgb = (rgb - IMAGENET_MEAN) / IMAGENET_STD
        ela = (arr[3:].astype(np.float32) / 255.0 - 0.5) / 0.5
        if self.augment and random.random() < 0.4:
            rgb = rgb * np.float32(random.uniform(0.92, 1.08))
        x = np.concatenate([rgb, ela], axis=0)
        return torch.from_numpy(np.ascontiguousarray(x)), torch.tensor(self.labels[idx], dtype=torch.float32)


def compute_metrics(y_true, y_prob, thresh=0.5):
    y_t = np.asarray(y_true, dtype=int)
    y_p = (np.asarray(y_prob, dtype=float) >= thresh).astype(int)
    tp = int(((y_t == 1) & (y_p == 1)).sum())
    tn = int(((y_t == 0) & (y_p == 0)).sum())
    fp = int(((y_t == 0) & (y_p == 1)).sum())
    fn = int(((y_t == 1) & (y_p == 0)).sum())
    total = max(1, len(y_t))
    acc = (tp + tn) / total
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    f1 = (2 * prec * rec) / max(1e-9, prec + rec) if (prec + rec) > 0 else 0.0
    neg_prec = tn / max(1, tn + fn)
    neg_f1 = (2 * neg_prec * spec) / max(1e-9, neg_prec + spec) if (neg_prec + spec) > 0 else 0.0
    macro_f1 = 0.5 * (f1 + neg_f1)
    bal_acc = 0.5 * (rec + spec)
    return {
        "n": int(len(y_t)),
        "authentic_n": int((y_t == 0).sum()),
        "manipulated_n": int((y_t == 1).sum()),
        "threshold": round(float(thresh), 3),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "macro_f1": round(macro_f1, 4),
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def eval_loader(model, loader):
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for xb, yb in loader:
            logits = model(xb).reshape(-1)
            p = torch.sigmoid(logits).cpu().numpy()
            probs.extend(p.tolist())
            labels.extend(yb.cpu().numpy().tolist())
    return np.asarray(labels, dtype=int), np.asarray(probs, dtype=float)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default=r"C:\Users\HP\Downloads\IMD2020.zip")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(6, os.cpu_count() or 4))

    t0 = time.time()
    print(f"Scanning {args.zip}...")
    by_scene, train_sc, val_sc, test_sc = build_scene_splits(args.zip, seed=args.seed)
    print(f"Scenes -> train: {len(train_sc)}, val: {len(val_sc)}, test: {len(test_sc)}")

    split_data = {k: {"arrs": [], "labels": [], "exts": []} for k in ("train", "val", "test")}
    corrupt = 0
    with zipfile.ZipFile(args.zip, "r") as zf:
        for sc, items in sorted(by_scene.items()):
            sp = "train" if sc in train_sc else ("val" if sc in val_sc else "test")
            for fname, lbl, ext in items:
                try:
                    raw = zf.read(fname)
                    arr = _extract_native_rgb_ela_uint8(raw, size=args.size, ela_quality=90)
                    split_data[sp]["arrs"].append(arr)
                    split_data[sp]["labels"].append(lbl)
                    split_data[sp]["exts"].append(ext)
                except Exception:
                    corrupt += 1

    for sp in ("train", "val", "test"):
        n = len(split_data[sp]["labels"])
        pos = sum(split_data[sp]["labels"])
        print(f"Split {sp}: {n} images (authentic={n - pos}, manipulated={pos})")
    print(f"Decoded & cached native ELA in {time.time() - t0:.1f}s (skipped corrupt={corrupt})")

    tr_labels = np.asarray(split_data["train"]["labels"], dtype=int)
    n_pos = max(1, int((tr_labels == 1).sum()))
    n_neg = max(1, int((tr_labels == 0).sum()))
    sample_weights = [1.0 / n_pos if y == 1 else 1.0 / n_neg for y in tr_labels]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(tr_labels), replacement=True)

    train_ds = CachedForensicDataset(split_data["train"]["arrs"], split_data["train"]["labels"], augment=True)
    val_ds = CachedForensicDataset(split_data["val"]["arrs"], split_data["val"]["labels"], augment=False)
    test_ds = CachedForensicDataset(split_data["test"]["arrs"], split_data["test"]["labels"], augment=False)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False)

    model = cnn_detector._build_resnet18_6ch(pretrained=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model: ForensicResNet18 6-ch ({n_params:,} params) initialized from cached ImageNet weights")

    criterion = nn.BCEWithLogitsLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    best_bal = -1.0
    best_state = None
    best_epoch = 0

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in train_loader:
            opt.zero_grad()
            logits = model(xb).reshape(-1)
            smooth_y = yb * 0.94 + 0.03
            loss = criterion(logits, smooth_y)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item()) * len(yb)
        sched.step()

        vy, vp = eval_loader(model, val_loader)
        vm = compute_metrics(vy, vp, thresh=0.5)
        tr_loss = loss_sum / max(1, len(train_ds))
        print(
            f"Epoch {ep:02d}/{args.epochs} | loss={tr_loss:.4f} | "
            f"val_acc={vm['accuracy']:.3f} bal_acc={vm['balanced_accuracy']:.3f} "
            f"spec={vm['specificity']:.3f} rec={vm['recall']:.3f} macro_f1={vm['macro_f1']:.3f}"
        )
        if vm["balanced_accuracy"] > best_bal:
            best_bal = vm["balanced_accuracy"]
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = ep

    model.load_state_dict(best_state)
    vy, vp = eval_loader(model, val_loader)

    # Select threshold on validation split maximizing balanced accuracy (with tie-break on macro_f1)
    best_th = 0.5
    best_key = (-1.0, -1.0)
    for th in np.linspace(0.25, 0.75, 51):
        m = compute_metrics(vy, vp, thresh=float(th))
        key = (m["balanced_accuracy"], m["macro_f1"])
        if key > best_key:
            best_key = key
            best_th = float(th)
    val_metrics = compute_metrics(vy, vp, thresh=best_th)

    ty, tp_prob = eval_loader(model, test_loader)
    test_metrics = compute_metrics(ty, tp_prob, thresh=best_th)
    jpg_mask = np.asarray([e in (".jpg", ".jpeg") for e in split_data["test"]["exts"]], dtype=bool)
    test_jpg_metrics = compute_metrics(ty[jpg_mask], tp_prob[jpg_mask], thresh=best_th) if jpg_mask.any() else None

    print("=== VALIDATION METRICS (best epoch", best_epoch, ") ===", val_metrics)
    print("=== HELD-OUT TEST METRICS (ALL) ===", test_metrics)
    print("=== HELD-OUT TEST METRICS (JPEG-ONLY) ===", test_jpg_metrics)

    os.makedirs(cnn_detector.DEFAULT_MODEL_DIR, exist_ok=True)
    torch.save(best_state, cnn_detector.DEFAULT_MODEL_PATH)
    meta = {
        "arch": "resnet18_6ch",
        "model_name": "ForensicResNet18 (RGB + Native ELA 6-ch)",
        "dataset": "IMD2020 (scene-grouped split: 70/15/15, zero scene overlap)",
        "in_channels": 6,
        "input_size": args.size,
        "ela_quality": 90,
        "num_parameters": n_params,
        "epochs_trained": args.epochs,
        "best_epoch": best_epoch,
        "decision_threshold": round(best_th, 3),
        "split_counts": {
            "train_scenes": len(train_sc),
            "val_scenes": len(val_sc),
            "test_scenes": len(test_sc),
            "train_images": len(train_ds),
            "val_images": len(val_ds),
            "test_images": len(test_ds),
            "corrupt_skipped": corrupt,
        },
        "val_metrics": val_metrics,
        "test_metrics": test_metrics,
        "test_jpg_only_metrics": test_jpg_metrics,
        "limitations": (
            "Trained on IMD2020 general/Reddit-style image manipulations (414 scenes, 414 authentic / 2010 manipulated), "
            "not agricultural crop damage photographs. Scores are uncalibrated and intended strictly as a manual-review screen."
        ),
    }
    with open(cnn_detector.DEFAULT_META_PATH, "w", encoding="utf-8") as fh:
        json.dump(meta, fh, indent=2)
    print("Saved model to:", cnn_detector.DEFAULT_MODEL_PATH)
    print("Saved metadata to:", cnn_detector.DEFAULT_META_PATH)


if __name__ == "__main__":
    main()

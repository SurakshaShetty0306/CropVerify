"""Train, calibrate, localize, and benchmark ForensicUNetResNet18 across multiple public datasets.

Datasets used (all leakage-free scene/source grouped):
- Training / Validation / In-Distribution Held-out Test:
  * IMD2020 (scene-grouped 70/15/15 split matching baseline seed=42)
  * CocoGlide (paired scene ID 70/15/15 split)
  * CASIA2.0 (Union-Find connected source ID 70/15/15 split across auth + manip)
- Strictly Unseen Cross-Dataset Benchmarks (0 samples used in training or validation):
  * Columbia Uncompressed Splicing (183 auth + 180 manip + 180 masks)
  * Coverage Copy-Move (100 auth + 100 manip + 100 masks)

Also benchmarks the backed-up legacy ForensicResNet18 model on the identical splits
and saves calibrated ForensicUNetResNet18 weights + metadata to core/models/.
"""
import argparse
import glob
import io
import json
import os
import random
import re
import sys
import tarfile
import time
import zipfile
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from core import cnn_detector

DEFAULT_IMD_ZIP = r"C:\Users\HP\Downloads\IMD2020.zip"
DEFAULT_TAR_DIR = (
    r"C:\Users\HP\.gemini\antigravity\brain\d3a0739a-1d23-41de-9b2e-be12e1d9cad2"
    r"\scratch\forensics_datasets"
)
DEFAULT_MEMMAP_DIR = (
    r"C:\Users\HP\.gemini\antigravity\brain\d3a0739a-1d23-41de-9b2e-be12e1d9cad2"
    r"\scratch\forensics_memmap"
)
DEFAULT_REPORT_JSON = (
    r"C:\Users\HP\.gemini\antigravity\brain\d3a0739a-1d23-41de-9b2e-be12e1d9cad2"
    r"\scratch\forensics_comparison_report.json"
)
DEFAULT_BACKUP_PT = os.path.join(
    ROOT, "backups", "adv_forensics_20261203_191402", "core", "models", "forensic_cnn.pt"
)
DEFAULT_BACKUP_META = os.path.join(
    ROOT, "backups", "adv_forensics_20261203_191402", "core", "models", "forensic_cnn_meta.json"
)

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
_CASIA_SRC_RE = re.compile(r"([a-z]{3}\d{5})", re.IGNORECASE)


def set_seed(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class UnionFind:
    def __init__(self):
        self.parent = {}

    def find(self, x):
        p = self.parent.setdefault(x, x)
        if p != x:
            self.parent[x] = self.find(p)
        return self.parent[x]

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def _split_groups_70_15_15(group_items: dict, seed: int = 42):
    """Stratified 70/15/15 split by group (each group has >=1 items)."""
    rng = random.Random(seed)
    meta = sorted(
        [(g, sum(1 for it in rows if it["label"] == 1)) for g, rows in group_items.items()],
        key=lambda x: (x[1], x[0]),
    )
    train_g, val_g, test_g = set(), set(), set()
    for i in range(0, len(meta), 20):
        chunk = [x[0] for x in meta[i : i + 20]]
        rng.shuffle(chunk)
        n = len(chunk)
        n_test = max(1, round(n * 0.15)) if n >= 5 else 0
        n_val = max(1, round(n * 0.15)) if n >= 7 else 0
        test_g.update(chunk[:n_test])
        val_g.update(chunk[n_test : n_test + n_val])
        train_g.update(chunk[n_test + n_val :])
    assert not (train_g & val_g)
    assert not (train_g & test_g)
    assert not (val_g & test_g)
    return train_g, val_g, test_g


def index_imd2020(zip_path: str, seed: int = 42):
    """Exact same scene split as baseline ForensicResNet18 so test scenes are identical."""
    by_scene = defaultdict(list)
    mask_lookup = {}
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = [info.filename for info in zf.infolist() if not info.is_dir()]
        for fn in names:
            if "_mask" in fn.lower() and fn.lower().endswith(".png"):
                mask_lookup[fn.lower()] = fn
        for fn in names:
            bn = os.path.basename(fn).lower()
            ext = os.path.splitext(bn)[1]
            if ext not in (".jpg", ".jpeg", ".png") or "_mask" in bn:
                continue
            scene_id = fn.split("/")[0]
            label = 0 if "_orig" in bn else 1
            mask_member = None
            has_mask = False
            if label == 0:
                has_mask = True
            else:
                cand = (fn.rsplit(".", 1)[0] + "_mask.png").lower()
                if cand in mask_lookup:
                    mask_member = mask_lookup[cand]
                    has_mask = True
            by_scene[scene_id].append({
                "dataset": "IMD2020",
                "source_type": "zip",
                "archive": zip_path,
                "img_member": fn,
                "mask_member": mask_member,
                "has_mask": has_mask,
                "label": label,
                "ext": ext,
                "group": f"imd:{scene_id}",
            })
    tr_g, va_g, te_g = _split_groups_70_15_15(by_scene, seed=seed)
    splits = {"train": [], "val": [], "test": []}
    for sc, rows in by_scene.items():
        sp = "train" if sc in tr_g else ("val" if sc in va_g else "test")
        splits[sp].extend(rows)
    return splits


def _index_tar_dataset(tar_paths: list, dataset_name: str):
    """Index tar archives storing .cls, .png, and optional .mask.png per sample stem."""
    records = []
    for tpath in sorted(tar_paths):
        by_stem = defaultdict(dict)
        with tarfile.open(tpath, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name
                if name.endswith(".mask.png"):
                    stem = name[: -len(".mask.png")]
                    by_stem[stem]["mask_member"] = name
                elif name.endswith(".cls"):
                    stem = name[: -len(".cls")]
                    cls_txt = tf.extractfile(m).read().decode("utf-8", errors="ignore").strip()
                    by_stem[stem]["cls"] = 1 if cls_txt == "1" else 0
                elif name.endswith(".png"):
                    stem = name[: -len(".png")]
                    by_stem[stem]["img_member"] = name
        for stem, info in by_stem.items():
            if "img_member" not in info:
                continue
            label = info.get("cls")
            if label is None:
                label = 1 if "/manip/" in stem.lower() else 0
            mask_m = info.get("mask_member")
            has_mask = (label == 0) or (mask_m is not None)
            orig_ext = os.path.splitext(stem)[1].lower() or ".png"
            records.append({
                "dataset": dataset_name,
                "source_type": "tar",
                "archive": tpath,
                "img_member": info["img_member"],
                "mask_member": mask_m,
                "has_mask": has_mask,
                "label": int(label),
                "ext": orig_ext,
                "stem": os.path.basename(stem),
            })
    return records


def index_cocoglide(tar_dir: str, seed: int = 42):
    tars = glob.glob(os.path.join(tar_dir, "CocoGlide-*.tar"))
    recs = _index_tar_dataset(tars, "CocoGlide")
    by_group = defaultdict(list)
    for r in recs:
        sc = r["stem"].split(".")[0]
        r["group"] = f"coco:{sc}"
        by_group[sc].append(r)
    tr_g, va_g, te_g = _split_groups_70_15_15(by_group, seed=seed)
    splits = {"train": [], "val": [], "test": []}
    for sc, rows in by_group.items():
        sp = "train" if sc in tr_g else ("val" if sc in va_g else "test")
        splits[sp].extend(rows)
    return splits


def index_casia2(tar_dir: str, seed: int = 42):
    tars = glob.glob(os.path.join(tar_dir, "CASIA2.0-*.tar"))
    recs = _index_tar_dataset(tars, "CASIA2.0")
    uf = UnionFind()
    rec_root_keys = []
    for idx, r in enumerate(recs):
        tokens = [t.lower() for t in _CASIA_SRC_RE.findall(r["stem"])]
        if not tokens:
            tokens = [f"uniq_{idx}_{r['stem']}"]
        anchor = tokens[0]
        for t in tokens[1:]:
            uf.union(anchor, t)
        rec_root_keys.append(anchor)

    by_comp = defaultdict(list)
    for r, anchor in zip(recs, rec_root_keys):
        comp = uf.find(anchor)
        r["group"] = f"casia:{comp}"
        by_comp[comp].append(r)

    tr_g, va_g, te_g = _split_groups_70_15_15(by_comp, seed=seed)
    splits = {"train": [], "val": [], "test": []}
    for comp, rows in by_comp.items():
        sp = "train" if comp in tr_g else ("val" if comp in va_g else "test")
        splits[sp].extend(rows)
    return splits


def index_cross_dataset(tar_dir: str, prefix: str, dataset_name: str):
    tars = glob.glob(os.path.join(tar_dir, f"{prefix}-*.tar"))
    recs = _index_tar_dataset(tars, dataset_name)
    for r in recs:
        r["group"] = f"{dataset_name.lower()}:{r['stem']}"
    return recs


class ArchiveReader:
    """Keep archive handles open for fast sequential member extraction."""

    def __init__(self):
        self._zips = {}
        self._tars = {}

    def read_bytes(self, rec: dict, member_key: str) -> bytes:
        member = rec.get(member_key)
        if not member:
            return b""
        arc = rec["archive"]
        if rec["source_type"] == "zip":
            zf = self._zips.get(arc)
            if zf is None:
                zf = zipfile.ZipFile(arc, "r")
                self._zips[arc] = zf
            return zf.read(member)
        tf = self._tars.get(arc)
        if tf is None:
            tf = tarfile.open(arc, "r")
            self._tars[arc] = tf
        return tf.extractfile(member).read()

    def close(self):
        for zf in self._zips.values():
            zf.close()
        for tf in self._tars.values():
            tf.close()
        self._zips.clear()
        self._tars.clear()


def _extract_sample_pair(
    reader: ArchiveReader,
    rec: dict,
    size: int = 224,
    mask_size: int = 112,
    ela_quality: int = 90,
    jpeg_aug_prob: float = 0.0,
    rng: random.Random = None,
):
    raw_img = reader.read_bytes(rec, "img_member")
    with Image.open(io.BytesIO(raw_img)) as im:
        rgb = im.convert("RGB")

    # Optional mild JPEG recompression on training split only to avoid PNG/JPG header shortcuts
    if jpeg_aug_prob > 0.0 and rng is not None and rng.random() < jpeg_aug_prob:
        q = rng.randint(75, 96)
        buf = io.BytesIO()
        rgb.save(buf, "JPEG", quality=q)
        buf.seek(0)
        with Image.open(buf) as recomp:
            rgb = recomp.convert("RGB")

    feat_u8 = cnn_detector.extract_forensic_channels_u8(rgb, size=size, ela_quality=ela_quality)

    if rec["label"] == 0:
        mask_u8 = np.zeros((mask_size, mask_size), dtype=np.uint8)
        has_mask = True
    elif rec.get("mask_member"):
        raw_mask = reader.read_bytes(rec, "mask_member")
        with Image.open(io.BytesIO(raw_mask)) as mim:
            m_res = mim.convert("L").resize((mask_size, mask_size), Image.Resampling.NEAREST)
            mask_u8 = (np.asarray(m_res, dtype=np.uint8) > 127).astype(np.uint8)
            has_mask = True
    else:
        mask_u8 = np.zeros((mask_size, mask_size), dtype=np.uint8)
        has_mask = False

    return feat_u8, mask_u8, has_mask


def _normalize_6ch(u8: np.ndarray) -> np.ndarray:
    rgb = (u8[:3].astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    res = (u8[3:].astype(np.float32) / 255.0 - 0.5) / 0.5
    return np.concatenate([rgb, res], axis=0).astype(np.float32)


def build_memmap_split(
    records: list,
    out_prefix: str,
    reader: ArchiveReader,
    jpeg_aug_prob: float = 0.0,
    seed: int = 42,
):
    """Extract (6, 224, 224) uint8 features & (112, 112) binary masks into disk memmaps."""
    n = len(records)
    os.makedirs(os.path.dirname(out_prefix), exist_ok=True)
    x_path = f"{out_prefix}_x.dat"
    m_path = f"{out_prefix}_m.dat"
    meta_path = f"{out_prefix}_meta.json"

    x_mm = np.memmap(x_path, dtype=np.uint8, mode="w+", shape=(n, 6, 224, 224))
    m_mm = np.memmap(m_path, dtype=np.uint8, mode="w+", shape=(n, 112, 112))
    labels = np.zeros(n, dtype=np.int64)
    has_masks = np.zeros(n, dtype=np.uint8)
    valid_indices = []
    skipped = 0
    rng = random.Random(seed)
    t0 = time.time()

    for i, rec in enumerate(records):
        try:
            u8, mask_u8, hm = _extract_sample_pair(
                reader, rec, jpeg_aug_prob=jpeg_aug_prob, rng=rng
            )
            idx_out = len(valid_indices)
            x_mm[idx_out] = u8
            m_mm[idx_out] = mask_u8
            labels[idx_out] = int(rec["label"])
            has_masks[idx_out] = 1 if hm else 0
            valid_indices.append(rec)
        except Exception:
            skipped += 1
        if (i + 1) % 1000 == 0 or (i + 1) == n:
            print(
                f"  [extract {os.path.basename(out_prefix)}] {i+1}/{n} "
                f"(valid={len(valid_indices)}, skipped={skipped}) in {time.time()-t0:.1f}s",
                flush=True,
            )

    x_mm.flush()
    m_mm.flush()
    n_valid = len(valid_indices)
    del x_mm, m_mm

    info = {
        "n": n_valid,
        "skipped": skipped,
        "x_path": x_path,
        "m_path": m_path,
        "labels": labels[:n_valid].tolist(),
        "has_masks": has_masks[:n_valid].tolist(),
        "datasets": [r["dataset"] for r in valid_indices],
        "exts": [r["ext"] for r in valid_indices],
    }
    with open(meta_path, "w", encoding="utf-8") as fh:
        json.dump(info, fh)
    return info


class MemmapForensicDataset(Dataset):
    def __init__(self, split_info: dict, augment: bool = False):
        self.n = split_info["n"]
        self.x_mm = np.memmap(split_info["x_path"], dtype=np.uint8, mode="r", shape=(self.n, 6, 224, 224))
        self.m_mm = np.memmap(split_info["m_path"], dtype=np.uint8, mode="r", shape=(self.n, 112, 112))
        self.labels = np.array(split_info["labels"], dtype=np.float32)
        self.has_masks = np.array(split_info["has_masks"], dtype=np.float32)
        self.datasets = split_info["datasets"]
        self.exts = split_info["exts"]
        self.augment = augment

    def __len__(self):
        return self.n

    def __getitem__(self, idx: int):
        u8 = np.array(self.x_mm[idx], copy=True)
        mask = np.array(self.m_mm[idx], dtype=np.float32, copy=True)

        if self.augment:
            if random.random() < 0.5:
                u8 = u8[:, :, ::-1].copy()
                mask = mask[:, ::-1].copy()
            if random.random() < 0.5:
                u8 = u8[:, ::-1, :].copy()
                mask = mask[::-1, :].copy()
            k_rot = random.randint(0, 3)
            if k_rot:
                u8 = np.rot90(u8, k=k_rot, axes=(1, 2)).copy()
                mask = np.rot90(mask, k=k_rot, axes=(0, 1)).copy()
            # Mild brightness/contrast jitter on RGB channels ONLY (keep SRM/ELA residuals intact)
            if random.random() < 0.35:
                gain = random.uniform(0.90, 1.10)
                bias = random.uniform(-10.0, 10.0)
                u8[:3] = np.clip(u8[:3].astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)

        x = _normalize_6ch(u8)
        return (
            torch.from_numpy(x),
            torch.tensor(self.labels[idx], dtype=torch.float32),
            torch.from_numpy(mask),
            torch.tensor(self.has_masks[idx], dtype=torch.float32),
        )


def compute_roc_auc(y_true: np.ndarray, y_score: np.ndarray):
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    # Exact rank-based Mann-Whitney U statistic handling ties cleanly
    order = np.argsort(y_score)
    ranks = np.empty_like(y_score, dtype=np.float64)
    n = len(y_score)
    sorted_s = y_score[order]
    i = 0
    while i < n:
        j = i + 1
        while j < n and sorted_s[j] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + 1 + j)
        ranks[order[i:j]] = avg_rank
        i = j
    n_pos = float(len(pos))
    n_neg = float(len(neg))
    sum_pos_ranks = float(ranks[y_true == 1].sum())
    auc = (sum_pos_ranks - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg)
    return round(float(auc), 4)


def compute_calibration_metrics(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 10):
    brier = float(np.mean((probs - y_true) ** 2))
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = max(1, len(y_true))
    for b0, b1 in zip(bins[:-1], bins[1:]):
        if b1 == 1.0:
            sel = (probs >= b0) & (probs <= b1)
        else:
            sel = (probs >= b0) & (probs < b1)
        cnt = int(sel.sum())
        if cnt > 0:
            acc = float(y_true[sel].mean())
            conf = float(probs[sel].mean())
            ece += (cnt / n) * abs(acc - conf)
    return {"ece_10bin": round(ece, 4), "brier": round(brier, 4)}


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float):
    pred = (probs >= threshold).astype(np.int64)
    yt = y_true.astype(np.int64)
    tp = int(((pred == 1) & (yt == 1)).sum())
    tn = int(((pred == 0) & (yt == 0)).sum())
    fp = int(((pred == 1) & (yt == 0)).sum())
    fn = int(((pred == 0) & (yt == 1)).sum())
    n = max(1, len(yt))
    acc = (tp + tn) / n
    rec = tp / max(1, tp + fn)
    spec = tn / max(1, tn + fp)
    prec = tp / max(1, tp + fp)
    f1 = 2 * prec * rec / max(1e-9, prec + rec)
    bal_acc = 0.5 * (rec + spec)
    auc = compute_roc_auc(yt, probs)
    cal = compute_calibration_metrics(yt.astype(np.float32), probs)
    return {
        "n": int(len(yt)),
        "authentic_n": int((yt == 0).sum()),
        "manipulated_n": int((yt == 1).sum()),
        "threshold": round(float(threshold), 3),
        "accuracy": round(acc, 4),
        "balanced_accuracy": round(bal_acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "specificity": round(spec, 4),
        "f1_score": round(f1, 4),
        "roc_auc": auc,
        "ece_10bin": cal["ece_10bin"],
        "brier": cal["brier"],
        "confusion_matrix": {"tn": tn, "fp": fp, "fn": fn, "tp": tp},
    }


def compute_localization_metrics(
    gt_masks: np.ndarray,
    pred_probs: np.ndarray,
    y_true: np.ndarray,
    has_mask: np.ndarray,
    mask_thresh: float = 0.50,
):
    manip_sel = (y_true == 1) & (has_mask == 1)
    auth_sel = (y_true == 0)
    out = {
        "evaluated_manip_masks_n": int(manip_sel.sum()),
        "evaluated_auth_images_n": int(auth_sel.sum()),
        "mask_threshold": round(float(mask_thresh), 2),
    }
    if int(manip_sel.sum()) > 0:
        f1s, ious, precs, recs, pred_areas, gt_areas = [], [], [], [], [], []
        for gt, pr in zip(gt_masks[manip_sel], pred_probs[manip_sel]):
            gt_b = gt > 0.5
            pr_b = pr >= mask_thresh
            tp = float((gt_b & pr_b).sum())
            fp = float((~gt_b & pr_b).sum())
            fn = float((gt_b & ~pr_b).sum())
            prec = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if gt_b.sum() == 0 else 0.0)
            rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
            f1 = (2.0 * tp) / (2.0 * tp + fp + fn) if (2.0 * tp + fp + fn) > 0 else 1.0
            iou = tp / (tp + fp + fn) if (tp + fp + fn) > 0 else 1.0
            precs.append(prec)
            recs.append(rec)
            f1s.append(f1)
            ious.append(iou)
            pred_areas.append(float(pr_b.mean()) * 100.0)
            gt_areas.append(float(gt_b.mean()) * 100.0)
        out.update({
            "pixel_precision": round(float(np.mean(precs)), 4),
            "pixel_recall": round(float(np.mean(recs)), 4),
            "mask_f1": round(float(np.mean(f1s)), 4),
            "mask_iou": round(float(np.mean(ious)), 4),
            "manip_mean_pred_area_pct": round(float(np.mean(pred_areas)), 2),
            "manip_mean_gt_area_pct": round(float(np.mean(gt_areas)), 2),
        })
    if int(auth_sel.sum()) > 0:
        auth_area = [(pr >= mask_thresh).mean() * 100.0 for pr in pred_probs[auth_sel]]
        out["auth_mean_false_area_pct"] = round(float(np.mean(auth_area)), 2)
    return out


def sweep_threshold(y_true: np.ndarray, probs: np.ndarray):
    best_th, best_bal = 0.50, -1.0
    for th in np.arange(0.20, 0.81, 0.02):
        m = compute_classification_metrics(y_true, probs, float(th))
        if m["balanced_accuracy"] > best_bal:
            best_bal = m["balanced_accuracy"]
            best_th = float(round(th, 2))
    return best_th, best_bal


def fit_temperature(val_logits: np.ndarray, val_labels: np.ndarray):
    """Fit post-hoc temperature scalar T > 0.05 minimizing validation NLL."""
    logits_t = torch.tensor(val_logits, dtype=torch.float32)
    labels_t = torch.tensor(val_labels, dtype=torch.float32)
    best_t, best_nll = 1.0, float("inf")
    criterion = nn.BCEWithLogitsLoss()
    # Coarse grid + fine LBFGS around best candidate for rock-solid convexity
    for t_cand in np.linspace(0.3, 4.5, 85):
        nll = float(criterion(logits_t / float(t_cand), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t_cand)
    log_t = nn.Parameter(torch.tensor(np.log(best_t), dtype=torch.float32))
    opt = torch.optim.LBFGS([log_t], lr=0.05, max_iter=50)

    def closure():
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.05, 10.0)
        loss = criterion(logits_t / temp, labels_t)
        loss.backward()
        return loss

    opt.step(closure)
    t_opt = float(torch.exp(log_t).clamp(0.05, 10.0).item())
    return round(t_opt, 4)


def run_inference_unet(model, ds: MemmapForensicDataset, batch_size: int = 48):
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    model.eval()
    logits_all, labels_all, masks_gt_all, masks_pr_all, has_mask_all = [], [], [], [], []
    with torch.no_grad():
        for xb, yb, mb, hmb in loader:
            cls_logit, mask_logits = model(xb)
            logits_all.append(cls_logit.cpu().numpy())
            labels_all.append(yb.numpy())
            masks_gt_all.append(mb.numpy())
            masks_pr_all.append(torch.sigmoid(mask_logits).cpu().numpy())
            has_mask_all.append(hmb.numpy())
    return (
        np.concatenate(logits_all),
        np.concatenate(labels_all),
        np.concatenate(masks_gt_all),
        np.concatenate(masks_pr_all),
        np.concatenate(has_mask_all),
    )


def benchmark_legacy_model(reader: ArchiveReader, benchmark_sets: dict, pt_path: str, meta_path: str):
    """Evaluate backed-up legacy ForensicResNet18 on all identical test splits."""
    if not os.path.exists(pt_path) or not os.path.exists(meta_path):
        print("[Legacy Benchmark] Backup weights not found; skipping.", flush=True)
        return {}
    with open(meta_path, encoding="utf-8") as fh:
        old_meta = json.load(fh)
    thresh = float(old_meta.get("decision_threshold", 0.51))
    model = cnn_detector._build_resnet18_6ch(pretrained=False)
    model.load_state_dict(torch.load(pt_path, map_location="cpu", weights_only=True))
    model.eval()

    results = {}
    for name, recs in benchmark_sets.items():
        logits, labels = [], []
        t0 = time.time()
        batch_x = []
        with torch.no_grad():
            for rec in recs:
                raw = reader.read_bytes(rec, "img_member")
                with Image.open(io.BytesIO(raw)) as im:
                    arr = cnn_detector.compute_rgb_ela_array(im, size=224, ela_quality=90, arch="resnet18_6ch")
                batch_x.append(arr)
                labels.append(rec["label"])
                if len(batch_x) == 48:
                    xb = torch.from_numpy(np.stack(batch_x))
                    logits.append(model(xb).reshape(-1).numpy())
                    batch_x.clear()
            if batch_x:
                xb = torch.from_numpy(np.stack(batch_x))
                logits.append(model(xb).reshape(-1).numpy())
        lg = np.concatenate(logits)
        yt = np.array(labels, dtype=np.int64)
        probs = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
        m = compute_classification_metrics(yt, probs, thresh)
        results[name] = m
        print(
            f"[Legacy ForensicResNet18] {name:20s} n={m['n']:4d} | acc={m['accuracy']:.4f} "
            f"bal_acc={m['balanced_accuracy']:.4f} f1={m['f1_score']:.4f} auc={m['roc_auc']} "
            f"ece={m['ece_10bin']:.4f} ({time.time()-t0:.1f}s)",
            flush=True,
        )
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--imd-zip", default=DEFAULT_IMD_ZIP)
    parser.add_argument("--tar-dir", default=DEFAULT_TAR_DIR)
    parser.add_argument("--memmap-dir", default=DEFAULT_MEMMAP_DIR)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--samples-per-epoch", type=int, default=1920)
    parser.add_argument("--lr", type=float, default=4e-4)
    parser.add_argument("--reuse-memmaps", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    torch.set_num_threads(min(8, os.cpu_count() or 4))

    print("[1/6] Indexing leakage-free dataset splits...", flush=True)
    imd_splits = index_imd2020(args.imd_zip, seed=args.seed)
    coco_splits = index_cocoglide(args.tar_dir, seed=args.seed)
    casia_splits = index_casia2(args.tar_dir, seed=args.seed)
    columbia_test = index_cross_dataset(args.tar_dir, "Columbia", "Columbia")
    coverage_test = index_cross_dataset(args.tar_dir, "Coverage", "Coverage")

    train_recs = imd_splits["train"] + coco_splits["train"] + casia_splits["train"]
    val_recs = imd_splits["val"] + coco_splits["val"] + casia_splits["val"]

    # Leakage assertion across all in-distribution groups
    tr_g = {r["group"] for r in train_recs}
    va_g = {r["group"] for r in val_recs}
    te_g = {r["group"] for r in (imd_splits["test"] + coco_splits["test"] + casia_splits["test"])}
    assert not (tr_g & va_g) and not (tr_g & te_g) and not (va_g & te_g), "Group leakage detected!"

    for dname, sp in [("IMD2020", imd_splits), ("CocoGlide", coco_splits), ("CASIA2.0", casia_splits)]:
        print(
            f"  {dname:10s}: train={len(sp['train'])} (pos={sum(r['label'] for r in sp['train'])}) | "
            f"val={len(sp['val'])} | test={len(sp['test'])}",
            flush=True,
        )
    print(f"  Columbia (unseen cross-dataset): {len(columbia_test)} (pos={sum(r['label'] for r in columbia_test)})", flush=True)
    print(f"  Coverage (unseen cross-dataset): {len(coverage_test)} (pos={sum(r['label'] for r in coverage_test)})", flush=True)

    reader = ArchiveReader()
    bench_sets = {
        "IMD2020_test": imd_splits["test"],
        "IMD2020_test_jpg": [r for r in imd_splits["test"] if r["ext"] in (".jpg", ".jpeg")],
        "CASIA2_test": casia_splits["test"],
        "CocoGlide_test": coco_splits["test"],
        "Combined_test": imd_splits["test"] + casia_splits["test"] + coco_splits["test"],
        "Columbia_cross": columbia_test,
        "Coverage_cross": coverage_test,
    }

    legacy_cache = os.path.join(args.memmap_dir, "legacy_baseline.json")
    if args.reuse_memmaps and os.path.exists(legacy_cache):
        print("\n[2/6] Loaded cached legacy ForensicResNet18 benchmark...", flush=True)
        with open(legacy_cache, encoding="utf-8") as fh:
            legacy_metrics = json.load(fh)
    else:
        print("\n[2/6] Benchmarking backed-up legacy ForensicResNet18 on exact same test sets...", flush=True)
        legacy_metrics = benchmark_legacy_model(reader, bench_sets, DEFAULT_BACKUP_PT, DEFAULT_BACKUP_META)
        os.makedirs(args.memmap_dir, exist_ok=True)
        with open(legacy_cache, "w", encoding="utf-8") as fh:
            json.dump(legacy_metrics, fh, indent=2)

    def _load_or_build(records, prefix, jpeg_aug):
        mpath = f"{prefix}_meta.json"
        if args.reuse_memmaps and os.path.exists(mpath):
            with open(mpath, encoding="utf-8") as fh:
                return json.load(fh)
        return build_memmap_split(records, prefix, reader, jpeg_aug_prob=jpeg_aug, seed=args.seed)

    print("\n[3/6] Loading/extracting 6-ch RGB+SRM3+SRM5+ELA_L + 112x112 masks into memmaps...", flush=True)
    train_info = _load_or_build(train_recs, os.path.join(args.memmap_dir, "train"), 0.25)
    val_info = _load_or_build(val_recs, os.path.join(args.memmap_dir, "val"), 0.0)
    test_infos = {}
    for bname, brecs in bench_sets.items():
        if bname in ("IMD2020_test_jpg", "Combined_test"):
            continue
        test_infos[bname] = _load_or_build(brecs, os.path.join(args.memmap_dir, bname), 0.0)
    reader.close()

    train_ds = MemmapForensicDataset(train_info, augment=True)
    val_ds = MemmapForensicDataset(val_info, augment=False)

    # Stratified subset of val (<=350/dataset) for fast balanced checkpoint selection per epoch
    rng_val = random.Random(args.seed)
    val_fast_idx = []
    by_val_ds = defaultdict(list)
    for idx, dname in enumerate(val_ds.datasets):
        by_val_ds[dname].append(idx)
    for dname in sorted(by_val_ds):
        idxs = by_val_ds[dname]
        if len(idxs) > 350:
            pos = [i for i in idxs if val_ds.labels[i] == 1]
            neg = [i for i in idxs if val_ds.labels[i] == 0]
            rng_val.shuffle(pos)
            rng_val.shuffle(neg)
            idxs = pos[:175] + neg[:175]
        val_fast_idx.extend(idxs)
    val_fast_loader = DataLoader(torch.utils.data.Subset(val_ds, val_fast_idx), batch_size=48, shuffle=False, num_workers=0)
    val_fast_ds_names = [val_ds.datasets[i] for i in val_fast_idx]

    # Balance sampling inversely across (dataset, label) pairs so every dataset & class contributes cleanly
    pair_counts = defaultdict(int)
    for d, y in zip(train_ds.datasets, train_ds.labels):
        pair_counts[(d, int(y))] += 1
    sample_weights = [1.0 / max(1, pair_counts[(d, int(y))]) for d, y in zip(train_ds.datasets, train_ds.labels)]
    sampler = WeightedRandomSampler(sample_weights, num_samples=args.samples_per_epoch, replacement=True)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, sampler=sampler, num_workers=0)

    print("\n[4/6] Training ForensicUNetResNet18 (image classification + pixel localization)...", flush=True)
    model = cnn_detector._build_unet_resnet18_6ch(pretrained=not args.eval_only)
    n_params = sum(p.numel() for p in model.parameters())
    best_epoch = args.epochs
    best_state = None
    best_tmp_pt = os.path.join(args.memmap_dir, "best_tmp_unet.pt")

    if args.eval_only:
        print(f"  [eval-only] Loading existing weights from {cnn_detector.DEFAULT_MODEL_PATH}", flush=True)
        best_state = torch.load(cnn_detector.DEFAULT_MODEL_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(best_state)
    else:
        print(f"  Model parameters: {n_params:,} | steps/epoch: {len(train_loader)}", flush=True)

        optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-5)
        bce_loss = nn.BCEWithLogitsLoss()

        best_score = -1.0
        best_epoch = 0

        for epoch in range(1, args.epochs + 1):
            t_ep = time.time()
            model.train()
            tot_loss, n_steps = 0.0, 0
            for step_idx, (xb, yb, mb, hmb) in enumerate(train_loader, start=1):
                optimizer.zero_grad()
                cls_logit, mask_logits = model(xb)
                cls_l = bce_loss(cls_logit, yb)

                valid_mask = hmb > 0.5
                if valid_mask.any():
                    ml_v = mask_logits[valid_mask]
                    gt_v = mb[valid_mask]
                    mask_bce = F.binary_cross_entropy_with_logits(ml_v, gt_v)
                    pos_sel = (yb > 0.5) & valid_mask
                    if pos_sel.any():
                        pr_p = torch.sigmoid(mask_logits[pos_sel])
                        gt_p = mb[pos_sel]
                        inter = (pr_p * gt_p).sum(dim=(1, 2))
                        union = pr_p.sum(dim=(1, 2)) + gt_p.sum(dim=(1, 2))
                        dice_l = (1.0 - (2.0 * inter + 1.0) / (union + 1.0)).mean()
                    else:
                        dice_l = torch.tensor(0.0)
                    mask_l = 0.55 * mask_bce + 0.45 * dice_l
                else:
                    mask_l = torch.tensor(0.0)

                loss = cls_l + 0.85 * mask_l
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                tot_loss += float(loss.item())
                n_steps += 1
                if step_idx % 20 == 0 or step_idx == len(train_loader):
                    print(
                        f"    [Ep {epoch}/{args.epochs}] step {step_idx}/{len(train_loader)} loss={tot_loss/n_steps:.4f} ({time.time()-t_ep:.1f}s)",
                        flush=True,
                    )
            scheduler.step()

            model.eval()
            f_lg, f_yt, f_gt, f_pr, f_hm = [], [], [], [], []
            with torch.no_grad():
                for xb, yb, mb, hmb in val_fast_loader:
                    cl, ml = model(xb)
                    f_lg.append(cl.cpu().numpy())
                    f_yt.append(yb.numpy())
                    f_gt.append(mb.numpy())
                    f_pr.append(torch.sigmoid(ml).cpu().numpy())
                    f_hm.append(hmb.numpy())
            v_lg = np.concatenate(f_lg)
            v_yt = np.concatenate(f_yt)
            v_gt = np.concatenate(f_gt)
            v_pr = np.concatenate(f_pr)
            v_hm = np.concatenate(f_hm)
            v_prob = 1.0 / (1.0 + np.exp(-np.clip(v_lg, -20.0, 20.0)))
            th_ep, bal_ep = sweep_threshold(v_yt, v_prob)
            macro_aucs = []
            for dn in ("IMD2020", "CASIA2.0", "CocoGlide"):
                sel = np.array([d == dn for d in val_fast_ds_names])
                if sel.any():
                    a = compute_roc_auc(v_yt[sel].astype(np.int64), v_prob[sel])
                    if a is not None:
                        macro_aucs.append(a)
            macro_auc = float(np.mean(macro_aucs)) if macro_aucs else 0.5
            loc_ep = compute_localization_metrics(v_gt, v_pr, v_yt, v_hm, mask_thresh=0.50)
            sel_score = 0.50 * macro_auc + 0.50 * bal_ep
            print(
                f"  Epoch {epoch:2d}/{args.epochs} | loss={tot_loss/max(1,n_steps):.4f} | "
                f"val_bal_acc={bal_ep:.4f} macro_auc={macro_auc:.4f} val_mask_f1={loc_ep.get('mask_f1', 0):.4f} "
                f"(th={th_ep:.2f}, {time.time()-t_ep:.1f}s)",
                flush=True,
            )
            if sel_score > best_score:
                best_score = sel_score
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                torch.save(best_state, best_tmp_pt)

        model.load_state_dict(best_state)
    model.eval()

    print(f"\n[5/6] Fitting post-hoc temperature calibration on balanced val split (best_epoch={best_epoch})...", flush=True)
    v_lg, v_yt, v_gt, v_pr, v_hm = run_inference_unet(model, val_ds)
    rng_cal = random.Random(args.seed)
    val_bal_idx = []
    for dname in sorted(by_val_ds):
        idxs = by_val_ds[dname]
        pos = [i for i in idxs if val_ds.labels[i] == 1]
        neg = [i for i in idxs if val_ds.labels[i] == 0]
        k = min(len(pos), len(neg), 175)
        rng_cal.shuffle(pos)
        rng_cal.shuffle(neg)
        val_bal_idx.extend(pos[:k] + neg[:k])
    v_lg_bal, v_yt_bal = v_lg[val_bal_idx], v_yt[val_bal_idx]
    v_prob_raw = 1.0 / (1.0 + np.exp(-np.clip(v_lg_bal, -20.0, 20.0)))
    val_cal_before = compute_calibration_metrics(v_yt_bal, v_prob_raw)
    temp = fit_temperature(v_lg_bal, v_yt_bal)
    v_prob_cal = 1.0 / (1.0 + np.exp(-np.clip(v_lg_bal / temp, -20.0, 20.0)))
    val_cal_after = compute_calibration_metrics(v_yt_bal, v_prob_cal)
    best_thresh, val_bal_after = sweep_threshold(v_yt_bal, v_prob_cal)
    val_cls_metrics = compute_classification_metrics(v_yt_bal, v_prob_cal, best_thresh)
    val_loc_metrics = compute_localization_metrics(v_gt, v_pr, v_yt, v_hm, mask_thresh=0.50)
    print(
        f"  Balanced Val (n={len(v_yt_bal)}) Temperature T={temp:.4f} | Val ECE: {val_cal_before['ece_10bin']:.4f} -> {val_cal_after['ece_10bin']:.4f} | "
        f"Val Brier: {val_cal_before['brier']:.4f} -> {val_cal_after['brier']:.4f} | th={best_thresh}",
        flush=True,
    )

    print("\n[6/6] Evaluating ONCE on all held-out test & cross-dataset benchmarks...", flush=True)
    new_metrics = {}
    new_loc_metrics = {}
    comb_logits, comb_labels, comb_gt, comb_pr, comb_hm = [], [], [], [], []
    for bname, tinfo in test_infos.items():
        tds = MemmapForensicDataset(tinfo, augment=False)
        lg, yt, gt_m, pr_m, hm = run_inference_unet(model, tds)
        pr_raw = 1.0 / (1.0 + np.exp(-np.clip(lg, -20.0, 20.0)))
        pr_cal = 1.0 / (1.0 + np.exp(-np.clip(lg / temp, -20.0, 20.0)))
        cm = compute_classification_metrics(yt, pr_cal, best_thresh)
        cal_raw = compute_calibration_metrics(yt, pr_raw)
        cm["raw_ece_10bin"] = cal_raw["ece_10bin"]
        cm["raw_brier"] = cal_raw["brier"]
        lm = compute_localization_metrics(gt_m, pr_m, yt, hm, mask_thresh=0.50)
        new_metrics[bname] = cm
        new_loc_metrics[bname] = lm
        print(
            f"  {bname:18s} n={cm['n']:4d} | acc={cm['accuracy']:.4f} bal_acc={cm['balanced_accuracy']:.4f} "
            f"prec={cm['precision']:.4f} rec={cm['recall']:.4f} spec={cm['specificity']:.4f} "
            f"f1={cm['f1_score']:.4f} auc={cm['roc_auc']} | ece {cal_raw['ece_10bin']:.4f}->{cm['ece_10bin']:.4f} | "
            f"mask_f1={lm.get('mask_f1')} iou={lm.get('mask_iou')}",
            flush=True,
        )
        if bname == "IMD2020_test":
            jpg_idx = [i for i, e in enumerate(tds.exts) if e in (".jpg", ".jpeg")]
            cm_jpg = compute_classification_metrics(yt[jpg_idx], pr_cal[jpg_idx], best_thresh)
            lm_jpg = compute_localization_metrics(gt_m[jpg_idx], pr_m[jpg_idx], yt[jpg_idx], hm[jpg_idx], 0.50)
            new_metrics["IMD2020_test_jpg"] = cm_jpg
            new_loc_metrics["IMD2020_test_jpg"] = lm_jpg
        if bname in ("IMD2020_test", "CASIA2_test", "CocoGlide_test"):
            comb_logits.append(lg)
            comb_labels.append(yt)
            comb_gt.append(gt_m)
            comb_pr.append(pr_m)
            comb_hm.append(hm)

    c_lg = np.concatenate(comb_logits)
    c_yt = np.concatenate(comb_labels)
    c_gt = np.concatenate(comb_gt)
    c_pr = np.concatenate(comb_pr)
    c_hm = np.concatenate(comb_hm)
    c_raw = 1.0 / (1.0 + np.exp(-np.clip(c_lg, -20.0, 20.0)))
    c_cal = 1.0 / (1.0 + np.exp(-np.clip(c_lg / temp, -20.0, 20.0)))
    c_cm = compute_classification_metrics(c_yt, c_cal, best_thresh)
    c_cal_raw = compute_calibration_metrics(c_yt, c_raw)
    c_cm["raw_ece_10bin"] = c_cal_raw["ece_10bin"]
    c_cm["raw_brier"] = c_cal_raw["brier"]
    c_lm = compute_localization_metrics(c_gt, c_pr, c_yt, c_hm, mask_thresh=0.50)
    new_metrics["Combined_test"] = c_cm
    new_loc_metrics["Combined_test"] = c_lm
    print(
        f"  {'Combined_test':18s} n={c_cm['n']:4d} | acc={c_cm['accuracy']:.4f} bal_acc={c_cm['balanced_accuracy']:.4f} "
        f"f1={c_cm['f1_score']:.4f} auc={c_cm['roc_auc']} | ece {c_cal_raw['ece_10bin']:.4f}->{c_cm['ece_10bin']:.4f} | "
        f"mask_f1={c_lm.get('mask_f1')} iou={c_lm.get('mask_iou')}",
        flush=True,
    )

    os.makedirs(os.path.dirname(cnn_detector.DEFAULT_MODEL_PATH), exist_ok=True)
    torch.save(best_state, cnn_detector.DEFAULT_MODEL_PATH)
    cnn_detector.clear_cache()

    meta_out = {
        "arch": "unet_resnet18_6ch",
        "model_name": "ForensicUNetResNet18 (RGB + SRM3/5 + Native ELA 6-ch + Pixel Localization)",
        "dataset": "Multi-dataset leakage-free (IMD2020 + CASIA2.0 + CocoGlide train/val/test; Columbia & Coverage held-out)",
        "in_channels": 6,
        "input_size": 224,
        "mask_size": 112,
        "ela_quality": 90,
        "num_parameters": n_params,
        "epochs_trained": args.epochs,
        "best_epoch": best_epoch,
        "decision_threshold": best_thresh,
        "mask_threshold": 0.50,
        "calibration": {
            "method": "temperature_scaling",
            "temperature": temp,
            "calibrated_on_domain": "Public manipulation val split (IMD2020 + CASIA2.0 + CocoGlide) — NOT agricultural field photos",
            "val_before": val_cal_before,
            "val_after": val_cal_after,
            "combined_test_before": c_cal_raw,
            "combined_test_after": {"ece_10bin": c_cm["ece_10bin"], "brier": c_cm["brier"]},
        },
        "split_counts": {
            "imd2020": {k: len(v) for k, v in imd_splits.items()},
            "casia2": {k: len(v) for k, v in casia_splits.items()},
            "cocoglide": {k: len(v) for k, v in coco_splits.items()},
            "columbia_cross": len(columbia_test),
            "coverage_cross": len(coverage_test),
            "train_extracted": train_info["n"],
            "val_extracted": val_info["n"],
        },
        "val_metrics": val_cls_metrics,
        "val_localization": val_loc_metrics,
        "test_metrics": c_cm,
        "test_localization": c_lm,
        "per_dataset_test_metrics": new_metrics,
        "per_dataset_localization": new_loc_metrics,
        "limitations": (
            "Trained & temperature-calibrated on public digital forgery datasets (IMD2020, CASIA2.0, CocoGlide), "
            "evaluated unseen on Columbia & Coverage. NOT trained or calibrated on agricultural crop damage photographs."
        ),
    }
    with open(cnn_detector.DEFAULT_META_PATH, "w", encoding="utf-8") as fh:
        json.dump(meta_out, fh, indent=2)

    comparison = {
        "legacy_resnet18_6ch": legacy_metrics,
        "new_unet_resnet18_6ch": new_metrics,
        "new_localization": new_loc_metrics,
        "calibration": meta_out["calibration"],
    }
    with open(DEFAULT_REPORT_JSON, "w", encoding="utf-8") as fh:
        json.dump(comparison, fh, indent=2)
    print(f"\nSaved model -> {cnn_detector.DEFAULT_MODEL_PATH}", flush=True)
    print(f"Saved meta  -> {cnn_detector.DEFAULT_META_PATH}", flush=True)
    print(f"Saved comparison -> {DEFAULT_REPORT_JSON}", flush=True)


if __name__ == "__main__":
    main()

"""Isolated Phase 3 Task 4 experimental study: Format Bias, JPEG Strategies, SRM/ELA Consistency & Parity.

Reads existing cached manifests/tars/memmaps strictly in read-only mode; writes CSV/JSON results
ONLY into experiments/cnn_format_bias_v2/output/. Never modifies weights, code, or production data.
"""
import csv
import glob
import io
import json
import math
import os
import random
import sys
import tarfile
from collections import Counter, defaultdict

import numpy as np
import torch
from PIL import Image, ImageChops, ImageDraw

HERE = os.path.dirname(os.path.abspath(__file__))
CROPVERIFY_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CROPVERIFY_ROOT)

from core import cnn_detector
from scripts import train_advanced_forensics as T

TAR_DIR = T.DEFAULT_TAR_DIR
MEMMAP_DIR = T.DEFAULT_MEMMAP_DIR
TASK3_DIR = os.path.join(CROPVERIFY_ROOT, "experiments", "dataset_integrity_v2", "output")
OUT_DIR = os.path.join(HERE, "output")


def _tar_member_map(prefix: str) -> dict:
    """Map (dataset_archive_basename, stem, label) -> (tar_path, img_member_name) without writing files."""
    out = {}
    for tpath in sorted(glob.glob(os.path.join(TAR_DIR, f"{prefix}-*.tar"))):
        tbase = os.path.basename(tpath)
        with tarfile.open(tpath, "r") as tf:
            for m in tf.getmembers():
                if m.isfile() and m.name.endswith(".png") and not m.name.endswith(".mask.png"):
                    stem = os.path.basename(m.name[:-4])
                    lbl = 1 if ("/manip/" in m.name.lower() or "manip" in tbase.lower() or stem.startswith("Tp_")) else 0
                    out[(tbase, stem, lbl)] = (tpath, m.name)
    return out


class ReadOnlyTarHandlePool:
    def __init__(self):
        self._tars = {}

    def read_img(self, tar_path: str, member: str) -> Image.Image:
        tf = self._tars.get(tar_path)
        if tf is None:
            tf = tarfile.open(tar_path, "r")
            self._tars[tar_path] = tf
        raw = tf.extractfile(member).read()
        with Image.open(io.BytesIO(raw)) as im:
            return im.convert("RGB")

    def read_raw_bytes(self, tar_path: str, member: str) -> bytes:
        tf = self._tars.get(tar_path)
        if tf is None:
            tf = tarfile.open(tar_path, "r")
            self._tars[tar_path] = tf
        return tf.extractfile(member).read()

    def close(self):
        for tf in self._tars.values():
            tf.close()
        self._tars.clear()


def _phi_corr(a_binary: list, b_binary: list) -> float:
    """Phi correlation coefficient between two binary variables."""
    if not a_binary:
        return 0.0
    a = np.asarray(a_binary, dtype=float)
    b = np.asarray(b_binary, dtype=float)
    tp = float(((a == 1) & (b == 1)).sum())
    tn = float(((a == 0) & (b == 0)).sum())
    fp = float(((a == 1) & (b == 0)).sum())
    fn = float(((a == 0) & (b == 1)).sum())
    denom = math.sqrt(max(1e-12, (tp + fp) * (tp + fn) * (tn + fp) * (tn + fn)))
    return round((tp * tn - fp * fn) / denom, 4)


def run_task1_format_and_dimension_audit(pool: ReadOnlyTarHandlePool) -> dict:
    """Audit format distribution by split/label and measure image dimensions & lossless-byte density."""
    rows_fmt = []
    corr_summary = {}

    # 1) CASIA2 Task 3 manifests + original memmaps
    casia_man = json.load(open(os.path.join(TASK3_DIR, "casia2_split_manifest.json"), encoding="utf-8"))
    for sp in ("train", "val", "test"):
        sp_rows = casia_man["splits"][sp]
        total_sp = max(1, len(sp_rows))
        cnt = Counter((r["label"], r["ext"]) for r in sp_rows)
        for (lbl, ext), n in sorted(cnt.items()):
            rows_fmt.append({
                "dataset": "CASIA2.0 (Task3 Repaired)",
                "split": sp,
                "label": "authentic" if lbl == 0 else "manipulated",
                "format": ext,
                "count": n,
                "pct_of_split": round(100.0 * n / total_sp, 2),
            })
        is_lossless = [1 if r["ext"] in (".tif", ".png", ".bmp") else 0 for r in sp_rows]
        labels = [r["label"] for r in sp_rows]
        corr_summary[f"CASIA2_Task3_{sp}"] = {
            "n": len(sp_rows),
            "phi_non_jpg_vs_manipulated": _phi_corr(is_lossless, labels),
            "tif_manip_frac": round(sum(1 for r in sp_rows if r["ext"] == ".tif" and r["label"] == 1) / max(1, sum(1 for r in sp_rows if r["label"] == 1)), 4),
            "tif_auth_frac": round(sum(1 for r in sp_rows if r["ext"] == ".tif" and r["label"] == 0) / max(1, sum(1 for r in sp_rows if r["label"] == 0)), 4),
        }

    # 2) CocoGlide Task 3 manifests
    coco_man = json.load(open(os.path.join(TASK3_DIR, "cocoglide_split_manifest.json"), encoding="utf-8"))
    for sp in ("train", "val", "test"):
        sp_rows = coco_man["splits"][sp]
        total_sp = max(1, len(sp_rows))
        cnt = Counter((r["label"], ".png") for r in sp_rows)
        for (lbl, ext), n in sorted(cnt.items()):
            rows_fmt.append({
                "dataset": "CocoGlide (Task3)",
                "split": sp,
                "label": "authentic" if lbl == 0 else "manipulated",
                "format": ext,
                "count": n,
                "pct_of_split": round(100.0 * n / total_sp, 2),
            })

    # 3) IMD2020 cached memmap splits
    for sp, meta_fn in (("train", "train_meta.json"), ("val", "val_meta.json"), ("test", "IMD2020_test_meta.json")):
        info = json.load(open(os.path.join(MEMMAP_DIR, meta_fn), encoding="utf-8"))
        imd_items = [(info["labels"][i], info["exts"][i]) for i, d in enumerate(info["datasets"]) if d == "IMD2020"]
        total_sp = max(1, len(imd_items))
        cnt = Counter(imd_items)
        for (lbl, ext), n in sorted(cnt.items()):
            rows_fmt.append({
                "dataset": "IMD2020 (Cached Split)",
                "split": sp,
                "label": "authentic" if lbl == 0 else "manipulated",
                "format": ext,
                "count": n,
                "pct_of_split": round(100.0 * n / total_sp, 2),
            })
        corr_summary[f"IMD2020_cached_{sp}"] = {
            "n": len(imd_items),
            "phi_png_vs_manipulated": _phi_corr([1 if e == ".png" else 0 for _, e in imd_items], [l for l, _ in imd_items]),
        }

    # 4) Legacy combined training split (original memmap) to confirm historical bias in legacy training
    tr_legacy = json.load(open(os.path.join(MEMMAP_DIR, "train_meta.json"), encoding="utf-8"))
    leg_pairs = list(zip(tr_legacy["labels"], tr_legacy["exts"]))
    corr_summary["Legacy_Combined_Train"] = {
        "n": len(leg_pairs),
        "phi_non_jpg_vs_manipulated": _phi_corr([1 if e in (".tif", ".png", ".bmp") else 0 for _, e in leg_pairs], [l for l, _ in leg_pairs]),
        "non_jpg_auth_n": sum(1 for l, e in leg_pairs if l == 0 and e != ".jpg"),
        "non_jpg_manip_n": sum(1 for l, e in leg_pairs if l == 1 and e != ".jpg"),
        "jpg_auth_n": sum(1 for l, e in leg_pairs if l == 0 and e == ".jpg"),
        "jpg_manip_n": sum(1 for l, e in leg_pairs if l == 1 and e == ".jpg"),
    }

    # 5) Held-out Columbia & Coverage
    for dname, prefix in (("Columbia", "Columbia"), ("Coverage", "Coverage")):
        tmap = _tar_member_map(prefix)
        lbl_cnt = Counter(lbl for (_, _, lbl) in tmap.keys())
        for lbl, n in sorted(lbl_cnt.items()):
            rows_fmt.append({
                "dataset": f"{dname} (Unseen Cross)",
                "split": "cross_test",
                "label": "authentic" if lbl == 0 else "manipulated",
                "format": ".tif",
                "count": n,
                "pct_of_split": round(100.0 * n / max(1, len(tmap)), 2),
            })

    with open(os.path.join(OUT_DIR, "format_distribution_by_split.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "split", "label", "format", "count", "pct_of_split"])
        w.writeheader()
        w.writerows(rows_fmt)

    # Dimensions & bits-per-pixel proxy across tar archives
    dim_rows = []
    for dname, prefix in (("CASIA2.0", "CASIA2.0"), ("CocoGlide", "CocoGlide"), ("Columbia", "Columbia"), ("Coverage", "Coverage")):
        tmap = _tar_member_map(prefix)
        buckets = defaultdict(list)
        for (_, stem, lbl_int), (tp, m) in tmap.items():
            raw = pool.read_raw_bytes(tp, m)
            with Image.open(io.BytesIO(raw)) as im:
                w_px, h_px = im.size
            lbl = "manipulated" if lbl_int == 1 else "authentic"
            ext = os.path.splitext(stem)[1].lower() or ".png"
            bpp = (len(raw) * 8.0) / max(1, w_px * h_px)
            buckets[(lbl, ext)].append((w_px, h_px, bpp))
        for (lbl, ext), vals in sorted(buckets.items()):
            ws = sorted(v[0] for v in vals)
            hs = sorted(v[1] for v in vals)
            bpps = sorted(v[2] for v in vals)
            mid = len(vals) // 2
            dim_rows.append({
                "dataset": dname,
                "label": lbl,
                "format": ext,
                "count": len(vals),
                "min_wh": f"{min(ws)}x{min(hs)}",
                "median_wh": f"{ws[mid]}x{hs[mid]}",
                "max_wh": f"{max(ws)}x{max(hs)}",
                "median_png_bpp": round(bpps[mid], 3),
            })

    with open(os.path.join(OUT_DIR, "dimensions_by_dataset_label.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["dataset", "label", "format", "count", "min_wh", "median_wh", "max_wh", "median_png_bpp"])
        w.writeheader()
        w.writerows(dim_rows)

    return {"format_rows": rows_fmt, "correlations": corr_summary, "dimensions": dim_rows}


def _recompress_jpeg(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    with Image.open(buf) as rec:
        return rec.convert("RGB")


def _apply_strategy(img: Image.Image, orig_ext: str, strategy: str, rng: random.Random) -> Image.Image:
    """Label-blind preprocessing strategy A/B/C/D."""
    if strategy == "A_original":
        return img
    if strategy == "B_uniform_Q85":
        return _recompress_jpeg(img, 85)
    if strategy == "C_multi_Q75":
        return _recompress_jpeg(img, 75)
    if strategy == "C_multi_Q85":
        return _recompress_jpeg(img, 85)
    if strategy == "C_multi_Q92":
        return _recompress_jpeg(img, 92)
    if strategy == "C_rand_75_92":
        return _recompress_jpeg(img, rng.choice((75, 85, 92)))
    if strategy == "D_label_blind_format_norm":
        # Strictly label-blind: only uses orig_ext container hint (never class label) to standardize non-JPEG lossless
        if orig_ext.lower() not in (".jpg", ".jpeg"):
            return _recompress_jpeg(img, 90)
        return img
    raise ValueError(strategy)


def run_task2_jpeg_bias_experiment(pool: ReadOnlyTarHandlePool) -> dict:
    """Measure feature-channel alignment and frozen-CNN sensitivity under Strategies A/B/C/D."""
    torch.set_num_threads(min(8, os.cpu_count() or 4))
    casia_man = json.load(open(os.path.join(TASK3_DIR, "casia2_split_manifest.json"), encoding="utf-8"))
    casia_tmap = _tar_member_map("CASIA2.0")
    cov_tmap = _tar_member_map("Coverage")
    coco_man = json.load(open(os.path.join(TASK3_DIR, "cocoglide_split_manifest.json"), encoding="utf-8"))
    coco_tmap = _tar_member_map("CocoGlide")
    coco_by_stem_lbl = {(st, lbl): (tp, mem) for (_, st, lbl), (tp, mem) in coco_tmap.items()}
    casia_by_arc = {(tbase, st, lbl): (tp, mem) for (tbase, st, lbl), (tp, mem) in casia_tmap.items()}

    # Sample strictly balanced deterministic cohorts from Task 3 TRAIN (channel study) + HELD-OUT Coverage / CocoGlide
    tr_rows = casia_man["splits"]["train"]
    auth_jpg = [r for r in tr_rows if r["label"] == 0 and r["ext"] == ".jpg"][:100]
    manip_jpg = [r for r in tr_rows if r["label"] == 1 and r["ext"] == ".jpg"][:100]
    manip_tif = [r for r in tr_rows if r["label"] == 1 and r["ext"] == ".tif"][:100]

    raw_items = []
    for cname, items in (("CASIA2_train_auth_jpg", auth_jpg), ("CASIA2_train_manip_jpg", manip_jpg), ("CASIA2_train_manip_tif", manip_tif)):
        for r in items:
            tp, mem = casia_by_arc[(r["archive"], r["stem"], r["label"])]
            raw_items.append((cname, r["label"], r["ext"], pool.read_img(tp, mem)))

    for (_, stem, lbl), (tp, mem) in sorted(cov_tmap.items()):
        raw_items.append(("Coverage_cross_tif", lbl, ".tif", pool.read_img(tp, mem)))

    for r in coco_man["splits"]["test"]:
        match = coco_by_stem_lbl.get((r["stem"], r["label"]))
        if match:
            raw_items.append(("CocoGlide_test_png", r["label"], ".png", pool.read_img(match[0], match[1])))

    # Load existing frozen production CNN strictly read-only for sensitivity check (NO modifications)
    model, meta, err = cnn_detector._load_cached()
    assert model is not None, f"Could not load frozen CNN: {err}"
    temp = float((meta.get("calibration") or {}).get("temperature") or 1.3)
    thresh = float(meta.get("decision_threshold") or 0.5)

    strategies = ["A_original", "B_uniform_Q85", "C_multi_Q75", "C_multi_Q92", "D_label_blind_format_norm"]
    channel_rows = []
    cnn_rows = []

    def _eval_cohort(tag: str, group_items: list, strategy: str):
        srm3_vals, srm5_vals, ela_vals = [], [], []
        probs_auth, probs_manip = [], []
        batch_x, batch_y = [], []
        s_rng = random.Random(42)

        def _flush():
            if not batch_x:
                return
            xb = torch.from_numpy(np.stack(batch_x))
            with torch.no_grad():
                cl, _ = model(xb)
                pr = torch.sigmoid(cl / temp).cpu().numpy()
            for p_val, y_val in zip(pr.tolist(), batch_y):
                if y_val == 0:
                    probs_auth.append(p_val)
                else:
                    probs_manip.append(p_val)
            batch_x.clear()
            batch_y.clear()

        for _, lbl, ext, im in group_items:
            proc = _apply_strategy(im, ext, strategy, s_rng)
            u8 = cnn_detector.extract_forensic_channels_u8(proc, size=224, ela_quality=90)
            srm3_vals.append(float(u8[3].mean()))
            srm5_vals.append(float(u8[4].mean()))
            ela_vals.append(float(u8[5].mean()))
            arr = T._normalize_6ch(u8)
            batch_x.append(arr)
            batch_y.append(lbl)
            if len(batch_x) == 48:
                _flush()
        _flush()

        channel_rows.append({
            "cohort": tag,
            "strategy": strategy,
            "n": len(group_items),
            "srm3_mean": round(float(np.mean(srm3_vals)), 3),
            "srm5_mean": round(float(np.mean(srm5_vals)), 3),
            "ela_l_mean": round(float(np.mean(ela_vals)), 3),
            "ela_l_std": round(float(np.std(ela_vals)), 3),
        })

        if probs_auth and probs_manip:
            yt = np.array([0] * len(probs_auth) + [1] * len(probs_manip))
            pr_all = np.array(probs_auth + probs_manip)
            pred = (pr_all >= thresh).astype(int)
            spec = float((pred[:len(probs_auth)] == 0).mean())
            rec = float((pred[len(probs_auth):] == 1).mean())
            acc = float((pred == yt).mean())
            cnn_rows.append({
                "cohort": tag,
                "strategy": strategy,
                "n": len(yt),
                "mean_prob_auth": round(float(np.mean(probs_auth)), 4),
                "mean_prob_manip": round(float(np.mean(probs_manip)), 4),
                "accuracy": round(acc, 4),
                "specificity": round(spec, 4),
                "recall": round(rec, 4),
                "balanced_accuracy": round(0.5 * (spec + rec), 4),
            })
        elif probs_auth or probs_manip:
            vals = probs_auth or probs_manip
            flag_rate = float((np.array(vals) >= thresh).mean())
            cnn_rows.append({
                "cohort": tag,
                "strategy": strategy,
                "n": len(vals),
                "mean_prob_auth": round(float(np.mean(probs_auth)), 4) if probs_auth else None,
                "mean_prob_manip": round(float(np.mean(probs_manip)), 4) if probs_manip else None,
                "accuracy": None,
                "specificity": round(1.0 - flag_rate, 4) if probs_auth else None,
                "recall": round(flag_rate, 4) if probs_manip else None,
                "balanced_accuracy": None,
            })

    by_tag = defaultdict(list)
    for it in raw_items:
        by_tag[it[0]].append(it)

    for strat in strategies:
        print(f"    -> evaluating strategy: {strat}", flush=True)
        for cname in ("CASIA2_train_auth_jpg", "CASIA2_train_manip_jpg", "CASIA2_train_manip_tif", "Coverage_cross_tif", "CocoGlide_test_png"):
            _eval_cohort(cname, by_tag[cname], strat)

    with open(os.path.join(OUT_DIR, "jpeg_compression_channel_stats.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cohort", "strategy", "n", "srm3_mean", "srm5_mean", "ela_l_mean", "ela_l_std"])
        w.writeheader()
        w.writerows(channel_rows)

    with open(os.path.join(OUT_DIR, "frozen_cnn_format_sensitivity.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=["cohort", "strategy", "n", "mean_prob_auth", "mean_prob_manip", "accuracy", "specificity", "recall", "balanced_accuracy"])
        w.writeheader()
        w.writerows(cnn_rows)

    return {"channel_rows": channel_rows, "cnn_rows": cnn_rows}


def run_task3_srm_ela_consistency() -> list:
    """Compare cached post-hoc RGB jitter (A) vs pre-extraction RGB/spatial augmentation (B/C/D)."""
    # Build rich crop-texture-like synthetic image (1280x960)
    rng = np.random.default_rng(7)
    base_arr = rng.integers(35, 195, size=(960, 1280, 3), dtype=np.uint8)
    base_im = Image.fromarray(base_arr, mode="RGB")
    draw = ImageDraw.Draw(base_im)
    draw.rectangle([200, 180, 620, 560], fill=(95, 145, 55))
    draw.ellipse([700, 260, 1080, 720], fill=(165, 125, 65))
    # Save once as Q92 JPEG to mimic smartphone upload
    buf = io.BytesIO()
    base_im.save(buf, "JPEG", quality=92)
    buf.seek(0)
    photo = Image.open(buf).convert("RGB")

    # Baseline D (no augmentation, consistent 6-ch)
    u8_D = cnn_detector.extract_forensic_channels_u8(photo, size=224, ela_quality=90)
    x_D = T._normalize_6ch(u8_D)

    model, meta, _ = cnn_detector._load_cached()
    temp = float((meta.get("calibration") or {}).get("temperature") or 1.3)

    def _prob(x_arr):
        with torch.no_grad():
            cl, _ = model(torch.from_numpy(x_arr).unsqueeze(0))
            return round(float(torch.sigmoid(cl / temp).item()), 4)

    p_D = _prob(x_D)
    rows = []

    for tag, gain, bias, do_flip in (
        ("bright_plus_flip", 1.10, 10.0, True),
        ("dark_minus", 0.90, -10.0, False),
    ):
        # Approach A: current memmap training behavior (spatial flip/rot + RGB-only jitter AFTER caching SRM/ELA)
        u8_A = u8_D.copy()
        if do_flip:
            u8_A = u8_A[:, :, ::-1].copy()
        u8_A[:3] = np.clip(u8_A[:3].astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)
        x_A = T._normalize_6ch(u8_A)

        # Approach B: apply photometric RGB jitter BEFORE extracting all 6 channels (plus optional flip before)
        rgb_np = np.clip(np.asarray(photo, dtype=np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)
        aug_im = Image.fromarray(rgb_np, mode="RGB")
        if do_flip:
            aug_im = aug_im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        u8_B = cnn_detector.extract_forensic_channels_u8(aug_im, size=224, ela_quality=90)
        x_B = T._normalize_6ch(u8_B)

        # Compare A vs B (frozen cached residuals vs physically consistent recomputed residuals)
        diff_AB = np.abs(x_A - x_B)
        rows.append({
            "case": tag,
            "comparison": "A_cached_posthoc_vs_B_consistent_recompute",
            "rgb_max_abs_diff": round(float(diff_AB[:3].max()), 5),
            "srm3_max_abs_diff": round(float(diff_AB[3].max()), 5),
            "srm5_max_abs_diff": round(float(diff_AB[4].max()), 5),
            "ela_max_abs_diff": round(float(diff_AB[5].max()), 5),
            "srm3_mae": round(float(diff_AB[3].mean()), 5),
            "srm5_mae": round(float(diff_AB[4].mean()), 5),
            "ela_mae": round(float(diff_AB[5].mean()), 5),
            "prob_D_unaug": p_D,
            "prob_A_cached_aug": _prob(x_A),
            "prob_B_recomputed_aug": _prob(x_B),
            "abs_prob_gap_A_vs_B": round(abs(_prob(x_A) - _prob(x_B)), 4),
        })

    with open(os.path.join(OUT_DIR, "srm_ela_channel_consistency.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def run_task4_train_inference_parity() -> list:
    """Compare exact numerical parity between training normalization & inference compute_rgb_ela_array."""
    cases = [
        ("224x224_PNG", (224, 224), "PNG"),
        ("640x480_JPEG", (640, 480), "JPEG"),
        ("1600x1200_JPEG_cap1280", (1600, 1200), "JPEG"),
        ("2500x1407_PNG_nonmult8", (2500, 1407), "PNG"),
    ]
    rows = []
    rng = np.random.default_rng(11)
    for cname, (w, h), fmt in cases:
        arr = rng.integers(20, 220, size=(h, w, 3), dtype=np.uint8)
        im = Image.fromarray(arr, mode="RGB")
        buf = io.BytesIO()
        im.save(buf, fmt, **({"quality": 92} if fmt == "JPEG" else {}))
        buf.seek(0)
        in_im = Image.open(buf).convert("RGB")

        # Training path (without random JPEG aug / post-cache jitter)
        u8_tr = cnn_detector.extract_forensic_channels_u8(in_im, size=224, ela_quality=90)
        x_tr = T._normalize_6ch(u8_tr)

        # Inference path
        x_inf = cnn_detector.compute_rgb_ela_array(in_im, size=224, ela_quality=90, arch="unet_resnet18_6ch")

        diff = np.abs(x_tr - x_inf)
        per_ch_max = [round(float(diff[c].max()), 7) for c in range(6)]
        per_ch_mae = [round(float(diff[c].mean()), 7) for c in range(6)]
        rows.append({
            "test_image": cname,
            "dtype_train": str(x_tr.dtype),
            "dtype_infer": str(x_inf.dtype),
            "shape": str(tuple(x_inf.shape)),
            "rgb_range": f"[{round(float(x_inf[:3].min()), 3)}, {round(float(x_inf[:3].max()), 3)}]",
            "forensic_range": f"[{round(float(x_inf[3:].min()), 3)}, {round(float(x_inf[3:].max()), 3)}]",
            "overall_max_abs_diff": round(float(diff.max()), 7),
            "overall_mean_abs_diff": round(float(diff.mean()), 7),
            "per_ch_max_abs_diff": str(per_ch_max),
            "per_ch_mean_abs_diff": str(per_ch_mae),
        })

    with open(os.path.join(OUT_DIR, "train_inference_parity.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    return rows


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    pool = ReadOnlyTarHandlePool()
    try:
        print("[1/4] Auditing format, label correlation & dimension distributions...", flush=True)
        t1 = run_task1_format_and_dimension_audit(pool)
        print("[2/4] Running JPEG Strategies A/B/C/D channel & frozen-CNN sensitivity experiment...", flush=True)
        t2 = run_task2_jpeg_bias_experiment(pool)
        print("[3/4] Running SRM/ELA channel consistency experiment...", flush=True)
        t3 = run_task3_srm_ela_consistency()
        print("[4/4] Verifying training vs inference preprocessing parity...", flush=True)
        t4 = run_task4_train_inference_parity()
    finally:
        pool.close()

    with open(os.path.join(OUT_DIR, "study_results.json"), "w", encoding="utf-8") as fh:
        json.dump({"task1": t1, "task2": t2, "task3": t3, "task4": t4}, fh, indent=2)
    print("Completed Task 4 isolated study ->", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()

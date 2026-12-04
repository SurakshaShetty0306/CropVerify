"""Isolated Phase 3 Task 5 Evaluation: Frozen ForensicUNetResNet18 on Corrected Task 3 Splits.

Strictly read-only against existing models, code, datasets, manifests, memmaps, and production data.
All outputs are written exclusively to experiments/cnn_frozen_evaluation_v2/output/.
"""
import csv
import glob
import hashlib
import io
import json
import os
import sys
import time
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CROPVERIFY_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, CROPVERIFY_ROOT)

from core import cnn_detector
from scripts import train_advanced_forensics as T

TAR_DIR = T.DEFAULT_TAR_DIR
MEMMAP_DIR = T.DEFAULT_MEMMAP_DIR
TASK3_DIR = os.path.join(CROPVERIFY_ROOT, "experiments", "dataset_integrity_v2", "output")
TASK4_REPORT = os.path.join(CROPVERIFY_ROOT, "experiments", "cnn_format_bias_v2", "FORMAT_BIAS_REPORT.md")
OUT_DIR = os.path.join(HERE, "output")
SCRATCH_CMP = os.path.join(
    os.path.dirname(MEMMAP_DIR), "forensics_comparison_report.json"
)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_task1_inputs() -> dict:
    """Locate, verify, and summarize Task 3 corrected manifests and integrity properties."""
    expected = [
        "casia2_split_manifest.json",
        "cocoglide_split_manifest.json",
        "combined_integrity_report.json",
        "imd2020_cached_integrity_report.json",
    ]
    found = {}
    for fn in expected:
        fp = os.path.join(TASK3_DIR, fn)
        if not os.path.exists(fp):
            raise FileNotFoundError(f"Missing required Task 3 manifest: {fp}")
        found[fn] = {
            "path": fp,
            "sha256": sha256_file(fp),
        }

    casia_man = json.load(open(found["casia2_split_manifest.json"]["path"], encoding="utf-8"))
    coco_man = json.load(open(found["cocoglide_split_manifest.json"]["path"], encoding="utf-8"))
    combined_rep = json.load(open(found["combined_integrity_report.json"]["path"], encoding="utf-8"))

    # Verify strict cross-split integrity constraints from Task 3
    for ds_key, man in (("casia2", casia_man), ("cocoglide", coco_man)):
        cs = man["integrity_report"]["cross_split"]
        for pair_name, pair_stats in cs.items():
            assert pair_stats["source_group_overlap_count"] == 0, f"{ds_key} {pair_name} group overlap"
            assert pair_stats["source_token_overlap_count"] == 0, f"{ds_key} {pair_name} token overlap"
            assert pair_stats["raw_sha256_overlap_count"] == 0, f"{ds_key} {pair_name} raw_sha256 overlap"
            assert pair_stats["rgb224_sha256_overlap_count"] == 0, f"{ds_key} {pair_name} rgb224_sha256 overlap"
            assert pair_stats["perceptual_overlap_b_in_a"]["confirmed_conj_pairs"] == 0, (
                f"{ds_key} {pair_name} confirmed dual-hash perceptual overlap"
            )
        for cross_name, hchk in man["heldout_checks"].items():
            for sp in ("train", "val", "test"):
                assert hchk[f"raw_sha256_overlap_{sp}"] == 0, f"{ds_key} vs {cross_name} {sp} raw sha overlap"
                assert hchk[f"perceptual_in_{sp}"]["confirmed_conj_pairs"] == 0, (
                    f"{ds_key} vs {cross_name} {sp} confirmed perceptual overlap"
                )

    return {
        "manifests": found,
        "casia2_summary": {
            "total_records": casia_man["total_records"],
            "ambiguous_source_count": casia_man["ambiguous_source_count"],
            "quarantined_count": casia_man["quarantined_count"],
            "perceptual_merges_applied": casia_man["perceptual_merges_applied"],
            "oversized_groups_pinned_to_train": casia_man["oversized_groups_pinned_to_train"],
            "split_counts": casia_man["split_counts"],
            "cross_split_zero_leak": True,
        },
        "cocoglide_summary": {
            "total_records": coco_man["total_records"],
            "split_counts": coco_man["split_counts"],
            "cross_split_zero_leak": True,
        },
        "columbia_heldout_n": combined_rep["columbia_heldout_n"],
        "coverage_heldout_n": combined_rep["coverage_heldout_n"],
        "task4_report_exists": os.path.exists(TASK4_REPORT),
        "task4_recommended_approach": (
            "Strategy C (multi-quality uniform JPEG standardization Q75/Q82/Q95 excluding Q90 ELA collision) "
            "+ Approach B (photometric/spatial augmentation prior to 6-channel SRM/ELA extraction)"
        ),
    }


def load_legacy_train_rgb_hashes() -> dict:
    """Hash 224x224 uint8 RGB planes in cached legacy train_x.dat read-only to detect historical train exposure."""
    mpath = os.path.join(MEMMAP_DIR, "train_meta.json")
    if not os.path.exists(mpath):
        return {}
    info = json.load(open(mpath, encoding="utf-8"))
    x_mm = np.memmap(info["x_path"], dtype=np.uint8, mode="r", shape=(info["n"], 6, 224, 224))
    by_ds = defaultdict(set)
    for i in range(info["n"]):
        ds_name = info["datasets"][i]
        by_ds[ds_name].add(hashlib.sha256(x_mm[i, :3].tobytes()).hexdigest())
    return dict(by_ds)


def build_evaluation_cohorts() -> list:
    """Resolve Task 3 corrected manifests and cross-dataset archives to live archive records."""
    casia_man = json.load(open(os.path.join(TASK3_DIR, "casia2_split_manifest.json"), encoding="utf-8"))
    coco_man = json.load(open(os.path.join(TASK3_DIR, "cocoglide_split_manifest.json"), encoding="utf-8"))

    casia_recs = T.index_cross_dataset(TAR_DIR, "CASIA2.0", "CASIA2.0")
    casia_map = {(os.path.basename(r["archive"]), r["stem"], int(r["label"])): r for r in casia_recs}

    coco_recs = T.index_cross_dataset(TAR_DIR, "CocoGlide", "CocoGlide")
    coco_map = {(r["stem"], int(r["label"])): r for r in coco_recs}

    columbia_recs = T.index_cross_dataset(TAR_DIR, "Columbia", "Columbia")
    coverage_recs = T.index_cross_dataset(TAR_DIR, "Coverage", "Coverage")

    cohorts = []

    for sp, role in (("train", "TRAIN"), ("val", "VAL"), ("test", "TEST")):
        resolved = []
        for mr in casia_man["splits"][sp]:
            key = (os.path.basename(mr["archive"]), mr["stem"], int(mr["label"]))
            rec = dict(casia_map[key])
            rec["orig_ext"] = mr["ext"]
            resolved.append(rec)
        assert len(resolved) == len(casia_man["splits"][sp])
        cohorts.append({
            "cohort": f"CASIA2_Task3_{sp}",
            "dataset": "CASIA2.0",
            "split": sp,
            "role": role,
            "records": resolved,
            "localization_trustworthy": True,
            "localization_note": "CASIA2.0 matching-dimension PNG GT masks (mostly binary {0,255}; 11/3072 near-binary).",
        })

    for sp, role in (("train", "TRAIN"), ("val", "VAL"), ("test", "TEST")):
        resolved = []
        for mr in coco_man["splits"][sp]:
            key = (mr["stem"], int(mr["label"]))
            rec = dict(coco_map[key])
            rec["orig_ext"] = os.path.splitext(mr["stem"])[1].lower() or ".png"
            resolved.append(rec)
        assert len(resolved) == len(coco_man["splits"][sp])
        cohorts.append({
            "cohort": f"CocoGlide_Task3_{sp}",
            "dataset": "CocoGlide",
            "split": sp,
            "role": role,
            "records": resolved,
            "localization_trustworthy": True,
            "localization_note": "CocoGlide strict binary {0,255} 256x256 diffusion masks.",
        })

    for cname, ds_name, recs, loc_ok, loc_note in (
        (
            "Columbia_cross",
            "Columbia",
            columbia_recs,
            False,
            "EXCLUDED from trustworthy localization: all 180/180 tar masks are non-binary grayscale edge maps ([22..184]); >127 selects only ~4.6% boundary strip.",
        ),
        (
            "Coverage_cross",
            "Coverage",
            coverage_recs,
            True,
            "Coverage copy-move binary GT masks (97/100 strict {0,255}, 3/100 anti-aliased).",
        ),
    ):
        for r in recs:
            r["orig_ext"] = r["ext"]
        cohorts.append({
            "cohort": cname,
            "dataset": ds_name,
            "split": "cross",
            "role": "UNSEEN_CROSS",
            "records": recs,
            "localization_trustworthy": loc_ok,
            "localization_note": loc_note,
        })

    return cohorts


def compute_detailed_classification(
    y_true: np.ndarray, probs_cal: np.ndarray, probs_raw: np.ndarray, threshold: float, temperature: float
) -> dict:
    m = T.compute_classification_metrics(y_true, probs_cal, threshold)
    cal_raw = T.compute_calibration_metrics(y_true.astype(np.float32), probs_raw)
    tn = m["confusion_matrix"]["tn"]
    fp = m["confusion_matrix"]["fp"]
    fn = m["confusion_matrix"]["fn"]
    tp = m["confusion_matrix"]["tp"]
    auth_n = m["authentic_n"]
    manip_n = m["manipulated_n"]
    fpr = fp / (fp + tn) if (fp + tn) > 0 else None
    fnr = fn / (fn + tp) if (fn + tp) > 0 else None
    auth_scores = probs_cal[y_true == 0]
    manip_scores = probs_cal[y_true == 1]

    out = dict(m)
    out.update({
        "temperature": round(float(temperature), 4),
        "manip_prevalence_pct": round(100.0 * manip_n / max(1, len(y_true)), 2),
        "fpr_authentic": round(fpr, 4) if fpr is not None else None,
        "fnr_manipulated": round(fnr, 4) if fnr is not None else None,
        "raw_ece_10bin": cal_raw["ece_10bin"],
        "raw_brier": cal_raw["brier"],
        "mean_prob_auth": round(float(auth_scores.mean()), 4) if len(auth_scores) else None,
        "mean_prob_manip": round(float(manip_scores.mean()), 4) if len(manip_scores) else None,
    })
    return out


def compute_detailed_localization(rows: list, mask_thresh: float = 0.50) -> dict:
    """Evaluate localization separately for aligned, non-empty 112x112 GT masks and authentic false-area checks."""
    manip_rows = [r for r in rows if r["label"] == 1]
    auth_rows = [r for r in rows if r["label"] == 0]
    eval_manip = [r for r in manip_rows if r["has_valid_gt_mask_112"] and r["trustworthy_mask"]]
    excl_no_gt = [r for r in manip_rows if not r["has_valid_gt_mask_112"]]
    excl_untrust = [r for r in manip_rows if not r["trustworthy_mask"]]

    res = {
        "manip_total_n": len(manip_rows),
        "auth_total_n": len(auth_rows),
        "evaluated_manip_n": len(eval_manip),
        "excluded_manip_empty_or_missing_mask_n": len(excl_no_gt),
        "excluded_manip_untrustworthy_mask_n": len(excl_untrust),
        "mask_threshold": round(mask_thresh, 2),
        "pred_mask_dim": "112x112",
    }

    if eval_manip:
        res.update({
            "macro_pixel_precision": round(float(np.mean([r["pixel_prec"] for r in eval_manip])), 4),
            "macro_pixel_recall": round(float(np.mean([r["pixel_rec"] for r in eval_manip])), 4),
            "macro_mask_f1": round(float(np.mean([r["mask_f1"] for r in eval_manip])), 4),
            "macro_mask_iou": round(float(np.mean([r["mask_iou"] for r in eval_manip])), 4),
            "manip_mean_pred_area_pct": round(float(np.mean([r["pred_area_pct"] for r in eval_manip])), 2),
            "manip_mean_gt_area_pct": round(float(np.mean([r["gt_area_pct_112"] for r in eval_manip])), 2),
            "manip_zero_pred_mask_pct": round(100.0 * np.mean([r["pred_area_pct"] == 0.0 for r in eval_manip]), 2),
            "tp_cls_mean_iou": (
                round(float(np.mean([r["mask_iou"] for r in eval_manip if r["pred"] == 1])), 4)
                if any(r["pred"] == 1 for r in eval_manip) else None
            ),
            "fn_cls_mean_iou": (
                round(float(np.mean([r["mask_iou"] for r in eval_manip if r["pred"] == 0])), 4)
                if any(r["pred"] == 0 for r in eval_manip) else None
            ),
        })
    else:
        res.update({
            "macro_pixel_precision": None,
            "macro_pixel_recall": None,
            "macro_mask_f1": None,
            "macro_mask_iou": None,
            "manip_mean_pred_area_pct": None,
            "manip_mean_gt_area_pct": None,
            "manip_zero_pred_mask_pct": None,
            "tp_cls_mean_iou": None,
            "fn_cls_mean_iou": None,
        })

    if auth_rows:
        res["auth_mean_false_area_pct"] = round(float(np.mean([r["pred_area_pct"] for r in auth_rows])), 2)
        res["auth_pct_with_any_false_mask"] = round(100.0 * np.mean([r["pred_area_pct"] > 0.0 for r in auth_rows]), 2)
    else:
        res["auth_mean_false_area_pct"] = None
        res["auth_pct_with_any_false_mask"] = None
    return res


def run_parity_spot_check(reader: T.ArchiveReader, cohorts: list, batch_map: dict) -> dict:
    """Verify batch evaluator outputs match production core.cnn_detector.predict() on sample images."""
    samples = []
    for c in cohorts:
        if c["role"] in ("TEST", "UNSEEN_CROSS"):
            samples.append((c["cohort"], c["records"][0]))
            samples.append((c["cohort"], c["records"][-1]))
    max_prob_diff = 0.0
    max_mask_diff = 0.0
    mismatches = 0
    for cname, r in samples:
        raw = reader.read_bytes(r, "img_member")
        with Image.open(io.BytesIO(raw)) as im:
            prod = cnn_detector.predict(im, return_mask=True)
        row = batch_map[(cname, r["archive"], r["stem"], int(r["label"]))]
        pdiff = abs(prod["calibrated_score"] - round(row["prob_cal"], 3))
        mdiff = abs(prod["tampered_area_pct"] - row["pred_area_pct"])
        max_prob_diff = max(max_prob_diff, pdiff)
        max_mask_diff = max(max_mask_diff, mdiff)
        if prod["flagged"] != bool(row["pred"]):
            mismatches += 1
    return {
        "checked_samples_n": len(samples),
        "max_rounded_prob_diff": round(max_prob_diff, 6),
        "max_tampered_area_pct_diff": round(max_mask_diff, 4),
        "decision_mismatches": mismatches,
    }


def evaluate_all(batch_size: int = 48):
    os.makedirs(OUT_DIR, exist_ok=True)
    torch.set_num_threads(max(1, min(6, os.cpu_count() or 4)))

    print("[1/5] Verifying Task 3 manifests and Task 4 context...", flush=True)
    task1 = verify_task1_inputs()

    print("[2/5] Loading frozen checkpoint core/models/forensic_cnn.pt & legacy train hashes...", flush=True)
    model, meta, err = cnn_detector._load_cached()
    if model is None or err:
        raise RuntimeError(f"Failed loading frozen CNN: {err}")
    arch = meta.get("arch", "unet_resnet18_6ch")
    size = int(meta.get("input_size", 224))
    ela_q = int(meta.get("ela_quality", 90))
    thresh = float(meta.get("decision_threshold", 0.5))
    cal = meta.get("calibration") or {}
    temp = float(cal.get("temperature") or 1.0)
    mask_thresh = float(meta.get("mask_threshold", 0.5))

    legacy_hashes = load_legacy_train_rgb_hashes()
    all_legacy_hashes = set().union(*legacy_hashes.values()) if legacy_hashes else set()

    cohorts = build_evaluation_cohorts()
    reader = T.ArchiveReader()

    all_pred_rows = []
    cohort_cls_rows = []
    cohort_loc_rows = []
    subcohort_rows = []
    missing_or_invalid = []
    batch_lookup = {}

    print("[3/5] Running frozen inference across all 8 corrected splits/cross-datasets...", flush=True)
    t_start = time.time()
    for c in cohorts:
        cname = c["cohort"]
        recs = c["records"]
        t0 = time.time()
        bx, meta_items = [], []
        cohort_rows = []

        def _flush():
            if not bx:
                return
            xb = torch.from_numpy(np.stack(bx))
            with torch.no_grad():
                cls_lg, mask_lg = model(xb)
            lg_np = cls_lg.cpu().numpy().astype(np.float64)
            mp_np = torch.sigmoid(mask_lg).cpu().numpy().astype(np.float32)

            for item, lg, pr_m in zip(meta_items, lg_np, mp_np):
                prob_raw = 1.0 / (1.0 + float(np.exp(-np.clip(lg, -20.0, 20.0))))
                prob_cal = 1.0 / (1.0 + float(np.exp(-np.clip(lg / max(0.05, temp), -20.0, 20.0))))
                pred = int(prob_cal >= thresh)

                pr_b = pr_m >= mask_thresh
                pred_area_pct = round(float(pr_b.mean()) * 100.0, 2)
                mask_peak = round(float(pr_m.max()), 4)

                gt_u8 = item["gt_u8"]
                has_gt_nonzero = bool(gt_u8 is not None and (gt_u8 > 0).any())
                gt_area_pct = round(float((gt_u8 > 0).mean()) * 100.0, 2) if gt_u8 is not None else 0.0

                p_prec = p_rec = p_f1 = p_iou = ""
                if item["label"] == 1 and has_gt_nonzero and c["localization_trustworthy"]:
                    gt_b = gt_u8 > 0
                    tp_p = float((gt_b & pr_b).sum())
                    fp_p = float((~gt_b & pr_b).sum())
                    fn_p = float((gt_b & ~pr_b).sum())
                    p_prec = round(tp_p / (tp_p + fp_p), 4) if (tp_p + fp_p) > 0 else 0.0
                    p_rec = round(tp_p / (tp_p + fn_p), 4) if (tp_p + fn_p) > 0 else 0.0
                    p_f1 = round((2.0 * tp_p) / (2.0 * tp_p + fp_p + fn_p), 4) if (2.0 * tp_p + fp_p + fn_p) > 0 else 0.0
                    p_iou = round(tp_p / (tp_p + fp_p + fn_p), 4) if (tp_p + fp_p + fn_p) > 0 else 0.0

                row = {
                    "cohort": cname,
                    "dataset": c["dataset"],
                    "split": c["split"],
                    "role": c["role"],
                    "archive": item["archive"],
                    "stem": item["stem"],
                    "orig_ext": item["orig_ext"],
                    "label": item["label"],
                    "in_legacy_train": int(item["in_legacy_train"]),
                    "prob_raw": round(prob_raw, 6),
                    "prob_cal": round(prob_cal, 6),
                    "pred": pred,
                    "pred_area_pct": pred_area_pct,
                    "mask_peak": mask_peak,
                    "gt_orig_dim_match": int(item["dim_match"]),
                    "gt_binary_ok": int(item["gt_binary_ok"]),
                    "has_valid_gt_mask_112": int(has_gt_nonzero),
                    "gt_area_pct_112": gt_area_pct,
                    "trustworthy_mask": int(c["localization_trustworthy"]),
                    "pixel_prec": p_prec,
                    "pixel_rec": p_rec,
                    "mask_f1": p_f1,
                    "mask_iou": p_iou,
                }
                cohort_rows.append(row)
                batch_lookup[(cname, item["archive"], item["stem"], item["label"])] = row

            bx.clear()
            meta_items.clear()

        for r in recs:
            try:
                raw_img = reader.read_bytes(r, "img_member")
                with Image.open(io.BytesIO(raw_img)) as im:
                    img_w, img_h = im.size
                    arr = cnn_detector.compute_rgb_ela_array(im, size=size, ela_quality=ela_q, arch=arch)
                    u8_rgb = cnn_detector.extract_forensic_channels_u8(im, size=size, ela_quality=ela_q)[:3]
                    rgb_sha = hashlib.sha256(u8_rgb.tobytes()).hexdigest()

                in_leg = rgb_sha in all_legacy_hashes
                gt_u8 = None
                dim_match = False
                gt_binary_ok = True
                if int(r["label"]) == 1:
                    if not r.get("mask_member"):
                        dim_match = False
                        gt_binary_ok = False
                    else:
                        raw_m = reader.read_bytes(r, "mask_member")
                        with Image.open(io.BytesIO(raw_m)) as mm:
                            dim_match = (mm.size == (img_w, img_h))
                            m_l = mm.convert("L")
                            uvals = set(np.unique(np.asarray(m_l)).tolist())
                            if not uvals.issubset({0, 255}):
                                # Check if merely minor anti-aliasing or full continuous/edge encoding (like Columbia)
                                mid_frac = float(((np.asarray(m_l) > 10) & (np.asarray(m_l) < 245)).mean())
                                gt_binary_ok = mid_frac < 0.05
                            m_112 = m_l.resize((112, 112), Image.Resampling.NEAREST)
                            gt_u8 = (np.asarray(m_112, dtype=np.uint8) > 127).astype(np.uint8)

                bx.append(arr)
                meta_items.append({
                    "archive": r["archive"],
                    "stem": r["stem"],
                    "orig_ext": r["orig_ext"],
                    "label": int(r["label"]),
                    "in_legacy_train": in_leg,
                    "gt_u8": gt_u8,
                    "dim_match": dim_match,
                    "gt_binary_ok": gt_binary_ok,
                })
                if len(bx) >= batch_size:
                    _flush()
            except Exception as exc:
                missing_or_invalid.append({"cohort": cname, "stem": r["stem"], "error": str(exc)})
        _flush()

        yt = np.array([row["label"] for row in cohort_rows], dtype=np.int64)
        pcal = np.array([row["prob_cal"] for row in cohort_rows], dtype=np.float64)
        praw = np.array([row["prob_raw"] for row in cohort_rows], dtype=np.float64)

        cls_m = compute_detailed_classification(yt, pcal, praw, thresh, temp)
        cls_m.update({
            "cohort": cname,
            "dataset": c["dataset"],
            "split": c["split"],
            "role": c["role"],
            "seen_in_legacy_train_n": sum(row["in_legacy_train"] for row in cohort_rows),
            "unseen_by_legacy_checkpoint_n": sum(1 - row["in_legacy_train"] for row in cohort_rows),
            "missing_or_invalid_n": sum(1 for m in missing_or_invalid if m["cohort"] == cname),
        })
        cohort_cls_rows.append(cls_m)

        loc_m = compute_detailed_localization(cohort_rows, mask_thresh=mask_thresh)
        loc_m.update({
            "cohort": cname,
            "dataset": c["dataset"],
            "split": c["split"],
            "role": c["role"],
            "trustworthy_mask": c["localization_trustworthy"],
            "note": c["localization_note"],
        })
        cohort_loc_rows.append(loc_m)

        # Subcohorts: seen vs unseen, and format breakdowns (.jpg vs .tif vs .bmp)
        for sub_name, filt in (
            ("unseen_by_legacy_checkpoint", lambda x: x["in_legacy_train"] == 0),
            ("seen_in_legacy_train", lambda x: x["in_legacy_train"] == 1),
            ("format_jpg", lambda x: x["orig_ext"] in (".jpg", ".jpeg")),
            ("format_tif", lambda x: x["orig_ext"] == ".tif"),
            ("format_bmp", lambda x: x["orig_ext"] == ".bmp"),
            ("format_png", lambda x: x["orig_ext"] == ".png"),
        ):
            sub_rows = [row for row in cohort_rows if filt(row)]
            if len(sub_rows) < 5:
                continue
            if sub_name.startswith("format_") and len(sub_rows) == len(cohort_rows):
                continue
            if sub_name == "seen_in_legacy_train" and len(sub_rows) == 0:
                continue
            if sub_name == "unseen_by_legacy_checkpoint" and len(sub_rows) == len(cohort_rows):
                continue
            s_yt = np.array([x["label"] for x in sub_rows], dtype=np.int64)
            s_pcal = np.array([x["prob_cal"] for x in sub_rows], dtype=np.float64)
            s_praw = np.array([x["prob_raw"] for x in sub_rows], dtype=np.float64)
            sm = compute_detailed_classification(s_yt, s_pcal, s_praw, thresh, temp)
            sm["cohort"] = cname
            sm["subcohort"] = sub_name
            sm["role"] = c["role"]
            subcohort_rows.append(sm)

        all_pred_rows.extend(cohort_rows)
        print(
            f"  {cname:22s} n={len(cohort_rows):4d} bal_acc={cls_m['balanced_accuracy']:.4f} "
            f"auc={cls_m['roc_auc']} spec={cls_m['specificity']:.4f} rec={cls_m['recall']:.4f} "
            f"mask_f1={loc_m['macro_mask_f1']} ({time.time()-t0:.1f}s)",
            flush=True,
        )

    print("[4/5] Running production predict() parity check and historical comparisons...", flush=True)
    parity = run_parity_spot_check(reader, cohorts, batch_lookup)
    reader.close()

    # Build clean Task 3 test-only & cross-dataset pooled summaries (explicitly NO training splits)
    for pool_name, pool_cohorts, pool_role in (
        ("Task3_InDomain_Test_Pooled (CASIA2+CocoGlide)", {"CASIA2_Task3_test", "CocoGlide_Task3_test"}, "TEST_POOLED"),
        ("CrossDataset_Unseen_Pooled (Columbia+Coverage)", {"Columbia_cross", "Coverage_cross"}, "CROSS_POOLED"),
    ):
        prows = [row for row in all_pred_rows if row["cohort"] in pool_cohorts]
        pyt = np.array([x["label"] for x in prows], dtype=np.int64)
        ppcal = np.array([x["prob_cal"] for x in prows], dtype=np.float64)
        ppraw = np.array([x["prob_raw"] for x in prows], dtype=np.float64)
        pm = compute_detailed_classification(pyt, ppcal, ppraw, thresh, temp)
        pm.update({
            "cohort": pool_name,
            "dataset": "Pooled",
            "split": "pooled",
            "role": pool_role,
            "seen_in_legacy_train_n": sum(x["in_legacy_train"] for x in prows),
            "unseen_by_legacy_checkpoint_n": sum(1 - x["in_legacy_train"] for x in prows),
            "missing_or_invalid_n": 0,
        })
        cohort_cls_rows.append(pm)

    # Historical comparison rows
    hist_cmp = json.load(open(SCRATCH_CMP, encoding="utf-8")) if os.path.exists(SCRATCH_CMP) else {}
    hist_new = meta.get("per_dataset_test_metrics", {})
    hist_loc = meta.get("per_dataset_localization", {})
    hist_old = hist_cmp.get("legacy_resnet18_6ch", {})

    cur_cls_by_name = {r["cohort"]: r for r in cohort_cls_rows}
    cur_loc_by_name = {r["cohort"]: r for r in cohort_loc_rows}
    hist_rows = []
    for ds_lbl, old_k, new_k, cur_k, comparable, cmp_note in (
        (
            "CASIA2.0 test",
            "CASIA2_test",
            "CASIA2_test",
            "CASIA2_Task3_test",
            False,
            "Not directly comparable: legacy test (461 auth/206 manip) had regex + donor leakage; Task 3 test (612 auth/311 manip) fixes split but still overlaps 473 images seen in legacy train_x.dat.",
        ),
        (
            "CocoGlide test",
            "CocoGlide_test",
            "CocoGlide_test",
            "CocoGlide_Task3_test",
            False,
            "Same n=154 (77/77), but Task 3 re-grouped by hash swaps 81/154 samples that were in legacy train_x.dat into Task 3 test.",
        ),
        (
            "Columbia cross",
            "Columbia_cross",
            "Columbia_cross",
            "Columbia_cross",
            True,
            "Directly comparable (identical 183 auth / 180 manip held-out cohort, 0 training exposure); pixel masks excluded due to non-binary edge encoding.",
        ),
        (
            "Coverage cross",
            "Coverage_cross",
            "Coverage_cross",
            "Coverage_cross",
            True,
            "Directly comparable (identical 100 auth / 100 manip copy-move cohort, 0 training exposure).",
        ),
    ):
        hn = hist_new.get(new_k, {})
        ho = hist_old.get(old_k, {})
        hl = hist_loc.get(new_k, {})
        cr = cur_cls_by_name[cur_k]
        cl = cur_loc_by_name[cur_k]
        hist_rows.append({
            "benchmark": ds_lbl,
            "directly_comparable": comparable,
            "legacy_resnet18_acc": ho.get("accuracy"),
            "legacy_resnet18_bal_acc": ho.get("balanced_accuracy"),
            "legacy_resnet18_auc": ho.get("roc_auc"),
            "hist_unet_meta_n": hn.get("n"),
            "hist_unet_meta_bal_acc": hn.get("balanced_accuracy"),
            "hist_unet_meta_auc": hn.get("roc_auc"),
            "hist_unet_meta_spec": hn.get("specificity"),
            "hist_unet_meta_rec": hn.get("recall"),
            "hist_unet_meta_mask_f1": hl.get("mask_f1"),
            "frozen_task3_n": cr["n"],
            "frozen_task3_bal_acc": cr["balanced_accuracy"],
            "frozen_task3_auc": cr["roc_auc"],
            "frozen_task3_spec": cr["specificity"],
            "frozen_task3_rec": cr["recall"],
            "frozen_task3_mask_f1": cl["macro_mask_f1"],
            "comparability_note": cmp_note,
        })

    print("[5/5] Writing CSV and JSON outputs to output/...", flush=True)
    # Write classification_metrics.csv
    cls_fields = [
        "cohort", "dataset", "split", "role", "n", "authentic_n", "manipulated_n",
        "manip_prevalence_pct", "threshold", "temperature", "accuracy", "balanced_accuracy",
        "precision", "recall", "specificity", "f1_score", "roc_auc", "fpr_authentic",
        "fnr_manipulated", "ece_10bin", "brier", "raw_ece_10bin", "raw_brier",
        "mean_prob_auth", "mean_prob_manip", "tn", "fp", "fn", "tp",
        "seen_in_legacy_train_n", "unseen_by_legacy_checkpoint_n", "missing_or_invalid_n",
    ]
    with open(os.path.join(OUT_DIR, "classification_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cls_fields)
        w.writeheader()
        for r in cohort_cls_rows:
            flat = {k: r.get(k) for k in cls_fields}
            flat.update(r["confusion_matrix"])
            w.writerow(flat)

    # Write subcohort_diagnostics.csv
    sub_fields = [
        "cohort", "subcohort", "role", "n", "authentic_n", "manipulated_n",
        "accuracy", "balanced_accuracy", "precision", "recall", "specificity",
        "f1_score", "roc_auc", "fpr_authentic", "fnr_manipulated",
        "mean_prob_auth", "mean_prob_manip", "tn", "fp", "fn", "tp",
    ]
    with open(os.path.join(OUT_DIR, "subcohort_diagnostics.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=sub_fields)
        w.writeheader()
        for r in subcohort_rows:
            flat = {k: r.get(k) for k in sub_fields}
            flat.update(r["confusion_matrix"])
            w.writerow(flat)

    # Write localization_metrics.csv
    loc_fields = [
        "cohort", "dataset", "split", "role", "trustworthy_mask", "pred_mask_dim",
        "mask_threshold", "manip_total_n", "auth_total_n", "evaluated_manip_n",
        "excluded_manip_empty_or_missing_mask_n", "excluded_manip_untrustworthy_mask_n",
        "macro_pixel_precision", "macro_pixel_recall", "macro_mask_f1", "macro_mask_iou",
        "manip_mean_pred_area_pct", "manip_mean_gt_area_pct", "manip_zero_pred_mask_pct",
        "tp_cls_mean_iou", "fn_cls_mean_iou", "auth_mean_false_area_pct",
        "auth_pct_with_any_false_mask", "note",
    ]
    with open(os.path.join(OUT_DIR, "localization_metrics.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=loc_fields)
        w.writeheader()
        for r in cohort_loc_rows:
            w.writerow({k: r.get(k) for k in loc_fields})

    # Write historical_comparison.csv
    hist_fields = list(hist_rows[0].keys())
    with open(os.path.join(OUT_DIR, "historical_comparison.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=hist_fields)
        w.writeheader()
        for r in hist_rows:
            w.writerow(r)

    # Write per-image predictions_summary.csv
    pred_fields = list(all_pred_rows[0].keys())
    with open(os.path.join(OUT_DIR, "predictions_summary.csv"), "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=pred_fields)
        w.writeheader()
        w.writerows(all_pred_rows)

    summary = {
        "evaluation_config": {
            "model_path": cnn_detector.DEFAULT_MODEL_PATH,
            "model_sha256": sha256_file(cnn_detector.DEFAULT_MODEL_PATH),
            "meta_path": cnn_detector.DEFAULT_META_PATH,
            "meta_sha256": sha256_file(cnn_detector.DEFAULT_META_PATH),
            "cnn_detector_sha256": sha256_file(os.path.join(CROPVERIFY_ROOT, "core", "cnn_detector.py")),
            "arch": arch,
            "input_size": size,
            "mask_size": 112,
            "ela_quality": ela_q,
            "decision_threshold": thresh,
            "mask_threshold": mask_thresh,
            "calibration_method": cal.get("method"),
            "temperature": temp,
            "runtime_seconds": round(time.time() - t_start, 2),
        },
        "task1_inputs": task1,
        "parity_check_vs_predict": parity,
        "missing_or_invalid_samples": missing_or_invalid,
        "classification_metrics": cohort_cls_rows,
        "subcohort_diagnostics": subcohort_rows,
        "localization_metrics": cohort_loc_rows,
        "historical_comparison": hist_rows,
    }
    with open(os.path.join(OUT_DIR, "evaluation_results.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Done in {time.time() - t_start:.1f}s -> {OUT_DIR}", flush=True)


if __name__ == "__main__":
    evaluate_all()

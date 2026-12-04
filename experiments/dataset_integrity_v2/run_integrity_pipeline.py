"""Execute isolated Phase 3 Task 3 split generation and integrity verification without modifying existing files."""
import argparse
import glob
import hashlib
import json
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CROPVERIFY_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, CROPVERIFY_ROOT)

import dataset_splitter as ds

DEFAULT_TAR_DIR = (
    r"C:\Users\HP\.gemini\antigravity\brain\d3a0739a-1d23-41de-9b2e-be12e1d9cad2"
    r"\scratch\forensics_datasets"
)
DEFAULT_MEMMAP_DIR = (
    r"C:\Users\HP\.gemini\antigravity\brain\d3a0739a-1d23-41de-9b2e-be12e1d9cad2"
    r"\scratch\forensics_memmap"
)
OUT_DIR = os.path.join(HERE, "output")


def _audit_cached_imd2020(memmap_dir: str) -> dict:
    """Audit existing cached IMD2020 memmap splits read-only and verify cross-split overlaps."""
    splits_rows = {"train": [], "val": [], "test": []}
    for sp_out, meta_name in (("train", "train_meta.json"), ("val", "val_meta.json"), ("test", "IMD2020_test_meta.json")):
        mpath = os.path.join(memmap_dir, meta_name)
        if not os.path.exists(mpath):
            return {"available": False, "reason": f"Missing {mpath}"}
        with open(mpath, encoding="utf-8") as fh:
            info = json.load(fh)
        mm = np.memmap(info["x_path"], dtype=np.uint8, mode="r", shape=(info["n"], 6, 224, 224))
        for i in range(info["n"]):
            if info["datasets"][i] != "IMD2020":
                continue
            rgb_bytes = mm[i, :3].tobytes()
            rgb_sha = hashlib.sha256(rgb_bytes).hexdigest()
            im = Image.fromarray(np.transpose(mm[i, :3], (1, 2, 0)))
            splits_rows[sp_out].append({
                "dataset": "IMD2020",
                "stem": f"cached_{sp_out}_{i}",
                "label": int(info["labels"][i]),
                "ext": info["exts"][i],
                "sources": [f"cached_group_{sp_out}_{i}"],
                "group_id": f"cached_{sp_out}_{i}",
                "raw_sha256": None,
                "rgb224_sha256": rgb_sha,
                "dhash": ds.compute_dhash(im),
                "phash": ds.compute_phash(im),
            })

    # Measure raw cached overlaps (do not assert fail, because we are auditing the EXISTING cached IMD2020 splits)
    audit_existing = ds.verify_split_integrity(splits_rows, fail_on_leak=False)

    # Also test how duplicate-aware grouping repairs those cached IMD2020 overlaps if re-grouped
    all_imd = splits_rows["train"] + splits_rows["val"] + splits_rows["test"]
    for idx, r in enumerate(all_imd):
        r["sources"] = [f"imd_node_{idx}"]
    repaired_grp = ds.build_leakage_safe_groups(all_imd, merge_exact_sha=True, merge_perceptual_conj=(4, 6))
    repaired_splits = ds.split_source_groups(repaired_grp, seed=42)
    repaired_report = ds.verify_split_integrity(repaired_splits, fail_on_leak=True)

    return {
        "available": True,
        "source": "Cached memmaps (read-only; original Downloads/IMD2020.zip sits outside workspace sandbox)",
        "existing_cached_splits_audit": audit_existing,
        "repaired_hash_grouped_preview": {
            "counts": {k: len(repaired_splits[k]) for k in ("train", "val", "test")},
            "perceptual_merges": repaired_grp["perceptual_merges"],
            "integrity": repaired_report,
        },
    }


def _check_against_cross(splits: dict, cross_recs: list, label: str) -> dict:
    train_shas = {r["raw_sha256"] for r in splits["train"] if r.get("raw_sha256")}
    val_shas = {r["raw_sha256"] for r in splits["val"] if r.get("raw_sha256")}
    test_shas = {r["raw_sha256"] for r in splits["test"] if r.get("raw_sha256")}
    cross_shas = {r["raw_sha256"] for r in cross_recs if r.get("raw_sha256")}

    dh_c = [r["dhash"] for r in cross_recs if r.get("dhash") is not None]
    ph_c = [r["phash"] for r in cross_recs if r.get("phash") is not None]
    out = {
        "cross_dataset": label,
        "n": len(cross_recs),
        "raw_sha256_overlap_train": len(cross_shas & train_shas),
        "raw_sha256_overlap_val": len(cross_shas & val_shas),
        "raw_sha256_overlap_test": len(cross_shas & test_shas),
    }
    for sp in ("train", "val", "test"):
        dh_s = [r["dhash"] for r in splits[sp] if r.get("dhash") is not None]
        ph_s = [r["phash"] for r in splits[sp] if r.get("phash") is not None]
        pm = ds._pairwise_perceptual_matches(dh_c, ph_c, dh_s, ph_s, same=False)
        out[f"perceptual_in_{sp}"] = {k: v for k, v in pm.items() if k != "sample_pairs"}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tar-dir", default=DEFAULT_TAR_DIR)
    parser.add_argument("--memmap-dir", default=DEFAULT_MEMMAP_DIR)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    print("[1/4] Indexing CASIA2.0, CocoGlide, Columbia, Coverage tar shards (in-memory)...", flush=True)
    casia_recs = ds.index_tar_records_with_hashes(glob.glob(os.path.join(args.tar_dir, "CASIA2.0-*.tar")), "CASIA2.0")
    coco_recs = ds.index_tar_records_with_hashes(glob.glob(os.path.join(args.tar_dir, "CocoGlide-*.tar")), "CocoGlide")
    columbia_recs = ds.index_tar_records_with_hashes(glob.glob(os.path.join(args.tar_dir, "Columbia-*.tar")), "Columbia")
    coverage_recs = ds.index_tar_records_with_hashes(glob.glob(os.path.join(args.tar_dir, "Coverage-*.tar")), "Coverage")

    print("[2/4] Building CASIA2.0 multi-source + hash-merged leakage-safe splits...", flush=True)
    casia_grp = ds.build_leakage_safe_groups(
        casia_recs, merge_exact_sha=True, merge_perceptual_conj=(4, 6), oversized_threshold=100
    )
    casia_splits = ds.split_source_groups(casia_grp, seed=args.seed, val_ratio=0.15, test_ratio=0.15, pin_oversized_to_train=True)
    casia_integrity = ds.verify_split_integrity(casia_splits, fail_on_leak=True)

    casia_manifest = {
        "dataset": "CASIA2.0 (12 cached WebDataset tar shards)",
        "seed": args.seed,
        "total_records": len(casia_recs),
        "ambiguous_source_count": sum(1 for r in casia_recs if r["ambiguous_source"]),
        "quarantined_count": len(casia_splits["quarantine"]),
        "perceptual_merges_applied": casia_grp["perceptual_merges"],
        "oversized_groups_pinned_to_train": casia_grp["oversized_groups"],
        "split_counts": {k: len(casia_splits[k]) for k in ("train", "val", "test", "quarantine")},
        "integrity_report": casia_integrity,
        "heldout_checks": {
            "Columbia": _check_against_cross(casia_splits, columbia_recs, "Columbia"),
            "Coverage": _check_against_cross(casia_splits, coverage_recs, "Coverage"),
        },
        "splits": {
            sp: [
                {
                    "stem": r["stem"],
                    "archive": r["archive"],
                    "label": r["label"],
                    "ext": r["ext"],
                    "group_id": r["group_id"],
                    "sources": r["sources"],
                    "oversized": r["oversized"],
                    "raw_sha256": r["raw_sha256"],
                }
                for r in casia_splits[sp]
            ]
            for sp in ("train", "val", "test", "quarantine")
        },
    }
    with open(os.path.join(OUT_DIR, "casia2_split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(casia_manifest, fh, indent=2)

    print("[3/4] Building CocoGlide source-grouped splits & integrity report...", flush=True)
    coco_grp = ds.build_leakage_safe_groups(coco_recs, merge_exact_sha=True, merge_perceptual_conj=(4, 6), oversized_threshold=100)
    coco_splits = ds.split_source_groups(coco_grp, seed=args.seed, val_ratio=0.15, test_ratio=0.15)
    coco_integrity = ds.verify_split_integrity(coco_splits, fail_on_leak=True)
    coco_manifest = {
        "dataset": "CocoGlide",
        "seed": args.seed,
        "total_records": len(coco_recs),
        "split_counts": {k: len(coco_splits[k]) for k in ("train", "val", "test", "quarantine")},
        "integrity_report": coco_integrity,
        "heldout_checks": {
            "Columbia": _check_against_cross(coco_splits, columbia_recs, "Columbia"),
            "Coverage": _check_against_cross(coco_splits, coverage_recs, "Coverage"),
        },
        "splits": {
            sp: [{"stem": r["stem"], "label": r["label"], "group_id": r["group_id"], "raw_sha256": r["raw_sha256"]} for r in coco_splits[sp]]
            for sp in ("train", "val", "test")
        },
    }
    with open(os.path.join(OUT_DIR, "cocoglide_split_manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(coco_manifest, fh, indent=2)

    print("[4/4] Auditing cached IMD2020 memmaps & compiling combined report...", flush=True)
    imd_audit = _audit_cached_imd2020(args.memmap_dir)
    with open(os.path.join(OUT_DIR, "imd2020_cached_integrity_report.json"), "w", encoding="utf-8") as fh:
        json.dump(imd_audit, fh, indent=2)

    summary = {
        "casia2": {k: v for k, v in casia_manifest.items() if k != "splits"},
        "cocoglide": {k: v for k, v in coco_manifest.items() if k != "splits"},
        "imd2020_cached": imd_audit,
        "columbia_heldout_n": len(columbia_recs),
        "coverage_heldout_n": len(coverage_recs),
    }
    with open(os.path.join(OUT_DIR, "combined_integrity_report.json"), "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)
    print("Wrote isolated manifests and reports to:", OUT_DIR, flush=True)


if __name__ == "__main__":
    main()

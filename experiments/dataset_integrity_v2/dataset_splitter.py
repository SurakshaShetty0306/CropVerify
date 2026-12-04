"""Isolated leakage-free CNN dataset grouping, splitting, and cross-split integrity verification.

Designed in Phase 3 Task 3 to resolve CASIA2 source-ID splitting defects without modifying any
production code, existing archives, memmaps, or model checkpoints.
"""
import hashlib
import io
import json
import os
import random
import re
import tarfile
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

# Canonical CASIA2.0 source patterns:
#   Authentic: Au_ani_00002, Au_arc_10155, Au_nat_00012 -> ("ani00002", "arc10155", "nat00012")
#   Tampered : Tp_D_CND_M_N_ani00018_sec00096_00138   -> (target="ani00018", donor="sec00096")
CASIA_AUTH_RE = re.compile(r"^Au_([a-z]+)_(\d+)", re.IGNORECASE)
CASIA_TOKEN_RE = re.compile(r"([a-z]{3})_?(\d{4,6})", re.IGNORECASE)


class UnionFind:
    """Disjoint-set structure for linking multi-source derivatives and duplicate groups."""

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


def compute_dhash(img: Image.Image) -> int:
    px = list(img.convert("L").resize((9, 8), Image.Resampling.BILINEAR).getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def compute_phash(img: Image.Image) -> int:
    arr = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=float)
    n = 32
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    dct_mat = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n))
    dct = dct_mat @ arr @ dct_mat.T
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = 0
    for v in low:
        bits = (bits << 1) | int(v > med)
    return bits


_POPCOUNT_LUT = np.array([bin(i).count("1") for i in range(256)], dtype=np.uint8)


def extract_casia2_sources(stem: str, label: int) -> dict:
    """Extract normalized source IDs from CASIA2 authentic (Au_*) and manipulated (Tp_*) stems."""
    base = os.path.basename(stem)
    if label == 0:
        m = CASIA_AUTH_RE.match(base)
        if m:
            tok = f"{m.group(1).lower()}{m.group(2)}"
            return {"sources": [tok], "role": "authentic_source", "ambiguous": False}
    matches = CASIA_TOKEN_RE.findall(base)
    if matches:
        sources = []
        for cat, num in matches:
            norm = f"{cat.lower()}{num}"
            if norm not in sources:
                sources.append(norm)
        return {
            "sources": sources,
            "role": "multi_source_manip" if len(sources) > 1 else ("manip_single_src" if label == 1 else "authentic_fallback"),
            "ambiguous": False,
        }
    return {"sources": [], "role": "ambiguous_unmatched", "ambiguous": True}


def index_tar_records_with_hashes(tar_paths: list, dataset_name: str, compute_hashes: bool = True) -> list:
    """Read WebDataset tar shards strictly in-memory without writing temporary files."""
    records = []
    for tpath in sorted(tar_paths):
        by_stem = defaultdict(dict)
        with tarfile.open(tpath, "r") as tf:
            for m in tf.getmembers():
                if not m.isfile():
                    continue
                name = m.name
                if name.endswith(".mask.png"):
                    by_stem[name[: -len(".mask.png")]]["mask_member"] = name
                elif name.endswith(".cls"):
                    cls_txt = tf.extractfile(m).read().decode("utf-8", errors="ignore").strip()
                    by_stem[name[: -len(".cls")]]["cls"] = 1 if cls_txt == "1" else 0
                elif name.endswith(".png"):
                    by_stem[name[: -len(".png")]]["img_member"] = name

            for stem, info in by_stem.items():
                if "img_member" not in info:
                    continue
                label = info.get("cls")
                if label is None:
                    label = 1 if "/manip/" in stem.lower() else 0
                bname = os.path.basename(stem)
                orig_ext = os.path.splitext(bname)[1].lower() or ".png"

                raw_sha256 = None
                rgb224_sha256 = None
                dhash_val = None
                phash_val = None
                width = height = None
                if compute_hashes:
                    raw_bytes = tf.extractfile(info["img_member"]).read()
                    raw_sha256 = hashlib.sha256(raw_bytes).hexdigest()
                    with Image.open(io.BytesIO(raw_bytes)) as im:
                        rgb = im.convert("RGB")
                        width, height = rgb.size
                        r224 = rgb.resize((224, 224), Image.Resampling.BILINEAR)
                        rgb224_sha256 = hashlib.sha256(np.asarray(r224, dtype=np.uint8).tobytes()).hexdigest()
                        dhash_val = compute_dhash(r224)
                        phash_val = compute_phash(r224)

                if dataset_name == "CASIA2.0":
                    src_info = extract_casia2_sources(bname, int(label))
                elif dataset_name == "CocoGlide":
                    sc = bname.split(".")[0]
                    src_info = {"sources": [f"coco_{sc}"], "role": "paired_scene", "ambiguous": False}
                else:
                    src_info = {"sources": [f"{dataset_name.lower()}_{bname}"], "role": "standalone", "ambiguous": False}

                records.append({
                    "dataset": dataset_name,
                    "archive": os.path.basename(tpath),
                    "stem": bname,
                    "label": int(label),
                    "ext": orig_ext,
                    "has_mask": bool((int(label) == 0) or info.get("mask_member")),
                    "width": width,
                    "height": height,
                    "sources": src_info["sources"],
                    "source_role": src_info["role"],
                    "ambiguous_source": src_info["ambiguous"],
                    "raw_sha256": raw_sha256,
                    "rgb224_sha256": rgb224_sha256,
                    "dhash": dhash_val,
                    "phash": phash_val,
                })
    return records


def _pairwise_perceptual_matches(dh_a, ph_a, dh_b, ph_b, strict_d=4, strict_p=6, mod_d=6, mod_p=8, same=False):
    """Vectorized 64-bit dHash/pHash cross-comparison separating confirmed dual-hash matches from single-hash collisions."""
    if not len(dh_a) or not len(dh_b):
        return {
            "confirmed_conj_pairs": 0,
            "confirmed_conj_queries": 0,
            "strict_either_pairs": 0,
            "strict_either_queries": 0,
            "moderate_either_pairs": 0,
            "moderate_either_queries": 0,
            "sample_pairs": [],
        }
    da = np.array(dh_a, dtype=np.uint64)[:, None]
    db = np.array(dh_b, dtype=np.uint64)[None, :]
    pa = np.array(ph_a, dtype=np.uint64)[:, None]
    pb = np.array(ph_b, dtype=np.uint64)[None, :]

    dd = _POPCOUNT_LUT[(da ^ db).view(np.uint8).reshape(len(dh_a), len(dh_b), 8)].sum(axis=2)
    dp = _POPCOUNT_LUT[(pa ^ pb).view(np.uint8).reshape(len(ph_a), len(ph_b), 8)].sum(axis=2)
    if same:
        np.fill_diagonal(dd, 99)
        np.fill_diagonal(dp, 99)

    conj_m = (dd <= strict_d) & (dp <= strict_p)
    strict_m = (dd <= strict_d) | (dp <= strict_p)
    mod_m = (dd <= mod_d) | (dp <= mod_p)
    samples = []
    ri, ci = np.where(conj_m if conj_m.any() else strict_m)
    for r_idx, c_idx in zip(ri[:15], ci[:15]):
        if same and c_idx <= r_idx:
            continue
        samples.append((int(r_idx), int(c_idx), int(dd[r_idx, c_idx]), int(dp[r_idx, c_idx])))
    return {
        "confirmed_conj_pairs": int(conj_m.sum() // (2 if same else 1)),
        "confirmed_conj_queries": int(conj_m.any(axis=1).sum()),
        "strict_either_pairs": int(strict_m.sum() // (2 if same else 1)),
        "strict_either_queries": int(strict_m.any(axis=1).sum()),
        "moderate_either_pairs": int(mod_m.sum() // (2 if same else 1)),
        "moderate_either_queries": int(mod_m.any(axis=1).sum()),
        "sample_pairs": samples,
    }


def build_leakage_safe_groups(
    records: list,
    merge_exact_sha: bool = True,
    merge_perceptual_conj: tuple = (2, 4),
    oversized_threshold: int = 100,
) -> dict:
    """Group all records via multi-source tokens + exact/near-duplicate hashes without breaking parent/child edges.

    Ambiguous-source records are quarantined separately if they cannot be safely linked.
    Oversized connected components (> oversized_threshold) are flagged explicitly rather than broken silently.
    """
    uf = UnionFind()
    quarantined = []
    assignable = []

    for idx, rec in enumerate(records):
        node_key = f"rec:{idx}"
        if rec.get("ambiguous_source") and not rec.get("raw_sha256"):
            rec_copy = {**rec, "group_id": f"quarantine:{idx}", "oversized": False}
            quarantined.append(rec_copy)
            continue
        for src in rec.get("sources") or [f"anon:{idx}"]:
            uf.union(node_key, f"src:{src}")
        if merge_exact_sha:
            if rec.get("raw_sha256"):
                uf.union(node_key, f"rawsha:{rec['raw_sha256']}")
            if rec.get("rgb224_sha256"):
                uf.union(node_key, f"rgbsha:{rec['rgb224_sha256']}")
        assignable.append((idx, node_key, rec))

    # Merge very strict perceptual near-duplicates (both dHash<=d_th AND pHash<=p_th) so copied source images link cleanly
    perceptual_merges = 0
    if merge_perceptual_conj and len(assignable) > 1 and all(r[2].get("dhash") is not None for r in assignable):
        d_th, p_th = merge_perceptual_conj
        dh = np.array([r[2]["dhash"] for r in assignable], dtype=np.uint64)
        ph = np.array([r[2]["phash"] for r in assignable], dtype=np.uint64)
        n = len(assignable)
        # Process in chunks of 512 to keep RAM minimal
        for start in range(0, n, 512):
            end = min(n, start + 512)
            dd = _POPCOUNT_LUT[(dh[start:end, None] ^ dh[None, :]).view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)
            dp = _POPCOUNT_LUT[(ph[start:end, None] ^ ph[None, :]).view(np.uint8).reshape(end - start, n, 8)].sum(axis=2)
            hits_r, hits_c = np.where((dd <= d_th) & (dp <= p_th))
            for lr, gc in zip(hits_r, hits_c):
                gr = start + int(lr)
                gc = int(gc)
                if gc > gr:
                    if uf.find(assignable[gr][1]) != uf.find(assignable[gc][1]):
                        perceptual_merges += 1
                    uf.union(assignable[gr][1], assignable[gc][1])

    groups = defaultdict(list)
    for _, node_key, rec in assignable:
        gid = uf.find(node_key)
        groups[gid].append(rec)

    oversized_groups = []
    group_meta = {}
    for gid, items in groups.items():
        is_over = len(items) > oversized_threshold
        src_union = sorted({s for it in items for s in (it.get("sources") or [])})
        if is_over:
            oversized_groups.append({"group_id": gid, "count": len(items), "sources_count": len(src_union), "pos": sum(it["label"] for it in items)})
        group_meta[gid] = {
            "group_id": gid,
            "count": len(items),
            "pos": sum(it["label"] for it in items),
            "neg": sum(1 - it["label"] for it in items),
            "sources": src_union,
            "oversized": is_over,
        }
        for it in items:
            it["group_id"] = gid
            it["oversized"] = is_over

    return {
        "groups": dict(groups),
        "group_meta": group_meta,
        "oversized_groups": sorted(oversized_groups, key=lambda x: -x["count"]),
        "quarantined": quarantined,
        "perceptual_merges": perceptual_merges,
    }


def split_source_groups(
    grouped: dict,
    seed: int = 42,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    pin_oversized_to_train: bool = True,
) -> dict:
    """Split source groups into train/val/test preserving whole groups & class balance across strata."""
    groups = grouped["groups"]
    meta = grouped["group_meta"]
    total_n = sum(len(v) for v in groups.values())
    target_val = round(total_n * val_ratio)
    target_test = round(total_n * test_ratio)

    train_ids, val_ids, test_ids = [], [], []
    pinned_ids = []
    buckets = defaultdict(list)
    normal_n = 0
    for gid, m in meta.items():
        if pin_oversized_to_train and m["oversized"]:
            pinned_ids.append(gid)
            train_ids.append(gid)
        else:
            normal_n += m["count"]
            has_pos = 2 if (m["pos"] > 0 and m["neg"] > 0) else (1 if m["pos"] > 0 else 0)
            sz_bin = "L" if m["count"] >= 5 else ("M" if m["count"] >= 2 else "S")
            buckets[(has_pos, sz_bin)].append(gid)

    # Scale per-stratum val/test shares against remaining non-oversized pool so global targets (~15%/15%) hold
    eff_val_ratio = min(0.40, target_val / max(1, normal_n)) if normal_n else 0.0
    eff_test_ratio = min(0.40, target_test / max(1, normal_n)) if normal_n else 0.0

    rng = random.Random(seed)
    val_n = 0
    test_n = 0
    for bkey in sorted(buckets):
        gids = sorted(buckets[bkey])
        rng.shuffle(gids)
        b_total = sum(meta[g]["count"] for g in gids)
        b_val_target = round(b_total * eff_val_ratio)
        b_test_target = round(b_total * eff_test_ratio)
        b_val_n = 0
        b_test_n = 0
        for gid in gids:
            sz = meta[gid]["count"]
            if b_test_n < b_test_target and test_n < target_test and (b_test_n <= b_val_n or b_val_n >= b_val_target):
                test_ids.append(gid)
                b_test_n += sz
                test_n += sz
            elif b_val_n < b_val_target and val_n < target_val:
                val_ids.append(gid)
                b_val_n += sz
                val_n += sz
            else:
                train_ids.append(gid)

    assert not (set(train_ids) & set(val_ids))
    assert not (set(train_ids) & set(test_ids))
    assert not (set(val_ids) & set(test_ids))

    return {
        "train": [r for gid in train_ids for r in groups[gid]],
        "val": [r for gid in val_ids for r in groups[gid]],
        "test": [r for gid in test_ids for r in groups[gid]],
        "quarantine": list(grouped["quarantined"]),
        "pinned_oversized_group_ids": pinned_ids,
    }


def verify_split_integrity(
    splits: dict,
    strict_d: int = 4,
    strict_p: int = 6,
    mod_d: int = 6,
    mod_p: int = 8,
    fail_on_leak: bool = True,
) -> dict:
    """Run comprehensive cross-split and within-split integrity assertions."""
    names = ("train", "val", "test")
    within = {}
    for sp in names:
        rows = splits[sp]
        raw_shas = [r["raw_sha256"] for r in rows if r.get("raw_sha256")]
        rgb_shas = [r["rgb224_sha256"] for r in rows if r.get("rgb224_sha256")]
        dh = [r["dhash"] for r in rows if r.get("dhash") is not None]
        ph = [r["phash"] for r in rows if r.get("phash") is not None]
        within[sp] = {
            "n": len(rows),
            "authentic_n": sum(1 - r["label"] for r in rows),
            "manipulated_n": sum(r["label"] for r in rows),
            "source_groups_n": len({r["group_id"] for r in rows}),
            "within_raw_sha256_dups": len(raw_shas) - len(set(raw_shas)),
            "within_rgb224_sha256_dups": len(rgb_shas) - len(set(rgb_shas)),
            "within_perceptual": (
                _pairwise_perceptual_matches(dh, ph, dh, ph, strict_d, strict_p, mod_d, mod_p, same=True)
                if len(dh) <= 4500 else {"skipped": "large_split_pairwise"}
            ),
            "ext_by_label": {
                f"{lbl}:{ext}": cnt
                for (lbl, ext), cnt in sorted(Counter((r["label"], r["ext"]) for r in rows).items())
            },
        }

    cross = {}
    failures = []
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        ra, rb = splits[a], splits[b]
        ga = {r["group_id"] for r in ra}
        gb = {r["group_id"] for r in rb}
        sa = {s for r in ra for s in (r.get("sources") or [])}
        sb = {s for r in rb for s in (r.get("sources") or [])}
        rsha_a = {r["raw_sha256"] for r in ra if r.get("raw_sha256")}
        rsha_b = {r["raw_sha256"] for r in rb if r.get("raw_sha256")}
        rgb_a = {r["rgb224_sha256"] for r in ra if r.get("rgb224_sha256")}
        rgb_b = {r["rgb224_sha256"] for r in rb if r.get("rgb224_sha256")}

        grp_ov = sorted(ga & gb)
        src_ov = sorted(sa & sb)
        raw_ov = sorted(rsha_a & rsha_b)
        rgb_ov = sorted(rgb_a & rgb_b)

        dh_a = [r["dhash"] for r in ra if r.get("dhash") is not None]
        ph_a = [r["phash"] for r in ra if r.get("phash") is not None]
        dh_b = [r["dhash"] for r in rb if r.get("dhash") is not None]
        ph_b = [r["phash"] for r in rb if r.get("phash") is not None]
        # Note: query side is b checked against reference side a
        perc = _pairwise_perceptual_matches(dh_b, ph_b, dh_a, ph_a, strict_d, strict_p, mod_d, mod_p, same=False)

        pair_key = f"{a}_vs_{b}"
        cross[pair_key] = {
            "source_group_overlap_count": len(grp_ov),
            "source_token_overlap_count": len(src_ov),
            "raw_sha256_overlap_count": len(raw_ov),
            "rgb224_sha256_overlap_count": len(rgb_ov),
            "perceptual_overlap_b_in_a": {k: v for k, v in perc.items() if k != "sample_pairs"},
            "perceptual_sample_pairs": [
                {"b_stem": rb[bi]["stem"], "a_stem": ra[ai]["stem"], "dhash_dist": dd, "phash_dist": dp}
                for bi, ai, dd, dp in perc["sample_pairs"]
            ],
        }
        if grp_ov:
            failures.append(f"{pair_key}: source_group_overlap={len(grp_ov)}")
        if src_ov:
            failures.append(f"{pair_key}: source_token_overlap={len(src_ov)} ({src_ov[:5]})")
        if raw_ov:
            failures.append(f"{pair_key}: raw_sha256_overlap={len(raw_ov)}")
        if rgb_ov:
            failures.append(f"{pair_key}: rgb224_sha256_overlap={len(rgb_ov)}")
        if perc["confirmed_conj_pairs"] > 0:
            failures.append(f"{pair_key}: confirmed_perceptual_conj_overlap={perc['confirmed_conj_pairs']}")

    report = {
        "thresholds": {
            "strict_dhash_max": strict_d,
            "strict_phash_max": strict_p,
            "moderate_dhash_max": mod_d,
            "moderate_phash_max": mod_p,
        },
        "within_split": within,
        "cross_split": cross,
        "assertions_passed": len(failures) == 0,
        "failures": failures,
    }
    if fail_on_leak and failures:
        raise AssertionError("Cross-split integrity verification failed: " + "; ".join(failures))
    return report

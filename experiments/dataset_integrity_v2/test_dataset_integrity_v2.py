"""Unit and integrity tests for isolated Phase 3 Task 3 dataset splitting pipeline."""
import hashlib
import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import dataset_splitter as ds


def test_casia2_source_extraction_fixes_au_underscore_defect():
    r_au = ds.extract_casia2_sources("Au_ani_00002.jpg", label=0)
    assert r_au["ambiguous"] is False and r_au["sources"] == ["ani00002"]

    r_tp = ds.extract_casia2_sources("Tp_D_CND_M_N_ani00002_sec00096_00138.tif", label=1)
    assert r_tp["ambiguous"] is False and r_tp["sources"] == ["ani00002", "sec00096"]
    assert r_tp["role"] == "multi_source_manip"

    r_ambig = ds.extract_casia2_sources("random_unnamed_photo_99.jpg", label=0)
    assert r_ambig["ambiguous"] is True and r_ambig["sources"] == []


def test_multi_source_grouping_keeps_parents_and_pin_oversized_to_train():
    # Authentic Au_a + Au_b linked via Tp_a_b, plus unrelated Au_c..Au_z
    recs = [
        {"dataset": "CASIA2.0", "stem": "Au_ani_00001.jpg", "label": 0, "ext": ".jpg", "sources": ["ani00001"], "ambiguous_source": False, "raw_sha256": "s1", "rgb224_sha256": "r1", "dhash": 1, "phash": 1},
        {"dataset": "CASIA2.0", "stem": "Au_sec_00002.jpg", "label": 0, "ext": ".jpg", "sources": ["sec00002"], "ambiguous_source": False, "raw_sha256": "s2", "rgb224_sha256": "r2", "dhash": 1000, "phash": 1000},
        {"dataset": "CASIA2.0", "stem": "Tp_D_ani00001_sec00002_1.tif", "label": 1, "ext": ".tif", "sources": ["ani00001", "sec00002"], "ambiguous_source": False, "raw_sha256": "s3", "rgb224_sha256": "r3", "dhash": 2000, "phash": 2000},
    ]
    for i in range(10, 40):
        recs.append({
            "dataset": "CASIA2.0", "stem": f"Au_nat_{i:05d}.jpg", "label": i % 2, "ext": ".jpg",
            "sources": [f"nat{i:05d}"], "ambiguous_source": False,
            "raw_sha256": f"sx_{i}", "rgb224_sha256": f"rx_{i}",
            "dhash": (1 << (i % 63)) ^ (i * 1234567), "phash": (1 << ((i + 7) % 63)) ^ (i * 7654321),
        })

    grp = ds.build_leakage_safe_groups(recs, oversized_threshold=2)
    assert len(grp["oversized_groups"]) == 1 and grp["oversized_groups"][0]["count"] == 3
    splits = ds.split_source_groups(grp, seed=42, pin_oversized_to_train=True)
    # All 3 linked multi-source records must stay together in train and NEVER leak to val/test
    train_stems = {r["stem"] for r in splits["train"]}
    assert {"Au_ani_00001.jpg", "Au_sec_00002.jpg", "Tp_D_ani00001_sec00002_1.tif"}.issubset(train_stems)
    rep = ds.verify_split_integrity(splits, fail_on_leak=True)
    assert rep["assertions_passed"] is True


def test_cross_split_integrity_assertion_fails_on_leak():
    leaked_splits = {
        "train": [{"stem": "a.jpg", "label": 0, "ext": ".jpg", "group_id": "g1", "sources": ["ani00001"], "raw_sha256": "dup_sha", "rgb224_sha256": "r1", "dhash": 0, "phash": 0}],
        "val": [{"stem": "b.jpg", "label": 1, "ext": ".tif", "group_id": "g2", "sources": ["ani00001"], "raw_sha256": "dup_sha", "rgb224_sha256": "r2", "dhash": 0, "phash": 0}],
        "test": [{"stem": "c.jpg", "label": 0, "ext": ".jpg", "group_id": "g3", "sources": ["nat00003"], "raw_sha256": "s3", "rgb224_sha256": "r3", "dhash": 0xFFFFFFFFFFFFFFFF, "phash": 0xFFFFFFFFFFFFFFFF}],
    }
    with pytest.raises(AssertionError, match="Cross-split integrity verification failed"):
        ds.verify_split_integrity(leaked_splits, fail_on_leak=True)


def test_ambiguous_unhashed_records_are_quarantined():
    recs = [
        {"dataset": "CASIA2.0", "stem": "weird_name.jpg", "label": 0, "ext": ".jpg", "sources": [], "ambiguous_source": True, "raw_sha256": None, "rgb224_sha256": None, "dhash": None, "phash": None},
    ]
    grp = ds.build_leakage_safe_groups(recs)
    assert len(grp["quarantined"]) == 1 and len(grp["groups"]) == 0

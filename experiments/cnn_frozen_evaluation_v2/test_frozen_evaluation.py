"""Isolated unit & integrity tests for Phase 3 Task 5 frozen CNN evaluation outputs."""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "output")


def test_evaluation_outputs_present_and_complete():
    res_path = os.path.join(OUT_DIR, "evaluation_results.json")
    assert os.path.exists(res_path), "evaluation_results.json missing"
    data = json.load(open(res_path, encoding="utf-8"))

    cfg = data["evaluation_config"]
    assert cfg["decision_threshold"] == 0.5
    assert cfg["mask_threshold"] == 0.5
    assert cfg["temperature"] == 1.3
    assert len(data["missing_or_invalid_samples"]) == 0

    parity = data["parity_check_vs_predict"]
    assert parity["checked_samples_n"] >= 8
    assert parity["decision_mismatches"] == 0
    assert parity["max_rounded_prob_diff"] <= 0.002


def test_classification_identities_and_split_counts():
    cls_path = os.path.join(OUT_DIR, "classification_metrics.csv")
    rows = list(csv.DictReader(open(cls_path, encoding="utf-8")))
    by_name = {r["cohort"]: r for r in rows}

    expected_n = {
        "CASIA2_Task3_train": 4298,
        "CASIA2_Task3_val": 923,
        "CASIA2_Task3_test": 923,
        "CocoGlide_Task3_train": 716,
        "CocoGlide_Task3_val": 154,
        "CocoGlide_Task3_test": 154,
        "Columbia_cross": 363,
        "Coverage_cross": 200,
    }
    for cname, exp_n in expected_n.items():
        r = by_name[cname]
        n = int(r["n"])
        assert n == exp_n
        tn, fp, fn, tp = int(r["tn"]), int(r["fp"]), int(r["fn"]), int(r["tp"])
        assert tn + fp + fn + tp == n
        assert int(r["authentic_n"]) == tn + fp
        assert int(r["manipulated_n"]) == fn + tp
        assert int(r["missing_or_invalid_n"]) == 0
        assert abs((1.0 - float(r["specificity"])) - float(r["fpr_authentic"])) < 1e-3
        assert abs((1.0 - float(r["recall"])) - float(r["fnr_manipulated"])) < 1e-3
        assert float(r["threshold"]) == 0.5


def test_columbia_untrusted_mask_exclusion():
    loc_path = os.path.join(OUT_DIR, "localization_metrics.csv")
    rows = list(csv.DictReader(open(loc_path, encoding="utf-8")))
    by_name = {r["cohort"]: r for r in rows}

    col = by_name["Columbia_cross"]
    assert col["trustworthy_mask"] == "False"
    assert int(col["evaluated_manip_n"]) == 0
    assert int(col["excluded_manip_untrustworthy_mask_n"]) == 180
    assert col["macro_mask_f1"] == ""

    cov = by_name["Coverage_cross"]
    assert cov["trustworthy_mask"] == "True"
    assert int(cov["evaluated_manip_n"]) == 100

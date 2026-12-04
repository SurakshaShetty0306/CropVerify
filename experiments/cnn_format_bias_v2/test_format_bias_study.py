"""Unit tests for Phase 3 Task 4 format-bias & preprocessing consistency study (isolated)."""
import os
import sys

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
CROPVERIFY_ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, CROPVERIFY_ROOT)

import run_format_bias_study as S


def test_label_blind_strategy_d_independent_of_label():
    import random
    im = Image.fromarray(np.full((128, 128, 3), 120, dtype=np.uint8), mode="RGB")
    out_tif = S._apply_strategy(im, ".tif", "D_label_blind_format_norm", random.Random(1))
    out_jpg = S._apply_strategy(im, ".jpg", "D_label_blind_format_norm", random.Random(1))
    # Does not accept or branch on class label; deterministic container rule only
    assert out_tif.size == (128, 128) and out_jpg.size == (128, 128)


def test_parity_rows_zero_diff():
    rows = S.run_task4_train_inference_parity()
    assert len(rows) == 4
    for r in rows:
        assert float(r["overall_max_abs_diff"]) == 0.0
        assert float(r["overall_mean_abs_diff"]) == 0.0


def test_srm_ela_consistency_detects_posthoc_divergence():
    rows = S.run_task3_srm_ela_consistency()
    assert len(rows) == 2
    # Photometric jitter applied post-cache diverges from physically recomputed SRM/ELA channels
    assert any(float(r["ela_max_abs_diff"]) > 0.05 for r in rows)

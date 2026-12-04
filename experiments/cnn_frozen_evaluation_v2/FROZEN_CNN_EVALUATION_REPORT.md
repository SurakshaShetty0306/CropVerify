# CropVerify Phase 3 — Task 5: Frozen CNN Evaluation on Corrected Dataset Splits

*Isolated evaluation of existing frozen `core/models/forensic_cnn.pt` (`ForensicUNetResNet18`, SHA-256 `b6965586...89cec0`) on Phase 3 Task 3 leakage-safe manifests and unseen cross-datasets. No model training, fine-tuning, recalibration, threshold tuning, or production code modification occurred.*

---

## 1. Task 1 — Evaluation Inputs & Integrity Verification

All Task 3 manifests in `experiments/dataset_integrity_v2/output/` were verified intact prior to evaluation:
- [casia2_split_manifest.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/casia2_split_manifest.json) (SHA-256 `a15b20683b31e183ad2cc71e83883c219b380b5aece7404705b84ff07ecbe1d3`): `6,144` records (`train = 4,298` [1,853 auth / 2,445 manip], `val = 923` [607 auth / 316 manip], `test = 923` [612 auth / 311 manip], `quarantine = 0`). Zero ambiguous filenames (`ambiguous_source_count = 0`); `25` dual-hash perceptual merges applied; `1` oversized connected component (`rec:5882`, `2,125` images across `690` source tokens) pinned strictly to `train` — causing `val`/`test` to be `~66%` authentic / `~34%` manipulated. Zero cross-split `source_group`, `source_token`, `raw_sha256`, `rgb224_sha256`, and confirmed dual-hash perceptual overlap (`confirmed_conj_pairs = 0`).
- [cocoglide_split_manifest.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/cocoglide_split_manifest.json) (SHA-256 `7f09f4e8d987fd5f89fd8c997cd56196e6d0efe02d5fdfcf44de1e981e3881f1`): `1,024` paired `.png` images (`train = 716`, `val = 154`, `test = 154`; exact `50%/50%` balance; zero cross-split overlap across all hash/source checks).
- [combined_integrity_report.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/combined_integrity_report.json) (`22399500...256598`) and [imd2020_cached_integrity_report.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/imd2020_cached_integrity_report.json) (`a0ea74a0...15226`): Held-out cross-datasets `Columbia` (`363`: `183` auth / `180` manip) and `Coverage` (`200`: `100` auth / `100` manip), verified zero raw SHA-256 overlap and zero dual-hash perceptual confirmed conjunction overlap with Task 3 splits (and `0` exact `rgb224_sha256` overlap with legacy `train_x.dat`).
- **Task 4 Recommended Approach (For Future Candidates Only):** [FORMAT_BIAS_REPORT.md](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/cnn_format_bias_v2/FORMAT_BIAS_REPORT.md) recommended uniform label-blind multi-quality JPEG standardization (`Strategy C`: e.g., `Q75, Q82, Q95`, avoiding `Q90` collision with `ela_quality=90`) plus pre-extraction augmentation (`Approach B`). **Primary Task 5 evaluation uses strictly unmodified `core.cnn_detector` preprocessing.**

---

## 2. Task 2 & Task 3 — Frozen Inference Configuration & Classification Results

- **Model & Fixed Operating Point:** `ForensicUNetResNet18` (`unet_resnet18_6ch`), `input_size = 224`, `mask_size = 112`, `ela_quality = 90`, `decision_threshold = 0.50`, `mask_threshold = 0.50`, `temperature = 1.3` (`temperature_scaling`).
- **Parity & Completeness:** `0` missing or invalid predictions across all `7,731` images (`missing_or_invalid_samples = []`). Spot-check parity vs `core.cnn_detector.predict()` across test and cross cohorts (`n=8`): `max_rounded_prob_diff = 0.0`, `max_tampered_area_pct_diff = 0.0`, `decision_mismatches = 0`.

### Primary Classification Metrics Across All Splits (Full CSV: [classification_metrics.csv](output/classification_metrics.csv))

| Cohort | Role | `n` (Auth / Manip) | Acc | Bal Acc | Prec | Rec (`1-FNR`) | Spec (`1-FPR`) | F1 | ROC-AUC | Auth FPR | Manip FNR | ECE / Brier (`T=1.3`) | CM (`TN/FP/FN/TP`) | Seen in Legacy Train |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CASIA2_Task3_train`** *(1)* | `TRAIN` | 4,298 (1,853 / 2,445) | 0.6919 | 0.7013 | 0.7835 | 0.6335 | 0.7690 | 0.7006 | 0.7673 | 23.10% | 36.65% | 0.1485 / 0.2145 | 1425 / 428 / 896 / 1549 | 1,439 (`33.5%`) |
| **`CASIA2_Task3_val`** | `VAL` | 923 (607 / 316) | 0.7541 | 0.7417 | 0.6254 | 0.7025 | 0.7809 | 0.6617 | 0.8127 | 21.91% | 29.75% | 0.0926 / 0.1729 | 474 / 133 / 94 / 222 | 501 (`54.3%`) |
| **`CASIA2_Task3_test`** | `TEST` | 923 (612 / 311) | 0.7443 | **0.7242** | 0.6113 | **0.6624** | **0.7859** | 0.6358 | **0.8072** | **21.41%** | **33.76%** | 0.0811 / 0.1756 | 481 / 131 / 105 / 206 | **473 (`51.2%`)** |
| **`CocoGlide_Task3_train`** *(1)* | `TRAIN` | 716 (358 / 358) | 0.5922 | 0.5922 | 0.5587 | 0.8771 | 0.3073 | 0.6826 | 0.7240 | 69.27% | 12.29% | 0.1050 / 0.2207 | 110 / 248 / 44 / 314 | 372 (`52.0%`) |
| **`CocoGlide_Task3_val`** | `VAL` | 154 (77 / 77) | 0.5779 | 0.5779 | 0.5469 | 0.9091 | 0.2468 | 0.6829 | 0.7281 | 75.32% | 9.09% | 0.0968 / 0.2218 | 19 / 58 / 7 / 70 | 71 (`46.1%`) |
| **`CocoGlide_Task3_test`** | `TEST` | 154 (77 / 77) | 0.5649 | **0.5649** | 0.5385 | **0.9091** | **0.2208** | 0.6763 | **0.6701** | **77.92%** | 9.09% | 0.0535 / 0.2312 | 17 / 60 / 7 / 70 | **81 (`52.6%`)** |
| **`Columbia_cross`** | `UNSEEN_CROSS` | 363 (183 / 180) | 0.6860 | **0.6866** | 0.6587 | **0.7611** | **0.6120** | 0.7062 | **0.7151** | **38.80%** | 23.89% | 0.1269 / 0.2233 | 112 / 71 / 43 / 137 | **0 (`0.0%`)** |
| **`Coverage_cross`** | `UNSEEN_CROSS` | 200 (100 / 100) | 0.4950 | **0.4950** | 0.4970 | **0.8300** | **0.1600** | 0.6217 | **0.5041** | **84.00%** | 17.00% | 0.0797 / 0.2592 | 16 / 84 / 17 / 83 | **0 (`0.0%`)** |
| **`Task3_InDomain_Test_Pooled`** | `TEST_POOLED` | 1,077 (689 / 388) | 0.7187 | 0.7171 | 0.5910 | 0.7113 | 0.7228 | 0.6456 | 0.7946 | 27.72% | 28.87% | 0.0687 / 0.1836 | 498 / 191 / 112 / 276 | 554 (`51.4%`) |
| **`CrossDataset_Unseen_Pooled`** | `CROSS_POOLED` | 563 (283 / 280) | 0.6181 | 0.6190 | 0.5867 | 0.7857 | 0.4523 | 0.6718 | 0.6258 | 54.77% | 21.43% | 0.0668 / 0.2360 | 128 / 155 / 60 / 220 | 0 (`0.0%`) |

*(1) `TRAIN` rows describe fitting/split behavior only and must NOT be cited as generalization evidence.*

### Critical Hidden Confound Discovered: Prior Legacy Training Exposure Inside Task 3 Splits ([subcohort_diagnostics.csv](output/subcohort_diagnostics.csv))

Because `forensic_cnn.pt` was previously trained on legacy `train_x.dat` (`5,554` samples generated by `train_advanced_forensics.py`'s older split), **`51.2%` of `CASIA2_Task3_test` (`473/923`) and `52.6%` of `CocoGlide_Task3_test` (`81/154`) were already in legacy `train_x.dat`**:
- **`CASIA2_Task3_test` (`unseen_by_legacy_checkpoint`, `n=450`):** `bal_acc = 0.6963`, `AUC = 0.7831`, `spec = 0.7750`, **`recall = 0.6176`** (`FNR = 38.24%`), vs **`seen_in_legacy_train` (`n=473`):** `bal_acc = 0.7557`, `AUC = 0.8337`, `spec = 0.7952`, `recall = 0.7163`. Removing previously seen legacy training images drops `CASIA2_Task3_test` recall by **`-9.87 pp`** and balanced accuracy by **`-5.94 pp`**!
- Similarly, in `CASIA2_Task3_train`, only `33.5%` (`1,439/4,298`) were in legacy `train_x.dat`, which explains why Task 3 `train` scores lower (`bal_acc = 0.7013`) than Task 3 `val`/`test` (`54.3%`/`51.2%` seen).

---

## 3. Task 4 — Pixel-Level Localization Evaluation (Separate Audit)

Full table: [localization_metrics.csv](output/localization_metrics.csv). All predicted masks are `112×112` probability maps thresholded at `0.50`. Ground-truth masks were checked for original dimension match (`img.size == mask.size`), value domain (binary vs grayscale), and non-emptiness after `112×112` nearest-neighbor resize.

| Cohort | Mask Trust Status | Eval Manip `n` | Excluded Manip `n` | Pixel Prec | Pixel Rec | Mask F1 | Mask IoU | Manip Zero-Mask % | TP-Cls Mean IoU | TP IoU ≥ 0.50 % | Auth False-Mask % (Mean False Area) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`CASIA2_Task3_train`** | Trustworthy (`0` dim mismatch) | 2,445 | 0 | 0.1821 | 0.1443 | 0.1127 | 0.0773 | 41.51% | 0.0973 | — | 25.85% (`1.10%`) |
| **`CASIA2_Task3_val`** | Trustworthy | 316 | 0 | 0.0801 | 0.0744 | 0.0456 | 0.0301 | 47.15% | 0.0353 | — | 24.55% (`1.24%`) |
| **`CASIA2_Task3_test`** | Trustworthy (`unseen F1=0.0537`, `seen F1=0.0694`) | 311 | 0 | **0.1028** | **0.1001** | **0.0608** | **0.0412** | **43.09%** | 0.0496 | **2.91%** | 25.33% (`1.02%`) |
| **`CocoGlide_Task3_test`** | Trustworthy strict binary `{0,255}` | 77 | 0 | 0.4854 | 0.3124 | **0.3225** | **0.2346** | 14.29% | 0.2548 | **17.14%** | **71.43%** (`4.56%`) |
| **`Coverage_cross`** | Trustworthy (`97/100` binary, `3/100` anti-aliased) | 100 | 0 | 0.2258 | 0.2170 | **0.1683** | **0.1064** | 18.00% | 0.1219 | **0.00%** | **83.00%** (`6.87%`) |
| **`Columbia_cross`** | **UNTRUSTED — EXCLUDED** | **0** | **180** *(excluded)* | `—` | `—` | `—` | `—` | `—` | `—` | `—` | 40.98% (`3.10%`) |

- **Why `Columbia_cross` (`180` masks) Is Excluded:** Inspection of `Columbia-*.tar` proved that `180/180` `.mask.png` files are non-binary 8-bit grayscale edge/region maps (`[22..184]`, `0/180` binary `{0,255}`). Thresholding `>127` extracts only `~4.6%` boundary pixels (`area/perimeter ~11.7 px`) instead of the full spliced region, making pixel F1/IoU invalid for claiming spatial accuracy.
- **Localization Failure Summary:** Even on datasets with strict binary masks, localization is weak to non-functional: `43.09%` of manipulated `CASIA2_Task3_test` images output empty masks (`0.0%` area), `Coverage_cross` authentic images trigger `83.00%` false-positive masks (`6.87%` mean area — nearly indistinguishable from manipulated `7.04%`), and even correctly flagged `TP` images achieve `IoU >= 0.50` only `2.91%` of the time on `CASIA2_Task3_test`, `17.14%` on `CocoGlide_Task3_test`, and `0.00%` on `Coverage_cross`.

---

## 4. Task 5 — Historical Comparison & Direct Comparability Audit

Full comparison table: [historical_comparison.csv](output/historical_comparison.csv).

| Benchmark | Directly Comparable? | Legacy `ResNet18` (Bal Acc / AUC) | Historical Meta `UNet` (Bal Acc / AUC / Spec / Rec / Mask F1) | Frozen CNN on Task 3 (Bal Acc / AUC / Spec / Rec / Mask F1) | Explanation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CASIA2.0 test`** | **No** | 0.4418 / 0.4450 | 0.7324 / 0.7959 / 0.7852 / 0.6796 / 0.0552 (`n=667`) | 0.7242 / 0.8072 / 0.7859 / 0.6624 / 0.0608 (`n=923`; unseen AUC `0.7831`, rec `0.6176`) | Legacy test (`461/206`) leaked source IDs/donors/duplicates; Task 3 test (`612/311`) changes class balance and isolates splits internally, yet overlaps `473` legacy-trained images. **Task 3 did not improve the CNN** — `forensic_cnn.pt` is frozen. |
| **`CocoGlide test`** | **No** | 0.5000 / 0.4847 | 0.5714 / 0.7308 / 0.2208 / 0.9221 / 0.4232 (`n=154`) | 0.5649 / **0.6701** / 0.2208 / 0.9091 / **0.3225** (`n=154`) | Same size (`77/77`), but hash-grouped Task 3 splitting moved `81` legacy-train images into test & swapped splits; **AUC drops `-6.07 pp` (`0.7308 → 0.6701`) and mask F1 drops `-10.07 pp` (`0.4232 → 0.3225`)**. |
| **`Columbia cross`** | **Yes** | 0.5994 / 0.6621 | 0.6866 / 0.7151 / 0.6120 / 0.7611 / *(0.0381 untrusted)* | 0.6866 / 0.7151 / 0.6120 / 0.7611 / *Excluded* | Identical held-out cohort (`0` legacy training overlap). Historical `mask_f1 = 0.0381` was measured against `>127`-thresholded non-binary edge maps. |
| **`Coverage cross`** | **Yes** | 0.5000 / 0.4999 | 0.4950 / 0.5041 / 0.1600 / 0.8300 / 0.1683 | 0.4950 / 0.5041 / 0.1600 / 0.8300 / 0.1683 | Identical held-out copy-move cohort (`0` overlap): remains at pure chance discrimination (`AUC = 0.5041`, `FPR = 84.00%`). |

---

## 5. Task 6 — Format-Bias Interpretation & Secondary Sensitivity Analysis

### Measured Primary Format/Dimension Observations
- **Authentic-Image False Positives Remain Severe on Non-JPEG Containers:** `CocoGlide_Task3_test` (`.png`): `FPR = 77.92%` (`mean_prob_auth = 0.5147`); `Coverage_cross` (`.tif`): `FPR = 84.00%` (`mean_prob_auth = 0.5503`); `Columbia_cross` (`.tif`): `FPR = 38.80%`; `CASIA2_Task3_test` (predominantly `.jpg` authentic): `FPR = 21.41%`.
- **Format Subcohort Inside `CASIA2_Task3_test`:** `.jpg`-only (`n=688`: `609` auth / `79` manip) achieves `AUC = 0.7896`, `specificity = 0.7882`, `recall = 0.6456`, **`precision = 0.2833`**, whereas `.tif`-only (`n=232`: `0` auth / `232` manip) has `recall = 0.6681` and slightly higher mean manipulated probability (`0.5221` vs `0.4996`). Note that `CASIA2` `.jpg`-only precision (`28.33%`) is severely degraded when manipulated `.tif` images are removed from the mix!
- **Classification–Localization Decoupling Check:** Although `ForensicUNetResNet18.cls_head` ingests pooled mask statistics (`max, mean, top5%`), localization spatial IoU frequently fails even when classification succeeds (`TP-cls IoU >= 0.50` is only `2.91%` on `CASIA2_Task3_test`, `17.14%` on `CocoGlide_Task3_test`, `0.00%` on `Coverage_cross`).

### Strictly Separate Secondary Format Sensitivity (`SECONDARY_SENSITIVITY_ONLY`, Fixed `threshold = 0.5`)

Full table: [secondary_format_sensitivity.csv](output/secondary_format_sensitivity.csv). Recompressing all test & cross cohorts uniformly with JPEG prior to unmodified inference:

| Cohort | Baseline (`bal_acc` / `Spec` / `Rec` / `AUC`) | `SECONDARY_B_uniform_Q85` | `SECONDARY_C_uniform_Q75` | Measured Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **`CASIA2_Task3_test`** | 0.7242 / 0.7859 / 0.6624 / 0.8072 | 0.7091 / 0.8072 / 0.6109 / 0.7911 | 0.7002 / 0.8056 / 0.5949 / 0.7858 | Standardizing `.tif` → JPEG lowers manipulated recall (`-5.15 to -6.75 pp`) and slightly dips AUC (`-1.6 to -2.1 pp`), proving non-trivial but non-exclusive reliance on `.tif` cues alongside memorized/semantic CASIA2 features. |
| **`CocoGlide_Task3_test`** | 0.5649 / **0.2208** / **0.9091** / 0.6701 | 0.5325 / **0.5065** / 0.5584 / 0.6181 | 0.5519 / **0.5714** / 0.5325 / 0.6116 | JPEG recompression slashes `.png` authentic FPR (`77.9% → 42.9–49.4%`) and cuts recall equally sharply (`90.9% → 53.3–55.8%`), confirming lossless `.png` ELA/noise intensity drove much of CocoGlide's high prediction score. |
| **`Columbia_cross`** | 0.6866 / 0.6120 / 0.7611 / 0.7151 | 0.6695 / 0.6557 / 0.6833 / 0.7144 | 0.6667 / 0.6612 / 0.6722 / 0.7134 | AUC holds steady (`0.715 → 0.713`) while probabilities shift downward for both classes, showing partial splicing-edge transfer alongside `.tif` sensitivity. |
| **`Coverage_cross`** | 0.4950 / 0.1600 / 0.8300 / **0.5041** | 0.5100 / 0.2500 / 0.7700 / 0.5065 | 0.5200 / 0.2700 / 0.7700 / 0.5044 | Remains at chance (`AUC ~0.505`) across all qualities; uniform JPEG reduces authentic FPR by `9–11 pp` without fixing copy-move blindness. |

*Separating Evidence from Hypotheses:* We directly **measured** that removing lossless `.png`/`.tif` compression drops authentic FPR by `28.6–35.1 pp` on `CocoGlide` and `9–11 pp` on `Coverage`, proving compression-level sensitivity causally drives a large fraction of false positives. Remaining generalization gaps (e.g., `Coverage AUC = 0.5041`, `CASIA2 unseen recall = 61.76%`) are caused by copy-move invariance limitations, post-cache augmentation inconsistency (Task 4), and domain mismatch — not format bias alone.

---

## 6. Task 8 — Final Scientific Assessment

1. **How well does the existing CNN detect manipulated images on corrected splits?**
   Modest on in-domain `CASIA2_Task3_test` (`bal_acc = 0.7242`, `AUC = 0.8072`, `recall = 0.6624`), **but inflated by `51.2%` legacy-train overlap**; on strictly unseen CASIA2 samples performance drops to `bal_acc = 0.6963`, `AUC = 0.7831`, `recall = 0.6176`. Weak on `CocoGlide_Task3_test` (`bal_acc = 0.5649`, `AUC = 0.6701`, `spec = 0.2208`).
2. **Does it generalize to unseen datasets?**
   **Poorly and inconsistently.** On `Columbia_cross` (uncompressed coarse splices), `AUC = 0.7151` (`bal_acc = 0.6866`), whereas on `Coverage_cross` (matched copy-move), performance collapses to **random chance (`bal_acc = 0.4950`, `AUC = 0.5041`)**.
3. **Is authentic-image false-positive performance acceptable?**
   **No.** Authentic FPR is `21.41%` even on predominantly-JPEG `CASIA2_Task3_test`, `38.80%` on `Columbia_cross`, `77.92%` on `CocoGlide_Task3_test`, and `84.00%` on `Coverage_cross`.
4. **Is localization reliable?**
   **No.** `CASIA2_Task3_test` achieves `macro_mask_f1 = 0.0608` (`IoU = 0.0412`, `43.09%` empty masks on manipulated images), `Coverage_cross` triggers false-positive masks on `83.00%` of authentic images (`6.87%` area vs `7.04%` manipulated), and `CocoGlide_Task3_test` triggers `71.43%` authentic false-mask rate. `Columbia` cached masks are non-binary edge maps unsuitable for pixel-IoU evaluation.
5. **Does the model rely on dataset-specific characteristics?**
   **Yes (measured).** Compression/container characteristics strongly shift predicted probabilities (especially on lossless `.png`/`.tif` benchmarks), copy-move manipulations matching host compression go undetected (`Coverage AUC = 0.5041`), and legacy CASIA2 training leakage inflates apparent CASIA2 accuracy (`+5.94 pp bal_acc` on previously seen vs unseen samples).
6. **Is the current CNN suitable as a supporting signal in CropVerify?**
   **Only strictly as a low-weight, non-decisive supporting indicator paired with human officer review and primary physical evidence (GPS boundary verification, NDVI/satellite time series, SHA-256/pHash duplicates, and EXIF metadata).** Because authentic FPR exceeds `21–84%` across public benchmarks and **zero real smartphone agricultural crop claim benchmarks exist**, the CNN must **never** independently flag, reject, or accuse a farmer or insurance claim of fraud.
7. **Key limitations to disclose during the project viva:**
   - Not trained, calibrated (`T=1.3`), or evaluated on labeled real-world agricultural crop damage photos.
   - `51.2%` of Task 3 CASIA2 test (`473/923`) and `52.6%` of Task 3 CocoGlide test (`81/154`) were present in the legacy `train_x.dat` memmap that trained the frozen checkpoint.
   - `Downloads/IMD2020.zip` lies outside the sandbox, precluding clean-split re-evaluation of raw IMD2020 here (`forensic_cnn_meta.json` already recorded weak `IMD2020_test bal_acc = 0.5483`, `AUC = 0.6028`, `spec = 0.2903`).
   - `Columbia-*.tar` ground-truth masks are non-binary grayscale edge maps rather than clean binary forgery masks.
   - Copy-move manipulations (`Coverage AUC = 0.5041`) and lossless/high-quality JPEG domain shifts cause high authentic false positives.
8. **Should we proceed to an isolated candidate-training experiment?**
   **Yes.** Next logical phase (strictly isolated outside production until proven superior) should train a candidate model on **Task 3 leakage-free source-grouped splits + Task 4 `Strategy C` uniform multi-quality JPEG standardization + `Approach B` pre-extraction augmentation**, evaluated against a clean `unseen` holdout and compared rigorously against this frozen baseline before considering any model replacement.

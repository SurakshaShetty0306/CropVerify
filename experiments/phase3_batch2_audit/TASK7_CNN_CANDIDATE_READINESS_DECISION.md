# CropVerify Phase 3 — Task 7: CNN Candidate Readiness and Experiment Decision

*Prepared strictly inside `experiments/phase3_batch2_audit/`. No candidate training was started and production weights (`core/models/forensic_cnn.pt`) remain untouched.*

---

## 1. Formal Decision: **ADDITIONAL DATA REQUIRED** *(Postpone Immediate Training Run Until Prerequisite Benchmark & Clean Data Inputs Are Staged)*

### Why a Candidate Training Run Is **NOT** Justified Immediately Today (Before Data Readiness)
While a future isolated candidate experiment IS scientifically warranted to fix the verified flaws of `forensic_cnn.pt`, launching a training run right now with only currently mounted workspace caches would fail critical validity gates:

1. **Zero Agricultural Benchmark Exists Locally (Task 6):** We cannot validate whether any retrained candidate improves false-positive rate on genuine crop field photographs or detects crop manipulations without staging at least a **Tier 1 Authentic Agricultural Benchmark** (`Paddy Doctor` + `GWHD 2021`, `CC BY 4.0`) and **Tier 2 Controlled Agricultural Manipulation Set** first. Training without agricultural evaluation would repeat the blind domain gap of the original model.
2. **Raw `IMD2020.zip` Archive Sits Outside Sandbox:** In [Task 3](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/imd2020_cached_integrity_report.json) and [Task 4](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/cnn_format_bias_v2/FORMAT_BIAS_REPORT.md), `Downloads/IMD2020.zip` was unreachable inside the sandbox. Only legacy pre-extracted uint8 `memmap` caches (`1,714 train / 359 val / 351 test`) are available locally, and those cached arrays have **already frozen** the inconsistent `25%` JPEG / `Q90` ELA extraction and `rgb224` post-cache setup. To train with consistent **Strategy C multi-quality JPEG standardization + Approach B pre-extraction augmentation**, we must either:
   - Stage `IMD2020.zip` into the workspace/data directory with hash-grouped splits (Task 3 noticed `567` perceptual merges repairing IMD2020 cache overlaps), **OR**
   - Explicitly exclude IMD2020 memmaps and use raw tar sources (`CASIA2.0` + `CocoGlide`) supplemented by controlled agricultural manipulation pairs.
3. **Task 3 Split Imbalance Side-Effect Must Be Addressed in Sampling:** In [casia2_split_manifest.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/casia2_split_manifest.json), pinning oversized connected component `rec:5882` (`2,125` records) exclusively to `train` makes `CASIA2_Task3_train` `56.89%` manipulated while `CASIA2_Task3_val` (`34.24%`) and `CASIA2_Task3_test` (`33.69%`) are heavily authentic-skewed. Training without explicit class/format-balanced sampling and validation threshold calibration on Task 3 val risks miscalibration.
4. **Input Resolution & Copy-Move Limitations (`Task 5`):** Existing `ForensicUNetResNet18` downsamples entire images to `224×224` (`112×112` mask), where small CASIA2 edits (`<0.5%` area in `299/3072` images) nearly vanish (`CASIA2_Task3_test` mask F1 = `0.0608`, `43.09%` empty masks) and copy-move pairs match background compression (`Coverage AUC = 0.5041`, `84.00%` authentic FPR). Retraining the exact same pipeline without addressing format uniformity, pre-extraction augmentation, and scale/loss weighting would only partially mitigate errors.

---

## 2. Assessment of the 7 Proposed Candidate Improvements

| # | Proposed Improvement | Scientific Justification from Tasks 1–6 | Verdict for Candidate Plan |
| :--- | :--- | :--- | :--- |
| **1** | **Source-grouped train/val/test splits** | Task 3 proved legacy CASIA2 had donor/Union-Find giant components & 23 raw SHA overlaps; Task 5 proved `51.2%` of Task 3 CASIA2 test & `52.6%` of CocoGlide test were exposed in legacy `train_x.dat`, inflating recall by `+9.87 pp` (`0.7163` vs `0.6176`). | **MANDATORY** (Use verified `casia2_split_manifest.json`, `cocoglide_split_manifest.json`, and perceptual+site grouped agricultural/IMD2020 splits). |
| **2** | **Multi-quality JPEG standardization (`Q75, Q82, Q95`, excluding `Q90`)** | Task 4 proved `.tif`/`.png` container skew (`Phi = 0.55–0.82` in CASIA2) causes causal authentic FPR jumps (`CocoGlide 77.9% → 42.9%` at `Q75`). Crucially, Task 4 also proved `Q90` standardization collides with `ela_quality=90`, collapsing `ela_l_mean` by ~80–90%! | **MANDATORY** (Standardize BOTH classes equally across `{75, 82, 95}`, explicitly avoiding `90` and avoiding `<65` over-compression). |
| **3** | **Consistent preprocessing of all 6 channels** | Task 4 verified static `train_advanced_forensics` vs `cnn_detector.compute_rgb_ela_array` matches to `0.0` max abs diff (`train_inference_parity.csv`). Divergence occurred only from `augment=True`. | **MANDATORY** (Use one shared helper for training tensor extraction and inference, never skipping normalization parity checks). |
| **4** | **RGB augmentation BEFORE SRM & ELA extraction (`Approach B`)** | Task 4 proved post-cache brightness/contrast jitter (`0.90–1.10`, `-10..+10`) causes `0.235` normalized `ELA` channel error and `0.0551` score drift on a single image because `SRM`/`ELA` still reflect pre-jitter pixels. | **MANDATORY** (Apply brightness/contrast/JPEG-tier transforms FIRST to RGB, then compute `SRM3`, `SRM5`, `ELA_L`; keep post-extraction ops purely geometric flips/rotations or pre-render 3 consistent epoch variants). |
| **5** | **Resolution & localization improvements** | `224×224` (`112×112` mask) gave `CASIA2_Task3_test` mask F1 = `0.0608` (`43.09%` empty masks) and `Coverage` authentic false-mask trigger = `83.00%`. Also `Columbia` tar masks are non-binary edge maps (`excluded = 180`). | **RECOMMENDED WITH CONSTRAINTS** (Evaluate higher input resolution such as `320×320` or `384×384` if CPU budget permits, exclude non-binary Columbia masks from mask-loss/IoU, add stronger authentic-mask zero penalty + focal/Dice balance; verify CPU inference latency stays `< 1.0s/photo`). |
| **6** | **Authentic agricultural FPR evaluation** | Frozen model shows `21.4%–84.0%` authentic FPR across public sets and zero agricultural validation. | **MANDATORY GATE** (Assemble CC-BY-4.0 `Paddy Doctor` + `GWHD 2021` authentic field sets across Q75/Q82/Q95 tiers before accepting any candidate). |
| **7** | **Validation-only calibration & threshold selection** | Frozen `forensic_cnn_meta.json` applied `T = 1.3` and `threshold = 0.50`, resulting in `ECE = 0.081–0.127` on test/cross and high authentic FPR. | **MANDATORY** (Fit temperature `T` & sweep decision threshold strictly on Task 3 `val` / balanced validation subset; report both `@0.50` fixed and val-calibrated metrics on `test` — **never** fit on test labels). |

---

## 3. Pre-Conditioned Isolated Experiment Plan (Ready Once Prerequisite Data Is Approved)

If the user approves **Batch 3A (Data Staging)** followed by **Batch 3B (Isolated Candidate Training)**, execute strictly under these boundaries:

- **Workspace Isolation:** All code, configs, checkpoints, and outputs live ONLY inside `experiments/cnn_candidate_v2/`. Production `core/models/forensic_cnn.pt`, `core/models/forensic_cnn_meta.json`, `core/cnn_detector.py`, `app.py`, and `data/*.json` are **never touched** during training or evaluation.
- **Exact Data & Split Manifests:**
  - `CASIA2.0`: [casia2_split_manifest.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/casia2_split_manifest.json) (`4,298` train / `923` val / `923` test; zero cross-split leak).
  - `CocoGlide`: [cocoglide_split_manifest.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/cocoglide_split_manifest.json) (`716` train / `154` val / `154` test).
  - `IMD2020` (ONLY if `IMD2020.zip` is explicitly staged into workspace and grouped with perceptual + scene integrity per [imd2020_cached_integrity_report.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/dataset_integrity_v2/output/imd2020_cached_integrity_report.json); otherwise exclude legacy memmap caches).
  - **Agricultural Tier 1 Authentic Holdout:** `Paddy Doctor` (`CC BY 4.0`, `n >= 500` site/variety grouped) + `GWHD 2021` (`CC BY 4.0`, `n >= 500` domain-grouped) across `{Q75, Q82, Q95}`.
  - **Agricultural Tier 2 Controlled Manipulation Holdout:** Paired crop copy-move / splice / retouching (`n >= 300`, exact pixel masks, same JPEG tiers, zero overlap with Tier 1 scenes).
  - **Unseen Cross-Datasets:** `Columbia_cross` (`363`, classification only — masks excluded per non-binary audit) + `Coverage_cross` (`200`, classification + copy-move masks).
- **Candidate Training Configuration:**
  - Model: `ForensicUNetResNet18` (preserving existing 6-ch architecture family unless resolution/capacity ablation specifies `320×320`, checked for `<1s` CPU inference).
  - Preprocessing: Uniform label-blind multi-quality JPEG standardization (`{75, 82, 95}`, NO `Q90`), brightness/contrast jitter (`gain 0.90–1.10`, `bias -10..+10`) applied **BEFORE** `extract_forensic_channels_u8(..., ela_quality=90)`, horizontal/vertical flips + 90° rotations.
  - Loss & Sampling: Class-balanced mini-batches (`WeightedRandomSampler`), BCE/focal classification loss + weighted mask BCE+Dice (including explicit low-false-area penalty on authentic images).
  - Calibration & Threshold: Fit temperature `T` minimizing validation NLL and select operating threshold maximizing validation Youden/balanced-F1 with authentic-FPR cap strictly on `val` split.
- **Required Evaluation Metrics & Promotion / Rollback Boundaries:**
  - Report ALL metrics both under original formats AND `{Q75, Q82, Q95}` standardized test sets: Accuracy, Balanced Accuracy, ROC-AUC, Specificity, Authentic FPR, Manipulated Recall, Mask F1/IoU (excluding Columbia masks), Authentic False-Mask Area %, ECE, Brier.
  - Compare candidate side-by-side against **Task 5 Frozen Baseline (`forensic_cnn.pt`)** on **strictly unseen samples**.
  - **Strict Promotion Gate (otherwise discard candidate, zero rollback impact because production was never touched):** Candidate may only be proposed for future integration if it improves **BOTH**: (a) `CASIA2/CocoGlide/Coverage` balanced accuracy and authentic specificity across standardized JPEG qualities, **AND** (b) authentic FPR on `Paddy Doctor` + `GWHD 2021` drops to an acceptable screening level without losing agricultural Tier 2 manipulation recall.
  - **Rollback Boundary:** Because candidate weights stay exclusively in `experiments/cnn_candidate_v2/candidate_cnn.pt`, rollback is trivial/zero-risk (production `forensic_cnn.pt` remains unchanged until a separate approved integration phase).

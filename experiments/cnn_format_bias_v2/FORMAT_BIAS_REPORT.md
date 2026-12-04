# CropVerify Phase 3 — Task 4: CNN Format Bias & Preprocessing Consistency Report

*Generated strictly from read-only dataset inspection and isolated in-memory experiments in `experiments/cnn_format_bias_v2/`. No existing weights, training scripts, datasets, manifests, or production application files were modified.*

---

## 1. Existing Problem Summary

Two structural vulnerabilities were audited against verified data from Task 2 and Task 3:
1. **Severe Format-Label Skew Across Training & Split Benchmarks:** Non-JPEG lossless containers (`.tif`, `.png`) are overwhelmingly concentrated in the `manipulated` class across `CASIA2.0` (`1,777` `.tif` manipulated vs `0` `.tif` authentic; `phi = 0.5470` in Task 3 `train` and **`0.8041–0.8233`** in Task 3 `val`/`test`) and `IMD2020` (`197` `.png` manipulated vs `0` `.png` authentic). In legacy `train_advanced_forensics.py`, only `25%` of extracted training images received JPEG recompression (`Q75–96`), leaving `75%` exposed to container-noise shortcuts.
2. **Post-Cache Photometric Augmentation Mismatch:** During legacy memmap training (`MemmapForensicDataset`), random RGB brightness/contrast jitter (`gain 0.90–1.10`, `bias -10..+10`) is applied **after** `SRM3`, `SRM5`, and `ELA_L` channels have already been extracted and frozen in uint8 memmaps.

---

## 2. Format & Dimension Distribution Tables

*(Full CSVs: [format_distribution_by_split.csv](output/format_distribution_by_split.csv) and [dimensions_by_dataset_label.csv](output/dimensions_by_dataset_label.csv))*

### A. Format Distribution & Binary Correlation (`Phi`) by Dataset / Split

| Dataset & Split | Auth `.jpg` | Auth `.bmp` | Auth `.tif` | Auth `.png` | Manip `.jpg` | Manip `.tif` | Manip `.png` | `Phi` (Non-JPG vs Manip) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **CASIA2 (Task 3 `train`, n=4298)** | 1,814 | 39 | **0** | 0 | 1,142 | **1,303** | 0 | **0.5470** |
| **CASIA2 (Task 3 `val`, n=923)** | 606 | 1 | **0** | 0 | 74 | **242** | 0 | **0.8233** |
| **CASIA2 (Task 3 `test`, n=923)** | 609 | 3 | **0** | 0 | 79 | **232** | 0 | **0.8041** |
| **CocoGlide (`train / val / test`, n=1024)** | 0 | 0 | 0 | 512 | 0 | 0 | 512 | **0.0000** (100% PNG) |
| **IMD2020 Cached (`train / val / test`, n=2424)** | 414 | 0 | 0 | **0** | 1,813 | 0 | **197** | `0.1298–0.1566` (PNG=100% manip) |
| **Legacy Combined Train (`n=5554`)** | 2,411 | 29 | **0** | 358 | 1,547 | **720** | 489 | **0.3319** |
| **Columbia Cross (`n=363`)** | 0 | 0 | 183 | 0 | 0 | 180 | 0 | `0.0000` (100% TIF) |
| **Coverage Cross (`n=200`)** | 0 | 0 | 100 | 0 | 0 | 100 | 0 | `0.0000` (100% TIF) |

### B. Dimensions & Lossless Bit-Density Summary
- **CASIA2.0:** Authentic & manipulated share median `384×256` (`min 160×160`, `max 900×901`; `.bmp` authentic median `640×480`). Median cached tar PNG density `13.1–13.7 bpp`.
- **CocoGlide:** Strictly uniform `256×256` `.png` (`14.2–14.9 bpp`).
- **Columbia:** Authentic median `1002×768` (`8.51 bpp`) vs Manipulated median `768×666` (`9.69 bpp`).
- **Coverage:** Paired `median 472×388` (`12.0–12.2 bpp`).

*Key Scientific Distinction:* Format-label correlation (`Phi = 0.547–0.823` in CASIA2) is a **confirmed dataset fact**; whether the frozen CNN causally relies on format/compression signals is tested directly in Section 3.

---

## 3. JPEG Compression Analysis & Frozen-CNN Sensitivity (Strategies A–D)

*(Full CSVs: [jpeg_compression_channel_stats.csv](output/jpeg_compression_channel_stats.csv) and [frozen_cnn_format_sensitivity.csv](output/frozen_cnn_format_sensitivity.csv))*

Evaluated in-memory across Task 3 CASIA2 `train` subsets (`n=100` each: `.jpg auth`, `.jpg manip`, `.tif manip`), `Coverage_cross_tif` (`n=200`), and `CocoGlide_test_png` (`n=154`) under:
- **A (`A_original`):** Unmodified stored image → 6-ch extraction (`Q90` ELA).
- **B (`B_uniform_Q85`):** Identical single JPEG `Q85` recompression applied to **both classes** prior to 6-ch extraction.
- **C (`C_multi_Q75` / `C_multi_Q92`):** Controlled quality levels `Q75` and `Q92` applied uniformly to **both classes**.
- **D (`D_label_blind_format_norm`):** Container-only rule (never reading class labels) — recompress non-`.jpg` containers once at `Q90` while leaving `.jpg` untouched.

### Summary of Measured Feature & Frozen-CNN Shifts

| Cohort | Metric | `A_original` | `B_uniform_Q85` | `C_multi_Q75` | `C_multi_Q92` | `D_format_norm (Q90)` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **CASIA2 `train` Auth `.jpg`** (`n=100`) | `ela_l_mean` / Spec (`@0.5`) | `8.25` / `0.71` | `13.81` / `0.79` | `9.63` / `0.82` | `10.23` / `0.80` | `8.25` / `0.71` |
| **CASIA2 `train` Manip `.jpg`** (`n=100`) | `ela_l_mean` / Recall | `12.43` / `0.59` | `12.11` / `0.47` | `10.22` / `0.42` | `10.30` / `0.46` | `12.43` / `0.59` |
| **CASIA2 `train` Manip `.tif`** (`n=100`) | `ela_l_mean` / Recall | `12.70` / `0.58` | `14.96` / `0.42` | `11.25` / `0.32` | `11.58` / `0.38` | **`2.23` / `0.27`** *(ELA collapse!)* |
| **Coverage `cross` `.tif`** (`n=200`) | `ela_l_mean` / Spec / Rec | `21.11` / `0.16` / `0.83` | `10.43` / `0.25` / `0.77` | `7.73` / `0.27` / `0.77` | `10.40` / `0.22` / `0.78` | **`2.72` / `0.27` / `0.77`** |
| **CocoGlide `test` `.png`** (`n=154`) | `ela_l_mean` / Spec / Rec | `29.95` / **`0.2208`** / `0.9091` | `14.86` / **`0.5065`** / `0.5584` | `10.79` / **`0.5714`** / `0.5325` | `14.56` / `0.4675` / `0.6234` | **`3.27`** / `0.5584` / `0.5325` |

### Critical Findings
1. **Causal Compression-Sensitivity Confirmed:** Recompressing identical held-out `.png` (`CocoGlide`) and `.tif` (`Coverage`) images with standard JPEG **immediately cuts false positives on authentic images** (`CocoGlide` specificity rises `+28.6 pp` under `Q85` and `+35.1 pp` under `Q75`; `Coverage` specificity rises `+9–11 pp`) while reducing recall on manipulated `.png`/`.tif` — **proving** the frozen checkpoint partially uses compression/ELA magnitude as a manipulation indicator rather than invariant splice boundaries alone. *(Note: Coverage AUC remains ~0.50 regardless of JPEG quality because copy-move patches match background compression.)*
2. **Danger Discovered in Strategy D (`Q90`) vs `Q90` ELA:** When `D` standardizes `.tif`/`.png` at `Q90` and `extract_forensic_channels_u8()` immediately computes `ELA` by resaving at **`ela_quality=90`**, the two identical `Q90` passes cancel each other out, collapsing `ela_l_mean` by ~80–90% (`12.7 → 2.23`, `21.1 → 2.72`, `29.95 → 3.27`)! Never set standardization quality equal to `ela_quality`.
3. **Uniform `B` (`Q85`) and `C` (`Q75–Q92` excluding `Q90`)** successfully align `ela_l_mean` across authentic `.jpg` (`9.6–13.8`), `.tif` (`10.4–15.0`), and `.png` (`10.8–14.9`) into one overlapping range without colliding with `Q90` ELA.

---

## 4. SRM and ELA Channel Consistency Findings

*(Full CSV: [srm_ela_channel_consistency.csv](output/srm_ela_channel_consistency.csv))*

Tested on a `1280×960` Q92 smartphone-like crop-textured image comparing **Approach A** (legacy cached memmap + post-hoc RGB jitter `gain=1.10/+10` & flip, or `gain=0.90/-10`) vs. **Approach B** (photometric + spatial transform applied **before** computing all 6 channels) vs. **Approach D** (unaugmented baseline `P = 0.8218`):

| Case | `rgb_max_abs_diff` | `srm3_max_abs` (`MAE`) | `srm5_max_abs` (`MAE`) | `ela_max_abs` (`MAE`) | `P(A_cached)` vs `P(B_recomp)` | Gap |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`bright_plus_flip`** | `0.03501` | `0.09412` (`0.0339`) | `0.10196` (`0.0541`) | **`0.23529`** (`0.0344`) | `0.7587` vs `0.8138` | **`0.0551`** |
| **`dark_minus`** | `0.01751` | `0.10980` (`0.0401`) | `0.11765` (`0.0618`) | **`0.15686`** (`0.0256`) | `0.8311` vs `0.8332` | `0.0021` |

- **Confirmed:** Applying brightness/contrast jitter after caching creates physically inconsistent tensors (`up to 0.235` divergence in normalized `[-1, 1]` ELA space and `0.0551` prediction drift) because `SRM` and `ELA` reflect the *old* dynamic range while `RGB` reflects the *new* brightness/clipping.

---

## 5. Training vs. Inference Parity Results

*(Full CSV: [train_inference_parity.csv](output/train_inference_parity.csv))*

Verified across `224×224 PNG`, `640×480 JPEG`, `1600×1200 JPEG` (`>1280` cap path), and `2500×1407 PNG` (non-multiple-of-8 `1280` scale path) comparing `train_advanced_forensics._normalize_6ch(extract_forensic_channels_u8)` against `cnn_detector.compute_rgb_ela_array(..., arch="unet_resnet18_6ch")`:
- **Shape & Dtype:** Identical `float32`, `(6, 224, 224)` in all cases.
- **Value Ranges:** RGB ImageNet-normalized `[-1.775, 2.013]`, forensic channels `[-1.0, 1.0]`.
- **Numerical Error:** **`overall_max_abs_diff = 0.0`**, **`overall_mean_abs_diff = 0.0`**, `[0.0, 0.0, 0.0, 0.0, 0.0, 0.0]` per channel across all 4 geometries.
- **Confirmed Nuance:** Exact parity holds for **static unaugmented images**. Only training-time `augment=True` (25% pre-cache JPEG aug + post-cache RGB jitter) deviates from inference conditions.

---

## 6. Pros, Cons & Risks of Preprocessing Strategies

| Strategy | Advantages | Disadvantages / Risks |
| :--- | :--- | :--- |
| **A: Original Cached (`25%` JPEG train)** | Preserves pristine uncompressed traces when present | Leaves massive `.tif`/`.png` vs `.jpg` shortcut; `Phi = 0.80–0.82` in Task 3 val/test |
| **B: Uniform Fixed JPEG (e.g. `Q85`) on Both Classes** | Forces 100% container consistency across authentic & manipulated | Overfits if trained/tested on only one fixed quality (`Q85`); smartphone claims arrive at `Q60–Q98` |
| **C: Multi-Quality JPEG (`Q75, Q85, Q95` avoiding `Q90` collision)** | Eliminates lossless-vs-JPEG shortcut *and* teaches robustness to WhatsApp (`~Q75`), standard (`Q85`), and high-res (`Q95`) smartphone saves | **Over-compression risk:** Pushing `< Q65` erases subtle splicing/noise residuals and increases false negatives (`CocoGlide` recall fell from `0.91` to `0.53` when frozen model tested without retraining at `Q75`) |
| **D: Format-Aware (`Q90` on non-JPEG only)** | Zero extra loss on existing `.jpg` photos | At `Q90`, collides with `ela_quality=90` (`ela_l_mean` drops ~85%); even at `Q85/Q95`, single-compressed non-JPEG vs double-compressed `.jpg` still creates asymmetric step counts unless `.jpg` also undergoes matching augmentation |

---

## 7. Recommended Preprocessing Pipeline for Future Candidate Training (Not Yet Implemented)

1. **Apply Uniform Label-Blind JPEG Standardization + Paired Multi-Quality Range (`Strategy C`):**
   - For any future candidate training set, convert uncompressed/lossless inputs AND existing JPEGs through controlled JPEG quality tiers (`{75, 82, 95}`, explicitly avoiding `90` when `ela_quality=90` and avoiding `<70` except in small robustness fractions) **equally across authentic and manipulated samples**, preserving Task 3 source-grouped splits.
   - *Equally evaluate validation/test under BOTH original format and standardized JPEG quality (`Q82`/`Q85`) to measure true format-invariant generalization rather than tuning thresholds on test metrics.*
2. **Apply Photometric & Spatial Augmentation BEFORE Computing All 6 Channels (Approach B/C):**
   - Never apply brightness/contrast jitter after caching `SRM`/`ELA`. Either extract all 6 channels on the fly after RGB augmentation (~`15–25 ms`/image, fast enough with `DataLoader num_workers` or pre-extracted 3–4 fixed photometric/quality variants per training epoch!) or restrict post-cache memmap augmentation purely to geometric flips/90° rotations.
3. **Retain Exact Parity & Baseline Checkpoint:**
   - Keep `core/models/forensic_cnn.pt` (`b696558...`) and `core/cnn_detector.py` unchanged until a future candidate trained on Task 3 clean splits + consistent preprocessing demonstrably outperforms the baseline on CASIA2, CocoGlide, Columbia, Coverage, and an agricultural benchmark.

---

## 8. Remaining Limitations & Uncertainties

- **No New Retraining Was Performed:** Because Task 4 rules forbid training a new model, we proved frozen-model causal sensitivity (`+28.6–35.1 pp` specificity jump on CocoGlide `.png` and `+9–11 pp` on Coverage `.tif`) rather than post-retraining accuracy gains. Format-bias elimination can only be verified *after* an approved isolated candidate training run.
- **`IMD2020.zip` Archive Outside Sandbox:** Direct `IMD2020` original resolution/compression tables remain unmeasured because `Downloads/IMD2020.zip` sits outside the workspace sandbox; `IMD2020` split counts came from cached `memmap` metadata.
- **No Real Smartphone Agricultural Crop Photos Evaluated Here:** Compression behavior on genuine Android/WhatsApp crop photos remains to be benchmarked in a dedicated agricultural dataset task.

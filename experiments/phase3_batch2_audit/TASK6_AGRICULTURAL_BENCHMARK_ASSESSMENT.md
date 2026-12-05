# CropVerify Phase 3 — Task 6: Agricultural Benchmark Assessment

*Prepared strictly inside `experiments/phase3_batch2_audit/`. No datasets were downloaded and no existing application files, models, or training records were modified.*

---

## 1. Executive Summary

- **Key Finding:** **Zero public benchmark datasets currently exist specifically for agricultural crop-insurance image manipulation detection or pixel-level crop tampering localization.**
- Existing public agricultural vision datasets (**Paddy Doctor**, **PlantDoc**, **Global Wheat Head Detection 2021**, **Cassava Leaf Disease**, **DeepWeeds**, **PlantVillage**) contain **only authentic photographs** annotated for plant disease, weed, or organ classification/detection — **zero tampered images and zero forgery masks**.
- Existing forensic CNN weights ([forensic_cnn.pt](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/models/forensic_cnn.pt)) were trained solely on general web/digital forgery benchmarks (`IMD2020`, `CASIA2.0`, `CocoGlide`) and already exhibit **21.4%–84.0% authentic false-positive rates** ([Task 5 Evaluation](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/experiments/cnn_frozen_evaluation_v2/FROZEN_CNN_EVALUATION_REPORT.md)). Deploying any tampering CNN on dense crop foliage (high natural repetition, variable natural lighting, outdoor shadows, WhatsApp/mobile JPEG recompression) without an agricultural benchmark risks flagging genuine farmer claims at unacceptable rates.

---

## 2. Dataset Comparison & Licensing Audit

| Dataset | Scale & Resolution | Format & Capture Conditions | Existing Labels / Annotations | Source Grouping Capability | License & Project Suitability | Manipulation / Mask Support | Suitability Rating for CropVerify |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Paddy Doctor** *(IEEE DataPort DOI `10.21227/hz4v-af08` / Kaggle subset)* | **16,225** images (Kaggle subset ~10,407); raw CAT S62 Pro phone **`1080×1440`**, distributed **`480×640`** | `.jpg`/`.png`; real outdoor paddy fields in Tamil Nadu, India | 13 classes (12 paddy disease/pest + 1 normal/healthy); CSV metadata with **crop variety & age** | **Moderate** (metadata CSV tracks variety/age/field campaign context; no explicit plant-ID hash without perceptual grouping) | **CC BY 4.0** (attribution required; academic/project use **permitted**; full release requires IEEE DataPort login) | **None** (100% authentic crop photos; 0 manipulation labels/masks) | **HIGH** *(Best authentic Indian paddy smartphone reference)* |
| **Cassava Leaf Disease** *(Makerere AI Lab / NaCRRI, Kaggle & Dataverse)* | **21,367** labeled train/val images; typical **`600×800` RGB** | **JPEG**; mobile crowdsourced field surveys in Uganda | 5 classes (4 diseases + 1 healthy); no bounding boxes | **Low–Moderate** (no explicit farmer/plot ID; must apply Task 3 perceptual pHash/dHash grouping to split scenes) | **Kaggle Competition Rules** on Kaggle; **CC0** on standalone Makerere Dataverse releases | **None** (authentic field photos only; 0 tampering masks) | **HIGH (Dataverse CC0)** / **Restricted (Kaggle rules)** *(Large smartphone field authentic pool)* |
| **Global Wheat Head Detection (GWHD 2021)** *(Zenodo / consortium)* | **6,000+ RGB images** (**`1024×1024`**), 300,000+ wheat heads | High-res outdoor RGB; drones, vehicles, handheld/phone across **11 countries** | Bounding boxes for wheat heads across growth stages & lighting | **STRONG** (explicit **measurement domain / session / site / country** metadata enables zero-leak domain splitting) | **CC BY 4.0** (academic & commercial use **permitted** with attribution) | **None** (authentic field photos only; no tampering labels/masks) | **HIGH** *(Best multi-domain, high-res outdoor field crop benchmark)* |
| **DeepWeeds** *(Australian rangelands / James Cook Univ.)* | **17,509** field images; captured at `~4 px/mm` (`256×256` standard crop) | In-situ outdoor WeedLogger RGB across **8 Queensland rangeland sites** | 8 weed species + 1 heterogeneous negative background class | **Strong** (**8 explicit rangeland sites** allow site-grouped holdouts) | **CC BY 4.0** (data/annotations; Apache 2.0 code) | **None** (authentic rangeland/vegetation photos only) | **MEDIUM–HIGH** *(Good outdoor background/soil/foliage negative reference)* |
| **PlantDoc** *(IIT Gandhinagar, `arXiv:1911.08071`)* | **~2,598** images; **heterogeneous sizes** (thumbnails to `3000+ px`) | Web-scraped (Google/Ecosia) outdoor/mixed conditions | 13 plant species, 27 classes + bounding boxes | **Weak** (internet-scraped; high risk of re-encoded web thumbnails, watermarks, or near-duplicates) | **CC BY 4.0** | **None** (authentic/web disease images only) | **LOW–MEDIUM** *(Web-scraped compression history confounds forensic ELA/SRM baselines)* |
| **PlantVillage** *(Penn State / EPFL, Mendeley / TFDS)* | **54,303–54,306** images (`256×256` common release) | **Controlled lab** (detached leaves on plain gray/black background, uniform lighting) | 38 species-disease classes | Weak (adjacent frames of same detached leaf common) | **CC0 1.0** (Public Domain) | **None** (authentic lab leaves only) | **LOW (Not suitable for field FPR)** *(Unnatural plain lab backgrounds create severe domain shift)* |
| **General Forensics (`CASIA2`, `CocoGlide`, `IMD2020`, `Columbia`, `Coverage`)** | Existing workspace archives (`7,731+` evaluated) | `.jpg`, `.tif`, `.png`; generic scenes (rarely crops) | Authentic vs manipulated + pixel masks (except Columbia non-binary edge maps) | Repaired for CASIA2 & CocoGlide in Task 3; Columbia/Coverage fixed held-out | Academic research use (mixed public benchmark terms) | **Yes** (Splicing, copy-move, diffusion inpainting + pixel masks) | **GENERIC BASELINE ONLY** *(Non-agricultural domain; format bias documented in Task 4)* |

---

## 3. Core Scientific Gaps Preventing an Immediate Reliable Agricultural Manipulation Benchmark

1. **Zero Authentic Agricultural Reference Currently Present in Training/Validation:** The existing model (`forensic_cnn.pt`) has never seen real outdoor paddy/field textures during training or temperature calibration (`T = 1.3`).
2. **Repetitive Natural Foliage Confuses Copy-Move & Residual Detectors:** Outdoor paddy leaves, wheat canopies, and soil clods contain high-frequency repetitive textures that mimic copy-move or local high-pass noise (`SRM3`/`SRM5`), amplifying authentic false positives — consistent with `Coverage` copy-move AUC `0.5041` (`84.00%` authentic FPR) observed in Task 5.
3. **Zero Ground-Truth Agricultural Forgery Masks:** No public agricultural dataset labels insurance-relevant manipulations:
   - *Copy-move:* Duplicating healthy/diseased foliage patches or flood water to conceal healthy crop or exaggerate damage area.
   - *Splicing:* Pasting diseased leaves, hail damage, pests, or dry patches from external web photos onto a farmer's field photo.
   - *Inpainting / generative retouching:* Erasing standing crop or inserting synthetic damage with mobile editors or diffusion inpainting.
4. **Smartphone & Messaging-App Compression Shift:** Real claims arrive from mid-range phones (`Q85–Q96`) or WhatsApp-recompressed transfers (`~Q70–Q80`, downscaled `<=1600 px`). Benchmarks built from uncompressed `.tif`/`.png` sources (`Columbia`, `Coverage`, `CocoGlide`) or mixed web scrapes (`PlantDoc`) misrepresent real CropVerify upload characteristics.
5. **Dual-Label Absence (`Authentic Smartphone Camera` vs `Manipulated + Pixel Mask`):** Evaluating authentic FPR alone requires authentic camera field photos, while evaluating detection recall and pixel IoU requires realistically forged counterparts derived from the *same* field domains (preventing dataset/camera fingerprint leakage between authentic and manipulated classes!).

---

## 4. Recommended Agricultural Benchmark Strategy (Batch 3 Prerequisite)

Do **not** use `PlantVillage` (lab backgrounds) or raw `PlantDoc` (web-scrape compression artifacts) as primary forensic truth. Instead, build a **two-tier isolated benchmark inside `experiments/agri_benchmark_v1/`**:

1. **Tier 1 — Authentic Agricultural Field False-Positive Benchmark (Minimum Risk, Open License):**
   - Assemble **clean authentic field subsets** from **Paddy Doctor** (`CC BY 4.0` — prioritizes Tamil Nadu / Indian paddy fields matching CropVerify's Udupi paddy target crop, including variety/age metadata + perceptual grouping) and **GWHD 2021** (`CC BY 4.0` — site/session-grouped multi-country crops) + **DeepWeeds** (`CC BY 4.0` — 8-site vegetation negatives).
   - Apply **Task 4 Strategy C** realistic mobile compression tiers (`original`, `Q95`, `Q82`, `Q75`) uniformly so authentic FPR is measured across real camera vs WhatsApp-like qualities without lossless container bias.
   - **Usage:** Directly answers *"How often does the CNN falsely flag genuine farmer crop photographs?"* without requiring fake claims in production.
2. **Tier 2 — Controlled Agricultural Manipulation & Localization Benchmark (Explicitly Labeled Synthetic/Semi-Synthetic Eval):**
   - From **non-overlapping held-out source sites/groups** of `Paddy Doctor` / `GWHD 2021` (e.g., reserving specific field sites/campaigns strictly for Tier 2), programmatically + manually generate paired manipulations with **exact 1:1 binary pixel ground-truth masks**:
     - **Agri Copy-Move:** Realistic Poisson-blended/feathered patch cloning (diseased-to-healthy or soil-over-crop).
     - **Agri Splicing:** Cross-image lesion/damage or flood-patch insertion with color/scale matching.
     - **Agri Inpainting / Retouching:** Brush/diffusion-style object/canopy erasure.
   - Save BOTH authentic and manipulated outputs through the **identical JPEG encoding pipeline (`Q75`, `Q82`, `Q95`)** so class labels never correlate with file extension (`.png`/`.tif` vs `.jpg`), avoiding CASIA2/IMD2020 format shortcuts.
   - **Integrity Rules:** Strictly label Tier 2 results as **"Controlled Agricultural Manipulation Benchmark"** (never disguised as real insurance fraud claims) and enforce Task 3 perceptual (`dHash`/`pHash`) + site/source-group isolation so zero authentic scenes overlap between train and held-out agricultural tests.

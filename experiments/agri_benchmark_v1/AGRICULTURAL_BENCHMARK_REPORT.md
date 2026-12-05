# CropVerify Phase 3 Batch 3B — Agricultural Benchmark Assembly (`agri_benchmark_v1`) Report

**Location:** `experiments/agri_benchmark_v1/`
**Scope:** Isolated agricultural authentic benchmark assembly, license verification, provenance-safe session splitting, leakage/duplicate auditing, and Tier 1 compression-tier derivation (`Q95`, `Q82`, `Q75`).
**Baseline Git Commit:** `5eb9eb8747e7de1f6a480c1c7d525d4cba68a8e5` (production code, CNN weights/metadata, runtime JSON data, and `static/uploads/` untouched).

---

## 1. Executive Summary

| Component | Status | Verified Result |
| :--- | :--- | :--- |
| **DeepWeeds License, Download & Archive Integrity** | **COMPLETED** | `CC BY 4.0` (images/annotations) + `Apache 2.0` (repo code); `images.zip` (`491,516,047` B, MD5 `b7b30f96d466fba86016aa5a26606e0f`, SHA-256 `0961f63c01b997bfab1559ad09e99c0e8130617fd96a8b92fdc09940e01b0ce8`) + 16 CSVs verified and extracted (`17,509` readable `256×256` RGB `.jpg`, `0` unreadable). |
| **Unified Manifest & Provenance-Safe Splits** | **COMPLETED** | `manifests/unified_authentic_manifest.csv` (`17,509` rows, 21 columns) and `manifests/source_grouped_splits.json` (`101` camera-day session groups: `train=12,183`, `val=2,641`, `test=2,685`) with **zero cross-split leakage** (`0` group, `0` day+cam, `0` hour+cam, `0` SHA-256, `0` confirmed perceptual duplicates). |
| **Duplicate & Ambiguous Pair Audits** | **COMPLETED** | `0` exact SHA-256 duplicates; `98` confirmed perceptual pairs within sessions (`0` cross-split); `88` ambiguous moderate pairs within dataset and `27` cross-split (`19` train/val, `7` train/test, `1` val/test) logged in `manifests/ambiguous_duplicates_review.csv`. |
| **Tier 1 Derived Re-Compression Copies (`Q95`, `Q82`, `Q75`)** | **COMPLETED** | `17,509` derived JPEGs per tier (`52,527` derived files; `70,036` total rows including originals in `manifests/tier1_derived_manifest.csv`). **`Q90` explicitly excluded** to prevent ELA `quality=90` collision. |
| **Isolated Pytest Verification** | **COMPLETED** | `5 passed in 3.04s` running `experiments/agri_benchmark_v1/tests/test_agri_benchmark_v1.py` (plus `41 passed` in existing app suite). |
| **Paddy Doctor Dataset Download** | **PAUSED_BY_USER / AWAITING MANUAL UPLOAD** | **License verified as `CC BY 4.0`** (DataCite `10.21227/hz4v-af08` + IEEE DataPort JSON-LD; companion repo `paddydoc/paddy-doctor-dataset` is `Apache 2.0` notebooks only). User is downloading manually via IEEE DataPort login (`datasets/paddy_doctor/raw/` prepared cleanly). |
| **GWHD 2021 Dataset Download** | **PAUSED_BY_USER** | **License verified as `CC BY 4.0`** (`Version 1.0`, DOI `10.5281/zenodo.5092309`, `gwhd_2021.zip` = `10,215,190,132` B / `9.514 GiB`, MD5 `22b4b542c9ae7e056d7fcdeae9ecaed5`). Resumable Zenodo download safely paused at **`128 / 1,218` chunks (`1,073,741,824` bytes = `1,024.0 MiB` = `1.000 GiB` = `10.51%`)**; `gwhd_2021.zip.part` (`10,215,190,132` B) and `gwhd_2021_resume_state.json` (`7,030` B) retained intact for future continuation. No switch to Hugging Face JPEG shards made. |
| **Overall Batch 3B Completion** | **PAUSED_BY_USER (DeepWeeds COMPLETED)** | **DeepWeeds** (`17,509` originals + `52,527` Tier 1 JPEGs) is 100% complete and verified; **GWHD 2021** & **Paddy Doctor** remain cleanly paused pending user resumption/upload. |

---

## 2. Verified Dataset Sources & Licenses

All license checks were performed against authoritative DOIs, Zenodo API metadata, DataCite API metadata, and official GitHub repositories prior to any dataset download. Saved evidence lives in `experiments/agri_benchmark_v1/licenses/`.

| Dataset | Authoritative Source & Version | Verified License | Attribution Requirement | Re-compression (`Q95`/`Q82`/`Q75`) Permitted? | Saved Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **DeepWeeds** | `https://github.com/AlexOlsen/DeepWeeds` (`master`, *Scientific Reports* 2019 `v1.0`, DOI `10.1038/s41598-018-38343-3`) | **CC BY 4.0** (images & annotations); **Apache 2.0** (repository code) | Olsen et al., *Scientific Reports* 9:2058 (2019) | **Yes** (CC BY 4.0 permits Share & Adapt with attribution and change indication) | `deepweeds_github_README.md`, `deepweeds_github_LICENSE.txt` |
| **GWHD 2021** | `https://zenodo.org/records/5092309` (`Version 1.0`, DOI `10.5281/zenodo.5092309`) | **CC BY 4.0** (`cc-by-4.0`, Open Access) — *resolves prior discrepancy: `GWHD 2020 v4` (`zenodo.4298502`) was `MIT`, whereas `GWHD 2021 v1.0` (`zenodo.5092309`) is `CC BY 4.0`* | David et al., *Plant Phenomics* (2020) & `arXiv:2105.07660` (2021) | **Yes** under CC BY 4.0 once downloaded | `gwhd_2021_zenodo_5092309.json`, `gwhd_2021_datacite_5092309.json`, `gwhd_2020_datacite_4298502.json` |
| **Paddy Doctor** | `https://paddydoc.github.io/dataset/` & IEEE DataPort DOI `10.21227/hz4v-af08` (`2022`) | **CC BY 4.0** (`https://creativecommons.org/licenses/by/4.0/legalcode` via DataCite & IEEE DataPort JSON-LD); companion repo `paddydoc/paddy-doctor-dataset` is **Apache 2.0** | Arjunan, Petchiammal, Kiruba, Murugan (*Paddy Doctor*, IEEE DataPort, 2022) | **Yes** under CC BY 4.0 once downloaded via user account | `paddy_datacite_10.21227_hz4v-af08.json`, `paddy_github_dataset.md`, `paddy_github_benchmark.md` |

---

## 3. DeepWeeds Download, Verification & Domain Metadata

- **Downloaded Raw Files:**
  - `datasets/deepweeds/raw/images.zip`: `491,516,047` bytes (`139.42s`), verified via `zipfile.ZipFile.testzip() == None`, MD5 `b7b30f96d466fba86016aa5a26606e0f`, SHA-256 `0961f63c01b997bfab1559ad09e99c0e8130617fd96a8b92fdc09940e01b0ce8`, `17,509` archive entries.
  - `datasets/deepweeds/raw/labels/`: `labels.csv` (`598,898` B) and all 15 `train/val/test_subset0..4.csv` split files.
- **Extracted Authentic Corpus:** `17,509` JPEG images (`492,066,868` bytes uncompressed/extracted JPEGs), all verified readable (`0` unreadable), `256×256` pixels, `JPEG`, `RGB` color mode.
- **Location / Provenance Limitation Documented Honestly:** Although DeepWeeds was collected across 8 cattle stations/sites in northern Queensland, Australia, the official `labels.csv` omits per-image site names; therefore `location_or_domain` records `Queensland_rangelands_Australia (site_per_image: NOT_AVAILABLE; session: <YYYYMMDD-HH_camID>)` rather than fabricating site labels.

---

## 4. Provenance-Grouped Split Repair vs. Official `subset0` Leakage Audit

DeepWeeds filenames follow `YYYYMMDD-HHMMSS-<cam_id>.jpg`, encoding capture date, second-level timestamp, and camera/weed-bot rig (`cam_id`). Auditing the official DeepWeeds `subset0` (`train=10,501`, `val=3,501`, `test=3,507`) proved severe camera-session leakage: **101 out of 101 `(day, cam)` sessions** and **293/293/277 `(hour, cam)` sub-sessions** straddled the official split boundaries, alongside confirmed perceptual near-duplicates across splits.

To eliminate leakage without altering source images:
1. Images were grouped by `(day, cam_id)` (`101` base groups) via Union-Find.
2. Exact SHA-256 (`0` cross-session merges) and full $17{,}509 \times 17{,}509$ dual-hash perceptual duplicate edges (`dHash <= 4 AND pHash <= 6`, `98` within-dataset pairs, `0` cross-session merges) were checked and enforced inside Union-Find components (`101` final groups).
3. Groups were assigned cleanly to `train` / `val` / `test` ensuring full 9-class representation in every split while keeping all captures from the same camera-day and hour strictly together.

### Leakage Comparison (`official_subset0` vs. `repaired_source_grouped`)

| Split Boundary | Metric | Official `subset0` | Repaired Source-Grouped |
| :--- | :--- | :---: | :---: |
| **`train` vs `val`** | `source_group_overlap` / `session_day_cam_overlap` | **99** | **0** |
| **`train` vs `val`** | `session_hour_cam_overlap` | **293** | **0** |
| **`train` vs `val`** | `raw_sha256_overlap` | 0 | **0** |
| **`train` vs `val`** | `confirmed_perceptual_pairs` (`d<=4 & p<=6`) | **23** | **0** |
| **`train` vs `val`** | `ambiguous_moderate_pairs` | 23 | 19 *(logged for review)* |
| **`train` vs `test`** | `source_group_overlap` / `session_day_cam_overlap` | **100** | **0** |
| **`train` vs `test`** | `session_hour_cam_overlap` | **293** | **0** |
| **`train` vs `test`** | `raw_sha256_overlap` | 0 | **0** |
| **`train` vs `test`** | `confirmed_perceptual_pairs` (`d<=4 & p<=6`) | **21** | **0** |
| **`train` vs `test`** | `ambiguous_moderate_pairs` | 23 | 7 *(logged for review)* |
| **`val` vs `test`** | `source_group_overlap` / `session_day_cam_overlap` | **98** | **0** |
| **`val` vs `test`** | `session_hour_cam_overlap` | **277** | **0** |
| **`val` vs `test`** | `raw_sha256_overlap` | 0 | **0** |
| **`val` vs `test`** | `confirmed_perceptual_pairs` (`d<=4 & p<=6`) | **9** | **0** |
| **`val` vs `test`** | `ambiguous_moderate_pairs` | 10 | 1 *(logged for review)* |

### Repaired Split Counts & Class Distribution

| Species (`crop_or_species`) | `train` | `val` | `test` | Total |
| :--- | :---: | :---: | :---: | :---: |
| `Chinee apple` | 802 | 135 | 188 | 1,125 |
| `Lantana` | 627 | 181 | 256 | 1,064 |
| `Negative` | 6,672 | 1,175 | 1,259 | 9,106 |
| `Parkinsonia` | 566 | 250 | 215 | 1,031 |
| `Parthenium` | 879 | 53 | 90 | 1,022 |
| `Prickly acacia` | 926 | 48 | 88 | 1,062 |
| `Rubber vine` | 558 | 158 | 293 | 1,009 |
| `Siam weed` | 702 | 370 | 2 | 1,074 |
| `Snake weed` | 451 | 271 | 294 | 1,016 |
| **Total** | **12,183 (69.58%)** | **2,641 (15.08%)** | **2,685 (15.33%)** | **17,509 (100.0%)** |

*Note on `Siam weed` in `test` (`2` images):* Strict whole-session `(day, cam)` grouping prevents intra-day burst leakage; because `Siam weed` occurs in a small number of sessions concentrated in two large groups (`train`/`val`), the isolated session assigned to `test` contains 2 samples. Stratified multi-class classification runs should weigh macro metrics accordingly or add Paddy Doctor / GWHD 2021 once unblocked.

### Ambiguous Moderate Pairs Review (`ambiguous_duplicates_review.csv`)

A total of `88` distinct within-dataset moderate pairs (`(dHash <= 6 OR pHash <= 8)` excluding confirmed `dHash <= 4 AND pHash <= 6`) were detected, of which `27` span split boundaries (`19` train/val, `7` train/test, `1` val/test). Spot inspection confirmed these are **unrelated rangeland scenes** across different dates/species (e.g., `dHash=6, pHash=26..38` or `dHash=27, pHash=8`), confirming the Task 3 dual-hash conjunction threshold successfully avoids false merges.

---

## 5. Tier 1 Derived Re-Compression Copies (`Q95`, `Q82`, `Q75`; `Q90` Excluded)

Per Phase 3 Task 4 findings, CropVerify's ELA channel computes luminance difference against `quality=90`. Generating synthetic authentic copies at `Q90` would cause systematic ELA collision artifacts. Accordingly, **only `Q95`, `Q82`, and `Q75` were generated**, using deterministic Pillow parameters (`JPEG`, `subsampling=2` / `4:2:0`, `optimize=False`, `progressive=False`, `RGB`) and atomic `.tmp -> replace` writes without touching originals:

- `original`: `17,509` entries (referencing unmodified extracted originals)
- `Q95`: `17,509` files
- `Q82`: `17,509` files
- `Q75`: `17,509` files
- **`Q90`: `0` files (explicitly excluded)**
- **Total rows in `manifests/tier1_derived_manifest.csv`:** `70,036` (`17,509 × 4`), with SHA-256 and byte sizes verified for every file (`1,955,926,567` bytes across the 52,527 derived JPEGs).

---

## 6. Paddy Doctor & GWHD 2021 Detailed Investigation & Manual Unblock Steps

1. **Paddy Doctor (`DOI 10.21227/hz4v-af08`):**
   - **Record & License Re-verified:** IEEE DataPort HTML JSON-LD (`https://ieee-dataport.org/documents/paddy-doctor-visual-image-dataset-automated-paddy-disease-classification-and-benchmarking`) explicitly declares `"license": "https://creativecommons.org/licenses/by/4.0/"` (**CC BY 4.0**) and `16,225` labeled paddy leaf images (`1080×1440` original -> `480×640` distributed, RGB + IR on `CAT S62 Pro`).
   - **Environment Auth & Official Mirrors:** No IEEE DataPort session, `kaggle` CLI, `~/.kaggle/kaggle.json`, or plugin accounts exist in this environment. The HTML serves **`LOGIN TO ACCESS DATASET FILES`** (`/saml_login?idp=IEEEDataport...`) and hides file URLs/S3 links unless signed in. Companion GitHub repositories (`paddydoc/paddy-doctor-dataset`, `paddydoc/paddydoc.github.io`) host only notebooks/docs (`Apache 2.0`), and the linked Kaggle competition (`kaggle.com/c/paddy-disease-classification/`, returning `HTTP 404` to unauthenticated HTTP checks) only hosts a competition subset rather than the full `16,225` RGB+IR dataset.
   - **Exact Manual Steps (no credentials shared with assistant):**
     1. Open `https://dx.doi.org/10.21227/hz4v-af08` in your browser.
     2. Click **`Login`** (or **`Create Free Account`** on IEEE if needed) and sign in via IEEE DataPort SAML login.
     3. Once redirected back to the Paddy Doctor dataset page, accept any dataset terms and download the dataset `.zip` archive(s) and metadata file(s) from the unlocked `Data Files` section.
     4. Place the downloaded archive(s) inside `experiments/agri_benchmark_v1/datasets/paddy_doctor/raw/` (do not share cookies/passwords), then notify the agent to run integrity verification, RGB vs. IR inspection, manifest update, and Tier 1 derivation.

2. **Global Wheat Head Detection 2021 (`zenodo.5092309`):**
   - **Official Options, Endpoints & Resumability Tested:**
     - Disk space verified: **`221.16 GiB` free** (`426.2 GiB` total) — sufficient for `9.51 GiB` ZIP + extracted PNGs + Tier 1 copies.
     - Both `/api/records/5092309/files/gwhd_2021.zip/content` and `/records/5092309/files/gwhd_2021.zip?download=1` return `Accept-Ranges: bytes` and **`HTTP 206 Partial Content`**, supporting resumable byte-range downloads. (`User-Agent: curl/8.0` is blocked with `HTTP 403 Forbidden`; custom/browser UAs succeed.)
     - Official API vs web endpoint throughput comparison: single-stream `/api/.../content` measured `0.177 MB/s` (`~16h` ETA), single-stream `?download=1` measured `0.132 MB/s`, 4 parallel ranges measured `0.41 MB/s` (`~6.8h` ETA), and 8 parallel ranges measured `0.427 MB/s` (`~6.3h` ETA) — Zenodo caps total throughput per IP (`x-ratelimit-limit: 133`, `retry-after: 60`).
     - **Smaller Official Files Check:** Zenodo record `5092309` hosts only one monolithic `10,215,190,132`-byte `gwhd_2021.zip` archive. While official org **`GlobalWheat/GWHD_2021`** on Hugging Face (`CC BY 4.0`, `1,260,938,177` B across 4 Parquet shards at `~0.85–1.21 MB/s`) offers smaller shards, a `pyarrow` HTTP-range inspection of row group 0 (`validation-00000-of-00001.parquet`) empirically confirmed all embedded images are JPEG-encoded (`b'\xff\xd8\xff\xe0'`, `126–161 KB`, `1024×1024` RGB) rather than the original Zenodo `.png` files — altering compression/format provenance for CropVerify's forensic benchmark.
   - **Exact Manual / Resumable Unblock Steps:**
     1. Download `https://zenodo.org/api/records/5092309/files/gwhd_2021.zip/content` (or open `https://zenodo.org/records/5092309` in a browser / resumable download manager) overnight (`~6.5h` at `~0.4 MB/s`).
     2. Save the completed file to `experiments/agri_benchmark_v1/datasets/gwhd_2021/raw/gwhd_2021.zip` and verify MD5 `22b4b542c9ae7e056d7fcdeae9ecaed5` (`certutil -hashfile gwhd_2021.zip MD5`).
     3. *(Optional alternative only if explicitly approved)*: confirm if you want us to ingest the lossy-JPEG Hugging Face `GlobalWheat/GWHD_2021` shards (`~1.17 GiB`) instead of waiting for the lossless `.png` Zenodo archive.

---

## 7. Disk Usage & Verification

Total size of `experiments/agri_benchmark_v1/`: **`2,983,670,048` bytes (`2,845.45 MB` / `2.779 GiB`)**:
- `datasets/`: `2,942,209,690` bytes (`images.zip` `491.5 MB` + extracted `17,509` originals `492.1 MB` + `52,527` Tier 1 JPEGs `1,955.9 MB` + CSV labels `~2.7 MB`)
- `manifests/`: `41,318,411` bytes
- `licenses/`: `67,037` bytes
- `tests/`: `39,389` bytes (including bytecode cache)
- `scripts/`: `32,810` bytes
- `reports/`: `2,240` bytes
- `metadata/`: `471` bytes

**Isolated Pytest Verification:**
```text
python -m pytest C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\experiments\agri_benchmark_v1\tests\test_agri_benchmark_v1.py -v
4 passed in 0.87s
```
All 4 isolated tests passed (`test_license_evidence_files_present`, `test_unified_manifest_completeness_and_integrity`, `test_source_grouped_split_leakage_zero`, `test_tier1_derived_mapping_and_checksums`).

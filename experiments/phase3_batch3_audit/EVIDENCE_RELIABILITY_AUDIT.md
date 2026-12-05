# CropVerify — Phase 3, Batch 3: Evidence Reliability Audit Report (Tasks 9–12)

**Audit Scope:** Read-only technical, mathematical, forensic, and end-to-end UI/PDF audit of:
1. **Evidence Fusion** ([`core/fusion.py`](../../core/fusion.py))
2. **EXIF Verification** ([`core/forensics.py`](../../core/forensics.py), [`core/gps.py`](../../core/gps.py), [`app.py`](../../app.py), [`templates/index.html`](../../templates/index.html))
3. **ELA and Regional ELA** ([`core/forensics.py`](../../core/forensics.py))
4. **Duplicate Detection** ([`core/forensics.py`](../../core/forensics.py), [`app.py`](../../app.py))
5. **End-to-End Propagation** across dashboards, claim detail page, CSV export, and PDF report.

**Audit Baseline:** Git commit `5eb9eb8747e7de1f6a480c1c7d525d4cba68a8e5` (`master`). **Zero production files, CNN weights/metadata, runtime JSON data, or uploaded files were modified.**

---

## Executive Summary & Classification Matrix

| Area | Summary Assessment | Highest Severity | Key Verified Evidence |
| :--- | :--- | :---: | :--- |
| **1. Evidence Fusion** | Graceful handling of unavailable satellite/CNN/EXIF GPS and gallery upload exemption; however, **4 correlated metadata flags double-count** a stripped PNG/720p screenshot to `40 pts` (**Medium**), `"c2pa"`/`"digitalsourcetype"` camera credentials falsely trigger `+40 pts`, single-hash perceptual hits reach `+35` (`Medium`), and `missing_metadata` only inspects `make`/`datetime` instead of `has_exif`. | **Critical issue** (C2PA / correlated stripped-file inflation & single weak hash reaching Medium) | Empirical checks: clean `1280×720` PNG upload scored **`40 pts (Medium)`**; Sony photo with `c2pa digitalSourceType=digitalCapture` triggered `ai_tool_name` (**`+40 pts`**). |
| **2. EXIF Verification** | Correctly exempts missing EXIF from fraud, prioritizes `DateTimeOriginal` over `ModifyDate`, handles missing GPS safely, and flags `>30 days` prior capture & future timestamps; however, **`_dms()` fails to negate `bytes` refs (`b'S'`, `b'W'`)**, `OffsetTime*` timezones are ignored, naive `dt.date.today()` diverges from UTC submission clock, malformed timestamps collapse into `"UNAVAILABLE"`, and `live` mode drops `exif_gps` even if present. | **Critical issue** (`_dms` bytes hemisphere bug) & **Important issue** (timezone/UTC & live canvas UX) | Empirical check: `forensics._dms((13.0, 20.0, 0.0), b'S')` returned **`+13.333333`** instead of **`-13.333333`**. Live `<canvas>.toBlob()` strips EXIF, causing every live photo to show `"Missing camera EXIF"` warning in HTML. |
| **3. ELA & Regional ELA** | Deterministic Q90 re-save, non-punitive wording ("supporting indicator only"), and 4×4 cell overlay work safely; however, **`sc > 0.25` global ELA floor and `0.18` regional floor are ~5–8× higher than real JPEG residuals (`0.009–0.049`)**, yielding `0/5` detections on synthetic Q95/Q98/PNG splices and `0/10` flags in `claims.json`, plus `Q90` self-recompression blind spot (`0.009` mean vs `0.041`). | **Important issue** (severe false-negative insensitivity & Q90 blind spot) | Empirical check across `60` DeepWeeds agricultural photos: `ela_max=0.049` (vs `0.25`), `Q90 mean=0.009`; `5/5` synthetic Q95/Q98/PNG splices scored `0.029–0.045` (`flagged=False`, `regions=[]`). |
| **4. Duplicate Detection** | SHA-256 exact dedup + dual-hash tracking prevent exact+near double-counting cleanly; however, **`dHash <= 6 OR pHash <= 8` disjunction** causes unrelated agricultural scene false matches (`88` pairs on DeepWeeds, `27` across splits) and assigns `"HIGH"` confidence if either single hash is small while the other is `25–38`. Also lacks same-farmer re-submission labeling, 90°/EXIF-orientation normalization, flip/crop invariance, and locks under concurrent `/submit`. | **Critical issue** (single-hash OR disjunction + `+35 pts` automatic Medium risk) | Batch 3B empirical DeepWeeds audit found **`88`** moderate pairs (`27` across unrelated sessions/species, e.g., `dHash=6, pHash=26..38` or `dHash=27, pHash=8`); 10% crop escaped both hashes (`d=9, p=10`). |
| **5. End-to-End UI & PDF** | Priority level, score, `fraud_assessment="NOT_ASSESSED"`, disclaimers, and manual officer approval workflows align well overall; several **minor/important UI & PDF sync gaps** exist (`report.html` missing `capture_date_check.flag`/`cnn.flagged` from `'warn'` CSS, `dashboard.html` collapsing exact/near into `"| Duplicate!"`, `pdf_report.py` omitting `provenance_flags`/`ela_interpretation`, unlinked outdated `guide.html`). | **Important issue** (UI warn banner / dashboard duplicate label) & **Minor issue** (PDF/guide sync) | Inspected [`dashboard.html`](../../templates/dashboard.html), [`farmer_dashboard.html`](../../templates/farmer_dashboard.html), [`report.html`](../../templates/report.html), [`core/pdf_report.py`](../../core/pdf_report.py), and [`guide.html`](../../templates/guide.html). |

---

## Detailed Findings by Component (Sections 1–5)

### Component 1: Evidence Fusion ([`core/fusion.py`](../../core/fusion.py))

#### 1.1 Existing Implementation & How It Works
`fusion.fuse(photo, gps_res, sat, source="upload", damage_claimed=True, claim_id=None)` accumulates additive integer risk points across photo forensics, GPS checks, and satellite NDVI trend status (`LOW < 30`, `MEDIUM 30–59`, `HIGH >= 60`). It records itemized point triggers in `reasons`, contextual/non-penalizing caveats in `notes`, sets `fraud_assessment = "NOT_ASSESSED"`, `manual_review_required = True`, and includes an explicit decision-support disclaimer.

#### 1.2 Correctly Implemented Behavior (`Correct – no change required`)
1. **Unreliable / Unavailable Evidence Neutrality ([`core/fusion.py#L95-L185`](../../core/fusion.py#L95-L185)):** Missing CNN (`UNAVAILABLE`/`ERROR`), `NO_EXIF_GPS`, `UNAVAILABLE`/`SIMULATED`/`OFFLINE TEST DATA`/`LOW_SAMPLE (<9 px)`/`INSUFFICIENT_DATA`/non-vegetated (`baseline <= 0.05`) satellite evidence all add **0 points** and emit transparent notes.
2. **Gallery Upload GPS Exemption ([`core/fusion.py#L124-L152`](../../core/fusion.py#L124-L152)):** When `source == "upload"`, `phone_inside is False` and `exif_matches_phone is False` add **0 points** and log contextual gallery notes, evaluating `exif_inside` independently.
3. **Exact vs. Near Duplicate Mutual Exclusion ([`core/fusion.py#L57-L63`](../../core/fusion.py#L57-L63)):** `if exact_duplicate_of ... elif near_duplicate_of ...` guarantees an identical file is not charged both `+50` and `+35`.
4. **Low-Confidence Zero-Localization CNN Guard ([`core/fusion.py#L29-L46, L114-L115`](../../core/fusion.py#L29-L46)):** Attaches `LOW_CONF_ZERO_LOC_CNN_WARNING` whenever the CNN predicts `manipulated` (`LOW` confidence) with `0.0%` localized mask area.
5. **Officer Decision Preservation ([`core/fusion.py#L219-L221`](../../core/fusion.py#L219-L221), [`app.py#L876-L908`](../../app.py#L876-L908)):** Fusion never auto-approves or auto-rejects claims; all decisions require human officer POST to `/claim/<cid>/decide`.

#### 1.3 Bugs, Calculation Problems, & False-Positive Risks
1. **CRITICAL — C2PA / IPTC Digital Source Type Misclassified as AI Generation (`ai_tool_name` = `+40` pts):**
   - **Location:** [`core/forensics.py#L9-L14`](../../core/forensics.py#L9-L14), [`core/forensics.py#L262`](../../core/forensics.py#L262), [`core/fusion.py#L66-L67`](../../core/fusion.py#L66-L67).
   - **Problem:** `AI_TAGS` includes `"c2pa"`, `"digitalsourcetype"`, and `"trainedalgorithmicmedia"` via case-insensitive substring matching across `img.info`, `software`, `make`, and `extra`. Verified in runtime test (`task-2772`): a legitimate Sony camera JPEG carrying `c2pa digitalSourceType=digitalCapture` (authentic camera Content Credentials!) is flagged as **`ai_tool_name` (`+40 pts`, immediately `MEDIUM PRIORITY`)** with text `"File contains the name of an AI image tool"`.
2. **IMPORTANT — Correlated Quadruple-Counting of Single Stripped Non-Camera Exports (`40 pts` → `MEDIUM`):**
   - **Location:** [`core/forensics.py#L266-L270, L399`](../../core/forensics.py#L266-L270), [`core/fusion.py#L70-L92`](../../core/fusion.py#L70-L92).
   - **Problem:** Uploading a single benign stripped `1280×720` PNG screenshot or messaging-app export triggers **4 independent additive penalties for the same root fact** (no camera EXIF + non-JPEG upload): `upload (+10) + missing_metadata (+10) + non_camera_file_type (+10) + ai_typical_size (+10)` = **`40 pts (MEDIUM)`** (empirically verified in `task-2772`). Notably, `AI_SIZES` ([`core/forensics.py#L23`](../../core/forensics.py#L23)) includes `(1280, 720)` and `(720, 1280)` — standard HD 16:9 smartphone video/screen frames!
3. **IMPORTANT — `fusion.py` Header Invariant Violated by Single Signals Crossing `MEDIUM (30)`:**
   - **Location:** [`core/fusion.py#L1, L10-L13`](../../core/fusion.py#L1).
   - **Problem:** Docstring states `"Rule: no single weak signal reaches Medium"`, yet `near_duplicate` (`+35`), `ai_tool_name` (`+40`), `stock_or_web_name` (`+40`), and `phone_outside_field` (`+30`) reach `MEDIUM` alone — even when `near_duplicate` is a `MODERATE` single-hash false positive or `ai_tool_name` matches a camera's C2PA header. Moreover, any stripped gallery upload starts at `20 pts` (`upload +10` + `missing_metadata +10`), so ONE weak supporting indicator (`ela_flag +15`, `cnn_flagged +10`, or `no_satellite_drop +15`) hits `30–35 pts (MEDIUM)`. Note that our earlier Phase 3 Task 5 audit established the frozen CNN has uncalibrated agricultural false-positive risk, making `20 + 10 = 30 (MEDIUM)` especially brittle for gallery uploads.
4. **IMPORTANT — `AI_TAGS` + `EDIT_TAGS` Overlap Can Double-Count a Single Software Tag (`+65 pts HIGH`):**
   - **Location:** [`core/forensics.py#L9-L19, L262, L354`](../../core/forensics.py#L9-L19), [`core/fusion.py#L66, L74`](../../core/fusion.py#L66).
   - **Problem:** If EXIF `Software` contains `"Adobe Photoshop Firefly"` or `"Canva Magic"`, `ai_tool_name (+40)` AND `editing_software (+25)` both fire from the same tag string, summing directly to **`65 pts (HIGH PRIORITY)`**.
5. **MINOR — `SETTINGS` Dictionary Is Not Read by `fuse()`:**
   - **Location:** [`core/fusion.py#L6-L26, L58-L202`](../../core/fusion.py#L6-L26).
   - **Problem:** `SETTINGS` is imported by UI templates/docs, while `fuse()` hardcodes integer literals (`add(50, ...)`, `add(35, ...)`, `pts >= HIGH`) instead of reading `SETTINGS[...]` / `MEDIUM` / `HIGH`. Future edits to `SETTINGS` will silently desynchronize UI guide weights from actual fusion scoring.

---

### Component 2: EXIF Verification ([`core/forensics.py`](../../core/forensics.py), [`core/gps.py`](../../core/gps.py), [`app.py`](../../app.py), [`templates/index.html`](../../templates/index.html))

#### 2.1 Existing Implementation & How It Works
- `exif_info(img)` ([`core/forensics.py#L65-L92`](../../core/forensics.py#L65-L92)) reads Pillow `img.getexif()`, extracts `Make (271)`, `Model (272)`, `Software (305)`, `ImageDescription/Artist/Copyright (270, 315, 33432)`, prioritizes `ExifIFD (0x8769)` tags `DateTimeOriginal (36867)` / `DateTimeDigitized (36868)` over `ModifyDate (306)`, and parses `GPSInfo (0x8825)` tags `1, 2, 3, 4` via `_dms(v, ref)`.
- `check_capture_date()` ([`core/forensics.py#L106-L165`](../../core/forensics.py#L106-L165)) parses `YYYY:MM:DD`, flags `cap_date > today + 1 day` (`FUTURE_TIMESTAMP`, `+15`) and `(cap_date - damage_date).days < -30` (`BEFORE_DAMAGE_WINDOW`, `+15`), and sets `PLAUSIBLE` / `UNAVAILABLE` otherwise without treating missing EXIF as fraud.
- `gps.check()` ([`core/gps.py#L261-L302`](../../core/gps.py#L261-L302)) measures distance (`<= 50 m` from polygon boundary or `<= 200 m` from center point; `<= 300 m` for EXIF-vs-phone).

#### 2.2 Correctly Implemented Behavior (`Correct – no change required`)
1. **Missing EXIF Non-Punitive Framing ([`core/forensics.py#L109-L117`](../../core/forensics.py#L109-L117), [`core/gps.py#L275`](../../core/gps.py#L275)):** Missing date and missing GPS return `UNAVAILABLE` / `NO_EXIF_GPS` with `flag=False` and explicit notes stating missing EXIF is not proof of fraud.
2. **Tag Priority (`DateTimeOriginal` over `ModifyDate`) ([`core/forensics.py#L70-L75`](../../core/forensics.py#L70-L75)):** Correctly avoids mistaking a later file export timestamp (`306`) for the capture date when `36867`/`36868` exist.
3. **Polygon-Aware EXIF GPS Boundary Verification ([`core/gps.py#L280-L296`](../../core/gps.py#L280-L296)):** Correctly checks shortest perimeter distance against verified farm polygons (`50 m` tolerance) instead of center radius alone.

#### 2.3 Bugs, Calculation Problems, & Edge Cases
1. **CRITICAL — `_dms()` Hemisphere Sign Fails on `bytes` / Lowercase Refs:**
   - **Location:** [`core/forensics.py#L60-L62`](../../core/forensics.py#L60-L62).
   - **Problem:** `return -d if ref in ("S", "W") else d` fails when Pillow or camera IFDs provide `GPSLatitudeRef` / `GPSLongitudeRef` as `bytes` (`b"S"`, `b"W"`) or lowercase (`"s"`, `"w"`). Empirically verified (`task-2772`): `_dms((13.0, 20.0, 0.0), b'S')` returned **`+13.333333`** (Northern hemisphere!) instead of **`-13.333333`**. Note: even in India (`N/E`), external/test fixtures or `0x8825` edge encodings hit silent corruption; furthermore `_dms()` lacks range validation (`[-90, 90]`, `[-180, 180]`), `ZeroDivisionError` guards on `0/0` `IFDRational`, `len(v) < 3` handling, or `(0.0, 0.0)` Null-Island filtering — all errors are silently swallowed by `except Exception: pass` ([`#L90-L91`](../../core/forensics.py#L90-L91)) as `NO_EXIF_GPS`.
2. **IMPORTANT — Live Browser Camera (`<canvas>.toBlob()`) Always Strips EXIF, Creating Persistent False Warnings:**
   - **Location:** [`templates/index.html#L244-L256`](../../templates/index.html#L244-L256), [`core/forensics.py#L399`](../../core/forensics.py#L399), [`templates/report.html#L337`](../../templates/report.html#L337).
   - **Problem:** In-app live capture uses HTML5 `c.toBlob(..., 'image/jpeg', 0.92)`, which removes all EXIF headers. Thus **every** live photo yields `missing_metadata = True`, triggering `"Missing camera EXIF metadata — flagged for manual review"` in `verdict` and an amber **`warn`** banner in `report.html#L337`, even when `fusion.fuse` awards `0` points (`source == "live"`).
3. **IMPORTANT — `live` Upload Discards Photo EXIF GPS Completely:**
   - **Location:** [`app.py#L749`](../../app.py#L749).
   - **Problem:** `gps.check(analysis_center, phone, None if source == "live" else exif_gps, polygon=polygon)` skips checking `exif_gps` whenever the form declares `source == "live"`. If an API caller spoofs `source="live"` while attaching a JPEG with mismatched EXIF GPS 500 km away, the discrepancy is suppressed.
4. **IMPORTANT — Naive Local Date Comparison, Missing Timezone Tags, & Corrupt Timestamp Collapse:**
   - **Location:** [`core/forensics.py#L95-L165`](../../core/forensics.py#L95-L165).
   - **Problems:**
     - `dt.date.today()` uses server local calendar date rather than UTC (unlike `phone_time` UTC check at [`app.py#L757`](../../app.py#L757)) and is not anchored to claim `created` timestamp if re-analyzed later.
     - `OffsetTimeOriginal (36881)` / `OffsetTime (36880)` and `GPSTimeStamp` are ignored (`s[:10]` only).
     - Invalid non-empty strings (e.g. `"0000:00:00 00:00:00"` or `"invalid"`) return `status: "UNAVAILABLE"`, indistinguishable from genuinely absent timestamps.
     - `missing_metadata` (`not info["make"] and not info["datetime"]` at [`#L399`](../../core/forensics.py#L399)) ignores `has_exif` / `software` / `gps` — so a file stripped solely of `Make` & `DateTime` while retaining `Software="Photoshop"` still incurs `+10 missing_metadata_upload`.
     - Post-damage upper gap (e.g., EXIF capture 180 days *after* `damage_date`) receives `PLAUSIBLE` with no informational note for long-delayed photos.

---

### Component 3: ELA and Regional ELA ([`core/forensics.py`](../../core/forensics.py))

#### 3.1 Existing Implementation & How It Works
- Global ELA ([`core/forensics.py#L168-L182, L355`](../../core/forensics.py#L168-L182)): converts image to `RGB`, saves in-memory JPEG at `quality=90`, computes grayscale `abs(orig - resaved)`, takes the mean of the **top 1%** brightest residual pixels normalized to `[0, 1]`, sets `ela_flag = sc > 0.25`, and saves heatmap amplified `min(255, p * 20)`.
- Regional ELA ([`core/forensics.py#L185-L250`](../../core/forensics.py#L185-L250)): splits residual grayscale array into a `4×4` (`16`-cell) grid, records per-cell `mean` and top-5% `peak`, flags cells when `peak_v >= max(0.18, thresh * 1.8) or mean_v >= thresh` (`thresh = max(0.08, global_mean * 2.2)`), sets `localized_anomaly = bool(flagged_names and max_score >= max(0.18, global_mean * 2.2))`, and renders red-bordered `R#C#*` grid PNG (`_reg_ela.png`).
- Both outputs include non-conclusive disclaimers (`_ela_interpretation` at [`#L293-L302`](../../core/forensics.py#L293-L302)).

#### 3.2 Correctly Implemented Behavior (`Correct – no change required`)
1. **Non-Conclusive Phrasing:** Clearly frames ELA and Regional ELA as compression-difference inspection indicators rather than definitive proof of fraud (`_ela_interpretation`, `fusion.py#L77`).
2. **Legacy Claim Null-Safety:** UI (`report.html#L358, L369`) and PDF (`pdf_report.py#L404`) safely handle historical claims lacking `regional_ela`.
3. **Graceful Grid Rendering:** `regional_ela()` handles arbitrary dimensions cleanly without off-by-one crashes.

#### 3.3 Bugs, Calibration Failures, & False-Positive/Negative Risks
1. **IMPORTANT — Extreme False-Negative Rate Because Global (`> 0.25`) & Regional (`>= 0.18` / `>= 0.08`) Thresholds Exceed Real JPEG Residuals by 5–8×:**
   - **Empirical Verification (`task-2772` & `task-2780`):**
     - Across `60` genuine field images (DeepWeeds originals, `Q95`, `Q82`, `Q75`) plus in-memory `PNG` and `Q50`: **`0/60` (`0%`) flagged globally** (`ela_mean = 0.025–0.041`, **`ela_max = 0.049`**) and **`0/60` (`0%`) flagged regionally**.
     - Across all `10` stored claims in `data/claims.json`: **`0/10` flagged globally** and **`0/3` flagged regionally** (`7` legacy had `None`).
     - Across `5` controlled synthetic Q75-base splices (`uncompressed patch -> Q95`, `sharp graphic box -> Q98`, and `Q75 base + sharp box saved lossless PNG`): **`0/11` tests flagged** (`ela = 0.029–0.045` vs `0.25`, `max_reg = 0.026–0.039` vs `0.18`, `flagged_regions = []`).
   - **Root Cause:** Even `quality=90` quantization error on sharp RGB edges typically produces mean absolute error of ~`2–12 / 255` (`0.008–0.047`), whereas `0.25` requires top-1% pixel difference averaging **`> 64 / 255`** and `0.18` requires **`> 46 / 255`**! Thus realistic splicing/inpainting is effectively invisible to `ela_flag` and `regional_ela.localized_anomaly`.
2. **IMPORTANT — Visual Heatmap (`* 20` Amplification) vs. Numeric Threshold Disconnect:**
   - **Location:** [`core/forensics.py#L182`](../../core/forensics.py#L182).
   - **Problem:** Heatmap pixels scale by `20×` (`diff >= 13` saturates to white `255`), so normal JPEG compression (`diff = 8..11`) renders visually bright heatmaps (`160–220`) while `ela_score = 0.04`, `ela_flag = False`, and `regional_ela = []` report zero anomaly — confusing officers reviewing `_ela.png` alongside the table.
3. **IMPORTANT — `Q90` Compression Blind Spot & Format Sensitivity:**
   - **Location:** [`core/forensics.py#L168, L185`](../../core/forensics.py#L168).
   - **Problem:** Because ELA compares against fixed Pillow `quality=90`, images previously compressed at `Q90` collapse toward minimal difference (`ela_mean = 0.009`, `ela_max = 0.013` in `task-2772` vs `0.040–0.041` for `Q95`/`Q75`/`PNG`). Conversely, screenshots/PNGs (`RGB`, crisp text overlays) or heavily compressed low-Q camera bursts react inconsistently relative to JPEG quality history, and `Image.save(..., quality=90)` uses Pillow's default subsampling `4:2:0` rather than reading source chroma subsampling.
4. **MINOR — `exif` Orientation Not Applied Before Grid Division:**
   - **Location:** [`core/forensics.py#L311-L317`](../../core/forensics.py#L311-L317).
   - **Problem:** Un-transposed smartphone photos report rotated `R#C#` cell indices relative to how browsers render EXIF-rotated photos.

---

### Component 4: Duplicate Detection ([`core/forensics.py`](../../core/forensics.py), [`app.py`](../../app.py))

#### 4.1 Existing Implementation & How It Works
- `sha256(data)` hashes raw file bytes.
- `dhash(img)` computes 64-bit horizontal gradient difference hash (`9×8` grayscale BILINEAR).
- `phash(img)` computes 64-bit `32×32` DCT median-threshold perceptual hash.
- `analyse()` compares uploaded photo against `known = rows_hashes(rows)` ([`app.py#L181-L190`](../../app.py#L181-L190)):
  - Exact byte match (`k["sha"] == sha`) sets `exact_duplicate_of = k["id"]`.
  - Non-identical bytes trigger near-duplicate if `d_dist <= 6 OR p_dist <= 8`, sorting by `(best_distance, -(method contains '+'))`, marking `conf = "HIGH"` if `(d_hit and d_dist <= 3) or (p_hit and p_dist <= 4)` else `"MODERATE"`, keeping top `1` (`near_duplicate_of`) and top `5` (`near_duplicate_matches`).

#### 4.2 Correctly Implemented Behavior (`Correct – no change required`)
1. **SHA-256 Exact Check & Multi-Hash Persistence:** Exact SHA-256 reliably detects byte-identical re-uploads without colliding on re-encoded variants, and storing both `dhash` and `phash` works well on resized/recompressed duplicates (`Q50` -> `d=1, p=0`; `224×224` -> `d=0, p=0` in `task-2780`).
2. **Non-Auto-Fraud Principle:** Duplicates contribute priority points (`+50` / `+35`) cleanly without auto-rejecting claims.

#### 4.3 Bugs, False-Positive & False-Negative Risks
1. **CRITICAL — `dHash <= 6 OR pHash <= 8` Disjunction Creates High False-Positive Risk on Natural Agricultural Photos:**
   - **Location:** [`core/forensics.py#L328-L337`](../../core/forensics.py#L328-L337), [`core/fusion.py#L59-L63`](../../core/fusion.py#L59-L63).
   - **Evidence:** In Batch 3B's leakage audit across `17,509` DeepWeeds agricultural images, **`88` completely unrelated natural pairs** matched `(dHash <= 6 OR pHash <= 8)` while failing conjunction (`dHash <= 4 AND pHash <= 6`), including **`27` pairs from completely different dates/cameras/species** (e.g., `dHash=6, pHash=26..38` or `dHash=27, pHash=8`, `Prickly acacia` matched to `Negative`).
   - **Impact:** Under `forensics.py#L330`, every such unrelated match immediately gets flagged as `near_duplicate_of` — and if one hash happens to be `<= 4` (say `pHash=4, dHash=27` across uniform green paddy canopies), `#L337` labels it **`"HIGH"` similarity**, adding **`+35 pts` (`MEDIUM PRIORITY`)** automatically!
2. **IMPORTANT — Same-Farmer Resubmission / Test Claims Mixed Into `known` Pool:**
   - **Location:** [`app.py#L181-L190, L701, L726`](../../app.py#L181-L190).
   - **Problem:** `rows_hashes(rows)` checks against ALL entries in `data/claims.json`, including `Additional Evidence Required` / `Rejected` drafts from the **same farmer** as well as offline/demo test claims. Re-submitting an existing claim photo after an officer asks for clarification flags `+50 Exact duplicate` without distinguishing `same_farmer_resubmission` vs. `cross_farmer_reuse`.
3. **IMPORTANT — Orientation, Cropping (`10%`), & Horizontal Flip Blind Spots (False Negatives):**
   - **Evidence (`task-2780`):** While `Q50` (`d=1, p=0`) and resizing (`d=0, p=0`) match robustly, a **`10%` border crop** jumps to `dHash=9, pHash=10` (exceeding thresholds `6`/`8` -> missed!) and a **horizontal mirror flip** gives `dHash=37, pHash=32` (missed!), plus un-applied EXIF `Orientation` causes rotated re-uploads to miss.
4. **MINOR / ARCHITECTURAL — Exact-SHA Short-Circuit Hides Secondary Near-Matches & Concurrent Submit Race:**
   - Line `321` (`next(...)`) picks the *first* exact duplicate ID without listing if multiple prior claims shared that SHA-256. And `app.py#L701-L799` reads `claims.json`, runs 15–30s of satellite/CNN I/O, and overwrites `claims.json` without a file lock, creating a race condition if two claims with the same photo submit concurrently.

---

### End-to-End Trace & Cross-View Consistency (Section 5)

Tracing a claim from `/submit` -> `forensics.analyse` -> `gps.check` -> `fusion.fuse` -> `claims.json` -> `/farmer/dashboard` -> `/dashboard` -> `/dashboard/export.csv` -> `/claim/<cid>` -> `/claim/<cid>/pdf`:

1. **Consistent Across Views (`Correct`):**
   - `result.review_priority` / `result.level` (`LOW`/`MEDIUM`/`HIGH`), `result.score`, `fraud_assessment="NOT_ASSESSED"`, itemized `result.reasons`, `result.notes`, and manual `workflow_status` / `decision` propagate identically across `/dashboard`, `/farmer/dashboard`, `/claim/<cid>`, `/dashboard/export.csv`, and `/claim/<cid>/pdf`.
2. **IMPORTANT — `report.html` Photo Warning CSS Box Desynchronizes from Fusion/Verdict:**
   - **Location:** [`templates/report.html#L337`](../../templates/report.html#L337).
   - **Issue:** Warning styling checks `(provenance_flags or editing_software or ela_flag or exact_duplicate_of or near_duplicate_of or missing_metadata)` — omitting `capture_date_check.flag` and `cnn.flagged`, while including `missing_metadata` even for `source == "live"` (where browser canvas stripped EXIF!).
3. **IMPORTANT — `dashboard.html` Collapses Near-Duplicate Into Generic `"Duplicate!"` Label:**
   - **Location:** [`templates/dashboard.html#L72`](../../templates/dashboard.html#L72).
   - **Issue:** Displays `| Duplicate!` for both exact SHA-256 matches and `MODERATE` perceptual hits instead of distinguishing `| Exact Duplicate` vs. `| Similar Photo`.
4. **MINOR — `pdf_report.py` Omits Three Forensic Fields Visible in HTML:**
   - **Location:** [`core/pdf_report.py#L399-L410`](../../core/pdf_report.py#L399-L410) vs. [`templates/report.html#L358, L390-L393`](../../templates/report.html#L358).
   - **Issue:** PDF Section 2 lacks explicit rows/fields for `provenance_flags` (`AI / Stock / Format Hints`), `editing_software` boolean, `ela_interpretation` prose, and `regional_ela.localized_anomaly`; neither HTML nor PDF displays `near_duplicate_matches[1:]`.
5. **MINOR — `templates/guide.html` Drift from `core/fusion.py`:**
   - `templates/guide.html` omits `exif_capture_date_mismatch` (+15) and `cnn_flagged` (+10) and gallery upload GPS rules (`/guide` currently returns `404` per [`tests/test_core.py#L244`](../../tests/test_core.py#L244)).
6. **MINOR — Legacy Pre-Forensics/Pre-CNN Claims Guarded Cleanly (`Correct`):**
   - `report.html` (`#L355, L386, L424-L428`) and `pdf_report.py` (`#L390-L393, L403`) cleanly render missing `regional_ela`, `capture_date_check`, or `cnn` fields on archived claims without crashing.

---

## Consolidated Findings & Classifications (Section 6)

| ID | Classification | Component | Summary |
| :---: | :---: | :--- | :--- |
| **F-01** | **Critical issue** | EXIF (`_dms`) | `_dms()` checks `ref in ("S", "W")` without decoding `bytes` or case-normalizing; `b'S'`/`'s'` silently flips latitude/longitude sign to wrong hemisphere; malformed rationals silently dropped. |
| **F-02** | **Critical issue** | Provenance / Fusion | `AI_TAGS` treats authentic `"c2pa"` and `"digitalsourcetype"` camera headers as `ai_tool_name` (`+40 pts` Medium priority). |
| **F-03** | **Critical issue** | Duplicate Detection | `dHash <= 6 OR pHash <= 8` disjunction matches unrelated agricultural scenes (`88` false pairs in DeepWeeds, `27` cross-split), labels single-hash hits `"HIGH"`, and adds `+35 pts` (`Medium`) alone. |
| **F-04** | **Important issue** | Evidence Fusion | Single stripped `1280×720` PNG upload triggers 4 correlated metadata penalties (`+40 pts Medium`) without any tampering evidence; `AI_TAGS` + `EDIT_TAGS` overlap sums `+65 pts High` on one string; `SETTINGS` dict unused by `fuse()`. |
| **F-05** | **Important issue** | ELA & Regional ELA | Global (`> 0.25`) and Regional (`>= 0.18` / `>= 0.08`) thresholds miss `5/5` synthetic splices (`0.029–0.045`) and `10/10` real claims; `*20` heatmap visually diverges from `0.03–0.05` numeric scores; fixed `quality=90` blind spot (`0.009`). |
| **F-06** | **Important issue** | EXIF & Submission | `<canvas>.toBlob()` strips live capture EXIF causing permanent `missing_metadata` warning in HTML; `source="live"` drops `exif_gps`; local `date.today()` diverges from UTC; `OffsetTime*` ignored; malformed timestamps equal `"UNAVAILABLE"`. |
| **F-07** | **Important issue** | Duplicate Pool | `rows_hashes()` compares against test/demo claims and same-farmer drafts without context; `10%` crop and horizontal flip evade both hashes. |
| **F-08** | **Important issue** | End-to-End UI | `report.html#L337` omits `capture_date_check.flag` & `cnn.flagged` from `'warn'` CSS while warning on live `missing_metadata`; `dashboard.html#L72` merges exact & near duplicates into `"| Duplicate!"`. |
| **F-09** | **Minor issue** | PDF / App / Concurrency | PDF omits `provenance_flags` & `ela_interpretation`; `near_duplicate_matches[1:]` unexposed; `guide.html` out of sync; non-locked `/submit` read-modify-write race on `claims.json`; EXIF orientation not transposed before `dHash`/`pHash`/ELA grid. |
| **F-10** | **Correct – no change required** | Safety & Neutrality | Missing EXIF/GPS/Satellite/CNN add `0 pts`; gallery `phone_outside_field` adds `0 pts`; `fraud_assessment="NOT_ASSESSED"`; exact+near duplicate mutex; `DateTimeOriginal` precedence; polygon boundary tolerance. |

---

## Missing Test Coverage (Section 7)

Existing [`tests/test_core.py`](../../tests/test_core.py) passes (`41 passed`), yet lacks coverage for:
1. `_dms()` with `bytes` (`b"S"`, `b"W"`), lowercase (`"s"`, `"w"`), malformed `0/0` `IFDRational`, and `(0.0, 0.0)` Null-Island coords.
2. C2PA `digitalCapture` camera metadata vs. generative `trainedAlgorithmicMedia`.
3. Correlated penalty inflation on clean stripped `1280×720` PNG/WhatsApp uploads (`<= LOW` guard).
4. `check_capture_date()` around UTC midnight, invalid `"0000:00:00"` strings, and `OffsetTimeOriginal`.
5. Authentic vs. realistically spliced JPEG/PNG sensitivity for `ela()` and `regional_ela()`.
6. Dual-hash conjunction vs. single-hash disjunction on agricultural crop scenes (`pHash<=4, dHash=27` must NOT claim `"HIGH"` duplicate confidence), horizontal flips, EXIF orientation rotation, and same-farmer vs. cross-farmer differentiation.
7. Cross-view consistency assertions checking `report.html` `'warn'` banner on `capture_date_check.flag`/`cnn.flagged`/`source="live"`, `dashboard.html` `"Similar Photo"` vs. `"Exact Duplicate"`, and PDF Section 2 completeness.

---

## Proposed Implementation Plan & Risk Impact (Awaiting Explicit Approval — Section 8)

> **Important:** Per audit rules, **none** of the changes below have been implemented. All proposed score/threshold changes could shift future claim review scores relative to historical claims and therefore require explicit approval before implementation.

1. **Step A — Safe Metadata & UI Consistency Fixes (Zero/Low Score Risk):**
   - Fix `_dms()` `bytes`/case handling, coordinate bounds, and malformed EXIF `MALFORMED_GPS` / `MALFORMED_TIMESTAMP` statuses (mark timestamped backup before editing).
   - Parse C2PA / `digitalSourceType` value semantics (`digitalCapture` = authentic hint, NOT `ai_tool_name`; only `trainedAlgorithmicMedia` / `compositeWithTrainedAlgorithmicMedia` = generative flag).
   - Distinguish `same_farmer_resubmission` / exclude `_is_test_or_demo_claim` from production duplicate matching, apply `ImageOps.exif_transpose()` before hashing/ELA grid, fix `report.html#L337` warn condition, `dashboard.html#L72` exact vs. similar badge, and `pdf_report.py` Section 2 fields.
   - **Impact:** Eliminates Southern/Western GPS sign flip bug, eliminates C2PA authentic camera false `+40` penalty, stops warning farmers on live-canvas EXIF loss, and aligns HTML/Dashboard/PDF wording cleanly. Preserves existing claims untouched.
2. **Step B — Evidence Fusion De-Duplication & Wire `SETTINGS` (Score-Affecting — Requires Approval):**
   - Wire `fuse()` directly to `SETTINGS` constants; deduplicate `ai_tool_name` vs. `editing_software` overlap on the same software tag; cap correlated metadata hints (`non_camera_file_type` + `ai_typical_size` + `missing_metadata` on stripped gallery uploads, removing standard screen `1280×720`/`720×1280` from `AI_SIZES`) so one benign stripped export stays `LOW (< 30)`.
   - **Impact:** Reduces false `MEDIUM` queue noise on ordinary WhatsApp/gallery uploads; existing stored claim scores in `claims.json` remain untouched unless explicitly re-evaluated.
3. **Step C — Perceptual Duplicate Conjunction & Multi-Orientation Matching (Score-Affecting — Requires Approval):**
   - Require dual-hash conjunction `(dHash <= 6 AND pHash <= 8)` or strict fallback `(min <= 2 AND other <= 12)` for `near_duplicate` (`+35`), relegating single-hash hits (`dHash <= 6 XOR pHash <= 8`) to an informational `0-pt` review note (preventing unrelated field textures from jumping to `MEDIUM`), and check `hflip` orientation separately tagged as `"mirrored"`.
   - **Impact:** Eliminates agricultural scene false-positive `+35` flags while preserving sensitivity to resized/recompressed/mirrored duplicates.
4. **Step D — Empirical ELA Threshold Calibration & Multi-Quality Probe (Score-Affecting — Requires Approval):**
   - Evaluate ELA across multiple quality levels (e.g. Q75/Q90/Q95 min-residual profile or background-contrast z-score) calibrated on the Batch 3B agricultural benchmark (`DeepWeeds` + Tier 1 `Q95/Q82/Q75` + future Tier 2 splices) rather than arbitrary `0.25` / `0.18` floors, and scale heatmap contrast honestly with numeric score.
   - **Impact:** Deferred until Tier 2 manipulated agricultural benchmark data exists so new thresholds are empirically validated rather than guessed.

---

## Preservation & Test Verification (Section 9)

- **Audit Artifact Written:** `experiments/phase3_batch3_audit/EVIDENCE_RELIABILITY_AUDIT.md` (isolated inside `experiments/`).
- **Existing Test Suite Run (`pytest -q`):** **`41 passed` in `66.68s`** (`tests/test_core.py`, `tests/test_phase2_farm_location.py`) plus **`5 passed` in `1.65s`** (`experiments/agri_benchmark_v1/tests/test_agri_benchmark_v1.py`).
- **Production Preservation:** Checked post-audit that zero production source files, templates, `core/models/forensic_cnn.pt`, `core/models/forensic_cnn_meta.json`, `data/*.json`, `static/uploads/`, or Git `HEAD` (`5eb9eb8747e7de1f6a480c1c7d525d4cba68a8e5`) were altered.

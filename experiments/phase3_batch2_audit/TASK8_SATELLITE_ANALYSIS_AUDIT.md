# CropVerify Phase 3 — Task 8: Satellite Analysis Audit

*Strictly read-only code, data, and test audit conducted inside `C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify`. No production files or claim records were modified.*

---

## 1. Executive Summary & Overall Verdict

CropVerify's current satellite module ([core/satellite.py](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/satellite.py), [core/trend.py](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/trend.py), [core/fusion.py](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/fusion.py)) **does perform genuine, live Sentinel-2 L2A field-polygon NDVI analysis** via Earth Search STAC COGs (`rasterio`) — **not** fabricated or dummy satellite data — and honestly marks missing/unavailable or offline-CSV inputs. However, the audit identified **5 concrete technical caveats and UI/PDF/geospatial discrepancies** that must be understood and disclosed before Phase 3 Batch 3.

---

## 2. Detailed Pipeline Audit (Code & Live Data Evidence)

### A. Geometry Handling: Registered Field Polygon vs Approximate 30 m GPS Buffer
- **How geometry enters (`app.py` L721–724, L733–741):** During `/submit`, if a registered `field_id` exists and `gps.validate_polygon(raw_poly, require_polygon=True)["ok"]` succeeds (`>= 3` distinct corners, non-self-intersecting, `0.0005–5000 ha`), `polygon` is passed verbatim into `satellite.prepare_satellite_evidence(..., polygon=polygon)` with `analysis_center = tuple(reg_field["center"])`. Otherwise `polygon=None` and `analysis_center` uses the submitted point.
- **Exact pixel masking (`satellite.py` L131–201, L344–373, L387–393, L589–593):**
  - `_stac()`: When `polygon` is valid, sets `pad_m = 0.0` for `stat_bounds`, queries STAC using a GeoJSON `Polygon`, and calls `rasterio.features.geometry_mask(..., all_touched=False)` (falling back to `all_touched=True` only if zero pixel centers fall inside a sub-pixel polygon). **Pixels outside the farm polygon are strictly masked out.**
  - `_gee()` (only if `GEE_PROJECT` env var is set): Uses `ee.Geometry.Polygon` and `nd.reduceRegion(reducer, geom, 10)`.
  - **Point-buffer fallback:** Without a valid polygon, `_stac()` and `_gee()` analyze a **30 m circular buffer** around `(lat, lon)`, tag `analysis_area_mode = "30m_gps_buffer"`, `verified_boundary = False`, and append the warning: `"Using approximate 30 m GPS buffer (not a verified farm boundary)."`
  - **No usable geometry:** Invalid/missing coordinates and polygon return `processing_status = "NO_USABLE_GEOMETRY"`, `unavailable = True`, zero Sentinel-2 queries, and zero fabricated NDVI values (`satellite.py` L861–903).

### B. Sentinel-2 Data Sources, Reflectance Scaling, NDVI & SCL Filtering
- **Source priority (`satellite.py` L841–975):**
  1. **Offline Test CSV (`csv_text`):** Tagged `data_mode = "OFFLINE TEST DATA"`, `collection = "offline-csv"`, `processing_status = "OFFLINE_TEST_CSV"` (only exposed in UI when `CROPVERIFY_DEV_MODE=1` in [index.html](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/templates/index.html#L95-L107)).
  2. **Google Earth Engine (`_gee`, `COPERNICUS/S2_SR_HARMONIZED`):** Active only when `GEE_PROJECT` is configured (`GEE_PROJECT` is currently `False`/unset in this environment).
  3. **Earth Search Public STAC API (`_stac`, `sentinel-2-l2a`):** Primary active live path (`rasterio`, `numpy`, `PIL` are all installed). Verified in stored [claims.json](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/data/claims.json) records such as `CLAIM_008765766` (`refl=stac_v2_boa_fixed`, `35/35 px`), `52a89af8` (`26/26 px`), and `CLAIM_0087656565` (`6/6 px`).
  4. **Honest Unavailable Fallback (`L934–975`):** Returns `source = "SATELLITE DATA UNAVAILABLE"`, `data_mode = "UNAVAILABLE DATA"`, `unavailable = True`, `simulated = False`, zero fabricated numbers. Verified on `CLAIM_0087655` and `CLAIM_008765543` (`2006` dates).
- **BOA Reflectance Scaling Fix (`satellite.py` L25–75):** Masks `uint16 DN = 0` NoData as `NaN` first, enforces `offset_val = 0.0` on Earth Search v1 `sentinel-2-l2a` COGs (preventing double-subtraction of `-0.1` BOA offset that caused `~1.0` NDVI on archived legacy claims such as `CLAIM_00876565`, `mean_ndvi = 0.983`), and rejects negative reflectance (`red < 0` or `nir < 0`) and tiny denominators (`nir + red <= 1e-6`).
- **SCL Filtering & Spatial Adequacy (`satellite.py` L20–22, L96, L121–128, L468–484):**
  - Only `CLEAR_SCL = (4, 5, 6)` (Vegetation, Bare Soil/Non-Vegetated, Water) are treated as clear; `3` (cloud shadow) and `7, 8, 9, 10` (unclassified, cloud, cirrus) are masked out.
  - Per-date quality (`trend.py` L23–24): `VALID` if `clear_frac >= 0.70`, `PARTIAL` if `>= 0.30`, `UNRELIABLE` if `< 0.30`.
  - Spatial adequacy (`satellite.py` L22, L121–128): Requires `>= 9` valid 10 m pixels (`~0.09 ha`) for `MODERATE_SAMPLE` / `ADEQUATE` (`>= 25` px); `< 9` pixels marks `low_spatial_coverage = True` (`LOW_SAMPLE`).
  - Haze caution (`L477–483`): Flags `POSSIBLE_HAZE_OR_BARE_SOIL` when all valid pixels are `SCL=5` and (`nearby_cloud_frac >= 0.25` in a `150 m` halo OR `mean_red >= 0.28`).

### C. Claim-Date Selection & Temporal NDVI Analysis (`_select_best_observation`, `trend.py`)
- **Search window:** `claim_date - 75 days` to `min(claim_date + 60 days, today)` (`satellite.py` L384–385, L596–597).
- **Single-date scene selection (`L329–341`):** Picks the observation closest to `claim_date` prioritizing `(within ±30 days, VALID > PARTIAL > UNRELIABLE, abs(days_from_claim_date))`. Note: the selected scene can be **before** `claim_date` (e.g., `CLAIM_008765`: `damage_date = 2025-06-12`, `selected_date = 2025-05-15`; `CLAIM_0087656565`: `damage_date = 2026-10-06`, `selected_date = 2026-09-27`).
- **Temporal trend (`trend.py` L65–155):** Excludes `UNRELIABLE` observations; requires `>= 2` usable scenes strictly before `damage_date` (`before`) and `>= 1` usable scene on/after `damage_date` (`after`), otherwise returns `INSUFFICIENT_DATA`. Computes `baseline = median(before)` (requires `> 0.05` vegetated baseline), checks `>= 20%` drop (`DROP_FRACTION = 0.20`), and marks `persistent_drop = True` only if `>= 2` consecutive low post-claim observations occur and the latest post-claim observation remains low.

### D. Consistency Across Fusion, Report & Dashboard
- **Consistency confirmed:** `app.py` (L723–799) passes the exact same `polygon` and `analysis_center` to both `satellite.prepare_satellite_evidence` and `gps.check`, feeds the resulting `sat` dict directly into `fusion.fuse()`, stores it immutably in `claims.json`, and renders that snapshot across [report.html](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/templates/report.html), [pdf_report.py](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/pdf_report.py), and [dashboard.html](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/templates/dashboard.html).
- **Fusion safeguards (`fusion.py` L156–192):** `UNAVAILABLE`, `SIMULATED`, `low_spatial` (`< 9` valid px), `INSUFFICIENT_DATA`, `baseline <= 0.05`, and transient single-date dips all contribute **`0` risk points** (never penalizing missing data as fraud). Only `trend.status == "OK"` with `baseline > 0.05`, adequate spatial pixels, and `not significant_drop` adds **`+15` points** (`no_satellite_drop`).

---

## 3. Verification of Required Distinctions

| Distinction Required | Verified Implementation Behavior | Observed Stored / Test Evidence |
| :--- | :--- | :--- |
| **1. Live satellite vs offline sample** | Live STAC/GEE sets `data_mode = "LIVE SATELLITE DATA"`; CSV sets `"OFFLINE TEST DATA"` (`OFFLINE_TEST_CSV`) and is hidden from default officer dashboard queue (`_is_test_or_demo_claim`). | `CLAIM_008765766`: `LIVE SATELLITE DATA`, `stac_v2_boa_fixed`; `udupi-csv` test claims hidden unless `dev_mode`. |
| **2. Actual polygon vs 30 m buffer** | Valid polygon sets `analysis_area_mode = "polygon"`, `verified_boundary = True`, exact `geometry_mask`. Missing/invalid polygon uses `30m_gps_buffer`, `verified_boundary = False`. | `CLAIM_008765766` (`polygon`, `35/35 px`) vs `52a89af8` (`30m_gps_buffer`, `26/26 px`). |
| **3. Real observed NDVI vs mocked/synthetic** | `_stac`/`_gee` compute real Band 4/8 reflectance NDVI; failure/offline returns `unavailable = True` with zero NDVI values fabricated. | `CLAIM_0087655` & `CLAIM_008765543`: `UNAVAILABLE DATA`, `mean_ndvi = None`, `0` points. |
| **4. Valid imagery vs cloudy / insufficient** | SCL masks `(4,5,6)` vs cloud/shadow `(3,7,8,9,10)`; `<30%` clear (`UNRELIABLE`) dropped from trend; `<9` px triggers `LOW_SAMPLE` warning & 0 fusion points. | `CLAIM_008765` (`3/3 px`, `INSUFFICIENT_DATA`); `CLAIM_0087656565` (`6/6 px`, `LOW_SAMPLE`, 0 pts). |
| **5. Claim-date vs other-date imagery** | `_select_best_observation` selects nearest high-quality image within `±30d` (can be pre-claim or post-claim); trend explicitly splits `< damage_date` vs `>= damage_date`. | `CLAIM_0087656565`: `damage_date = 2026-10-06`, `selected_date = 2026-09-27` (`-9d`); `CLAIM_008765766`: `2026-10-12` (`+6d`). |

---

## 4. Technical Limitations, Edge Cases & Minor Discrepancies Found

1. **PDF Section 3 Ambiguous Geometry Label (`core/pdf_report.py` L458):** Section 3 unconditionally prints `"30 m approximate GPS buffer; Registered Field Polygon: Yes (... ha)"` even when a verified polygon was used for satellite analysis (Section 4 prints the accurate `"Verified registered polygon"` label).
2. **Selected Acquisition Date Can Be Pre-Claim (`report.html` L46–47, `dashboard.html` L68):** Because `_select_best_observation()` optimizes closeness regardless of sign (`abs(days)`), the KPI `Mean NDVI` & `Acquisition Date` card can display a **pre-damage** scene (e.g., `CLAIM_008765`: `2025-05-15` for `damage_date = 2025-06-12`, or `CLAIM_0087656565`: `2026-09-27` for `2026-10-06`) without an explicit `"Pre-claim"` / `"Post-claim"` tag alongside the headline number.
3. **`CLEAR_SCL = (4, 5, 6)` Includes `SCL=6` (Water) & Retains `POSSIBLE_HAZE_OR_BARE_SOIL` in `trend.py`:** Including `SCL=6` keeps valid flooded paddy water pixels (good for flood claims, though edge ponds near small parcels skew NDVI negative), while `SCL=5` haze-caution dates (`POSSIBLE_HAZE_OR_BARE_SOIL`) are still kept inside `analyse_trend()` (`before`/`after` arrays) even though flagged as uncertain.
4. **Spatial Pixel Adequacy Checked Only on Selected Scene (`best`), Not All Trend Dates:** `low_spatial_coverage` checks `best.get("valid_pixel_count") < 9`, not each `PARTIAL` date in `series`. On a `10–15` pixel border polygon, a partially cloudy `PARTIAL` date with only `3–5` clear boundary pixels still enters `analyse_trend()`.
5. **Tile-Level Pre-Filter (`eo:cloud_cover < 80`) in `_stac()` (`satellite.py` L398):** Filters entire `100 km × 100 km` Sentinel-2 MGRS tiles before inspecting the polygon; a farm lying in a clear window of an `85%`-cloudy tile is skipped.
6. **STAC Visualization UTM vs `EPSG:4326` Bounds (`satellite.py` L214–239, L534–556):** Unlike `_gee()`, which calls `.reproject("EPSG:4326", None, 10)`, `_stac()` renders raw UTM raster windows directly into Leaflet `L.imageOverlay(vis_bounds)` and draws polygon coordinates linearly in WGS84 (`_lonlat_to_px`), introducing minor UTM grid-convergence rotation skew on overlays at larger scales.
7. **`OFFLINE TEST DATA` CSV Path Still Eligible for `+15` Fusion Points (`fusion.py` L161–178):** `fusion.py` checks `sat.get("simulated")` and `t.get("status") in ("UNAVAILABLE", "SIMULATED")`, whereas `csv_text` sets `simulated = False` and `data_mode = "OFFLINE TEST DATA"` (`processing_status = "OFFLINE_TEST_CSV"`). While intended for dev-mode CSV demos (and filtered from officer queue by `_is_test_or_demo_claim`), offline CSV should never be enabled in production (`CROPVERIFY_DEV_MODE=0`).
8. **Silent Exception Swallowing on Map PNG Export (`satellite.py` L570–571, L675–676) & Pre-2015 Dates:** PNG rendering failures (`_colorize_ndvi` / `_save_rgb_from_bands`) fail silently without appending a note to `errors`, and `damage_date` values before Sentinel-2's 2015 launch (observed in `CLAIM_0087655` / `CLAIM_008765543` with `2006` typo dates) trigger slow network STAC queries before returning `UNAVAILABLE`.

---

## 5. Recommended Future Improvements (Do Not Implement Yet — Batch 3 Scope)

1. Fix [core/pdf_report.py](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/core/pdf_report.py#L458) Section 3 `Analysis Area Mode` wording to cleanly distinguish `"Registered Field Polygon (X ha)"` from `"Approximate 30 m GPS Buffer"` just like Section 4.
2. Tag `selected_date` in [report.html](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/templates/report.html) & [dashboard.html](file:///C:/Users/HP/OneDrive/Documents/crop-insurance-ai/cropverify/templates/dashboard.html) explicitly as `Pre-claim` (`selected_date < damage_date`) vs `Claim/Post-claim` (`>= damage_date`) and prefer post-claim valid imagery for post-damage display when available.
3. Enforce a minimum `valid_pixel_count` check per observation inside `analyse_trend()` (or exclude `valid_pixel_count < 4` on `PARTIAL` dates), log visualization errors in `sat.errors`, and short-circuit `damage_date < 2015-06-23` before querying Sentinel-2 STAC.
4. Reproject `_stac()` visualization patches to `EPSG:4326` (using `rasterio.warp.reproject`) to align Leaflet `imageOverlay` & polygon outlines without UTM meridian skew, and exclude `OFFLINE_TEST_CSV` from `no_satellite_drop` points unless explicitly testing in dev mode.

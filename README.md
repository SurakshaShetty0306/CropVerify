# CropVerify: AI-Assisted Crop Insurance Claim Verification (Decision Support Only)

## Quick Start
```bash
pip install -r requirements.txt
# If rasterio fails on Windows, remove it from requirements.txt; the app still runs (satellite falls back to SIMULATED unless GEE_PROJECT or CSV is used).
python app.py            # Open http://localhost:5000
python app.py --https    # Use on a phone (live GPS & camera require HTTPS; accept browser warning)
```

To compare gallery/Google/AI uploads against live camera captures in a demo:
```bash
# PowerShell:
$env:CROPVERIFY_ALLOW_UPLOAD="1"; python app.py
```

## Run Tests & Helper Scripts
- `python tests/test_core.py` — 17 unit + Flask end-to-end tests
- `python scripts/try_gps_ndvi.py 13.3409 74.7421 2026-10-20` — test real Sentinel-2 NDVI retrieval
- `python scripts/make_test_set.py my_photos test_set` — build attack variants from your real phone photos
- `python scripts/evaluate.py my_photos` — evaluate detection rates and export `evaluation_results.csv`
- `python scripts/seed_demo.py` — populate 1 sample paddy field and 3 demo claims (Low, Medium, High)

## Architecture (Matches Phase 1 Block Diagram + Live GPS & Provenance)
- `core/gps.py`: Haversine distance + field polygon boundary checks (`point_in_polygon`, `distance_to_polygon_m`, `check`)
- `core/satellite.py`: `get_claim_satellite_evidence()` / `prepare_satellite_evidence()` — CSV -> Google Earth Engine (`COPERNICUS/S2_SR_HARMONIZED`) -> Earth Search STAC (`sentinel-2-l2a`) -> `SIMULATED` fallback
- `core/trend.py`: Pixel-level SCL quality (`VALID >= 70%`, `PARTIAL >= 30%`, `UNRELIABLE`), median baseline, >=20% drop, >=2 consecutive persistent drop
- `core/forensics.py`: EXIF metadata, Error Level Analysis (ELA), SHA-256 exact match, dHash near-duplicate, AI/stock/format provenance hints
- `core/fusion.py`: Explainable risk scoring (`Low < 30`, `Medium 30-59`, `High >= 60`); single weak signals stay `Low`; simulated/unreliable satellite adds 0 points
- `app.py` + `templates/`: Field boundary registration (`/fields`), Live claim form (`/`), Claim report (`/claim/<id>`), Officer dashboard + CSV export (`/dashboard`), Demo & Viva guide (`/guide`)

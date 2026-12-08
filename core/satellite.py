"""Sentinel-2 NDVI retrieval, SCL cloud filtering, geometry masking, and NDVI / RGB visualization.

Priority order:
1. Uploaded GEE/Sentinel-2 CSV (explicitly labeled OFFLINE TEST DATA)
2. Google Earth Engine COPERNICUS/S2_SR_HARMONIZED (if GEE_PROJECT is set)
3. Earth Search public STAC API sentinel-2-l2a (requires rasterio)
4. SATELLITE DATA UNAVAILABLE (never fabricates NDVI values; recommends manual verification)
"""
import concurrent.futures
import csv
import datetime as dt
import io
import json
import math
import os
import urllib.request
from .trend import quality, analyse_trend

STAC = "https://earth-search.aws.element84.com/v1/search"
CLEAR_SCL = (4, 5, 6)  # vegetation, bare soil, water
CLOUD_CONTEXT_SCL = (3, 7, 8, 9, 10)  # shadow, unclassified/low-prob cloud, med/high cloud, cirrus
MIN_ADEQUATE_PIXELS = 9  # >=9 Sentinel-2 10m pixels (~0.09 ha) for reliable field-level sample


def derive_data_mode(sat: dict | None) -> str:
    """Derive canonical satellite data mode label consistently across UI, PDF, and CSV."""
    s = sat or {}
    explicit = s.get("data_mode")
    if explicit:
        return str(explicit)
    if s.get("unavailable"):
        return "UNAVAILABLE DATA"
    if s.get("simulated"):
        return "OFFLINE TEST DATA"
    return "LIVE SATELLITE DATA"


def scale_stac_reflectance(raw_dn, asset_meta=None, properties=None, collection="sentinel-2-l2a"):
    """Convert raw STAC raster DN to surface reflectance using collection-aware semantics.

    Returns (reflectance_float_array, valid_dn_mask). NoData pixels (DN=0 for uint16 Sentinel-2)
    are masked as NaN prior to scaling, and negative reflectances are NOT clamped to zero.
    """
    import numpy as np

    raw = np.asarray(raw_dn, dtype=float)
    rb = (asset_meta or {}).get("raster:bands") or [{}]
    band_info = rb[0] if isinstance(rb, list) and rb and isinstance(rb[0], dict) else {}

    nodata_raw = band_info.get("nodata", 0)
    nodata_val = 0.0 if nodata_raw is None else float(nodata_raw)
    dtype_str = str(band_info.get("data_type") or "uint16").lower()

    scale_raw = band_info.get("scale", 0.0001)
    try:
        scale_val = float(scale_raw)
        if not (math.isfinite(scale_val) and scale_val > 0.0):
            scale_val = 0.0001
    except (TypeError, ValueError):
        scale_val = 0.0001

    valid_dn = np.isfinite(raw) & (raw != nodata_val)
    if "uint16" in dtype_str and nodata_val == 0.0:
        valid_dn = valid_dn & (raw > 0.0)

    coll = (collection or "sentinel-2-l2a").strip().lower()
    if coll == "sentinel-2-l2a":
        # Earth Search v1 COGs already store offset-adjusted surface reflectance across
        # both pre-PB04 and PB>=04.00 (even when earthsearch:boa_offset_applied is False
        # or template raster:bands advertises offset=-0.1). Never double-subtract 1000.
        offset_val = 0.0
    else:
        asset_offset = band_info.get("offset")
        if asset_offset is not None:
            offset_val = float(asset_offset)
        else:
            props = properties or {}
            pb = str(props.get("s2:processing_baseline") or "")
            if pb >= "04.00" and not props.get("earthsearch:boa_offset_applied"):
                offset_val = -0.1
            else:
                offset_val = 0.0

    refl = np.full(raw.shape, np.nan, dtype=float)
    if valid_dn.any():
        refl[valid_dn] = raw[valid_dn] * scale_val + offset_val
    return refl, valid_dn


def compute_valid_ndvi(
    red_dn,
    nir_dn,
    scl,
    red_asset=None,
    nir_asset=None,
    properties=None,
    collection="sentinel-2-l2a",
    extra_mask=None,
):
    """Compute validated NDVI grid and pixel mask shared by statistics and visualizations."""
    import numpy as np

    red, valid_red_dn = scale_stac_reflectance(red_dn, asset_meta=red_asset, properties=properties, collection=collection)
    nir, valid_nir_dn = scale_stac_reflectance(nir_dn, asset_meta=nir_asset, properties=properties, collection=collection)
    scl_arr = np.asarray(scl)
    base_mask = np.ones(red.shape, dtype=bool) if extra_mask is None else np.asarray(extra_mask, dtype=bool)

    dn_ok = valid_red_dn & valid_nir_dn
    clear_scl = np.isin(scl_arr, CLEAR_SCL)
    non_neg_refl = dn_ok & np.isfinite(red) & np.isfinite(nir) & (red >= 0.0) & (nir >= 0.0)
    denom = nir + red
    denom_ok = non_neg_refl & np.isfinite(denom) & (denom > 1e-6)

    ndvi_grid = np.full(red.shape, np.nan, dtype=float)
    if denom_ok.any():
        vals = (nir[denom_ok] - red[denom_ok]) / denom[denom_ok]
        in_range = np.isfinite(vals) & (vals >= -1.0) & (vals <= 1.0)
        idx_r, idx_c = np.where(denom_ok)
        keep_r, keep_c = idx_r[in_range], idx_c[in_range]
        ndvi_grid[keep_r, keep_c] = vals[in_range]

    ok_mask = base_mask & clear_scl & denom_ok & np.isfinite(ndvi_grid)
    stats = {
        "total_px": int(base_mask.sum()),
        "valid_px": int(ok_mask.sum()),
        "nodata_px": int((base_mask & (~dn_ok)).sum()),
        "neg_refl_px": int((base_mask & dn_ok & ((red < 0.0) | (nir < 0.0))).sum()),
        "zero_denom_px": int((base_mask & non_neg_refl & (denom <= 1e-6)).sum()),
        "cloud_shadow_px": int((base_mask & dn_ok & (~clear_scl)).sum()),
    }
    return {"ndvi": ndvi_grid, "ok_mask": ok_mask, "red": red, "nir": nir, "stats": stats}


def _spatial_coverage(valid_px):
    if valid_px is None:
        return "UNKNOWN"
    if valid_px < MIN_ADEQUATE_PIXELS:
        return "LOW_SAMPLE"
    if valid_px < 25:
        return "MODERATE_SAMPLE"
    return "ADEQUATE"


def _bounds_from_location(lat, lon, polygon=None, pad_m=30.0):
    """Return (min_lon, min_lat, max_lon, max_lat) covering polygon or a buffered point."""
    dlat = pad_m / 111320.0
    dlon = pad_m / max(1e-6, 111320.0 * math.cos(math.radians(lat)))
    if polygon and len(polygon) >= 3:
        lats = [p[0] for p in polygon]
        lons = [p[1] for p in polygon]
        return (min(lons) - dlon, min(lats) - dlat, max(lons) + dlon, max(lats) + dlat)
    return (lon - dlon, lat - dlat, lon + dlon, lat + dlat)


def _leaflet_bounds(bounds_lonlat):
    """Convert (min_lon, min_lat, max_lon, max_lat) to Leaflet [[min_lat, min_lon], [max_lat, max_lon]]."""
    min_lon, min_lat, max_lon, max_lat = bounds_lonlat
    return [[round(min_lat, 7), round(min_lon, 7)], [round(max_lat, 7), round(max_lon, 7)]]


def _polygon_area_ha(polygon):
    if not polygon or len(polygon) < 3:
        return None
    lat0 = sum(p[0] for p in polygon) / len(polygon)
    lon0 = sum(p[1] for p in polygon) / len(polygon)
    cos_lat = max(1e-6, math.cos(math.radians(lat0)))
    pts = [((p[1] - lon0) * 111320.0 * cos_lat, (p[0] - lat0) * 111320.0) for p in polygon]
    area2 = sum(pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1] for i in range(len(pts)))
    return round(abs(area2) / 2.0 / 10000.0, 3)


def _valid_point(lat, lon):
    try:
        la, lo = float(lat), float(lon)
    except (TypeError, ValueError):
        return False
    return math.isfinite(la) and math.isfinite(lo) and -90.0 <= la <= 90.0 and -180.0 <= lo <= 180.0


def _geometry_summary(lat, lon, polygon=None):
    from .gps import validate_polygon

    if polygon and len(polygon) >= 3:
        chk = validate_polygon(polygon, require_polygon=True)
        if chk["ok"]:
            area_ha = chk["area_ha"]
            return {
                "mode": "polygon",
                "verified_boundary": True,
                "status_label": "Verified registered polygon",
                "area_ha": area_ha,
                "radius_m": None,
                "vertices": chk["vertices"],
                "label": f"Verified Registered Field Polygon ({area_ha} ha, {chk['vertices']} vertices; pixels outside masked out)",
            }
    if _valid_point(lat, lon):
        return {
            "mode": "30m_gps_buffer",
            "verified_boundary": False,
            "status_label": "Approximate GPS buffer",
            "area_ha": None,
            "radius_m": 30,
            "vertices": None,
            "label": f"Approximate 30 m GPS Buffer around ({float(lat):.5f}, {float(lon):.5f}) (not a verified farm boundary)",
        }
    return {
        "mode": "no_usable_geometry",
        "verified_boundary": False,
        "status_label": "No usable geometry",
        "area_ha": None,
        "radius_m": None,
        "vertices": None,
        "label": "No usable geometry (missing/invalid coordinates and farm polygon)",
    }


def _dedupe_by_date(series):
    """Merge duplicate date acquisitions by keeping highest clear_frac."""
    by_date = {}
    for s in series:
        prev = by_date.get(s["date"])
        if prev is None or s["clear_frac"] > prev["clear_frac"]:
            by_date[s["date"]] = s
    return [by_date[d] for d in sorted(by_date)]


def _lonlat_to_px(lat, lon, bounds_lonlat, size=240):
    min_lon, min_lat, max_lon, max_lat = bounds_lonlat
    x = (lon - min_lon) / max(1e-9, max_lon - min_lon) * size
    y = (max_lat - lat) / max(1e-9, max_lat - min_lat) * size
    return (x, y)


def _draw_geometry_overlay(img, bounds_lonlat, lat, lon, polygon=None):
    """Draw the exact registered polygon or 30m buffer circle aligned to bounds_lonlat."""
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    w, h = img.size
    if polygon and len(polygon) >= 3:
        pts = [_lonlat_to_px(p[0], p[1], bounds_lonlat, size=w) for p in polygon]
        draw.polygon(pts, outline=(255, 255, 255), width=2)
    else:
        cx, cy = _lonlat_to_px(lat, lon, bounds_lonlat, size=w)
        dlat = 30.0 / 111320.0
        dlon = 30.0 / max(1e-6, 111320.0 * math.cos(math.radians(lat)))
        x1, y1 = _lonlat_to_px(lat + dlat, lon - dlon, bounds_lonlat, size=w)
        x2, y2 = _lonlat_to_px(lat - dlat, lon + dlon, bounds_lonlat, size=w)
        draw.ellipse([x1, y1, x2, y2], outline=(255, 255, 255), width=2)
        draw.line([(cx - 5, cy), (cx + 5, cy)], fill=(255, 255, 255), width=2)
        draw.line([(cx, cy - 5), (cx, cy + 5)], fill=(255, 255, 255), width=2)


def _colorize_ndvi(ndvi_arr, ok_mask, out_path, bounds_lonlat=None, lat=None, lon=None, polygon=None):
    """Render a 2D NDVI array to a crisp PNG with the exact analysis geometry outline."""
    import numpy as np
    from PIL import Image, ImageDraw

    h, w = ndvi_arr.shape
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    rgb[:, :] = [148, 163, 184]  # masked cloud/shadow

    stops = [
        (-0.2, (153, 27, 27)),
        (0.15, (217, 119, 6)),
        (0.35, (234, 179, 8)),
        (0.55, (132, 204, 22)),
        (0.80, (21, 128, 61)),
    ]
    safe_nd = np.where(ok_mask & np.isfinite(ndvi_arr), ndvi_arr, 0.0)
    vals = np.clip(safe_nd, -0.2, 0.85)
    for idx in range(len(stops) - 1):
        v0, c0 = stops[idx]
        v1, c1 = stops[idx + 1]
        m = ok_mask & np.isfinite(ndvi_arr) & (vals >= v0) & (vals <= v1 if idx == len(stops) - 2 else vals < v1)
        if not m.any():
            continue
        t = (vals[m] - v0) / max(1e-6, v1 - v0)
        for ch in range(3):
            rgb[m, ch] = np.clip(c0[ch] + t * (c1[ch] - c0[ch]), 0, 255).astype(np.uint8)
    m_hi = ok_mask & np.isfinite(ndvi_arr) & (vals > stops[-1][0])
    if m_hi.any():
        rgb[m_hi] = stops[-1][1]

    img = Image.fromarray(rgb, mode="RGB").resize((240, 240), Image.Resampling.NEAREST)
    if bounds_lonlat is not None and lat is not None and lon is not None:
        _draw_geometry_overlay(img, bounds_lonlat, lat, lon, polygon=polygon)
    else:
        draw = ImageDraw.Draw(img)
        draw.ellipse([90, 90, 150, 150], outline=(255, 255, 255), width=2)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)


def _save_rgb_from_bands(red, green, blue, out_path):
    """Stretch Sentinel-2 L2A RGB surface reflectance bands cleanly without blurring native 10m pixels."""
    import numpy as np
    from PIL import Image

    stack = np.stack([red, green, blue], axis=-1).astype(float)
    valid = stack[np.isfinite(stack) & (stack > 0)]
    if valid.size >= 16:
        lo = float(np.percentile(valid, 2))
        hi = float(np.percentile(valid, 98))
    else:
        lo, hi = 0.01, 0.22
    if hi - lo < 0.05:
        lo = max(0.0, lo - 0.02)
        hi = lo + 0.18
    clean_stack = np.nan_to_num(stack, nan=lo, posinf=hi, neginf=lo)
    norm = np.clip((clean_stack - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    gamma = np.power(norm, 1.0 / 1.35)
    scaled = np.clip(gamma * 255.0, 0, 255).astype(np.uint8)
    # Use NEAREST so native 10m Sentinel-2 pixels remain sharp and match the NDVI grid
    img = Image.fromarray(scaled, mode="RGB").resize((300, 300), Image.Resampling.NEAREST)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)


def _save_rgb_from_tci(tci_arr, out_path):
    """Stretch pre-rendered 8-bit Sentinel-2 visual TCI RGB with crisp 10m pixel scaling."""
    import numpy as np
    from PIL import Image

    arr = np.transpose(tci_arr, (1, 2, 0)).astype(float)
    valid = arr[arr > 0]
    if valid.size >= 16:
        lo = float(np.percentile(valid, 2))
        hi = float(np.percentile(valid, 98))
    else:
        lo, hi = 10.0, 180.0
    if hi - lo < 30.0:
        hi = min(255.0, lo + 90.0)
    norm = np.clip((arr - lo) / max(1e-6, hi - lo), 0.0, 1.0)
    gamma = np.power(norm, 1.0 / 1.35)
    scaled = np.clip(gamma * 255.0, 0, 255).astype(np.uint8)
    img = Image.fromarray(scaled, mode="RGB").resize((300, 300), Image.Resampling.NEAREST)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    img.save(out_path)


def _acquisition_timing(selected_date, claim_date):
    """Classify selected satellite scene timing relative to claimed damage date."""
    if not selected_date or not claim_date:
        return {"timing": None, "offset_days": None, "note": None}
    try:
        sel_d = selected_date if isinstance(selected_date, dt.date) else dt.date.fromisoformat(str(selected_date)[:10])
        dmg_d = claim_date if isinstance(claim_date, dt.date) else dt.date.fromisoformat(str(claim_date)[:10])
    except ValueError:
        return {"timing": None, "offset_days": None, "note": None}
    delta = (sel_d - dmg_d).days
    if delta < 0:
        return {
            "timing": "Pre-claim",
            "offset_days": delta,
            "note": f"Pre-claim ({abs(delta)} day(s) before claim date)",
        }
    if delta == 0:
        return {
            "timing": "Claim-date",
            "offset_days": 0,
            "note": "Claim-date (same day as claim date)",
        }
    return {
        "timing": "Post-claim",
        "offset_days": delta,
        "note": f"Post-claim ({delta} day(s) after claim date)",
    }


describe_acquisition_timing = _acquisition_timing


def _select_best_observation(series, claim_date):
    """Pick the highest-quality observation closest to claim_date (preferring within +/- 30 days)."""
    usable = [s for s in series if s.get("ndvi") is not None]
    if not usable:
        return None
    rank = {"VALID": 0, "PARTIAL": 1, "UNRELIABLE": 2}

    def _key(s):
        days = abs((dt.date.fromisoformat(s["date"]) - claim_date).days)
        outside_30d = 0 if days <= 30 else 1
        return (outside_30d, rank.get(s.get("status", quality(s["clear_frac"])), 2), days)

    return min(usable, key=_key)


def _reproject_vis_to_4326(ds, vis_bounds, dst_shape=None, resampling=None, indexes=1):
    """Reproject a bounded rasterio dataset window cleanly into an EPSG:4326 north-up grid."""
    import numpy as np
    from rasterio.enums import Resampling
    from rasterio.transform import from_bounds
    from rasterio.warp import reproject, transform_bounds
    from rasterio.windows import Window, from_bounds as win_from_bounds

    if resampling is None:
        resampling = Resampling.nearest

    min_lon, min_lat, max_lon, max_lat = vis_bounds
    if dst_shape is None:
        mid_lat = 0.5 * (min_lat + max_lat)
        dlon = 10.0 / max(1e-6, 111320.0 * math.cos(math.radians(mid_lat)))
        dlat = 10.0 / 111320.0
        dst_w = max(8, min(512, int(round((max_lon - min_lon) / dlon))))
        dst_h = max(8, min(512, int(round((max_lat - min_lat) / dlat))))
    else:
        dst_h, dst_w = int(dst_shape[0]), int(dst_shape[1])

    dst_tf = from_bounds(min_lon, min_lat, max_lon, max_lat, dst_w, dst_h)

    left, bottom, right, top = transform_bounds("EPSG:4326", ds.crs, *vis_bounds)
    src_win = win_from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
    # Pad source window by 2 pixels inside raster bounds so edge rotation/reprojection stays populated
    padded = Window(
        src_win.col_off - 2,
        src_win.row_off - 2,
        src_win.width + 4,
        src_win.height + 4,
    ).intersection(Window(0, 0, ds.width, ds.height))
    if padded.width < 1 or padded.height < 1:
        raise ValueError("Visualization bounds fall outside Sentinel-2 tile extent")

    src_arr = ds.read(indexes, window=padded)
    src_tf = ds.window_transform(padded)
    src_nodata = ds.nodata if ds.nodata is not None else 0

    if isinstance(indexes, (list, tuple)):
        out = np.zeros((len(indexes), dst_h, dst_w), dtype=src_arr.dtype)
        for b in range(len(indexes)):
            reproject(
                source=src_arr[b],
                destination=out[b],
                src_transform=src_tf,
                src_crs=ds.crs,
                dst_transform=dst_tf,
                dst_crs="EPSG:4326",
                src_nodata=src_nodata,
                dst_nodata=src_nodata,
                resampling=resampling,
            )
    else:
        out = np.zeros((dst_h, dst_w), dtype=src_arr.dtype)
        reproject(
            source=src_arr,
            destination=out,
            src_transform=src_tf,
            src_crs=ds.crs,
            dst_transform=dst_tf,
            dst_crs="EPSG:4326",
            src_nodata=src_nodata,
            dst_nodata=src_nodata,
            resampling=resampling,
        )
    return out, (dst_h, dst_w), dst_tf


def _build_pixel_geometry_mask(ds, win, lat, lon, polygon=None):
    """Return a boolean mask matching the exact registered polygon or 30m circular GPS buffer."""
    import numpy as np
    from rasterio.features import geometry_mask
    from rasterio.warp import transform as warp_transform, transform_geom

    win_transform = ds.window_transform(win)
    shape = (int(win.height), int(win.width))
    if polygon and len(polygon) >= 3:
        ring = [[p[1], p[0]] for p in polygon]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        geom_ds = transform_geom("EPSG:4326", ds.crs, {"type": "Polygon", "coordinates": [ring]})
        mask = geometry_mask([geom_ds], out_shape=shape, transform=win_transform, invert=True, all_touched=False)
        if not mask.any():
            mask = geometry_mask([geom_ds], out_shape=shape, transform=win_transform, invert=True, all_touched=True)
        return mask

    rows, cols = np.indices(shape)
    xs, ys = ds.xy(rows + win.row_off, cols + win.col_off)
    lons, lats = warp_transform(ds.crs, "EPSG:4326", xs.ravel().tolist(), ys.ravel().tolist())
    lons_arr = np.asarray(lons, dtype=float).reshape(shape)
    lats_arr = np.asarray(lats, dtype=float).reshape(shape)
    dx = (lons_arr - lon) * 111320.0 * math.cos(math.radians(lat))
    dy = (lats_arr - lat) * 111320.0
    dist_m = np.hypot(dx, dy)
    mask = dist_m <= 30.0
    if not mask.any() and dist_m.size:
        mask = dist_m == dist_m.min()
    return mask


def _stac(date, lat, lon, polygon=None, ndvi_map_path=None, rgb_map_path=None, errors_out=None):
    import numpy as np
    import rasterio
    from rasterio.env import Env
    from rasterio.enums import Resampling
    from rasterio.warp import transform_bounds
    from rasterio.windows import Window, from_bounds

    d0 = date - dt.timedelta(days=75)
    d1 = min(date + dt.timedelta(days=60), dt.date.today())
    # Keep zero outer padding when polygon is provided; exact geometry mask enforces boundary
    stat_bounds = _bounds_from_location(lat, lon, polygon, pad_m=0.0 if (polygon and len(polygon) >= 3) else 30.0)
    vis_bounds = _bounds_from_location(lat, lon, polygon, pad_m=240.0)
    geom = (
        {"type": "Polygon", "coordinates": [[[p[1], p[0]] for p in polygon] + [[polygon[0][1], polygon[0][0]]]]}
        if polygon and len(polygon) >= 3
        else {"type": "Point", "coordinates": [lon, lat]}
    )
    body = {
        "collections": ["sentinel-2-l2a"],
        "intersects": geom,
        "datetime": f"{d0}T00:00:00Z/{d1}T23:59:59Z",
        "query": {"eo:cloud_cover": {"lt": 80}},
        "limit": 40,
    }
    req = urllib.request.Request(STAC, json.dumps(body).encode(), {"Content-Type": "application/json"})
    raw_items = json.load(urllib.request.urlopen(req, timeout=30))["features"]

    by_day = {}
    for it in raw_items:
        day = it["properties"]["datetime"][:10]
        cc = it["properties"].get("eo:cloud_cover", 100)
        if day not in by_day or cc < by_day[day]["properties"].get("eo:cloud_cover", 100):
            by_day[day] = it
    items = [by_day[d] for d in sorted(by_day)]

    def clipped_win(ds, bounds):
        left, bottom, right, top = transform_bounds("EPSG:4326", ds.crs, *bounds)
        w = from_bounds(left, bottom, right, top, ds.transform).round_offsets().round_lengths()
        return w.intersection(Window(0, 0, ds.width, ds.height))

    ctx_bounds = _bounds_from_location(lat, lon, polygon, pad_m=150.0)
    tile_errors = []

    def read_one(it):
        try:
            a, p = it["assets"], it["properties"]
            coll = it.get("collection", "sentinel-2-l2a")
            with Env(
                GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                GDAL_HTTP_CONNECTTIMEOUT="15",
                GDAL_HTTP_TIMEOUT="90",
                GDAL_HTTP_MAX_RETRY="2",
                GDAL_HTTP_RETRY_DELAY="1",
                CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
            ):
                with rasterio.open(a["red"]["href"]) as r_, rasterio.open(a["nir"]["href"]) as n_, rasterio.open(a["scl"]["href"]) as s_:
                    w_red = clipped_win(r_, stat_bounds)
                    if w_red.width < 1 or w_red.height < 1:
                        return None
                    geom_mask = _build_pixel_geometry_mask(r_, w_red, lat, lon, polygon=polygon)
                    if not geom_mask.any():
                        return None
                    red_raw = r_.read(1, window=w_red)
                    nir_raw = n_.read(1, window=clipped_win(n_, stat_bounds), out_shape=red_raw.shape, resampling=Resampling.nearest)
                    scl = s_.read(1, window=clipped_win(s_, stat_bounds), out_shape=red_raw.shape, resampling=Resampling.nearest)
                    ctx_scl = s_.read(1, window=clipped_win(s_, ctx_bounds))

            calc = compute_valid_ndvi(
                red_raw,
                nir_raw,
                scl,
                red_asset=a.get("red"),
                nir_asset=a.get("nir"),
                properties=p,
                collection=coll,
                extra_mask=geom_mask,
            )
            ok = calc["ok_mask"]
            st = calc["stats"]
            total_geom_px = st["total_px"]
            valid_geom_px = st["valid_px"]
            if valid_geom_px == 0:
                return None

            ndvi_px = calc["ndvi"][ok]
            red_px = calc["red"][ok]
            clear_frac = round(valid_geom_px / max(1, total_geom_px), 2)

            scl_poly = scl[geom_mask]
            u_vals, u_cnts = np.unique(scl_poly, return_counts=True)
            scl_counts = {int(k): int(v) for k, v in zip(u_vals, u_cnts)}
            scl_ok = scl[ok]
            all_scl5 = bool(scl_ok.size > 0 and np.all(scl_ok == 5))

            ctx_valid = ctx_scl[ctx_scl > 0]
            nearby_cloud_frac = round(float(np.isin(ctx_valid, CLOUD_CONTEXT_SCL).mean()), 2) if ctx_valid.size else 0.0
            mean_red = round(float(np.mean(red_px)), 3)

            obs_flag = None
            obs_note = None
            if all_scl5 and (nearby_cloud_frac >= 0.25 or mean_red >= 0.28):
                obs_flag = "POSSIBLE_HAZE_OR_BARE_SOIL"
                obs_note = (
                    f"All {valid_geom_px} valid pixel(s) classified SCL=5 (non-vegetated) with high Red reflectance "
                    f"({mean_red}) and {round(nearby_cloud_frac * 100)}% nearby cloud/unclassified pixels; "
                    "may reflect thin cloud/haze contamination or bare/bright soil rather than crop loss."
                )

            return {
                "date": p["datetime"][:10],
                "scene_id": it.get("id"),
                "collection": coll,
                "ndvi": round(float(np.mean(ndvi_px)), 3),
                "min_ndvi": round(float(np.min(ndvi_px)), 3),
                "max_ndvi": round(float(np.max(ndvi_px)), 3),
                "mean_red": mean_red,
                "clear_frac": clear_frac,
                "valid_pixel_count": valid_geom_px,
                "total_pixel_count": total_geom_px,
                "nodata_pixel_count": st["nodata_px"],
                "negative_reflectance_pixel_count": st["neg_refl_px"],
                "zero_denom_pixel_count": st["zero_denom_px"],
                "scl_counts": scl_counts,
                "nearby_cloud_frac": nearby_cloud_frac,
                "observation_flag": obs_flag,
                "observation_note": obs_note,
                "cloud_pct": round(float(p.get("eo:cloud_cover", (1.0 - clear_frac) * 100)), 1),
                "_item": it,
            }
        except Exception as exc:
            tile_errors.append(f"{it.get('id', '?')}: {type(exc).__name__}: {str(exc)[:100]}")
            return None

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        raw_series = [r for r in pool.map(read_one, items) if r is not None]

    if not raw_series and items and tile_errors:
        raise RuntimeError(
            f"{len(items)} STAC candidate scene(s) found, but Sentinel-2 COG raster reads failed/timed out ({tile_errors[0]})"
        )

    series = _dedupe_by_date(raw_series)
    if (ndvi_map_path or rgb_map_path) and series:
        for s in series:
            s["status"] = quality(s["clear_frac"])
        best = _select_best_observation(series, date)
        if best and "_item" in best:
            try:
                it = best["_item"]
                a, p = it["assets"], it["properties"]
                coll = it.get("collection", "sentinel-2-l2a")
                with Env(
                    GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
                    GDAL_HTTP_TIMEOUT="15",
                    GDAL_HTTP_MAX_RETRY="1",
                    CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif,.tiff",
                ):
                    with rasterio.open(a["red"]["href"]) as r_, rasterio.open(a["nir"]["href"]) as n_, rasterio.open(a["scl"]["href"]) as s_:
                        red_raw, vis_shape, _ = _reproject_vis_to_4326(r_, vis_bounds, resampling=Resampling.nearest, indexes=1)
                        nir_raw, _, _ = _reproject_vis_to_4326(n_, vis_bounds, dst_shape=vis_shape, resampling=Resampling.nearest, indexes=1)
                        scl, _, _ = _reproject_vis_to_4326(s_, vis_bounds, dst_shape=vis_shape, resampling=Resampling.nearest, indexes=1)
                        vis_calc = compute_valid_ndvi(
                            red_raw,
                            nir_raw,
                            scl,
                            red_asset=a.get("red"),
                            nir_asset=a.get("nir"),
                            properties=p,
                            collection=coll,
                        )
                        ok = vis_calc["ok_mask"]
                        nd_grid = vis_calc["ndvi"]
                        red = vis_calc["red"]
                        if ndvi_map_path:
                            _colorize_ndvi(
                                nd_grid, ok, ndvi_map_path,
                                bounds_lonlat=vis_bounds, lat=lat, lon=lon, polygon=polygon,
                            )
                        if rgb_map_path:
                            if "green" in a and "blue" in a:
                                with rasterio.open(a["green"]["href"]) as g_, rasterio.open(a["blue"]["href"]) as b_:
                                    green_raw, _, _ = _reproject_vis_to_4326(g_, vis_bounds, dst_shape=vis_shape, resampling=Resampling.nearest, indexes=1)
                                    blue_raw, _, _ = _reproject_vis_to_4326(b_, vis_bounds, dst_shape=vis_shape, resampling=Resampling.nearest, indexes=1)
                                    green, _ = scale_stac_reflectance(green_raw, asset_meta=a.get("green"), properties=p, collection=coll)
                                    blue, _ = scale_stac_reflectance(blue_raw, asset_meta=a.get("blue"), properties=p, collection=coll)
                                    _save_rgb_from_bands(red, green, blue, rgb_map_path)
                            elif "visual" in a:
                                with rasterio.open(a["visual"]["href"]) as v_:
                                    tci_arr, _, _ = _reproject_vis_to_4326(v_, vis_bounds, dst_shape=vis_shape, resampling=Resampling.nearest, indexes=[1, 2, 3])
                                    _save_rgb_from_tci(tci_arr, rgb_map_path)
            except Exception as exc:
                msg = f"visualization ({best.get('scene_id') or best.get('date')}): {type(exc).__name__}: {str(exc)[:140]}"
                if errors_out is not None:
                    errors_out.append(msg)
    for s in series:
        s.pop("_item", None)
    return series, "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", _leaflet_bounds(vis_bounds)


def _download_url(url, out_path):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with urllib.request.urlopen(url, timeout=30) as resp:
        with open(out_path, "wb") as fh:
            fh.write(resp.read())


def _gee(date, lat, lon, polygon=None, ndvi_map_path=None, rgb_map_path=None, errors_out=None):
    import ee
    import numpy as np

    ee.Initialize(project=os.environ["GEE_PROJECT"])
    geom = (
        ee.Geometry.Polygon([[p[1], p[0]] for p in polygon])
        if polygon and len(polygon) >= 3
        else ee.Geometry.Point([lon, lat]).buffer(30)
    )
    vis_bounds = _bounds_from_location(lat, lon, polygon, pad_m=240.0)
    vis_geom = ee.Geometry.Rectangle(list(vis_bounds))
    d0 = (date - dt.timedelta(days=75)).isoformat()
    d1 = min(date + dt.timedelta(days=60), dt.date.today()).isoformat()

    def f(img):
        clear = img.select("SCL").remap([4, 5, 6], [1, 1, 1], 0)
        nd = img.normalizedDifference(["B8", "B4"]).updateMask(clear)
        reducer = ee.Reducer.mean().combine(ee.Reducer.minMax(), "", True).combine(ee.Reducer.count(), "", True)
        st = nd.reduceRegion(reducer, geom, 10)
        tot = clear.reduceRegion(ee.Reducer.count(), geom, 10).get("remapped")
        cf = clear.reduceRegion(ee.Reducer.mean(), geom, 10).get("remapped")
        return ee.Feature(None, {
            "ee_id": img.id(),
            "date": img.date().format("YYYY-MM-dd"),
            "ndvi": st.get("nd_mean"),
            "min_ndvi": st.get("nd_min"),
            "max_ndvi": st.get("nd_max"),
            "valid_px": st.get("nd_count"),
            "total_px": tot,
            "clear": cf,
            "cloud_pct": img.get("CLOUDY_PIXEL_PERCENTAGE"),
        })

    col = ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED").filterBounds(geom).filterDate(d0, d1)
    s = []
    for r in col.map(f).getInfo()["features"]:
        pr = r["properties"]
        if pr.get("ndvi") is None or pr.get("clear") is None:
            continue
        cf = round(pr["clear"], 2)
        s.append({
            "date": pr["date"],
            "scene_id": pr.get("ee_id"),
            "collection": "COPERNICUS/S2_SR_HARMONIZED",
            "ndvi": round(pr["ndvi"], 3),
            "min_ndvi": round(pr["min_ndvi"], 3) if pr.get("min_ndvi") is not None else round(pr["ndvi"], 3),
            "max_ndvi": round(pr["max_ndvi"], 3) if pr.get("max_ndvi") is not None else round(pr["ndvi"], 3),
            "clear_frac": cf,
            "valid_pixel_count": int(pr["valid_px"]) if pr.get("valid_px") is not None else None,
            "total_pixel_count": int(pr["total_px"]) if pr.get("total_px") is not None else None,
            "cloud_pct": round(float(pr["cloud_pct"]), 1) if pr.get("cloud_pct") is not None else round((1.0 - cf) * 100, 1),
            "_ee_id": pr.get("ee_id"),
        })
    series = _dedupe_by_date(s)
    if (ndvi_map_path or rgb_map_path) and series:
        for item in series:
            item["status"] = quality(item["clear_frac"])
        best = _select_best_observation(series, date)
        if best and best.get("_ee_id"):
            try:
                best_img = ee.Image(f"COPERNICUS/S2_SR_HARMONIZED/{best['_ee_id']}")
                if ndvi_map_path:
                    clear = best_img.select("SCL").remap([4, 5, 6], [1, 1, 1], 0).rename("clear")
                    nd = best_img.normalizedDifference(["B8", "B4"]).rename("nd")
                    try:
                        patch = nd.addBands(clear).reproject("EPSG:4326", None, 10).sampleRectangle(region=vis_geom, defaultValue=-9999).getInfo()["properties"]
                        nd_arr = np.asarray(patch["nd"], dtype=float)
                        cl_arr = np.asarray(patch["clear"], dtype=float)
                        ok_mask = (cl_arr == 1) & (nd_arr > -999)
                        _colorize_ndvi(
                            np.where(nd_arr > -999, nd_arr, 0.0), ok_mask, ndvi_map_path,
                            bounds_lonlat=vis_bounds, lat=lat, lon=lon, polygon=polygon,
                        )
                    except Exception:
                        thumb_url = nd.updateMask(clear).visualize(
                            min=-0.2, max=0.85, palette=["#991b1b", "#d97706", "#eab308", "#84cc16", "#15803d"]
                        ).getThumbURL({"region": vis_geom, "dimensions": 240, "format": "png"})
                        _download_url(thumb_url, ndvi_map_path)
                if rgb_map_path:
                    try:
                        rgb_patch = best_img.select(["B4", "B3", "B2"]).divide(10000.0).reproject("EPSG:4326", None, 10).sampleRectangle(region=vis_geom, defaultValue=-1).getInfo()["properties"]
                        r_arr = np.maximum(0.0, np.asarray(rgb_patch["B4"], dtype=float))
                        g_arr = np.maximum(0.0, np.asarray(rgb_patch["B3"], dtype=float))
                        b_arr = np.maximum(0.0, np.asarray(rgb_patch["B2"], dtype=float))
                        _save_rgb_from_bands(r_arr, g_arr, b_arr, rgb_map_path)
                    except Exception:
                        rgb_url = best_img.select(["B4", "B3", "B2"]).visualize(min=200, max=2200, gamma=1.35).getThumbURL(
                            {"region": vis_geom, "dimensions": 240, "format": "png"}
                        )
                        _download_url(rgb_url, rgb_map_path)
            except Exception as exc:
                msg = f"visualization ({best.get('_ee_id') or best.get('date')}): {type(exc).__name__}: {str(exc)[:140]}"
                if errors_out is not None:
                    errors_out.append(msg)
    for item in series:
        item.pop("_ee_id", None)
    return series, "Google Earth Engine (COPERNICUS/S2_SR_HARMONIZED)", "COPERNICUS/S2_SR_HARMONIZED", _leaflet_bounds(vis_bounds)


def parse_csv_series(csv_text):
    """Parse an exported CSV containing date, ndvi, and optional clear_frac columns."""
    reader = csv.DictReader(io.StringIO(csv_text.strip()))
    if not reader.fieldnames:
        raise ValueError("Empty CSV")
    cols = {c.strip().lower(): c for c in reader.fieldnames}
    d_col = cols.get("date") or cols.get("acquisition_date")
    n_col = cols.get("ndvi") or cols.get("mean_ndvi")
    c_col = cols.get("clear_frac") or cols.get("clear_fraction") or cols.get("clear")
    if not d_col or not n_col:
        raise ValueError("CSV must contain 'date' and 'ndvi' columns")
    series = []
    for row in reader:
        d_val = (row.get(d_col) or "").strip()[:10]
        if not d_val:
            continue
        dt.date.fromisoformat(d_val)
        ndvi_val = round(float(row[n_col]), 3)
        if not (math.isfinite(ndvi_val) and -1.0 <= ndvi_val <= 1.0):
            continue
        clear_val = float(row[c_col]) if c_col and row.get(c_col) not in (None, "") else 1.0
        if not math.isfinite(clear_val):
            continue
        if clear_val > 1.0:
            clear_val = clear_val / 100.0
        cf = round(max(0.0, min(1.0, clear_val)), 2)
        series.append({
            "date": d_val,
            "scene_id": None,
            "collection": "offline-csv",
            "ndvi": ndvi_val,
            "min_ndvi": ndvi_val,
            "max_ndvi": ndvi_val,
            "clear_frac": cf,
            "valid_pixel_count": None,
            "total_pixel_count": None,
            "cloud_pct": round((1.0 - cf) * 100, 1),
        })
    if not series:
        raise ValueError("No valid rows found in CSV")
    return _dedupe_by_date(series)


def _package_success(series, source, collection, data_mode, processing_status, claim_date, errors, lat, lon, polygon=None, ndvi_map_file=None, rgb_map_file=None, vis_bounds=None, crop_type=None, poly_rejected_note=None):
    from .gps import validate_polygon

    for s in series:
        s["status"] = quality(s["clear_frac"])
    best = _select_best_observation(series, claim_date)
    valid_vals = [s for s in series if s["status"] != "UNRELIABLE"]
    geom_info = _geometry_summary(lat, lon, polygon=polygon)
    valid_px_cnt = best.get("valid_pixel_count") if best else None
    total_px_cnt = best.get("total_pixel_count") if best else None
    spatial_cov = _spatial_coverage(valid_px_cnt)
    low_spatial = valid_px_cnt is not None and valid_px_cnt < MIN_ADEQUATE_PIXELS
    warnings = []
    if poly_rejected_note:
        warnings.append(poly_rejected_note)
    if polygon and len(polygon) >= 3:
        poly_chk = validate_polygon(polygon)
        for pw in poly_chk.get("errors", []) + poly_chk.get("warnings", []):
            if pw not in warnings and not (low_spatial and "fewer than 9" in pw.lower()):
                warnings.append(pw)
    if low_spatial:
        area_note = f" inside the {geom_info['area_ha']} ha polygon" if geom_info.get("area_ha") else ""
        warnings.append(
            f"Very low spatial coverage: only {valid_px_cnt} valid 10 m Sentinel-2 pixel(s){area_note} "
            f"(recommended minimum >= {MIN_ADEQUATE_PIXELS} pixels / ~0.09 ha). "
            "100% cloud-free pixel validity does not guarantee adequate spatial coverage due to mixed boundary pixels; manual verification required."
        )
    if len(valid_vals) <= 1:
        warnings.append("Single valid observation or insufficient dates: no temporal NDVI trend generated.")
    if best:
        days_diff = abs((dt.date.fromisoformat(best["date"]) - claim_date).days)
        if days_diff > 30:
            warnings.append(f"No usable cloud-free scene within +/- 30 days of claim date; closest usable scene is {days_diff} days away ({best['date']}).")
        if best["status"] != "VALID":
            warnings.append(f"Selected image ({best['date']}) is {best['status']} due to cloud/shadow cover.")
        neg_cnt = best.get("negative_reflectance_pixel_count") or 0
        nd_cnt = best.get("nodata_pixel_count") or 0
        if neg_cnt or nd_cnt:
            warnings.append(
                f"Selected scene masked {nd_cnt} NoData and {neg_cnt} physically invalid negative reflectance pixel(s) prior to NDVI calculation."
            )
    flagged_obs = [s for s in series if s.get("observation_flag") == "POSSIBLE_HAZE_OR_BARE_SOIL"]
    if flagged_obs:
        dates_lbl = ", ".join(s["date"] for s in flagged_obs[:4])
        warnings.append(
            f"Observation quality caution ({dates_lbl}): SCL=5 (non-vegetated) pixels coincided with bright reflectance or nearby clouds/haze; "
            "retained in time series, but single-date drops on these dates are uncertain."
        )
    if not geom_info["verified_boundary"]:
        warnings.append("Using approximate 30 m GPS buffer (not a verified farm boundary).")
    warnings.append("NDVI indicates vegetation condition only; it cannot independently confirm damage cause or fraud.")

    if collection == "offline-csv":
        refl_pipeline = "offline_csv"
    elif "HARMONIZED" in str(collection or ""):
        refl_pipeline = "gee_harmonized"
    else:
        refl_pipeline = "stac_v2_boa_fixed"

    trend_res = analyse_trend(series, claim_date.isoformat(), crop_type=crop_type)
    timing_info = _acquisition_timing(best["date"] if best else None, claim_date)
    if best and timing_info["timing"] == "Pre-claim":
        warnings.append(
            f"Selected headline imagery ({best['date']}) is Pre-claim ({abs(timing_info['offset_days'])} day(s) before claimed damage date {claim_date.isoformat()}); "
            "review post-claim dates in the time series to confirm vegetation change after the event."
        )
    excl_low_px = int(trend_res.get("excluded_low_pixel_count") or 0)
    if excl_low_px > 0 and not low_spatial:
        warnings.append(
            f"{excl_low_px} observation(s) were excluded from temporal NDVI trend math due to fewer than {MIN_ADEQUATE_PIXELS} valid 10 m pixels."
        )
    return {
        "source": source,
        "collection": collection,
        "data_mode": data_mode,
        "processing_status": processing_status,
        "reflectance_pipeline": refl_pipeline,
        "simulated": False,
        "unavailable": False,
        "analysis_area_mode": geom_info["mode"],
        "analysis_geometry": geom_info,
        "selected_scene_id": best.get("scene_id") if best else None,
        "selected_date": best["date"] if best else None,
        "selected_date_timing": timing_info["timing"],
        "selected_date_offset_days": timing_info["offset_days"],
        "selected_date_timing_note": timing_info["note"],
        "selected_quality": best["status"] if best else "UNAVAILABLE",
        "selected_clear_frac": best.get("clear_frac") if best else None,
        "selected_valid_pixel_pct": round(best["clear_frac"] * 100, 1) if best and best.get("clear_frac") is not None else None,
        "selected_valid_pixel_count": valid_px_cnt,
        "selected_total_pixel_count": total_px_cnt,
        "spatial_coverage": spatial_cov,
        "low_spatial_coverage": low_spatial,
        "min_adequate_pixels": MIN_ADEQUATE_PIXELS,
        "trend_excluded_low_pixel_count": excl_low_px,
        "cloud_pct": best.get("cloud_pct") if best else None,
        "mean_ndvi": best.get("ndvi") if best else None,
        "min_ndvi": best.get("min_ndvi") if best else None,
        "max_ndvi": best.get("max_ndvi") if best else None,
        "ndvi_map_file": os.path.basename(ndvi_map_file) if ndvi_map_file and os.path.exists(ndvi_map_file) else None,
        "rgb_map_file": os.path.basename(rgb_map_file) if rgb_map_file and os.path.exists(rgb_map_file) else None,
        "vis_crs": "EPSG:4326" if (ndvi_map_file or rgb_map_file or vis_bounds) else None,
        "vis_bounds": vis_bounds or _leaflet_bounds(_bounds_from_location(lat, lon, polygon, pad_m=240.0)),
        "series": series,
        "valid_observation_count": len(valid_vals),
        "trend": trend_res,
        "warnings": warnings,
        "errors": errors,
    }


def get_claim_satellite_evidence(claim_date, lat, lon, polygon=None, csv_text=None, ndvi_map_path=None, rgb_map_path=None, crop_type=None):
    """Fetch satellite NDVI time series, apply SCL quality status, and compute NDVI statistics."""
    from .gps import validate_polygon

    if isinstance(claim_date, str):
        claim_date = dt.date.fromisoformat(claim_date)
    errors = []

    usable_polygon = None
    poly_rejected_note = None
    if polygon is not None and len(polygon) > 0:
        poly_chk = validate_polygon(polygon, require_polygon=True)
        if poly_chk["ok"]:
            usable_polygon = polygon
        else:
            poly_rejected_note = (
                "Provided polygon could not be used as a verified farm boundary ("
                + "; ".join(poly_chk["errors"])
                + "); fell back to approximate 30 m GPS buffer instead of analyzing an unverified or city-scale region."
            )

    if csv_text and csv_text.strip():
        try:
            series = parse_csv_series(csv_text)
            return _package_success(
                series,
                "Uploaded GEE/Satellite CSV (Offline Test Data)",
                "offline-csv",
                "OFFLINE TEST DATA",
                "OFFLINE_TEST_CSV",
                claim_date,
                errors,
                lat,
                lon,
                polygon=usable_polygon,
                crop_type=crop_type,
                poly_rejected_note=poly_rejected_note,
            )
        except Exception as e:
            errors.append(f"csv: {type(e).__name__}: {str(e)[:120]}")

    geom_info = _geometry_summary(lat, lon, polygon=usable_polygon)
    if geom_info["mode"] == "no_usable_geometry":
        no_geom_warnings = ([poly_rejected_note] if poly_rejected_note else []) + [
            "No usable geometry (missing or invalid GPS coordinates and farm polygon). Sentinel-2 imagery was not queried and no NDVI values were fabricated."
        ]
        return {
            "source": "SATELLITE DATA UNAVAILABLE",
            "collection": None,
            "data_mode": "UNAVAILABLE DATA",
            "processing_status": "NO_USABLE_GEOMETRY",
            "simulated": False,
            "unavailable": True,
            "analysis_area_mode": geom_info["mode"],
            "analysis_geometry": geom_info,
            "selected_scene_id": None,
            "selected_date": None,
            "selected_quality": "UNAVAILABLE",
            "selected_clear_frac": None,
            "selected_valid_pixel_pct": None,
            "selected_valid_pixel_count": None,
            "selected_total_pixel_count": None,
            "cloud_pct": None,
            "mean_ndvi": None,
            "min_ndvi": None,
            "max_ndvi": None,
            "ndvi_map_file": None,
            "rgb_map_file": None,
            "vis_bounds": None,
            "series": [],
            "valid_observation_count": 0,
            "trend": {
                "status": "UNAVAILABLE",
                "baseline": None,
                "significant_drop": None,
                "persistent_drop": None,
                "worst_drop_pct": None,
                "n_before": 0,
                "n_after": 0,
                "reason": "No usable field geometry or GPS coordinates were available.",
            },
            "warnings": no_geom_warnings,
            "errors": errors,
        }

    for name, fn in (("gee", _gee if os.environ.get("GEE_PROJECT") else None), ("stac", _stac)):
        if not fn:
            continue
        try:
            series, source, collection, vis_bounds = fn(
                claim_date, lat, lon, polygon=usable_polygon, ndvi_map_path=ndvi_map_path, rgb_map_path=rgb_map_path, errors_out=errors
            )
            if series:
                return _package_success(
                    series,
                    source,
                    collection,
                    "LIVE SATELLITE DATA",
                    "PROCESSED_OK",
                    claim_date,
                    errors,
                    lat,
                    lon,
                    polygon=usable_polygon,
                    ndvi_map_file=ndvi_map_path,
                    rgb_map_file=rgb_map_path,
                    vis_bounds=vis_bounds,
                    crop_type=crop_type,
                    poly_rejected_note=poly_rejected_note,
                )
            errors.append(f"{name}: no usable cloud-free images in search window")
        except Exception as e:
            errors.append(f"{name}: {type(e).__name__}: {str(e)[:160]}")

    unavail_warnings = ([poly_rejected_note] if poly_rejected_note else []) + [
        "SATELLITE DATA UNAVAILABLE (offline, authentication required, or no usable cloud-free scenes). "
        "No NDVI values were fabricated; manual verification is recommended."
    ]
    return {
        "source": "SATELLITE DATA UNAVAILABLE",
        "collection": None,
        "data_mode": "UNAVAILABLE DATA",
        "processing_status": "UNAVAILABLE",
        "simulated": False,
        "unavailable": True,
        "analysis_area_mode": geom_info["mode"],
        "analysis_geometry": geom_info,
        "selected_scene_id": None,
        "selected_date": None,
        "selected_quality": "UNAVAILABLE",
        "selected_clear_frac": None,
        "selected_valid_pixel_pct": None,
        "selected_valid_pixel_count": None,
        "selected_total_pixel_count": None,
        "cloud_pct": None,
        "mean_ndvi": None,
        "min_ndvi": None,
        "max_ndvi": None,
        "ndvi_map_file": None,
        "rgb_map_file": None,
        "vis_bounds": None,
        "series": [],
        "valid_observation_count": 0,
        "trend": {
            "status": "UNAVAILABLE",
            "baseline": None,
            "significant_drop": None,
            "persistent_drop": None,
            "worst_drop_pct": None,
            "n_before": 0,
            "n_after": 0,
            "reason": "No usable Sentinel-2 observations could be retrieved.",
        },
        "warnings": unavail_warnings,
        "errors": errors,
    }


# Name kept from the CropVerify document so the team's own module can replace this one.
prepare_satellite_evidence = get_claim_satellite_evidence

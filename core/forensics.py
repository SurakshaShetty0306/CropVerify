"""Photo forensics: EXIF, capture-date checks, ELA, 4x4 Regional ELA, SHA-256, pHash/dHash, provenance hints, and optional CNN screen."""
import datetime as dt
import hashlib
import io
import math
import re
import numpy as np
from PIL import Image, ImageChops, ImageDraw, ImageOps
from . import cnn_detector

AI_TAGS = (
    "midjourney", "dall-e", "dall·e", "stable diffusion", "firefly", "openai",
    "dreamstudio", "leonardo", "gemini", "imagen", "comfyui", "automatic1111", "flux", "ideogram",
    "chatgpt", "gpt-4o", "trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia",
    "compositewithalgorithmicmedia",
    "made with google ai", "bing image", "copilot", "craiyon", "nightcafe", "krea", "grok",
)
STOCK_TAGS = (
    "shutterstock", "getty", "unsplash", "istock", "alamy", "pexels",
    "adobe stock", "pixabay", "dreamstime", "123rf", "depositphotos", "vecteezy",
)
EDIT_TAGS = ("photoshop", "gimp", "lightroom", "snapseed", "canva", "pixlr", "picsart", "paint.net")
AI_SIZES = {
    (512, 512), (768, 768), (1024, 1024), (1024, 1792), (1792, 1024),
    (1344, 768), (768, 1344), (1024, 1536), (1536, 1024), (1408, 768), (768, 1408),
    (896, 1152), (1152, 896), (1200, 1200), (2048, 2048),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def dhash(img: Image.Image) -> int:
    px = list(img.convert("L").resize((9, 8)).getdata())
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | int(px[r * 9 + c] > px[r * 9 + c + 1])
    return bits


def phash(img: Image.Image) -> int:
    """64-bit DCT perceptual hash (pHash) invariant to resizing and minor recompression."""
    arr = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=float)
    n = 32
    k = np.arange(n)[:, None]
    x = np.arange(n)[None, :]
    dct_mat = np.cos(np.pi * (2 * x + 1) * k / (2.0 * n))
    dct = dct_mat @ arr @ dct_mat.T
    low = dct[:8, :8].flatten()
    med = float(np.median(low[1:]))
    bits = 0
    for v in low:
        bits = (bits << 1) | int(v > med)
    return bits


def hamming(a: int, b: int) -> int:
    return bin(a ^ b).count("1")


def _safe_hash_int(val):
    """Parse stored 64-bit decimal (or hex) hash safely; return None if missing or malformed."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    s = str(val).strip()
    if not s:
        return None
    try:
        return int(s)
    except ValueError:
        try:
            return int(s, 16)
        except ValueError:
            return None


def _classify_perceptual_pair(d_dist, p_dist, mirrored: bool = False):
    """Classify a perceptual hash pair into strong match (primary/strict_fallback/mirrored) or informational single-hash match."""
    if d_dist is not None and p_dist is not None:
        min_d = min(d_dist, p_dist)
        max_d = max(d_dist, p_dist)
        if d_dist <= 6 and p_dist <= 8:
            conf = "HIGH" if (d_dist <= 3 and p_dist <= 4) else "MODERATE"
            return {
                "strength": "STRONG",
                "match_type": "MIRRORED" if mirrored else "PRIMARY",
                "method": "Mirrored (dHash + pHash)" if mirrored else "dHash + pHash",
                "confidence": conf,
                "mirrored": bool(mirrored),
                "best_distance": min_d,
                "_sort_key": (1 if mirrored else 0, 0, d_dist + p_dist, max_d),
            }
        if min_d <= 2 and max_d <= 12:
            return {
                "strength": "STRONG",
                "match_type": "MIRRORED_STRICT_FALLBACK" if mirrored else "STRICT_FALLBACK",
                "method": "Mirrored (dHash + pHash, strict fallback)" if mirrored else "dHash + pHash (strict fallback)",
                "confidence": "MODERATE",
                "mirrored": bool(mirrored),
                "best_distance": min_d,
                "_sort_key": (1 if mirrored else 0, 1, d_dist + p_dist, max_d),
            }
        if not mirrored and (d_dist <= 6 or p_dist <= 8):
            method = "dHash only" if d_dist <= 6 else "pHash only"
            single_d = d_dist if d_dist <= 6 else p_dist
            return {
                "strength": "WEAK",
                "match_type": "WEAK_SINGLE_HASH",
                "method": method,
                "confidence": "INFORMATIONAL",
                "mirrored": False,
                "best_distance": single_d,
                "_sort_key": (2, 0, single_d, max_d),
            }
        return None

    if not mirrored:
        if d_dist is not None and d_dist <= 6:
            return {
                "strength": "WEAK",
                "match_type": "WEAK_SINGLE_HASH",
                "method": "dHash only (legacy missing pHash)",
                "confidence": "INFORMATIONAL",
                "mirrored": False,
                "best_distance": d_dist,
                "_sort_key": (2, 1, d_dist, d_dist),
            }
        if p_dist is not None and p_dist <= 8:
            return {
                "strength": "WEAK",
                "match_type": "WEAK_SINGLE_HASH",
                "method": "pHash only (legacy missing dHash)",
                "confidence": "INFORMATIONAL",
                "mirrored": False,
                "best_distance": p_dist,
                "_sort_key": (2, 1, p_dist, p_dist),
            }
    return None


_EXIF_DT_RE = re.compile(
    r"^\s*(\d{4})[:\-](\d{2})[:\-](\d{2})(?:[T\s](\d{2}):(\d{2})(?::(\d{2}))?)?(?:\s*(Z|[+-]\d{2}:?\d{2}))?"
)
_TZ_OFF_RE = re.compile(r"^\s*([+-])(\d{2}):?(\d{2})\s*$")


def _norm_exif_ref(ref) -> str:
    if isinstance(ref, (bytes, bytearray)):
        ref = ref.decode("utf-8", "ignore")
    return str(ref or "").strip("\x00 \t\r\n").upper()


def _dms(v, ref):
    if not isinstance(v, (list, tuple)) or len(v) < 3:
        raise ValueError("Malformed DMS sequence")
    deg = float(v[0])
    mins = float(v[1])
    secs = float(v[2])
    if not (math.isfinite(deg) and math.isfinite(mins) and math.isfinite(secs)):
        raise ValueError("Non-finite DMS component")
    if mins < 0 or secs < 0 or mins >= 60 or secs >= 60:
        raise ValueError("Out-of-range DMS minutes/seconds")
    d = abs(deg) + mins / 60.0 + secs / 3600.0
    if deg < 0:
        d = -d
    ref_norm = _norm_exif_ref(ref)
    if ref_norm in ("S", "W"):
        return -abs(d)
    if ref_norm in ("N", "E", ""):
        return d
    raise ValueError(f"Unexpected GPS ref: {ref_norm!r}")


def _extract_gps(gps_ifd):
    if not gps_ifd:
        return None, "ABSENT"
    if 2 not in gps_ifd or 4 not in gps_ifd:
        return None, "ABSENT"
    try:
        lat_ref = _norm_exif_ref(gps_ifd.get(1, "N"))
        lon_ref = _norm_exif_ref(gps_ifd.get(3, "E"))
        if lat_ref not in ("N", "S", "") or lon_ref not in ("E", "W", ""):
            return None, "MALFORMED_GPS"
        lat = _dms(gps_ifd[2], lat_ref or "N")
        lon = _dms(gps_ifd[4], lon_ref or "E")
    except Exception:
        return None, "MALFORMED_GPS"
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None, "MALFORMED_GPS"
    if abs(lat) > 90.0 or abs(lon) > 180.0:
        return None, "MALFORMED_GPS"
    if lat == 0.0 and lon == 0.0:
        return None, "NULL_ISLAND_GPS"
    return (lat, lon), "OK"


def exif_info(img: Image.Image):
    ex = img.getexif()
    extra_text = " ".join(str(ex.get(t) or "") for t in (270, 315, 33432)).strip()
    dt_str = str(ex.get(306) or "")
    tz_offset = ""
    try:
        ex_ifd = ex.get_ifd(0x8769)
        if ex_ifd:
            orig_dt = str(ex_ifd.get(36867) or ex_ifd.get(36868) or "").strip()
            if orig_dt:
                dt_str = orig_dt
            tz_offset = str(ex_ifd.get(36881) or ex_ifd.get(36882) or ex_ifd.get(36880) or "").strip()
    except Exception:
        pass
    gps_coords, gps_status = (None, "ABSENT")
    try:
        g = ex.get_ifd(0x8825)
        gps_coords, gps_status = _extract_gps(g)
    except Exception:
        gps_coords, gps_status = (None, "MALFORMED_GPS")
    info = {
        "make": str(ex.get(271) or ""),
        "model": str(ex.get(272) or ""),
        "software": str(ex.get(305) or ""),
        "datetime": dt_str.strip(),
        "tz_offset": tz_offset,
        "extra": extra_text,
        "gps": gps_coords,
        "gps_status": gps_status,
        "has_exif": len(ex) > 0,
    }
    return info


def _parse_tz_offset(tz_str: str):
    s = (tz_str or "").strip()
    if not s:
        return None
    if s.upper() == "Z":
        return dt.timezone.utc
    m = _TZ_OFF_RE.match(s)
    if not m:
        return None
    sign = 1 if m.group(1) == "+" else -1
    hh, mm = int(m.group(2)), int(m.group(3))
    if hh > 14 or mm >= 60:
        return None
    return dt.timezone(sign * dt.timedelta(hours=hh, minutes=mm))


def _parse_exif_date(dt_str: str, tz_offset: str = ""):
    s = (dt_str or "").strip()
    if not s:
        return None, "ABSENT"
    m = _EXIF_DT_RE.match(s)
    if not m:
        return None, "MALFORMED"
    try:
        y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if m.group(4) is not None and m.group(5) is not None:
            hh, mi = int(m.group(4)), int(m.group(5))
            ss = int(m.group(6) or 0)
            dt_naive = dt.datetime(y, mo, d, hh, mi, ss)
            tz = _parse_tz_offset(m.group(7) or tz_offset)
            if tz is not None:
                return dt_naive.replace(tzinfo=tz).astimezone(dt.timezone.utc).date(), "OK"
            return dt_naive.date(), "OK"
        return dt.date(y, mo, d), "OK"
    except ValueError:
        return None, "MALFORMED"


def check_capture_date(exif_dt_str: str, damage_date=None, today=None, tz_offset: str = ""):
    """Compare EXIF capture date against claimed damage date. Missing EXIF is never penalized."""
    cap_date, dt_status = _parse_exif_date(exif_dt_str, tz_offset=tz_offset)
    if dt_status == "MALFORMED":
        return {
            "capture_date": None,
            "damage_date": str(damage_date) if damage_date else None,
            "days_from_damage": None,
            "status": "MALFORMED_TIMESTAMP",
            "flag": False,
            "note": f"EXIF capture timestamp ({(exif_dt_str or '').strip()[:32]}) is present but malformed/unparseable; inspect manually.",
        }
    if cap_date is None:
        return {
            "capture_date": None,
            "damage_date": str(damage_date) if damage_date else None,
            "days_from_damage": None,
            "status": "UNAVAILABLE",
            "flag": False,
            "note": "No EXIF capture timestamp available (common in stripped/canvas images; not proof of fraud).",
        }
    ref_today = today or dt.datetime.now(dt.timezone.utc).date()
    if cap_date > ref_today + dt.timedelta(days=1):
        return {
            "capture_date": str(cap_date),
            "damage_date": str(damage_date) if damage_date else None,
            "days_from_damage": None,
            "status": "FUTURE_TIMESTAMP",
            "flag": True,
            "note": f"EXIF capture date ({cap_date}) is in the future relative to submission date ({ref_today}).",
        }
    if not damage_date:
        return {
            "capture_date": str(cap_date),
            "damage_date": None,
            "days_from_damage": None,
            "status": "CAPTURED",
            "flag": False,
            "note": f"EXIF capture date recorded: {cap_date}.",
        }
    try:
        dmg_dt = damage_date if isinstance(damage_date, dt.date) else dt.date.fromisoformat(str(damage_date)[:10])
    except ValueError:
        return {
            "capture_date": str(cap_date),
            "damage_date": str(damage_date),
            "days_from_damage": None,
            "status": "CAPTURED",
            "flag": False,
            "note": f"EXIF capture date recorded: {cap_date}.",
        }
    delta = (cap_date - dmg_dt).days
    if delta < -30:
        return {
            "capture_date": str(cap_date),
            "damage_date": str(dmg_dt),
            "days_from_damage": delta,
            "status": "BEFORE_DAMAGE_WINDOW",
            "flag": True,
            "note": f"EXIF capture date ({cap_date}) is {abs(delta)} day(s) before claimed damage date ({dmg_dt}); inspect whether archival photo was reused.",
        }
    return {
        "capture_date": str(cap_date),
        "damage_date": str(dmg_dt),
        "days_from_damage": delta,
        "status": "PLAUSIBLE",
        "flag": False,
        "note": f"EXIF capture date ({cap_date}) is consistent with damage date window ({dmg_dt}).",
    }


def _ela_raw(img: Image.Image, quality=90):
    rgb = img.convert("RGB")
    buf = io.BytesIO()
    rgb.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    return ImageChops.difference(rgb, Image.open(buf).convert("RGB"))


def ela(img: Image.Image, quality=90):
    """Error Level Analysis: re-save as JPEG and amplify the difference. Returns (score 0-1, ELA image)."""
    diff = _ela_raw(img, quality=quality)
    g = np.sort(np.asarray(diff.convert("L"), dtype=float).ravel())
    top = g[int(len(g) * 0.99):] if len(g) else np.array([0.0])
    score = float(np.mean(top)) / 255.0
    return round(score, 3), diff.point(lambda p: min(255, p * 20))


def regional_ela(img: Image.Image, grid=4, quality=90):
    """Divide ELA difference into 4x4 = 16 regions and highlight cells needing closer inspection."""
    diff = _ela_raw(img, quality=quality).convert("L")
    arr = np.asarray(diff, dtype=float) / 255.0
    h, w = arr.shape
    cells = []
    global_mean = float(np.mean(arr)) if arr.size else 0.0
    thresh = max(0.08, global_mean * 2.2)

    for r in range(grid):
        y0, y1 = (r * h) // grid, ((r + 1) * h) // grid
        for c in range(grid):
            x0, x1 = (c * w) // grid, ((c + 1) * w) // grid
            patch = arr[y0:y1, x0:x1]
            if not patch.size:
                mean_v, peak_v = 0.0, 0.0
            else:
                flat = np.sort(patch.ravel())
                top5 = flat[int(len(flat) * 0.95):] if len(flat) >= 20 else flat
                mean_v = float(np.mean(patch))
                peak_v = float(np.mean(top5))
            flagged = peak_v >= max(0.18, thresh * 1.8) or mean_v >= thresh
            cells.append({
                "region": f"R{r + 1}C{c + 1}",
                "row": r + 1,
                "col": c + 1,
                "mean": round(mean_v, 3),
                "peak": round(peak_v, 3),
                "flagged": bool(flagged),
            })

    flagged_names = [cell["region"] for cell in cells if cell["flagged"]]
    max_score = max((cell["peak"] for cell in cells), default=0.0)
    localized_anomaly = bool(flagged_names and max_score >= max(0.18, global_mean * 2.2))
    return {
        "grid": grid,
        "total_regions": grid * grid,
        "cells": cells,
        "flagged_regions": flagged_names,
        "max_region_score": round(max_score, 3),
        "global_mean": round(global_mean, 4),
        "localized_anomaly": localized_anomaly,
    }


def render_regional_ela(ela_img: Image.Image, reg: dict) -> Image.Image:
    """Draw 4x4 grid lines and red highlight boxes for flagged ELA regions."""
    canvas = ela_img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    w, h = canvas.size
    grid = reg.get("grid", 4)
    for i in range(1, grid):
        x = (i * w) // grid
        y = (i * h) // grid
        draw.line([(x, 0), (x, h)], fill=(180, 200, 180), width=1)
        draw.line([(0, y), (w, y)], fill=(180, 200, 180), width=1)
    for cell in reg.get("cells", []):
        r, c = cell["row"] - 1, cell["col"] - 1
        x0, x1 = (c * w) // grid, ((c + 1) * w) // grid
        y0, y1 = (r * h) // grid, ((r + 1) * h) // grid
        if cell["flagged"]:
            draw.rectangle([x0 + 2, y0 + 2, x1 - 2, y1 - 2], outline=(239, 68, 68), width=3)
            draw.text((x0 + 6, y0 + 6), f"{cell['region']}*", fill=(254, 202, 202))
        else:
            draw.text((x0 + 6, y0 + 6), cell["region"], fill=(210, 225, 215))
    return canvas


def _metadata_blob(img: Image.Image, info: dict) -> str:
    return (
        " ".join(str(v) for v in img.info.values())
        + " " + info["software"]
        + " " + info["make"]
        + " " + info.get("extra", "")
    ).lower()


def provenance(img: Image.Image, info: dict, fmt: str):
    """Hints only (not proof): AI tool names, stock/web names, odd file type, AI-typical sizes."""
    blob = _metadata_blob(img, info)
    flags = []
    if any(t in blob for t in AI_TAGS):
        flags.append("ai_tool_name")
    if any(t in blob for t in STOCK_TAGS):
        flags.append("stock_or_web_name")
    if fmt not in ("JPEG", "MPO") and not info["make"]:
        flags.append("non_camera_file_type")
    if img.size in AI_SIZES and not info["make"]:
        flags.append("ai_typical_size")
    return flags


def photo_verdict(
    flags, editing_sw, ela_flag, dup, near, info, fmt,
    date_chk=None, cnn_res=None, source=None, metadata_status=None, near_mirrored=False,
):
    """Human-readable photo origin summary (supporting indicator only, not conclusive proof)."""
    if dup:
        return "Reused / duplicate photo (matches an earlier claim)"
    if near:
        if near_mirrored:
            return "Mirrored / horizontally flipped similar photo (matches an earlier claim)"
        return "Reused / duplicate photo (matches an earlier claim)"
    if "ai_tool_name" in flags:
        return "AI-generator metadata indicator detected (requires manual verification)"
    if "stock_or_web_name" in flags:
        return "Stock / downloaded web image metadata detected (requires manual verification)"
    if date_chk and date_chk.get("flag"):
        return f"EXIF capture-date mismatch indicator ({date_chk.get('capture_date')} vs claimed damage {date_chk.get('damage_date')}; verify manually)"
    if "non_camera_file_type" in flags or "ai_typical_size" in flags:
        return "Non-camera file type or AI-typical dimensions with missing camera EXIF (not standalone proof)"
    if editing_sw or ela_flag:
        return "Possible image-editing indicator detected (supporting indicator only)"
    cnn_note = "; supporting CNN screen flagged for manual review" if (cnn_res and cnn_res.get("flagged")) else ""
    if info["make"] or (info["datetime"] and (not date_chk or date_chk.get("status") != "MALFORMED_TIMESTAMP")):
        return f"Camera EXIF present ({fmt or 'image'}); no AI or editing tags detected{cnn_note}"
    if source == "live":
        return f"Live browser camera capture (HTML5 canvas strips EXIF headers by default; not proof of manipulation){cnn_note}"
    if metadata_status == "MALFORMED":
        return f"Malformed EXIF metadata detected — inspect manually (not proof of manipulation){cnn_note}"
    return f"Missing camera EXIF metadata — flagged for manual review (not proof of manipulation){cnn_note}"


def _ela_interpretation(sc, ela_flag, reg_ela):
    localized = reg_ela.get("localized_anomaly")
    flagged = reg_ela.get("flagged_regions", [])
    if ela_flag and localized:
        return "Elevated global ELA with localized regional hotspot contrast (supporting indicator for inspection; JPEG compression artifacts alone do not establish fraud)."
    if ela_flag:
        return "Elevated global ELA without isolated hotspot contrast (often caused by low-quality JPEG saving or uniform recompression; not proof of manipulation)."
    if flagged:
        return "Normal global ELA with localized compression-difference zone(s) highlighted for officer review."
    return "No strong JPEG recompression anomaly detected."


def _apply_exif_orientation(img: Image.Image) -> Image.Image:
    try:
        transposed = ImageOps.exif_transpose(img)
        return transposed if transposed is not None else img
    except Exception:
        return img


def analyse(
    data: bytes,
    known=(),
    damage_date=None,
    run_cnn=True,
    return_overlay: bool = False,
    source: str | None = None,
    farmer_id: str | None = None,
):
    """known = list of {'id','sha','dhash','phash', ...} from earlier claims.

    Returns (report dict, ELA image) by default, or (report dict, ELA image, tamper_overlay_img_or_None)
    when return_overlay=True.
    """
    img = Image.open(io.BytesIO(data))
    img.load()
    fmt = img.format or ""
    info = exif_info(img)
    flags = provenance(img, info, fmt)
    blob = _metadata_blob(img, info)
    c2pa_digital_capture = (
        ("digitalsourcetype" in blob)
        and ("digitalcapture" in blob or "digital capture" in blob)
        and ("trainedalgorithmicmedia" not in blob)
    )
    oriented_img = _apply_exif_orientation(img)

    date_chk = check_capture_date(info.get("datetime", ""), damage_date=damage_date, tz_offset=info.get("tz_offset", ""))
    sc, ela_img = ela(oriented_img)
    reg_ela = regional_ela(oriented_img)
    sha = sha256(data)
    dh = dhash(oriented_img)
    ph = phash(oriented_img)
    flipped_img = ImageOps.mirror(oriented_img)
    dh_flip = dhash(flipped_img)
    ph_flip = phash(flipped_img)
    dup_entry = next((k for k in known if k.get("sha") == sha), None)
    dup = dup_entry["id"] if dup_entry else None
    dup_same_farmer = bool(
        dup_entry and (dup_entry.get("same_farmer") or (farmer_id and dup_entry.get("farmer_id") == farmer_id))
    )
    dup_prior_status = dup_entry.get("workflow_status") if dup_entry else None
    near_matches = []
    weak_matches = []
    for k in known:
        if k.get("sha") == sha:
            continue
        k_dh = _safe_hash_int(k.get("dhash"))
        k_ph = _safe_hash_int(k.get("phash"))
        d_dist = hamming(k_dh, dh) if k_dh is not None else None
        p_dist = hamming(k_ph, ph) if k_ph is not None else None
        sf = bool(k.get("same_farmer") or (farmer_id and k.get("farmer_id") == farmer_id))

        cls = _classify_perceptual_pair(d_dist, p_dist, mirrored=False)
        if cls and cls["strength"] == "STRONG":
            near_matches.append({
                "claim_id": k["id"],
                "method": cls["method"],
                "match_type": cls["match_type"],
                "mirrored": False,
                "dhash_distance": d_dist,
                "phash_distance": p_dist,
                "best_distance": cls["best_distance"],
                "confidence": cls["confidence"],
                "same_farmer": sf,
                "prior_status": k.get("workflow_status"),
                "_sort_key": cls["_sort_key"],
            })
            continue

        d_flip_dist = hamming(k_dh, dh_flip) if k_dh is not None else None
        p_flip_dist = hamming(k_ph, ph_flip) if k_ph is not None else None
        m_cls = _classify_perceptual_pair(d_flip_dist, p_flip_dist, mirrored=True)
        if m_cls and m_cls["strength"] == "STRONG":
            near_matches.append({
                "claim_id": k["id"],
                "method": m_cls["method"],
                "match_type": m_cls["match_type"],
                "mirrored": True,
                "dhash_distance": d_flip_dist,
                "phash_distance": p_flip_dist,
                "best_distance": m_cls["best_distance"],
                "confidence": m_cls["confidence"],
                "same_farmer": sf,
                "prior_status": k.get("workflow_status"),
                "_sort_key": m_cls["_sort_key"],
            })
            continue

        if cls and cls["strength"] == "WEAK":
            weak_matches.append({
                "claim_id": k["id"],
                "method": cls["method"],
                "match_type": cls["match_type"],
                "mirrored": False,
                "dhash_distance": d_dist,
                "phash_distance": p_dist,
                "best_distance": cls["best_distance"],
                "confidence": cls["confidence"],
                "same_farmer": sf,
                "prior_status": k.get("workflow_status"),
                "_sort_key": cls["_sort_key"],
            })

    near_matches.sort(key=lambda m: m["_sort_key"])
    weak_matches.sort(key=lambda m: m["_sort_key"])
    for m in near_matches:
        m.pop("_sort_key", None)
    for m in weak_matches:
        m.pop("_sort_key", None)

    top_near = near_matches[0] if near_matches else None
    top_mirrored = next((m for m in near_matches if m.get("mirrored")), None)
    near = top_near["claim_id"] if top_near else None
    near_method = top_near["method"] if top_near else None
    near_conf = top_near["confidence"] if top_near else None
    near_match_type = top_near["match_type"] if top_near else None
    near_is_mirrored = bool(top_near and top_near.get("mirrored"))
    near_same_farmer = top_near["same_farmer"] if top_near else False
    near_prior_status = top_near.get("prior_status") if top_near else None
    near_dist = {"dhash": top_near["dhash_distance"], "phash": top_near["phash_distance"]} if top_near else None

    editing_sw = any(t in info["software"].lower() for t in EDIT_TAGS)
    ai_tool_in_software = any(t in info["software"].lower() for t in AI_TAGS)
    ela_flag = sc > 0.25
    tamper_overlay = None
    if run_cnn:
        cnn_res = cnn_detector.predict(oriented_img, return_mask=bool(return_overlay))
        mask_arr = cnn_res.pop("mask_array", None)
        if return_overlay and mask_arr is not None:
            tamper_overlay = cnn_detector.render_tamper_overlay(
                oriented_img, mask_arr, mask_thresh=float(cnn_res.get("mask_threshold") or 0.50)
            )
    else:
        cnn_res = {
            "status": "SKIPPED",
            "prediction": None,
            "flagged": False,
            "raw_score": None,
            "calibrated_score": None,
            "is_calibrated": False,
            "decision_threshold": None,
            "confidence_band": None,
            "localization_available": False,
            "tampered_area_pct": None,
            "mask_peak_prob": None,
            "model_name": "ForensicUNetResNet18",
            "trained_dataset": None,
            "note": "CNN screening skipped for this invocation.",
            "disclaimer": "Supporting CNN screening indicator only.",
        }

    reverse_search = {
        "external_status": "PENDING_EXTERNAL_AUTH",
        "external_provider": None,
        "internal_cross_claim_status": "ACTIVE (SHA-256 + dHash + pHash across stored claims)",
        "note": (
            "External web reverse-image search is not enabled pending authenticated provider setup "
            "and farmer photo privacy controls; internal cross-claim deduplication remains active."
        ),
    }

    if info["gps_status"] == "MALFORMED_GPS" or date_chk.get("status") == "MALFORMED_TIMESTAMP":
        metadata_status = "MALFORMED"
    elif source == "live" and not info["has_exif"]:
        metadata_status = "CANVAS_STRIPPED_LIVE"
    elif not info["has_exif"]:
        metadata_status = "ABSENT"
    elif not info["make"] and not info["datetime"]:
        metadata_status = "PARTIAL"
    else:
        metadata_status = "PRESENT"

    missing_meta = not info["make"] and not info["datetime"]

    report = {
        "format": fmt,
        "size": list(oriented_img.size),
        "exif": {**info, "gps": list(info["gps"]) if info["gps"] else None},
        "capture_date_check": date_chk,
        "editing_software": editing_sw,
        "missing_metadata": missing_meta,
        "metadata_status": metadata_status,
        "c2pa_digital_capture": c2pa_digital_capture,
        "editing_software_name": info["software"] if editing_sw else None,
        "ai_tool_in_software": ai_tool_in_software,
        "ela_score": sc,
        "ela_flag": ela_flag,
        "ela_interpretation": _ela_interpretation(sc, ela_flag, reg_ela),
        "regional_ela": reg_ela,
        "sha256": sha,
        "exact_duplicate_confidence": "HIGH (Exact SHA-256 byte match)" if dup else None,
        "dhash": str(dh),
        "dhash_hex": f"{dh:016x}",
        "phash": str(ph),
        "phash_hex": f"{ph:016x}",
        "exact_duplicate_of": dup,
        "exact_duplicate_same_farmer": dup_same_farmer if dup else None,
        "exact_duplicate_prior_status": dup_prior_status if dup else None,
        "near_duplicate_of": near,
        "near_duplicate_method": near_method,
        "near_duplicate_match_type": near_match_type,
        "near_duplicate_is_mirrored": near_is_mirrored,
        "mirrored_duplicate_of": top_mirrored["claim_id"] if top_mirrored else None,
        "near_duplicate_distance": near_dist,
        "near_duplicate_confidence": near_conf,
        "near_duplicate_same_farmer": near_same_farmer if near else None,
        "near_duplicate_prior_status": near_prior_status if near else None,
        "near_duplicate_matches": near_matches[:5],
        "weak_duplicate_matches": weak_matches[:5],
        "provenance_flags": flags,
        "cnn": cnn_res,
        "reverse_image_search": reverse_search,
        "verdict": photo_verdict(
            flags, editing_sw, ela_flag, dup, near, info, fmt,
            date_chk=date_chk, cnn_res=cnn_res, source=source,
            metadata_status=metadata_status, near_mirrored=near_is_mirrored,
        ),
    }
    if return_overlay:
        return report, ela_img, tamper_overlay
    return report, ela_img

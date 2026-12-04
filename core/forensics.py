"""Photo forensics: EXIF, capture-date checks, ELA, 4x4 Regional ELA, SHA-256, pHash/dHash, provenance hints, and optional CNN screen."""
import datetime as dt
import hashlib
import io
import numpy as np
from PIL import Image, ImageChops, ImageDraw
from . import cnn_detector

AI_TAGS = (
    "midjourney", "dall-e", "dall·e", "stable diffusion", "firefly", "openai",
    "dreamstudio", "leonardo", "gemini", "imagen", "comfyui", "automatic1111", "flux", "ideogram",
    "chatgpt", "gpt-4o", "c2pa", "trainedalgorithmicmedia", "digitalsourcetype",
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
    (896, 1152), (1152, 896), (1200, 1200), (2048, 2048), (1280, 720), (720, 1280),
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


def _dms(v, ref):
    d = float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
    return -d if ref in ("S", "W") else d


def exif_info(img: Image.Image):
    ex = img.getexif()
    extra_text = " ".join(str(ex.get(t) or "") for t in (270, 315, 33432)).strip()
    dt_str = str(ex.get(306) or "")
    try:
        ex_ifd = ex.get_ifd(0x8769)
        if ex_ifd:
            orig_dt = str(ex_ifd.get(36867) or ex_ifd.get(36868) or "").strip()
            if orig_dt:
                dt_str = orig_dt
    except Exception:
        pass
    info = {
        "make": str(ex.get(271) or ""),
        "model": str(ex.get(272) or ""),
        "software": str(ex.get(305) or ""),
        "datetime": dt_str.strip(),
        "extra": extra_text,
        "gps": None,
        "has_exif": len(ex) > 0,
    }
    try:
        g = ex.get_ifd(0x8825)
        if g and 2 in g and 4 in g:
            info["gps"] = (_dms(g[2], g.get(1, "N")), _dms(g[4], g.get(3, "E")))
    except Exception:
        pass
    return info


def _parse_exif_date(dt_str: str):
    s = (dt_str or "").strip()
    if not s:
        return None
    head = s[:10].replace(":", "-")
    try:
        return dt.date.fromisoformat(head)
    except ValueError:
        return None


def check_capture_date(exif_dt_str: str, damage_date=None, today=None):
    """Compare EXIF capture date against claimed damage date. Missing EXIF is never penalized."""
    cap_date = _parse_exif_date(exif_dt_str)
    if cap_date is None:
        return {
            "capture_date": None,
            "damage_date": str(damage_date) if damage_date else None,
            "days_from_damage": None,
            "status": "UNAVAILABLE",
            "flag": False,
            "note": "No EXIF capture timestamp available (common in stripped/canvas images; not proof of fraud).",
        }
    ref_today = today or dt.date.today()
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


def provenance(img: Image.Image, info: dict, fmt: str):
    """Hints only (not proof): AI tool names, stock/web names, odd file type, AI-typical sizes."""
    blob = (
        " ".join(str(v) for v in img.info.values())
        + " " + info["software"]
        + " " + info["make"]
        + " " + info.get("extra", "")
    ).lower()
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


def photo_verdict(flags, editing_sw, ela_flag, dup, near, info, fmt, date_chk=None, cnn_res=None):
    """Human-readable photo origin summary (supporting indicator only, not conclusive proof)."""
    if dup or near:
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
    if info["make"] or info["datetime"]:
        return f"Camera EXIF present ({fmt or 'image'}); no AI or editing tags detected{cnn_note}"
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


def analyse(data: bytes, known=(), damage_date=None, run_cnn=True, return_overlay: bool = False):
    """known = list of {'id','sha','dhash','phash'} from earlier claims.

    Returns (report dict, ELA image) by default, or (report dict, ELA image, tamper_overlay_img_or_None)
    when return_overlay=True.
    """
    img = Image.open(io.BytesIO(data))
    img.load()
    fmt = img.format or ""
    info = exif_info(img)
    date_chk = check_capture_date(info.get("datetime", ""), damage_date=damage_date)
    sc, ela_img = ela(img)
    reg_ela = regional_ela(img)
    sha = sha256(data)
    dh = dhash(img)
    ph = phash(img)
    dup = next((k["id"] for k in known if k.get("sha") == sha), None)
    near_matches = []
    for k in known:
        if k.get("sha") == sha:
            continue
        d_dist = hamming(int(k["dhash"]), dh) if k.get("dhash") is not None else None
        p_dist = hamming(int(k["phash"]), ph) if k.get("phash") is not None else None
        d_hit = d_dist is not None and d_dist <= 6
        p_hit = p_dist is not None and p_dist <= 8
        if d_hit or p_hit:
            methods = []
            if d_hit:
                methods.append("dHash")
            if p_hit:
                methods.append("pHash")
            best_d = min(d_dist if d_hit else 99, p_dist if p_hit else 99)
            conf = "HIGH" if ((d_hit and d_dist <= 3) or (p_hit and p_dist <= 4)) else "MODERATE"
            near_matches.append({
                "claim_id": k["id"],
                "method": " + ".join(methods),
                "dhash_distance": d_dist,
                "phash_distance": p_dist,
                "best_distance": best_d,
                "confidence": conf,
            })
    near_matches.sort(key=lambda m: (m["best_distance"], -(1 if "+" in m["method"] else 0)))
    top_near = near_matches[0] if near_matches else None
    near = top_near["claim_id"] if top_near else None
    near_method = top_near["method"] if top_near else None
    near_conf = top_near["confidence"] if top_near else None
    near_dist = {"dhash": top_near["dhash_distance"], "phash": top_near["phash_distance"]} if top_near else None

    flags = provenance(img, info, fmt)
    editing_sw = any(t in info["software"].lower() for t in EDIT_TAGS)
    ela_flag = sc > 0.25
    tamper_overlay = None
    if run_cnn:
        cnn_res = cnn_detector.predict(img, return_mask=bool(return_overlay))
        mask_arr = cnn_res.pop("mask_array", None)
        if return_overlay and mask_arr is not None:
            tamper_overlay = cnn_detector.render_tamper_overlay(
                img, mask_arr, mask_thresh=float(cnn_res.get("mask_threshold") or 0.50)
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

    report = {
        "format": fmt,
        "size": list(img.size),
        "exif": {**info, "gps": list(info["gps"]) if info["gps"] else None},
        "capture_date_check": date_chk,
        "editing_software": editing_sw,
        "missing_metadata": not info["make"] and not info["datetime"],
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
        "near_duplicate_of": near,
        "near_duplicate_method": near_method,
        "near_duplicate_distance": near_dist,
        "near_duplicate_confidence": near_conf,
        "near_duplicate_matches": near_matches[:5],
        "provenance_flags": flags,
        "cnn": cnn_res,
        "reverse_image_search": reverse_search,
        "verdict": photo_verdict(flags, editing_sw, ela_flag, dup, near, info, fmt, date_chk=date_chk, cnn_res=cnn_res),
    }
    if return_overlay:
        return report, ela_img, tamper_overlay
    return report, ela_img

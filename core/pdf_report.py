"""Generate consolidated PDF Claim Verification Reports using ReportLab."""
import io
import math
import os
import urllib.request
from xml.sax.saxutils import escape
from PIL import Image as PILImage, ImageDraw as PILImageDraw, ImageOps as PILImageOps
from reportlab.graphics.charts.lineplots import LinePlot
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.graphics.widgets.markers import makeMarker
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import Image as RLImage, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle


def _derive_workflow_status(claim: dict) -> str:
    valid = ("Submitted", "Under Review", "Additional Evidence Required", "Approved", "Rejected")
    st = claim.get("status")
    if st in valid:
        return st
    dec_map = {
        "Approved": "Approved",
        "Rejected": "Rejected",
        "Additional Evidence Required": "Additional Evidence Required",
        "Under Review": "Under Review",
        "Field visit": "Under Review",
    }
    return dec_map.get(claim.get("decision"), "Submitted")


def _esc(val) -> str:
    return escape(str(val if val is not None and val != "" else "-"))


def _fmt_coord(pt) -> str:
    if isinstance(pt, (list, tuple)) and len(pt) >= 2 and pt[0] is not None and pt[1] is not None:
        return f"{float(pt[0]):.6f}, {float(pt[1]):.6f}"
    return "Not Available"


def _is_low_conf_zero_loc_cnn(cnn: dict) -> bool:
    if not cnn or cnn.get("status") != "OK":
        return False
    return (
        str(cnn.get("prediction", "")).lower() == "manipulated"
        and str(cnn.get("confidence_band", "")).upper() == "LOW"
        and cnn.get("localization_available") is True
        and cnn.get("tampered_area_pct") is not None
        and float(cnn.get("tampered_area_pct")) == 0.0
    )


def _kv_table(rows, col_widths=(55 * mm, 120 * mm), body_style=None):
    if body_style is None:
        body_style = getSampleStyleSheet()["BodyText"]
        body_style.fontSize = 8.5
        body_style.leading = 11
    wrapped = []
    for k, v in rows:
        v_str = str(v if v is not None and v != "" else "-")
        # Wrap long text in Paragraph so table cells wrap cleanly instead of clipping
        cell_v = Paragraph(_esc(v_str), body_style) if len(v_str) > 55 else v_str
        wrapped.append([str(k), cell_v])
    t = Table(wrapped, colWidths=list(col_widths))
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (0, -1), colors.HexColor("#eef4f0")),
        ("TEXTCOLOR", (0, 0), (-1, -1), colors.HexColor("#16241b")),
        ("FONTNAME", (0, 0), (0, -1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return t


def _gps_area_drawing(claim: dict) -> Drawing:
    """Render a clean vector sketch showing submitted GPS, 30m buffer, phone GPS, and field polygon."""
    w, h = 480, 140
    d = Drawing(w, h)
    d.add(Rect(0, 0, w, h, fillColor=colors.HexColor("#f7faf8"), strokeColor=colors.HexColor("#cbd5e1"), strokeWidth=0.8))

    field_pt = claim.get("field")
    if not (isinstance(field_pt, (list, tuple)) and len(field_pt) >= 2):
        d.add(String(16, h / 2, "Field GPS coordinates unavailable.", fontSize=9, fillColor=colors.HexColor("#52665a")))
        return d
    lat0, lon0 = float(field_pt[0]), float(field_pt[1])
    cos_lat = max(1e-6, math.cos(math.radians(lat0)))
    to_m = lambda pt: ((pt[1] - lon0) * 111320.0 * cos_lat, (pt[0] - lat0) * 111320.0)

    pts_m = [(0.0, 0.0), (-35.0, -35.0), (35.0, 35.0)]
    poly_m = []
    if claim.get("field_polygon") and len(claim["field_polygon"]) >= 3:
        poly_m = [to_m(p) for p in claim["field_polygon"]]
        pts_m.extend(poly_m)
    phone_m = to_m(claim["phone"]) if claim.get("phone") else None
    if phone_m and math.hypot(*phone_m) <= 500:
        pts_m.append(phone_m)
    exif_gps = claim.get("photo", {}).get("exif", {}).get("gps")
    exif_m = to_m(exif_gps) if exif_gps else None
    if exif_m and math.hypot(*exif_m) <= 500:
        pts_m.append(exif_m)

    max_r = max(45.0, max(max(abs(x), abs(y)) for x, y in pts_m) * 1.25)
    cx, cy = 120, h / 2
    scale = (h * 0.42) / max_r
    px = lambda mx: cx + mx * scale
    py = lambda my: cy + my * scale

    if poly_m:
        flat = []
        for mx, my in poly_m:
            flat.extend([px(mx), py(my)])
        d.add(Polygon(flat, fillColor=colors.HexColor("#bbf7d0"), strokeColor=colors.HexColor("#15803d"), strokeWidth=1.5))

    buf_r = max(4.0, 30.0 * scale)
    d.add(Circle(px(0), py(0), buf_r, fillColor=None, strokeColor=colors.HexColor("#2563eb"), strokeWidth=1.5, strokeDashArray=[3, 2]))
    d.add(Circle(px(0), py(0), 3.2, fillColor=colors.HexColor("#1d4ed8"), strokeColor=colors.white, strokeWidth=0.6))

    if phone_m and math.hypot(*phone_m) <= 500:
        d.add(Circle(px(phone_m[0]), py(phone_m[1]), 3.5, fillColor=colors.HexColor("#0284c7"), strokeColor=colors.white, strokeWidth=0.6))
    if exif_m and math.hypot(*exif_m) <= 500:
        d.add(Circle(px(exif_m[0]), py(exif_m[1]), 3.5, fillColor=colors.HexColor("#d97706"), strokeColor=colors.white, strokeWidth=0.6))

    lx = 245
    d.add(String(lx, 114, "Analysis Area Legend", fontName="Helvetica-Bold", fontSize=8.5, fillColor=colors.HexColor("#16241b")))
    d.add(Circle(lx + 5, 97, 3.5, fillColor=colors.HexColor("#1d4ed8"), strokeColor=colors.white))
    d.add(String(lx + 15, 94, f"{'Registered Field Center' if poly_m else 'Submitted Field GPS'} ({lat0:.6f}, {lon0:.6f})", fontSize=8, fillColor=colors.HexColor("#16241b")))
    d.add(Circle(lx + 5, 81, 4.5, fillColor=None, strokeColor=colors.HexColor("#2563eb"), strokeDashArray=[2, 1.5]))
    d.add(String(lx + 15, 78, "Approx. 30 m GPS Buffer (not verified boundary)", fontSize=8, fillColor=colors.HexColor("#1e40af")))
    d.add(Rect(lx + 1, 61, 9, 7, fillColor=colors.HexColor("#bbf7d0"), strokeColor=colors.HexColor("#15803d")))
    d.add(String(lx + 15, 62, "Registered Field Polygon" if poly_m else "Registered Field Polygon: None provided", fontSize=8, fillColor=colors.HexColor("#14532d")))
    if phone_m:
        d.add(Circle(lx + 5, 47, 3.2, fillColor=colors.HexColor("#0284c7"), strokeColor=colors.white))
        d.add(String(lx + 15, 44, f"Phone GPS (dist: {claim.get('gps', {}).get('phone_distance_m', '-')} m)", fontSize=8, fillColor=colors.HexColor("#16241b")))
    if exif_m:
        d.add(Circle(lx + 5, 31, 3.2, fillColor=colors.HexColor("#d97706"), strokeColor=colors.white))
        d.add(String(lx + 15, 28, "Photo EXIF GPS", fontSize=8, fillColor=colors.HexColor("#16241b")))
    return d


def _latlon_to_world_px(lat, lon, zoom):
    lat_c = max(-85.0511, min(85.0511, float(lat)))
    sin_y = math.sin(math.radians(lat_c))
    scale = 256.0 * (2 ** zoom)
    wx = (float(lon) + 180.0) / 360.0 * scale
    wy = (0.5 - math.log((1.0 + sin_y) / (1.0 - sin_y)) / (4.0 * math.pi)) * scale
    return wx, wy


def _fetch_tile(url):
    req = urllib.request.Request(url, headers={"User-Agent": "CropVerify/1.0"})
    with urllib.request.urlopen(req, timeout=4) as resp:
        return PILImage.open(io.BytesIO(resp.read())).convert("RGBA")


def _build_static_gps_map(claim: dict, width=540, height=300):
    """Render a real Esri Satellite (or OSM fallback) geographic map with polygon, 30m buffer, and GPS pins."""
    field_pt = claim.get("field")
    if not (isinstance(field_pt, (list, tuple)) and len(field_pt) >= 2):
        return None, None
    lat0, lon0 = float(field_pt[0]), float(field_pt[1])
    poly = claim.get("field_polygon") or []
    pts = [(lat0, lon0)]
    if len(poly) >= 3:
        pts.extend((float(p[0]), float(p[1])) for p in poly)
    c_lat = sum(p[0] for p in pts) / len(pts)
    c_lon = sum(p[1] for p in pts) / len(pts)

    # Pick highest zoom (15..17) where polygon + 30m buffer comfortably fit within ~65% of canvas
    zoom = 17
    dlat30 = 30.0 / 111320.0
    dlon30 = 30.0 / max(1e-6, 111320.0 * math.cos(math.radians(lat0)))
    all_pts = pts + [(lat0 + dlat30, lon0 + dlon30), (lat0 - dlat30, lon0 - dlon30)]
    for z in (17, 16, 15):
        pxs = [_latlon_to_world_px(a, b, z) for a, b in all_pts]
        span_x = max(x for x, _ in pxs) - min(x for x, _ in pxs)
        span_y = max(y for _, y in pxs) - min(y for _, y in pxs)
        if span_x <= width * 0.62 and span_y <= height * 0.62:
            zoom = z
            break
    else:
        zoom = 15

    cx, cy = _latlon_to_world_px(c_lat, c_lon, zoom)
    left_px, top_px = cx - width / 2.0, cy - height / 2.0
    tx0, tx1 = int(math.floor(left_px / 256.0)), int(math.floor((left_px + width) / 256.0))
    ty0, ty1 = int(math.floor(top_px / 256.0)), int(math.floor((top_px + height) / 256.0))
    max_t = (2 ** zoom) - 1

    canvas = PILImage.new("RGBA", (width, height), (235, 242, 238, 255))
    tiles_ok = 0
    provider = None
    for name, fmt in (
        ("Esri World Imagery", "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}"),
        ("OpenStreetMap", "https://tile.openstreetmap.org/{z}/{x}/{y}.png"),
    ):
        tiles_ok = 0
        for tx in range(tx0, tx1 + 1):
            for ty in range(ty0, ty1 + 1):
                if ty < 0 or ty > max_t:
                    continue
                wx_idx = tx % (max_t + 1)
                try:
                    tile = _fetch_tile(fmt.format(z=zoom, x=wx_idx, y=ty))
                    canvas.paste(tile, (int(round(tx * 256 - left_px)), int(round(ty * 256 - top_px))))
                    tiles_ok += 1
                except Exception:
                    pass
        if tiles_ok > 0:
            provider = name
            break
    if tiles_ok == 0:
        return None, None

    overlay = PILImage.new("RGBA", (width, height), (0, 0, 0, 0))
    od = PILImageDraw.Draw(overlay)
    to_img = lambda la, lo: (
        _latlon_to_world_px(la, lo, zoom)[0] - left_px,
        _latlon_to_world_px(la, lo, zoom)[1] - top_px,
    )

    # Registered field polygon (solid emerald green)
    if len(poly) >= 3:
        p_xy = [to_img(p[0], p[1]) for p in poly]
        od.polygon(p_xy, fill=(22, 163, 74, 65), outline=(22, 163, 74, 255))
        for i in range(len(p_xy)):
            od.line([p_xy[i], p_xy[(i + 1) % len(p_xy)]], fill=(34, 197, 94, 255), width=3)

    # Approximate 30 m GPS buffer (dashed bright blue circle)
    steps = 48
    buf_xy = [
        to_img(lat0 + dlat30 * math.sin(2 * math.pi * k / steps), lon0 + dlon30 * math.cos(2 * math.pi * k / steps))
        for k in range(steps)
    ]
    od.polygon(buf_xy, fill=(59, 130, 246, 35))
    for k in range(0, steps, 2):
        od.line([buf_xy[k], buf_xy[(k + 1) % steps]], fill=(37, 99, 235, 255), width=2)

    # Markers: Submitted GPS, Live Phone GPS, EXIF GPS
    sx, sy = to_img(lat0, lon0)
    od.ellipse([sx - 6, sy - 6, sx + 6, sy + 6], fill=(220, 38, 38, 255), outline=(255, 255, 255, 255), width=2)
    if claim.get("phone"):
        px, py = to_img(claim["phone"][0], claim["phone"][1])
        od.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(2, 132, 199, 255), outline=(255, 255, 255, 255), width=2)
    exif_gps = claim.get("photo", {}).get("exif", {}).get("gps")
    if exif_gps:
        ex, ey = to_img(exif_gps[0], exif_gps[1])
        od.ellipse([ex - 5, ey - 5, ex + 5, ey + 5], fill=(217, 119, 6, 255), outline=(255, 255, 255, 255), width=2)

    # Footer legend bar
    od.rectangle([0, height - 24, width, height], fill=(15, 23, 42, 195))
    legend_txt = f"{provider} (z{zoom}) | Solid Green: Polygon | Dashed Blue: 30m Buffer | Red: GPS"
    od.text((8, height - 17), legend_txt, fill=(248, 250, 252, 255))

    merged = PILImage.alpha_composite(canvas, overlay).convert("RGB")
    buf = io.BytesIO()
    merged.save(buf, format="PNG")
    buf.seek(0)
    return buf, provider


def _ndvi_trend_drawing(series: list, baseline) -> Drawing | None:
    """Render an NDVI time-series chart via ReportLab only when >=2 adequate-coverage valid/partial observations exist."""
    valid_pts = [
        (i, s)
        for i, s in enumerate([
            p for p in series
            if p.get("ndvi") is not None
            and p.get("status") != "UNRELIABLE"
            and (p.get("valid_pixel_count") is None or int(p.get("valid_pixel_count")) >= 9)
        ])
    ]
    if len(valid_pts) < 2:
        return None
    w, h = 480, 145
    d = Drawing(w, h)
    d.add(Rect(0, 0, w, h, fillColor=colors.HexColor("#fafcfa"), strokeColor=colors.HexColor("#d5e2da"), strokeWidth=0.6))

    plot = LinePlot()
    plot.x = 42
    plot.y = 28
    plot.width = w - 65
    plot.height = h - 46
    plot.data = [[(i, float(s["ndvi"])) for i, s in valid_pts]]
    plot.lines[0].strokeColor = colors.HexColor("#1b6b3f")
    plot.lines[0].strokeWidth = 2
    plot.lines[0].symbol = makeMarker("FilledCircle", size=4, fillColor=colors.HexColor("#1b6b3f"))
    plot.xValueAxis.valueMin = 0
    plot.xValueAxis.valueMax = max(1, len(valid_pts) - 1)
    plot.xValueAxis.valueSteps = list(range(len(valid_pts)))
    plot.xValueAxis.labelTextFormat = lambda idx: valid_pts[int(round(idx))][1]["date"][5:] if 0 <= int(round(idx)) < len(valid_pts) else ""
    plot.xValueAxis.labels.fontSize = 6.5
    plot.yValueAxis.valueMin = -0.1
    plot.yValueAxis.valueMax = 1.0
    plot.yValueAxis.valueSteps = [0.0, 0.25, 0.5, 0.75, 1.0]
    plot.yValueAxis.labels.fontSize = 7
    d.add(plot)

    if baseline is not None:
        by = plot.y + ((float(baseline) - (-0.1)) / 1.1) * plot.height
        d.add(Line(plot.x, by, plot.x + plot.width, by, strokeColor=colors.HexColor("#2563eb"), strokeDashArray=[4, 3], strokeWidth=1))
        d.add(String(plot.x + 4, min(plot.y + plot.height - 8, by + 3), f"Baseline {baseline}", fontSize=7, fillColor=colors.HexColor("#2563eb")))
    return d


def _oriented_rl_image(pth: str, width: float, height: float) -> RLImage:
    """Return a ReportLab proportional image honoring EXIF orientation and WebP compatibility without altering the file."""
    with PILImage.open(pth) as im:
        im.verify()
    with PILImage.open(pth) as im:
        fmt = (im.format or "").upper()
        ex = im.getexif()
        ori = ex.get(274) if ex else None
        if ori not in (None, 1) or fmt == "WEBP":
            transposed = PILImageOps.exif_transpose(im) if ori not in (None, 1) else im
            if transposed is not None:
                out_im = transposed if transposed.mode in ("RGB", "L") else transposed.convert("RGB")
                buf = io.BytesIO()
                out_im.save(buf, format="PNG")
                buf.seek(0)
                return RLImage(buf, width=width, height=height, kind="proportional")
    return RLImage(pth, width=width, height=height, kind="proportional")


def _resolve_claim_photo_path(claim: dict, upload_dir: str) -> str:
    cid = claim["id"]
    explicit = (claim.get("photo") or {}).get("photo_file") or claim.get("photo_file")
    if isinstance(explicit, str) and explicit and "/" not in explicit and "\\" not in explicit and ".." not in explicit:
        cand = os.path.join(upload_dir, explicit)
        if os.path.exists(cand):
            return cand
    for ext in (".jpg", ".png", ".webp"):
        cand = os.path.join(upload_dir, f"{cid}{ext}")
        if os.path.exists(cand):
            return cand
    return os.path.join(upload_dir, f"{cid}.jpg")


def build_claim_pdf(claim: dict, upload_dir: str) -> bytes:
    """Build a consolidated PDF verification report for a single claim and return raw PDF bytes."""
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=16 * mm, rightMargin=16 * mm, topMargin=15 * mm, bottomMargin=15 * mm)
    styles = getSampleStyleSheet()
    h1 = styles["Heading1"]
    h2 = styles["Heading2"]
    body = styles["BodyText"]
    body.fontSize = 8.8
    body.leading = 11.8

    story = []
    res = claim.get("result", {})
    photo = claim.get("photo", {})
    gps_res = claim.get("gps", {})
    sat = claim.get("satellite", {})
    tr = sat.get("trend", {})

    story.append(Paragraph(f"CropVerify — Claim Verification Report ({_esc(claim['id'])})", h1))
    story.append(Paragraph(
        "<b>AI-Assisted Crop Insurance Claim Verification Platform (Decision Support Only)</b> — "
        + _esc(res.get("disclaimer", "Human officer review required.")),
        body,
    ))
    story.append(Spacer(1, 6))

    story.append(Paragraph("1. Claim Details &amp; Combined Evidence Assessment", h2))
    from .satellite import derive_data_mode, describe_acquisition_timing
    sat_timing = describe_acquisition_timing(sat.get("selected_date"), claim.get("damage_date"))
    timing_tag = f" [{sat_timing['timing']}]" if sat_timing.get("timing") else ""
    data_mode_top = derive_data_mode(sat)
    sat_brief = (
        f"{data_mode_top} ({sat.get('source') or '-'}); "
        + (f"Date {sat.get('selected_date')}{timing_tag}, Mean NDVI {sat.get('mean_ndvi')}, Trend {tr.get('status')}"
           if not sat.get("unavailable") else "SATELLITE DATA UNAVAILABLE (0 pts added)")
    )
    near_tag = "mirrored" if (photo.get("near_duplicate_is_mirrored") or "mirrored" in str(photo.get("near_duplicate_method") or "").lower()) else "near"
    photo_brief = (
        f"{photo.get('verdict') or '-'}; Global ELA {photo.get('ela_score')}, "
        f"Duplicates: exact={photo.get('exact_duplicate_of') or 'none'}, {near_tag}={photo.get('near_duplicate_of') or 'none'}"
    )
    story.append(_kv_table([
        ["Claim ID", claim["id"]],
        ["Farmer Name", claim.get("farmer_name") or "-"],
        ["District & Crop Type", f"{claim.get('district') or '-'} | {claim.get('crop_type') or 'Paddy'}"],
        ["Registered Field Center" if claim.get("field_polygon") else "Submitted Field GPS", f"{claim.get('field_name') or 'Field'} ({_fmt_coord(claim.get('field'))})"],
        ["Claim / Damage Date", f"{claim.get('damage_date') or '-'} | Cause: {claim.get('cause') or '-'}"],
        ["Satellite Evidence Summary", sat_brief],
        ["Photo Forensics Summary", photo_brief],
        ["Combined Review Priority", f"{res.get('review_priority', res.get('level', '-'))} ({res.get('score', 0)} pts) — NOT a fraud probability"],
        ["Fraud Assessment", f"{res.get('fraud_assessment', 'NOT_ASSESSED')} (Workflow Status: {_derive_workflow_status(claim)} | Officer Decision: {claim.get('decision') or 'Pending Manual Verification'})"],
        ["Combined Summary", res.get("combined_summary") or "-"],
    ], body_style=body))
    story.append(Spacer(1, 5))

    if res.get("reasons"):
        story.append(Paragraph("<b>Reasons Flagged for Review:</b>", body))
        for r in res["reasons"]:
            story.append(Paragraph(f"• +{r['points']} pts: {_esc(r['text'])}", body))
    else:
        story.append(Paragraph("• No risk points triggered across photo, GPS, or satellite checks.", body))
    for n in res.get("notes", []):
        story.append(Paragraph(f"• Warning / Note: {_esc(n)}", body))
    story.append(Spacer(1, 8))

    story.append(Paragraph("2. Photo Forensics &amp; 4x4 Regional ELA", h2))
    exif = photo.get("exif", {})
    reg = photo.get("regional_ela", {})
    dc = photo.get("capture_date_check") or {}
    cnn = photo.get("cnn") or {}
    dup_conf = f" [{photo['near_duplicate_confidence']}]" if photo.get("near_duplicate_confidence") else ""
    near_lbl = "Mirrored Near" if (photo.get("near_duplicate_is_mirrored") or "mirrored" in str(photo.get("near_duplicate_method") or "").lower()) else "Near"
    exact_sf = (
        f" ({'same farmer' if photo.get('exact_duplicate_same_farmer') else 'cross-farmer'})"
        if photo.get("exact_duplicate_of") and photo.get("exact_duplicate_same_farmer") is not None else ""
    )
    near_sf = (
        f" ({'same farmer' if photo.get('near_duplicate_same_farmer') else 'cross-farmer'})"
        if photo.get("near_duplicate_of") and photo.get("near_duplicate_same_farmer") is not None else ""
    )
    weak_list = photo.get("weak_duplicate_matches") or []
    weak_txt = (
        " | Weak single-hash note (0 pts): "
        + ", ".join(f"{w.get('claim_id')} [{w.get('method')}]" for w in weak_list[:2] if w.get("claim_id"))
        if weak_list else ""
    )
    dup_line = (
        f"Exact (SHA-256): {photo.get('exact_duplicate_of') or 'none'}{exact_sf} | "
        f"{near_lbl} ({photo.get('near_duplicate_method') or 'pHash/dHash'}{dup_conf}): {photo.get('near_duplicate_of') or 'none'}{near_sf}{weak_txt}"
    )
    cnn_low_zero = _is_low_conf_zero_loc_cnn(cnn)
    if cnn.get("status") == "OK":
        eff_score = cnn.get("calibrated_score") if cnn.get("is_calibrated") and cnn.get("calibrated_score") is not None else cnn.get("raw_score")
        cal_txt = "benchmark-calibrated" if cnn.get("is_calibrated") else "uncalibrated"
        loc_txt = f" | Localized area: {cnn.get('tampered_area_pct')}% (peak prob {cnn.get('mask_peak_prob')})" if cnn.get("localization_available") and cnn.get("tampered_area_pct") is not None else ""
        cnn_line = (
            f"{str(cnn.get('prediction', '-')).upper()} (raw probability {cnn.get('raw_score')}, "
            f"{cal_txt} probability {eff_score} vs threshold {cnn.get('decision_threshold')}; "
            f"separation: {cnn.get('confidence_band')}{loc_txt}; "
            "calibrated on public forgery benchmarks only, not agricultural crop imagery)"
        )
    elif cnn.get("status"):
        cnn_line = f"{cnn.get('status')} ({cnn.get('note') or 'unavailable'})"
    else:
        cnn_line = "Not run (archived pre-CNN claim)"
    rev = photo.get("reverse_image_search") or {}
    rev_line = (
        f"External: {rev.get('external_status', 'PENDING_EXTERNAL_AUTH')} | "
        f"Internal: {rev.get('internal_cross_claim_status', 'ACTIVE (SHA-256 + dHash + pHash)')}"
    )
    meta_badge = f" | Metadata Status: {photo.get('metadata_status')}" if photo.get("metadata_status") else ""
    story.append(_kv_table([
        ["Photo Origin Assessment", photo.get("verdict") or "-"],
        ["Format & Dimensions", f"{photo.get('format') or '-'} {photo.get('size', [])} | Capture Mode: {claim.get('source') or '-'}"],
        ["EXIF Metadata", f"Make/Model: {exif.get('make') or '-'} {exif.get('model') or ''} | Date: {exif.get('datetime') or '-'}{meta_badge}"],
        ["EXIF Date vs Damage Date", f"{dc.get('status', 'UNAVAILABLE')} — {dc.get('note') or '-'}" if dc else "-"],
        ["Editing Software", f"{exif.get('software') or 'none'} (flagged: {bool(photo.get('editing_software'))})"],
        ["AI / Stock / Format Hints", ", ".join(photo.get("provenance_flags") or []) or "none"],
        ["ELA & 4x4 Regional ELA", f"Global ELA: {photo.get('ela_score')} (flagged: {photo.get('ela_flag')}) | Max Region Peak: {reg.get('max_region_score', '-')} | Localized Anomaly: {reg.get('localized_anomaly', '-')} | Flagged Regions: {', '.join(reg.get('flagged_regions', [])) or 'none'}"],
        ["ELA Interpretation", photo.get("ela_interpretation") or ("Elevated ELA" if photo.get("ela_flag") else "No strong ELA anomaly detected")],
        ["CNN Manipulation Screen", cnn_line],
        ["Duplicate Detection", dup_line],
        ["Reverse-Image Search", rev_line],
        ["SHA-256", photo.get("sha256") or "-"],
        ["pHash / dHash (Hex)", f"pHash: {photo.get('phash_hex') or '-'} | dHash: {photo.get('dhash_hex') or photo.get('dhash') or '-'}"],
    ], body_style=body))
    if cnn_low_zero:
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "<b>Low-confidence CNN screening flag:</b> The image-level classifier detected patterns associated with manipulated images, "
            "but the localization model did not identify any region above its detection threshold. No localized edited region was identified. "
            "This result is an experimental supporting signal, not proof of image manipulation or insurance fraud. Manual officer verification is required.",
            body,
        ))
    story.append(Spacer(1, 6))

    img_paths = [
        (_resolve_claim_photo_path(claim, upload_dir), "Submitted Crop Photo"),
        (os.path.join(upload_dir, f"{claim['id']}_ela.png"), "Global ELA Heatmap"),
        (os.path.join(upload_dir, f"{claim['id']}_reg_ela.png"), "4x4 Regional ELA Grid"),
        (os.path.join(upload_dir, f"{claim['id']}_tamper_loc.png"), "CNN Tamper Localization"),
    ]
    present_imgs = [(pth, cap) for pth, cap in img_paths if os.path.exists(pth)]
    if present_imgs:
        valid_cells, valid_caps = [], []
        col_w = (174.0 / len(present_imgs)) * mm
        img_w = col_w - 4.0 * mm
        img_h = 34.0 * mm if len(present_imgs) >= 4 else 40.0 * mm
        for pth, cap in present_imgs:
            try:
                valid_cells.append(_oriented_rl_image(pth, width=img_w, height=img_h))
                valid_caps.append(Paragraph(cap, body))
            except Exception:
                pass
        if valid_cells:
            col_w = (174.0 / len(valid_cells)) * mm
            story.append(Table([valid_cells, valid_caps], colWidths=[col_w] * len(valid_cells)))
    story.append(Spacer(1, 8))

    story.append(Paragraph("3. GPS Map &amp; Analysis Area", h2))
    field_coord_lbl = "Registered Field Center" if claim.get("field_polygon") else "Submitted Field GPS"
    phone_dist_str = (
        f"{gps_res.get('phone_distance_m')} m (inside registered field: {gps_res.get('phone_inside')})"
        if gps_res.get("phone_distance_m") is not None else "Not Available (uploaded without live GPS)"
    )
    if gps_res.get("exif_inside") is True:
        exif_dist_str = f"Location match — {gps_res.get('exif_distance_m')} m from boundary (inside registered field: True)"
    elif gps_res.get("exif_inside") is False:
        exif_dist_str = f"Location mismatch warning — {gps_res.get('exif_distance_m')} m outside field (inside registered field: False)"
    else:
        exif_dist_str = "Location cannot be verified — Not Available (no EXIF GPS tags; not treated as fraud)"
    ep_match = gps_res.get("exif_matches_phone")
    ep_dist = gps_res.get("exif_phone_distance_m")
    if ep_match is True:
        ep_match_str = f"True (matched{', ' + str(ep_dist) + ' m apart' if ep_dist is not None else ''})"
    elif ep_match is False:
        ep_match_str = f"False — Coordinate mismatch warning{' (' + str(ep_dist) + ' m apart)' if ep_dist is not None else ''}"
    else:
        ep_match_str = "Not Available"
    phone_acc = gps_res.get("phone_accuracy_m")
    phone_coord_str = _fmt_coord(claim.get("phone"))
    if claim.get("phone") and phone_acc is not None:
        phone_coord_str = f"{phone_coord_str} (accuracy: +/-{phone_acc} m)"
    sat_mode = sat.get("analysis_area_mode")
    has_poly = sat_mode == "polygon" or (sat_mode is None and bool(claim.get("field_polygon") and len(claim.get("field_polygon")) >= 3))
    poly_area = gps_res.get("area_ha") or claim.get("field_area_ha") or (sat.get("analysis_geometry") or {}).get("area_ha")
    if has_poly:
        area_lbl = f"{poly_area} ha" if poly_area is not None else "verified vertices"
        sec3_area_mode = f"Registered Field Polygon ({area_lbl}; satellite & GPS checks evaluated against polygon; 30 m point buffer shown separately on map)"
    elif sat_mode == "no_usable_geometry":
        sec3_area_mode = "No usable geometry (missing coordinates and field boundary polygon)"
    else:
        sec3_area_mode = "Approximate 30 m GPS buffer only (no verified registered field polygon)"
    story.append(_kv_table([
        ["Photo Capture Mode", str(claim.get("source") or "-")],
        [field_coord_lbl, _fmt_coord(claim.get("field"))],
        ["Submitted Phone GPS", phone_coord_str],
        ["Photo EXIF GPS", _fmt_coord(exif.get("gps"))],
        ["Analysis Area Mode", sec3_area_mode],
        ["Phone-to-Field Distance", phone_dist_str],
        ["Photo EXIF GPS Inside Field", exif_dist_str],
        ["Photo EXIF vs Phone Match", ep_match_str],
        ["Location Evidence Caveat", "Supporting evidence only: GPS agreement does not independently prove that the photograph depicts the registered farm."],
    ], body_style=body))
    if claim.get("source") == "upload":
        story.append(Spacer(1, 3))
        story.append(Paragraph(
            "<b>Gallery Upload GPS Policy:</b> Uploaded from device storage rather than captured live in-app. "
            "Browser phone coordinates represent the upload location (contextual evidence only; 0 distance-penalty points applied). "
            "Photo EXIF GPS is evaluated independently when available.",
            body,
        ))
    story.append(Spacer(1, 4))
    map_buf, map_provider = _build_static_gps_map(claim)
    if map_buf is not None:
        story.append(RLImage(map_buf, width=170 * mm, height=94 * mm, kind="proportional"))
        story.append(Paragraph(f"Geographic Verification Map ({_esc(map_provider)}): solid green = Registered Field Boundary; dashed blue = Approximate 30 m GPS Buffer.", body))
    else:
        story.append(_gps_area_drawing(claim))
    story.append(Spacer(1, 8))

    story.append(Paragraph("4. Satellite Analysis &amp; Provenance (Sentinel-2 NDVI)", h2))
    data_mode = derive_data_mode(sat)
    geom_meta = sat.get("analysis_geometry") or {}
    geom_status = geom_meta.get("status_label") or ("Verified registered polygon" if claim.get("field_polygon") else "Approximate GPS buffer")
    geom_label = f"{geom_status} — {geom_meta.get('label') or ('Registered Field Polygon' if claim.get('field_polygon') else 'Approximate 30 m GPS Buffer (not a verified farm boundary)')}"
    px_cnt = sat.get("selected_valid_pixel_count")
    px_tot = sat.get("selected_total_pixel_count")
    px_pct = sat.get("selected_valid_pixel_pct")
    valid_px_str = (
        f"{px_pct}% ({px_cnt}/{px_tot} pixels)" if px_cnt is not None and px_tot is not None
        else (f"{px_pct}%" if px_pct is not None else "-")
    )
    spatial_cov = sat.get("spatial_coverage") or (
        "LOW_SAMPLE" if (px_cnt is not None and px_cnt < 9)
        else ("MODERATE_SAMPLE" if (px_cnt is not None and px_cnt < 25)
              else ("ADEQUATE" if px_cnt is not None else "UNKNOWN"))
    )
    spatial_str = f"{spatial_cov} ({px_cnt} Sentinel-2 10 m pixel(s); >= 9 px / ~0.09 ha recommended)" if px_cnt is not None else spatial_cov
    acq_timing_note = sat_timing.get("note") or sat.get("selected_date_timing_note")
    acq_date_str = (
        f"{sat.get('selected_date') or 'None'}"
        + (f" [{acq_timing_note}]" if acq_timing_note else "")
        + f" (Claim Date: {claim.get('damage_date') or '-'})"
    )
    story.append(_kv_table([
        ["Data Classification & Status", f"{data_mode} | Processing Status: {sat.get('processing_status') or ('UNAVAILABLE' if sat.get('unavailable') else 'PROCESSED_OK')}"],
        ["Data Source & Collection", f"{sat.get('source') or '-'} | Collection: {sat.get('collection') or '-'}"],
        ["Sentinel-2 Scene / Item ID", sat.get("selected_scene_id") or "-"],
        ["Analysis Geometry", geom_label],
        ["Acquisition Date & Cloud %", f"{acq_date_str} | SCL Quality: {sat.get('selected_quality', 'UNAVAILABLE')} | Scene Cloud: {sat.get('cloud_pct') if sat.get('cloud_pct') is not None else '-'}%"],
        ["Cloud-Free Pixel Validity", valid_px_str],
        ["Spatial Sample Adequacy", spatial_str],
        ["NDVI Statistics", f"Mean: {sat.get('mean_ndvi')} | Min: {sat.get('min_ndvi')} | Max: {sat.get('max_ndvi')}"],
        ["Multi-Date Trend Status", f"{tr.get('status') or '-'} (Pre-claim: {tr.get('n_before', 0)}, Post-claim: {tr.get('n_after', 0)}) | Baseline: {tr.get('baseline')} | Significant Drop: {tr.get('significant_drop')} | Persistent Drop: {tr.get('persistent_drop')}"],
        ["Trend Evaluation Note", tr.get("reason") or "-"],
    ], body_style=body))
    story.append(Spacer(1, 5))

    sat_img_cells, sat_cap_cells = [], []
    rgb_file = sat.get("rgb_map_file")
    if rgb_file and os.path.exists(os.path.join(upload_dir, rgb_file)):
        sat_img_cells.append(RLImage(os.path.join(upload_dir, rgb_file), width=55 * mm, height=55 * mm))
        sat_cap_cells.append(Paragraph("Sentinel-2 L2A True Color RGB (10 m native pixels, contrast-stretched)", body))
    ndvi_map_file = sat.get("ndvi_map_file")
    if ndvi_map_file and os.path.exists(os.path.join(upload_dir, ndvi_map_file)):
        sat_img_cells.append(RLImage(os.path.join(upload_dir, ndvi_map_file), width=55 * mm, height=55 * mm))
        outline_lbl = "Registered Field Polygon" if claim.get("field_polygon") else "30 m GPS buffer"
        sat_cap_cells.append(Paragraph(f"NDVI Spatial Map (Red <=0.15 Bare/Water, Yellow 0.35 Stressed, Green >=0.60 Healthy; White = {outline_lbl})", body))
    if sat_img_cells:
        story.append(Table([sat_img_cells, sat_cap_cells], colWidths=[80 * mm] * len(sat_img_cells)))
        story.append(Spacer(1, 5))

    trend_chart = _ndvi_trend_drawing(sat.get("series", []), tr.get("baseline"))
    if trend_chart is not None:
        story.append(Paragraph("<b>NDVI Time-Series Graph (Valid/Partial Observations Only):</b>", body))
        story.append(trend_chart)
        story.append(Spacer(1, 5))
    elif sat.get("series"):
        story.append(Paragraph("<i>Single valid observation or insufficient dates: temporal NDVI line graph omitted.</i>", body))

    if sat.get("series"):
        s_rows = [["Date", "Mean NDVI", "Min", "Max", "Clear %", "Quality"]]
        for s in sat["series"][:18]:
            cf = s.get("clear_frac")
            cf_str = f"{round(cf * 100)}%" if cf is not None else "-"
            s_rows.append([str(s.get("date") or "-"), str(s.get("ndvi") if s.get("ndvi") is not None else "-"), str(s.get("min_ndvi") if s.get("min_ndvi") is not None else "-"), str(s.get("max_ndvi") if s.get("max_ndvi") is not None else "-"), cf_str, str(s.get("status") or "-")])
        st = Table(s_rows, colWidths=[28 * mm, 26 * mm, 24 * mm, 24 * mm, 24 * mm, 32 * mm])
        st.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#134e2e")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ]))
        story.append(st)
        story.append(Spacer(1, 5))

    warnings_list = list(sat.get("warnings", []))
    tr_base = tr.get("baseline")
    is_legacy_sat = (
        not sat.get("reflectance_pipeline")
        and sat.get("collection") == "sentinel-2-l2a"
        and (
            (sat.get("mean_ndvi") is not None and sat.get("mean_ndvi") >= 0.95)
            or (tr_base is not None and tr_base >= 0.95)
            or any(s.get("ndvi") is not None and s.get("ndvi") >= 0.95 for s in sat.get("series", []))
        )
    )
    if is_legacy_sat:
        warnings_list.insert(
            0,
            "Historical Record Notice: This archived claim was processed before the Sentinel-2 BOA reflectance offset fix "
            "and may show inflated NDVI (~1.0). Stored results and officer decisions remain unchanged; controlled re-evaluation may be performed in a future approved task.",
        )
    if tr.get("seasonality_note") and tr["seasonality_note"] not in warnings_list:
        warnings_list.append(tr["seasonality_note"])
    if px_cnt is not None and px_cnt < 9 and not any("low spatial coverage" in w.lower() for w in warnings_list):
        warnings_list.insert(
            0,
            f"Very low spatial coverage: only {px_cnt} valid 10 m Sentinel-2 pixel(s) in analysis area "
            "(minimum 9 pixels / ~0.09 ha recommended). 100% cloud-free pixel validity does not guarantee adequate spatial coverage due to mixed boundary pixels; manual verification required.",
        )
    for w in warnings_list:
        story.append(Paragraph(f"Limitation / Warning: {_esc(w)}", body))
    for e in sat.get("errors", []):
        story.append(Paragraph(f"Retrieval Error Note: {_esc(e)}", body))

    history = claim.get("decision_history") or []
    if history or claim.get("decision"):
        story.append(Spacer(1, 8))
        story.append(Paragraph("5. Officer Decision &amp; Audit Trail", h2))
        if history:
            h_rows = [["Timestamp", "Officer ID", "Previous", "New Status", "Decision", "Remarks"]]
            for h in history:
                h_rows.append([
                    str(h.get("timestamp") or "-"),
                    str(h.get("officer_id") or "-"),
                    str(h.get("previous_status") or "-"),
                    str(h.get("new_status") or "-"),
                    str(h.get("decision") or "-"),
                    Paragraph(_esc(h.get("remarks") or "-"), body),
                ])
            ht = Table(h_rows, colWidths=[30 * mm, 22 * mm, 24 * mm, 28 * mm, 28 * mm, 43 * mm])
            ht.setStyle(TableStyle([
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#134e2e")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7.6),
                ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]))
            story.append(ht)
        else:
            story.append(_kv_table([
                ["Workflow Status", _derive_workflow_status(claim)],
                ["Decision", claim.get("decision") or "-"],
                ["Officer ID & Time", f"{claim.get('decided_by') or '-'} | {claim.get('decided_at') or '-'}"],
                ["Officer Remarks", claim.get("officer_remarks") or "-"],
            ], body_style=body))

    doc.build(story)
    return buf.getvalue()

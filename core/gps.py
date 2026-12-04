"""GPS verification: checks whether phone and photo EXIF locations fall inside/near the registered field."""
import math
import re

EARTH_RADIUS_M = 6371000.0
_COORD_PAIR_RE = re.compile(
    r"^\s*([+-]?\d+(?:\.\d+)?)\s*[,;\s]+\s*([+-]?\d+(?:\.\d+)?)\s*$"
)


def parse_coordinate_query(query: str):
    """Parse a 'lat, lon' or 'lat lon' string into a valid (lat, lon) tuple, else None."""
    if not isinstance(query, str):
        return None
    m = _COORD_PAIR_RE.match(query.strip())
    if not m:
        return None
    try:
        lat = float(m.group(1))
        lon = float(m.group(2))
    except ValueError:
        return None
    if not (math.isfinite(lat) and math.isfinite(lon)):
        return None
    if -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
        return (round(lat, 6), round(lon, 6))
    return None


def haversine_m(lat1, lon1, lat2, lon2):
    """Great-circle distance in meters between two (lat, lon) coordinates."""
    p1, p2 = math.radians(lat1), math.radians(lat2)
    a = (
        math.sin((p2 - p1) / 2) ** 2
        + math.cos(p1) * math.cos(p2) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    )
    return 2 * EARTH_RADIUS_M * math.asin(min(1.0, math.sqrt(a)))


def polygon_centroid(polygon):
    """Return (lat, lon) centroid for a list of (lat, lon) vertices."""
    n = len(polygon)
    return (sum(p[0] for p in polygon) / n, sum(p[1] for p in polygon) / n)


def _to_local_xy(lat, lon, origin):
    lat0, lon0 = origin
    x = math.radians(lon - lon0) * EARTH_RADIUS_M * math.cos(math.radians(lat0))
    y = math.radians(lat - lat0) * EARTH_RADIUS_M
    return (x, y)


def _point_seg_dist(px, py, x1, y1, x2, y2):
    dx, dy = x2 - x1, y2 - y1
    seg_len2 = dx * dx + dy * dy
    if seg_len2 == 0:
        return math.hypot(px - x1, py - y1)
    t = max(0.0, min(1.0, ((px - x1) * dx + (py - y1) * dy) / seg_len2))
    return math.hypot(px - (x1 + t * dx), py - (y1 + t * dy))


def point_in_polygon(lat, lon, polygon):
    """Ray-casting point-in-polygon check for (lat, lon) against polygon vertices."""
    if not polygon or len(polygon) < 3:
        return False
    origin = polygon_centroid(polygon)
    px, py = _to_local_xy(lat, lon, origin)
    pts = [_to_local_xy(a, b, origin) for a, b in polygon]
    inside = False
    j = len(pts) - 1
    for i in range(len(pts)):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if ((yi > py) != (yj > py)) and (px < (xj - xi) * (py - yi) / ((yj - yi) or 1e-12) + xi):
            inside = not inside
        j = i
    return inside


def distance_to_polygon_m(lat, lon, polygon):
    """Return 0.0 if (lat, lon) is inside polygon, else shortest distance in meters to boundary."""
    if point_in_polygon(lat, lon, polygon):
        return 0.0
    origin = polygon_centroid(polygon)
    px, py = _to_local_xy(lat, lon, origin)
    pts = [_to_local_xy(a, b, origin) for a, b in polygon]
    return min(
        _point_seg_dist(px, py, *pts[i], *pts[(i + 1) % len(pts)])
        for i in range(len(pts))
    )


def polygon_area_ha(polygon):
    """Approximate area in hectares using shoelace formula in local meters."""
    if not polygon or len(polygon) < 3:
        return 0.0
    origin = polygon_centroid(polygon)
    pts = [_to_local_xy(a, b, origin) for a, b in polygon]
    area2 = sum(
        pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
        for i in range(len(pts))
    )
    return round(abs(area2) / 2.0 / 10000.0, 3)


def _orient(ax, ay, bx, by, cx, cy):
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_properly_intersect(p1, p2, p3, p4, eps=1e-9):
    """Return True if closed segments (p1,p2) and (p3,p4) properly cross each other."""
    o1 = _orient(p1[0], p1[1], p2[0], p2[1], p3[0], p3[1])
    o2 = _orient(p1[0], p1[1], p2[0], p2[1], p4[0], p4[1])
    o3 = _orient(p3[0], p3[1], p4[0], p4[1], p1[0], p1[1])
    o4 = _orient(p3[0], p3[1], p4[0], p4[1], p2[0], p2[1])
    return ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    )


def _is_self_intersecting(local_pts):
    n = len(local_pts)
    if n < 4:
        return False
    for i in range(n):
        a1, a2 = local_pts[i], local_pts[(i + 1) % n]
        for j in range(i + 2, n):
            if i == 0 and j == n - 1:
                continue
            b1, b2 = local_pts[j], local_pts[(j + 1) % n]
            if _segments_properly_intersect(a1, a2, b1, b2):
                return True
    return False


def validate_polygon(
    polygon,
    min_adequate_ha=0.09,
    large_warn_ha=200.0,
    max_plausible_ha=5000.0,
    require_polygon=False,
):
    """Validate field coordinates, vertex ordering, and parcel scale without inventing universal caps.

    Returns dict: {ok, errors, warnings, area_ha, vertices, self_intersecting, boundary_status}.
    """
    errors, warnings = [], []
    if not isinstance(polygon, (list, tuple)) or not polygon:
        return {
            "ok": False,
            "errors": ["At least one GPS coordinate is required."],
            "warnings": [],
            "area_ha": None,
            "vertices": 0,
            "self_intersecting": False,
            "boundary_status": "INVALID",
        }

    clean = []
    for idx, pt in enumerate(polygon):
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            errors.append(f"Vertex {idx + 1} must be a [lat, lon] coordinate pair.")
            continue
        try:
            lat = float(pt[0])
            lon = float(pt[1])
        except (TypeError, ValueError):
            errors.append(f"Vertex {idx + 1} has non-numeric coordinates.")
            continue
        if not (math.isfinite(lat) and math.isfinite(lon)):
            errors.append(f"Vertex {idx + 1} has non-finite coordinates.")
            continue
        if abs(lat) > 90.0:
            if abs(lon) <= 90.0:
                errors.append(f"Vertex {idx + 1} coordinates ({lat}, {lon}) appear reversed; expected (lat, lon) with latitude in [-90, 90].")
            else:
                errors.append(f"Vertex {idx + 1} latitude {lat} is outside valid [-90, 90] range.")
            continue
        if abs(lon) > 180.0:
            errors.append(f"Vertex {idx + 1} longitude {lon} is outside valid [-180, 180] range.")
            continue
        clean.append((lat, lon))

    # Drop consecutive coincident/duplicate vertices (and explicit closing vertex)
    deduped = []
    for pt in clean:
        if not deduped or haversine_m(deduped[-1][0], deduped[-1][1], pt[0], pt[1]) >= 0.5:
            deduped.append(pt)
    if len(deduped) >= 2 and haversine_m(deduped[0][0], deduped[0][1], deduped[-1][0], deduped[-1][1]) < 0.5:
        deduped = deduped[:-1]
    clean = deduped

    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "area_ha": None,
            "vertices": len(clean),
            "self_intersecting": False,
            "boundary_status": "INVALID",
        }

    if len(clean) < 3:
        msg = "Fewer than 3 distinct boundary corners provided; satellite checks will fall back to an approximate 30 m GPS buffer."
        if require_polygon:
            errors.append("At least 3 distinct boundary corners are required to register a verified farm polygon (a single point or city location cannot be saved as a farm boundary).")
            return {
                "ok": False,
                "errors": errors,
                "warnings": warnings,
                "area_ha": None,
                "vertices": len(clean),
                "self_intersecting": False,
                "boundary_status": "INCOMPLETE",
            }
        warnings.append(msg)
        return {
            "ok": True,
            "errors": [],
            "warnings": warnings,
            "area_ha": None,
            "vertices": len(clean),
            "self_intersecting": False,
            "boundary_status": "APPROXIMATE_POINT",
        }

    origin = polygon_centroid(clean)
    local_pts = [_to_local_xy(a, b, origin) for a, b in clean]
    area_ha = polygon_area_ha(clean)
    crossed = _is_self_intersecting(local_pts)

    if area_ha < 0.0005:
        errors.append("Field polygon has near-zero area (vertices appear collinear or identical).")
    if crossed:
        errors.append("Field polygon edges cross each other (self-intersecting geometry); mark vertices in perimeter order.")
    if area_ha > max_plausible_ha:
        errors.append(f"Field polygon area ({area_ha} ha) exceeds plausible single-parcel limit ({max_plausible_ha} ha) and may represent a city or region rather than one farm.")

    if area_ha < min_adequate_ha:
        warnings.append(
            f"Very small field boundary ({area_ha} ha): likely contains fewer than 9 Sentinel-2 10 m pixels "
            "(~0.09 ha minimum recommended for reliable field-level NDVI)."
        )
    elif area_ha > large_warn_ha:
        warnings.append(
            f"Unusually large field boundary ({area_ha} ha): verify boundary covers one insured plot rather than a wide region."
        )

    return {
        "ok": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
        "area_ha": area_ha,
        "vertices": len(clean),
        "self_intersecting": crossed,
        "boundary_status": "VERIFIED_POLYGON" if len(errors) == 0 else "INVALID",
    }


def check(field, phone=None, exif=None, radius_m=200, match_m=300, polygon=None, boundary_tolerance_m=50):
    """Check phone and photo EXIF GPS against a field point or polygon boundary.
    Missing input -> None (unknown), never penalized. GPS agreement is supporting evidence only."""
    use_poly = bool(polygon and len(polygon) >= 3)
    out = {
        "radius_m": boundary_tolerance_m if use_poly else radius_m,
        "boundary_mode": "polygon" if use_poly else "point_radius",
        "area_ha": polygon_area_ha(polygon) if use_poly else None,
        "phone_inside": None,
        "phone_distance_m": None,
        "exif_inside": None,
        "exif_distance_m": None,
        "exif_matches_phone": None,
        "exif_phone_distance_m": None,
        "exif_status": "NO_EXIF_GPS",
        "exif_phone_status": "UNAVAILABLE",
        "location_caveat": "GPS agreement is supporting location evidence only and does not prove that the photograph depicts the registered farm.",
    }
    def _eval_pt(pt):
        if use_poly:
            d = distance_to_polygon_m(*pt, polygon)
            return round(d), d <= boundary_tolerance_m
        d = haversine_m(*field, *pt)
        return round(d), d <= radius_m

    if (field or use_poly) and phone:
        d, inside = _eval_pt(phone)
        out.update(phone_distance_m=d, phone_inside=inside)
    if (field or use_poly) and exif:
        d, inside = _eval_pt(exif)
        out.update(exif_distance_m=d, exif_inside=inside)
        out["exif_status"] = (
            ("INSIDE_POLYGON" if use_poly else "INSIDE_BUFFER")
            if inside
            else ("OUTSIDE_POLYGON" if use_poly else "OUTSIDE_BUFFER")
        )
    if phone and exif:
        ep_dist = round(haversine_m(*phone, *exif))
        out["exif_phone_distance_m"] = ep_dist
        out["exif_matches_phone"] = ep_dist <= match_m
        out["exif_phone_status"] = "MATCH" if out["exif_matches_phone"] else "MISMATCH"
    return out

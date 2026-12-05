"""CropVerify: AI-assisted crop insurance claim verification (decision support only).
Run: python app.py   (add --https for phone GPS/camera on a real phone)"""
import concurrent.futures
import csv
import datetime as dt
import functools
import io
import json
import math
import os
import posixpath
import re
import sys
import threading
import time
import urllib.parse
import urllib.request
import uuid
from flask import Flask, Response, abort, jsonify, redirect, render_template, request, send_from_directory, session
from core import auth, forensics, fusion, gps, pdf_report, satellite, trend

BASE = os.path.dirname(os.path.abspath(__file__))
UP = os.path.join(BASE, "static", "uploads")
os.makedirs(UP, exist_ok=True)
DB = os.path.join(BASE, "data", "claims.json")
os.makedirs(os.path.dirname(DB), exist_ok=True)
MAX_PHOTO_BYTES = 15 * 1024 * 1024

app = Flask(__name__)
app.secret_key = os.environ.get("CROPVERIFY_SECRET_KEY") or "cropverify-local-dev-session-key"
app.config.update(
    SESSION_COOKIE_HTTPONLY=True,
    SESSION_COOKIE_SAMESITE="Lax",
    MAX_CONTENT_LENGTH=16 * 1024 * 1024,
)
if os.environ.get("CROPVERIFY_REQUIRE_HTTPS") == "1" or "--https" in sys.argv:
    app.config["SESSION_COOKIE_SECURE"] = True
ALLOW_UPLOAD = os.environ.get("CROPVERIFY_ALLOW_UPLOAD", "1") != "0" and "--no-upload" not in sys.argv
DEV_MODE = os.environ.get("CROPVERIFY_DEV_MODE") == "1"
_LAST_GEOCODE_TS = 0.0
_CLAIMS_LOCK = threading.RLock()

WORKFLOW_STATUSES = (
    "Submitted",
    "Under Review",
    "Additional Evidence Required",
    "Approved",
    "Rejected",
)
DECISION_TO_STATUS = {
    "Approved": "Approved",
    "Rejected": "Rejected",
    "Additional Evidence Required": "Additional Evidence Required",
    "Under Review": "Under Review",
    "Field visit": "Under Review",
}


def claim_workflow_status(claim_row: dict) -> str:
    """Derive canonical workflow status backwards-compatibly without mutating historical claims."""
    explicit = claim_row.get("status")
    if explicit in WORKFLOW_STATUSES:
        return explicit
    dec = claim_row.get("decision")
    if dec in DECISION_TO_STATUS:
        return DECISION_TO_STATUS[dec]
    return "Submitted"


def _is_test_or_demo_claim(r):
    sat = r.get("satellite", {})
    return bool(
        r.get("is_demo")
        or str(r.get("id", "")).startswith("demo_")
        or "[DEMO]" in (r.get("field_name") or "")
        or sat.get("simulated")
        or sat.get("data_mode") == "OFFLINE TEST DATA"
    )


def _is_demo_field(f):
    return f.get("id") == "demo_fld" or "[DEMO]" in (f.get("name") or "")


def _fields_path():
    return os.path.join(os.path.dirname(DB), "fields.json")


def _farmers_path():
    return os.path.join(os.path.dirname(DB), "farmers.json")


def _load_json(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def _save_json(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=2)


def load():
    return _load_json(DB)


def save(rows):
    _save_json(DB, rows)


def load_fields():
    return _load_json(_fields_path())


def save_fields(rows):
    _save_json(_fields_path(), rows)


def current_farmer():
    if session.get("role") != "farmer":
        return None
    return auth.get_farmer(_farmers_path(), session.get("farmer_id"))


@app.context_processor
def inject_auth():
    farmer = current_farmer()
    return {
        "current_farmer": farmer,
        "current_role": session.get("role"),
        "officer_user": session.get("officer_user") if session.get("role") == "officer" else None,
    }


def farmer_required(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("role") == "officer":
            abort(403)
        if not current_farmer():
            if request.is_json or request.path.startswith("/api/") or request.path == "/submit":
                return jsonify(error="Farmer login required."), 401
            return redirect(f"/login?next={urllib.parse.quote(request.full_path.rstrip('?'))}")
        return fn(*args, **kwargs)

    return wrapper


def officer_required(fn):
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if session.get("role") == "farmer":
            abort(403)
        if session.get("role") != "officer":
            return redirect(f"/officer/login?next={urllib.parse.quote(request.full_path.rstrip('?'))}")
        return fn(*args, **kwargs)

    return wrapper


def _can_access_claim(claim_row):
    if session.get("role") == "officer":
        return True
    farmer = current_farmer()
    if farmer and claim_row.get("farmer_id") == farmer["id"]:
        return True
    return False


_CLAIM_ID_RE = re.compile(r"^[A-Za-z0-9_-]{2,32}$")
_ASSET_NAME_RE = re.compile(r"^[A-Za-z0-9_.-]{1,80}$")
_CSV_FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def _safe_internal_next(raw_next, default_path: str) -> str:
    """Allow only safe single-origin relative paths for login redirects."""
    candidate = (raw_next or "").strip()
    if not candidate or "\\" in candidate or any(ord(ch) < 32 for ch in candidate):
        return default_path
    if not candidate.startswith("/") or candidate.startswith("//"):
        return default_path
    parsed = urllib.parse.urlsplit(candidate)
    if parsed.scheme or parsed.netloc:
        return default_path
    return candidate


def _safe_csv_cell(val):
    """Neutralize spreadsheet formula injection while preserving numbers and null cells."""
    if val is None or isinstance(val, (int, float)):
        return val
    s = str(val)
    if not s:
        return s
    stripped = s.lstrip(" ")
    if s[0] in _CSV_FORMULA_PREFIXES or (stripped and stripped[0] in _CSV_FORMULA_PREFIXES):
        return "'" + s
    return s


def _allowed_claim_assets(claim_row: dict) -> set[str]:
    cid = claim_row.get("id") or ""
    allowed = {
        f"{cid}.jpg",
        f"{cid}_ela.png",
        f"{cid}_reg_ela.png",
        f"{cid}_tamper_loc.png",
        f"{cid}_ndvi.png",
        f"{cid}_s2_rgb.png",
    }
    sat = claim_row.get("satellite") or {}
    for key in ("ndvi_map_file", "rgb_map_file"):
        fname = sat.get(key)
        if isinstance(fname, str) and _ASSET_NAME_RE.fullmatch(fname) and ".." not in fname:
            if fname.startswith(f"{cid}_") or fname.startswith(f"{cid}."):
                allowed.add(fname)
    return allowed


@app.before_request
def _block_direct_claim_uploads():
    norm = posixpath.normpath(request.path.replace("\\", "/")).lower()
    if norm == "/static/uploads" or norm.startswith("/static/uploads/"):
        abort(403)


@app.errorhandler(413)
def handle_request_too_large(_err):
    if request.is_json or request.path == "/submit" or request.path.startswith("/api/") or request.path.startswith("/fields"):
        return jsonify(error="Request exceeds the 16 MB maximum upload limit."), 413
    return "Request payload exceeds the allowed size limit (16 MB max).", 413


def ll(a, b):
    try:
        lat, lon = float(a), float(b)
        if math.isfinite(lat) and math.isfinite(lon) and -90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0:
            return (lat, lon)
    except (TypeError, ValueError):
        pass
    return None


def rows_hashes(rows, farmer_id=None, include_demo=False):
    out = []
    for r in rows:
        if not include_demo and _is_test_or_demo_claim(r):
            continue
        out.append({
            "id": r["id"],
            "sha": r["photo"]["sha256"],
            "dhash": r["photo"].get("dhash"),
            "phash": r["photo"].get("phash"),
            "farmer_id": r.get("farmer_id"),
            "same_farmer": bool(farmer_id and r.get("farmer_id") == farmer_id),
            "workflow_status": claim_workflow_status(r),
        })
    return out


def _buffer_ring_lonlat(lat, lon, radius_m=30.0, steps=24):
    """Return a GeoJSON-ready [lon, lat] ring approximating a circular GPS buffer."""
    dlat = radius_m / 111320.0
    dlon = radius_m / max(1e-6, 111320.0 * math.cos(math.radians(lat)))
    ring = []
    for i in range(steps):
        ang = 2.0 * math.pi * i / steps
        ring.append([round(lon + dlon * math.cos(ang), 6), round(lat + dlat * math.sin(ang), 6)])
    ring.append(ring[0])
    return ring


def build_claim_geojson(claim):
    """Build a GeoJSON FeatureCollection distinguishing 30m GPS buffer from verified polygon."""
    lat, lon = claim["field"][0], claim["field"][1]
    poly = claim.get("field_polygon")
    has_poly = bool(poly and len(poly) >= 3)
    features = [
        {
            "type": "Feature",
            "properties": {
                "role": "submitted_gps",
                "claim_id": claim["id"],
                "label": "Registered Field Center" if has_poly else "Submitted Field GPS",
            },
            "geometry": {"type": "Point", "coordinates": [lon, lat]},
        },
        {
            "type": "Feature",
            "properties": {
                "role": "approx_30m_buffer",
                "claim_id": claim["id"],
                "radius_m": 30,
                "verified_boundary": False,
                "label": "Approximate 30 m GPS Buffer (not a verified farm boundary)",
            },
            "geometry": {"type": "Polygon", "coordinates": [_buffer_ring_lonlat(lat, lon, 30.0)]},
        },
    ]
    if has_poly:
        ring = [[p[1], p[0]] for p in poly]
        if ring[0] != ring[-1]:
            ring.append(ring[0])
        features.append({
            "type": "Feature",
            "properties": {
                "role": "registered_field_polygon",
                "claim_id": claim["id"],
                "field_name": claim.get("field_name"),
                "area_ha": claim.get("gps", {}).get("area_ha"),
                "verified_boundary": True,
                "label": "Registered Field Boundary Polygon",
            },
            "geometry": {"type": "Polygon", "coordinates": [ring]},
        })
    return {"type": "FeatureCollection", "features": features}


# --- Public Home & Authentication ---
@app.get("/")
def index():
    return render_template("home.html", tab="home")


@app.route("/login", methods=["GET", "POST"])
def farmer_login():
    otp_status = auth.otp_provider_status()
    err = None
    tab_mode = request.args.get("mode", "login")
    if request.method == "POST":
        phone = request.form.get("phone", "")
        password = request.form.get("password", "")
        farmer = auth.authenticate_farmer(_farmers_path(), phone, password)
        if farmer:
            session.clear()
            session["role"] = "farmer"
            session["farmer_id"] = farmer["id"]
            nxt = _safe_internal_next(request.form.get("next") or request.args.get("next"), "/farmer/dashboard")
            return redirect(nxt)
        err = "Invalid mobile number or password."
    return render_template("login.html", tab="login", error=err, otp_status=otp_status, mode=tab_mode)


@app.post("/register")
def farmer_register():
    otp_status = auth.otp_provider_status()
    farmer, err = auth.create_farmer(
        _farmers_path(),
        phone=request.form.get("phone", ""),
        name=request.form.get("name", ""),
        password=request.form.get("password", ""),
        district=request.form.get("district", ""),
        village=request.form.get("village", ""),
        preferred_crop=request.form.get("preferred_crop", "Paddy"),
    )
    if err:
        return render_template("login.html", tab="login", error=err, otp_status=otp_status, mode="register"), 400
    session.clear()
    session["role"] = "farmer"
    session["farmer_id"] = farmer["id"]
    return redirect("/farmer/dashboard")


@app.post("/auth/otp/request")
def otp_request():
    phone = (request.get_json(silent=True) or request.form).get("phone", "")
    farmer = auth.find_farmer_by_phone(_farmers_path(), phone)
    if not farmer:
        return jsonify(error="No farmer account registered with that mobile number."), 404
    ok, res = auth.request_otp(phone)
    if not ok:
        if not auth.otp_provider_status()["configured"]:
            code_http = 503
        elif "wait " in res.lower() or "too many" in res.lower():
            code_http = 429
        else:
            code_http = 400
        return jsonify(error=res), code_http
    return jsonify(ok=True, status=res.get("status"), to=res.get("to"), cooldown_sec=res.get("cooldown_sec", 60))


@app.post("/auth/otp/verify")
def otp_verify():
    payload = request.get_json(silent=True) or request.form
    phone = payload.get("phone", "")
    code = payload.get("code", "")
    farmer = auth.find_farmer_by_phone(_farmers_path(), phone)
    if not farmer:
        return jsonify(error="No farmer account registered with that mobile number."), 404
    ok, res = auth.verify_otp(phone, code)
    if not ok:
        if not auth.otp_provider_status()["configured"]:
            code_http = 503
        elif "too many" in res.lower():
            code_http = 429
        else:
            code_http = 401
        return jsonify(error=res), code_http
    session.clear()
    session["role"] = "farmer"
    session["farmer_id"] = farmer["id"]
    return jsonify(ok=True, url="/farmer/dashboard")


@app.route("/officer/login", methods=["GET", "POST"])
def officer_login():
    err = None
    if request.method == "POST":
        username = request.form.get("username", "")
        password = request.form.get("password", "")
        if auth.officer_auth_blocked():
            err = "Officer authentication requires CROPVERIFY_OFFICER_USER and CROPVERIFY_OFFICER_PASS environment variables."
        elif auth.verify_officer(username, password):
            session.clear()
            session["role"] = "officer"
            session["officer_user"] = username.strip()
            nxt = _safe_internal_next(request.form.get("next") or request.args.get("next"), "/dashboard")
            return redirect(nxt)
        else:
            err = "Invalid officer credentials."
    return render_template(
        "officer_login.html",
        tab="officer",
        error=err,
        using_dev_defaults=not auth.officer_env_configured(),
        auth_blocked=auth.officer_auth_blocked(),
    )


@app.route("/logout", methods=["GET", "POST"])
def logout():
    session.clear()
    return redirect("/")


# --- Farmer Portal ---
@app.get("/farmer/dashboard")
@farmer_required
def farmer_dashboard():
    farmer = current_farmer()
    my_fields = [f for f in load_fields() if f.get("farmer_id") == farmer["id"] and not _is_demo_field(f)]
    raw_claims = sorted(
        [c for c in load() if c.get("farmer_id") == farmer["id"] and not _is_test_or_demo_claim(c)],
        key=lambda r: r.get("created", ""),
        reverse=True,
    )
    my_claims = [{**c, "workflow_status": claim_workflow_status(c)} for c in raw_claims]
    status_counts = {st: sum(1 for c in my_claims if c["workflow_status"] == st) for st in WORKFLOW_STATUSES}
    kpis = {
        "fields": len(my_fields),
        "total_claims": len(my_claims),
        "submitted": status_counts["Submitted"],
        "under_review": status_counts["Under Review"],
        "action_needed": status_counts["Additional Evidence Required"],
        "in_review_or_action": status_counts["Under Review"] + status_counts["Additional Evidence Required"],
        "approved": status_counts["Approved"],
        "rejected": status_counts["Rejected"],
    }
    return render_template(
        "farmer_dashboard.html",
        tab="farmer_dashboard",
        farmer=farmer,
        fields=my_fields,
        claims=my_claims,
        kpis=kpis,
        action_needed_count=status_counts["Additional Evidence Required"],
        profile_saved=request.args.get("saved") == "1",
        profile_error=request.args.get("err"),
    )


@app.post("/farmer/profile")
@farmer_required
def farmer_profile_update():
    farmer = current_farmer()
    _, err = auth.update_farmer_profile(
        _farmers_path(),
        farmer["id"],
        name=request.form.get("name", ""),
        district=request.form.get("district", ""),
        village=request.form.get("village", ""),
        preferred_crop=request.form.get("preferred_crop", "Paddy"),
    )
    if err:
        return redirect(f"/farmer/dashboard?err={urllib.parse.quote(err)}")
    return redirect("/farmer/dashboard?saved=1")


def _classify_geocode_granularity(item: dict) -> str:
    """Classify Nominatim place granularity so city/district matches are distinguished from villages/addresses."""
    addr_type = (item.get("addresstype") or item.get("type") or "").lower()
    cat = (item.get("category") or item.get("class") or "").lower()
    if addr_type in ("country", "state", "region", "county", "state_district", "district", "city", "town", "municipality", "administrative"):
        return "city_or_region"
    if addr_type in ("village", "hamlet", "suburb", "neighbourhood", "locality", "quarter", "farm", "isolated_dwelling"):
        return "village_or_locality"
    if cat == "boundary":
        return "city_or_region"
    return "address_or_poi"


def _prepare_field_geometry(payload: dict):
    """Validate and normalize a field boundary submission; rejects single points or invalid polygons."""
    raw_poly = payload.get("polygon") or []
    poly_chk = gps.validate_polygon(raw_poly, require_polygon=True)
    if not poly_chk["ok"]:
        return None, " ".join(poly_chk["errors"])
    polygon = []
    for pt in raw_poly:
        c = ll(pt[0], pt[1])
        if c:
            lat_r, lon_r = round(c[0], 6), round(c[1], 6)
            if not polygon or gps.haversine_m(polygon[-1][0], polygon[-1][1], lat_r, lon_r) >= 0.5:
                polygon.append([lat_r, lon_r])
    if len(polygon) >= 2 and gps.haversine_m(polygon[0][0], polygon[0][1], polygon[-1][0], polygon[-1][1]) < 0.5:
        polygon = polygon[:-1]
    if len(polygon) < 3:
        return None, "At least 3 distinct boundary corners are required to save a verified farm polygon."
    center = gps.polygon_centroid(polygon)
    return {
        "polygon": polygon,
        "center": [round(center[0], 6), round(center[1], 6)],
        "area_ha": poly_chk["area_ha"],
        "warnings": poly_chk["warnings"],
        "boundary_status": poly_chk.get("boundary_status", "VERIFIED_POLYGON"),
    }, None


@app.get("/fields")
@farmer_required
def fields_page():
    farmer = current_farmer()
    flds = [f for f in load_fields() if f.get("farmer_id") == farmer["id"] and not _is_demo_field(f)]
    edit_id = (request.args.get("edit") or "").strip()
    edit_field = next((f for f in flds if f.get("id") == edit_id), None) if edit_id else None
    return render_template("fields.html", tab="fields", fields=flds, farmer=farmer, edit_field=edit_field)


@app.post("/api/fields/validate")
@farmer_required
def validate_field_polygon_api():
    payload = request.get_json(silent=True) or {}
    raw_poly = payload.get("polygon") or []
    chk = gps.validate_polygon(raw_poly, require_polygon=True)
    clean_pts = []
    for pt in raw_poly:
        if isinstance(pt, (list, tuple)) and len(pt) == 2:
            c = ll(pt[0], pt[1])
            if c:
                clean_pts.append(c)
    center = None
    if clean_pts:
        c = gps.polygon_centroid(clean_pts)
        center = [round(c[0], 6), round(c[1], 6)]
    return jsonify({**chk, "center": center})


@app.post("/fields")
@farmer_required
def create_field():
    farmer = current_farmer()
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if not name:
        return jsonify(error="Field name is required."), 400
    geom, err = _prepare_field_geometry(payload)
    if err:
        return jsonify(error=err), 400
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows = load_fields()
    fid = uuid.uuid4().hex[:8]
    rows.append({
        "id": fid,
        "farmer_id": farmer["id"],
        "name": name,
        "farmer": (payload.get("farmer") or farmer["name"]).strip(),
        "crop": (payload.get("crop") or farmer.get("preferred_crop") or "Paddy").strip(),
        "center": geom["center"],
        "polygon": geom["polygon"],
        "area_ha": geom["area_ha"],
        "warnings": geom["warnings"],
        "boundary_verified": True,
        "boundary_status": "verified_polygon",
        "created": now,
        "updated": now,
    })
    save_fields(rows)
    return jsonify(
        ok=True,
        id=fid,
        area_ha=geom["area_ha"],
        center=geom["center"],
        polygon=geom["polygon"],
        warnings=geom["warnings"],
        boundary_status="verified_polygon",
    )


@app.post("/fields/<fid>/update")
@farmer_required
def update_field(fid):
    """Update an existing field polygon in fields.json without altering historical claim snapshots."""
    farmer = current_farmer()
    rows = load_fields()
    target = next((f for f in rows if f.get("id") == fid), None)
    if not target:
        return jsonify(error="Field not found."), 404
    if target.get("farmer_id") != farmer["id"]:
        return jsonify(error="You can only edit your own registered fields."), 403
    payload = request.get_json(silent=True) or {}
    name = (payload.get("name") or "").strip()
    if not name:
        return jsonify(error="Field name is required."), 400
    geom, err = _prepare_field_geometry(payload)
    if err:
        return jsonify(error=err), 400
    now = dt.datetime.now().isoformat(timespec="seconds")
    target["name"] = name
    target["farmer"] = (payload.get("farmer") or target.get("farmer") or farmer["name"]).strip()
    target["crop"] = (payload.get("crop") or target.get("crop") or farmer.get("preferred_crop") or "Paddy").strip()
    target["center"] = geom["center"]
    target["polygon"] = geom["polygon"]
    target["area_ha"] = geom["area_ha"]
    target["warnings"] = geom["warnings"]
    target["boundary_verified"] = True
    target["boundary_status"] = "verified_polygon"
    target["updated"] = now
    save_fields(rows)
    return jsonify(
        ok=True,
        id=fid,
        area_ha=geom["area_ha"],
        center=geom["center"],
        polygon=geom["polygon"],
        warnings=geom["warnings"],
        boundary_status="verified_polygon",
    )


@app.post("/fields/<fid>/delete")
@farmer_required
def delete_field(fid):
    farmer = current_farmer()
    all_fields = load_fields()
    target = next((f for f in all_fields if f["id"] == fid), None)
    if not target:
        abort(404)
    if target.get("farmer_id") != farmer["id"]:
        abort(403)
    save_fields([f for f in all_fields if f["id"] != fid])
    return redirect("/fields")


@app.get("/api/geocode")
@farmer_required
def geocode_place():
    """Search coordinates ('lat, lon') or places via OpenStreetMap Nominatim for map centering only."""
    global _LAST_GEOCODE_TS
    q = (request.args.get("q") or "").strip()
    if len(q) < 2:
        return jsonify(error="Enter at least 2 characters or coordinates (lat, lon) to search."), 400

    coord = gps.parse_coordinate_query(q)
    if coord:
        lat, lon = coord
        return jsonify(
            results=[{
                "display_name": f"Exact Coordinates: {lat:.6f}, {lon:.6f}",
                "lat": lat,
                "lon": lon,
                "type": "coordinates",
                "granularity": "exact_coordinates",
                "is_exact_coordinate": True,
                "center_only": True,
            }],
            attribution="Direct coordinate lookup (map centered — add corners on map to mark boundary)",
            is_coordinate_query=True,
        )

    elapsed = time.monotonic() - _LAST_GEOCODE_TS
    if elapsed < 1.0:
        time.sleep(1.0 - elapsed)
    _LAST_GEOCODE_TS = time.monotonic()
    params = urllib.parse.urlencode({
        "q": q,
        "format": "jsonv2",
        "limit": 6,
        "addressdetails": 1,
    })
    url = f"https://nominatim.openstreetmap.org/search?{params}"
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "CropVerify/1.0 (Agricultural Insurance Field Registration)",
            "Accept-Language": "en",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            items = json.loads(resp.read().decode("utf-8"))
        results = [
            {
                "display_name": it.get("display_name"),
                "lat": float(it["lat"]),
                "lon": float(it["lon"]),
                "type": it.get("type") or it.get("category") or "place",
                "granularity": _classify_geocode_granularity(it),
                "is_exact_coordinate": False,
                "center_only": True,
                "boundingbox": it.get("boundingbox"),
            }
            for it in items
        ]
        return jsonify(
            results=results,
            attribution="Search powered by OpenStreetMap Nominatim (map-centering helper only — not a verified farm boundary)",
            is_coordinate_query=False,
        )
    except Exception as e:
        return jsonify(error=f"Location search unavailable: {type(e).__name__}. You can still enter latitude/longitude directly (e.g. 13.4135, 74.7285), tap Use GPS, or pan the satellite map manually."), 502


@app.get("/claim/new")
@farmer_required
def new_claim_page():
    farmer = current_farmer()
    dev = DEV_MODE or request.args.get("dev") == "1"
    flds = [f for f in load_fields() if f.get("farmer_id") == farmer["id"] and not _is_demo_field(f)]
    preselect_field_id = (request.args.get("field_id") or "").strip()
    return render_template(
        "index.html",
        tab="claim",
        fields=flds,
        farmer=farmer,
        preselect_field_id=preselect_field_id,
        allow_upload=ALLOW_UPLOAD,
        dev_mode=dev,
    )


@app.post("/submit")
@farmer_required
def submit():
    farmer = current_farmer()
    f = request.files.get("photo")
    field_id = (request.form.get("field_id") or "").strip()
    reg_field = next((x for x in load_fields() if x["id"] == field_id), None) if field_id else None
    if reg_field and reg_field.get("farmer_id") != farmer["id"]:
        return jsonify(error="Selected field does not belong to your farmer account."), 403
    field = ll(request.form.get("field_lat"), request.form.get("field_lon"))
    if not field and reg_field:
        field = tuple(reg_field["center"])
    if not f or not field:
        return jsonify(error="Photo and field GPS coordinates are required"), 400
    try:
        damage = dt.date.fromisoformat(request.form.get("damage_date", ""))
    except ValueError:
        return jsonify(error="Bad damage date"), 400

    source = "live" if request.form.get("source") == "live" else "upload"
    phone = ll(request.form.get("phone_lat"), request.form.get("phone_lon"))
    if not ALLOW_UPLOAD and (source != "live" or not phone):
        return jsonify(error="Live photo and live GPS are required. Gallery uploads are not accepted."), 400

    rows = load()
    raw_cid = (request.form.get("claim_id") or "").strip()
    if raw_cid:
        if not re.fullmatch(r"[A-Za-z0-9_-]{2,32}", raw_cid):
            return jsonify(error="Claim ID must be 2-32 characters (letters, numbers, - or _)."), 400
        if any(r["id"] == raw_cid for r in rows):
            return jsonify(error=f"Claim ID '{raw_cid}' already exists. Use a unique Claim ID."), 400
        cid = raw_cid
    else:
        cid = uuid.uuid4().hex[:8]
        while any(r["id"] == cid for r in rows):
            cid = uuid.uuid4().hex[:8]

    farmer_name = (request.form.get("farmer_name") or farmer.get("name") or "").strip()
    district = (request.form.get("district") or farmer.get("district") or "").strip()
    crop_type = (request.form.get("crop_type") or (reg_field.get("crop") if reg_field else "") or farmer.get("preferred_crop") or "Paddy").strip()

    data = f.read(MAX_PHOTO_BYTES + 1)
    if not data or len(data) > MAX_PHOTO_BYTES:
        return jsonify(error="Photograph file is empty or exceeds the 15 MB size limit."), 400
    raw_poly = reg_field.get("polygon") if reg_field else None
    poly_valid = bool(raw_poly and len(raw_poly) >= 3 and gps.validate_polygon(raw_poly, require_polygon=True)["ok"])
    polygon = [list(pt) for pt in raw_poly] if poly_valid else None
    analysis_center = tuple(reg_field["center"]) if (reg_field and polygon) else field
    csv_text = request.form.get("csv_text")
    known = rows_hashes(rows, farmer_id=farmer["id"], include_demo=bool(csv_text and csv_text.strip()))
    ndvi_map_path = os.path.join(UP, f"{cid}_ndvi.png")
    rgb_map_path = os.path.join(UP, f"{cid}_s2_rgb.png")

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        photo_fut = pool.submit(
            forensics.analyse,
            data,
            known,
            damage_date=str(damage),
            return_overlay=True,
            source=source,
            farmer_id=farmer["id"],
        )
        sat_fut = pool.submit(
            satellite.prepare_satellite_evidence,
            damage,
            *analysis_center,
            polygon=polygon,
            csv_text=csv_text,
            ndvi_map_path=ndvi_map_path,
            rgb_map_path=rgb_map_path,
            crop_type=crop_type,
        )
        try:
            photo, ela_img, tamper_overlay = photo_fut.result()
        except Exception:
            return jsonify(error="File is not a readable image"), 400
        sat = sat_fut.result()

    exif_gps = tuple(photo["exif"]["gps"]) if photo["exif"]["gps"] else None
    gres = gps.check(analysis_center, phone, exif_gps, polygon=polygon)
    try:
        acc_val = float(request.form.get("phone_accuracy_m", ""))
        gres["phone_accuracy_m"] = round(acc_val, 1) if (math.isfinite(acc_val) and acc_val >= 0.0) else None
    except (TypeError, ValueError):
        gres["phone_accuracy_m"] = None
    try:
        pt = dt.datetime.fromisoformat(request.form.get("phone_time", "").replace("Z", "+00:00"))
        gres["time_ok"] = abs((dt.datetime.now(dt.timezone.utc) - pt).total_seconds()) <= 600
    except ValueError:
        gres["time_ok"] = None

    result = fusion.fuse(photo, gres, sat, source, True, claim_id=cid)

    with _CLAIMS_LOCK:
        latest_rows = load()
        if any(r["id"] == cid for r in latest_rows):
            return jsonify(error=f"Claim ID '{cid}' already exists. Use a unique Claim ID."), 400

        with open(os.path.join(UP, f"{cid}.jpg"), "wb") as out_img:
            out_img.write(data)
        ela_img.save(os.path.join(UP, f"{cid}_ela.png"))
        reg_img = forensics.render_regional_ela(ela_img, photo["regional_ela"])
        reg_img.save(os.path.join(UP, f"{cid}_reg_ela.png"))
        if tamper_overlay is not None:
            tamper_overlay.save(os.path.join(UP, f"{cid}_tamper_loc.png"))

        latest_rows.append({
            "id": cid,
            "farmer_id": farmer["id"],
            "farmer_phone": farmer["phone"],
            "farmer_name": farmer_name,
            "district": district,
            "crop_type": crop_type,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "damage_date": str(damage),
            "cause": (request.form.get("cause") or "").strip(),
            "field_id": reg_field["id"] if reg_field else None,
            "field_name": reg_field["name"] if reg_field else None,
            "field_polygon": polygon,
            "field_area_ha": (reg_field.get("area_ha") or gps.polygon_area_ha(polygon)) if polygon else None,
            "field_boundary_verified": bool(polygon),
            "field": list(analysis_center),
            "submitted_gps": list(field),
            "phone": list(phone) if phone else None,
            "phone_time": request.form.get("phone_time"),
            "source": source,
            "photo": photo,
            "gps": gres,
            "satellite": sat,
            "result": result,
            "decision": None,
            "officer_remarks": "",
            "decided_at": None,
        })
        save(latest_rows)
    return jsonify(id=cid, url=f"/claim/{cid}")


def _has_legacy_reflectance_warning(claim_row):
    sat = claim_row.get("satellite", {})
    if sat.get("reflectance_pipeline") or sat.get("collection") != "sentinel-2-l2a":
        return False
    tr_base = sat.get("trend", {}).get("baseline")
    if (sat.get("mean_ndvi") is not None and sat.get("mean_ndvi") >= 0.95) or (tr_base is not None and tr_base >= 0.95):
        return True
    return any(s.get("ndvi") is not None and s.get("ndvi") >= 0.95 for s in sat.get("series", []))


# --- Claim Verification Report, PDF & GeoJSON ---
@app.get("/claim/<cid>")
def claim(cid):
    if session.get("role") not in ("farmer", "officer"):
        return redirect(f"/login?next=/claim/{cid}")
    c = next((r for r in load() if r["id"] == cid), None) or abort(404)
    if not _can_access_claim(c):
        abort(403)
    sat = c.get("satellite", {})
    valid_series = [
        s for s in sat.get("series", [])
        if s.get("ndvi") is not None
        and s.get("status", "VALID") != "UNRELIABLE"
        and (s.get("valid_pixel_count") is None or int(s.get("valid_pixel_count")) >= satellite.MIN_ADEQUATE_PIXELS)
    ]
    sat_timing = satellite.describe_acquisition_timing(sat.get("selected_date"), c.get("damage_date"))
    reg_ela_exists = os.path.exists(os.path.join(UP, f"{cid}_reg_ela.png"))
    tamper_loc_exists = os.path.exists(os.path.join(UP, f"{cid}_tamper_loc.png"))
    geojson = build_claim_geojson(c)
    tab_name = "dashboard" if session.get("role") == "officer" else "farmer_dashboard"
    return render_template(
        "report.html",
        tab=tab_name,
        c=c,
        workflow_status=claim_workflow_status(c),
        valid_series=valid_series,
        sat_timing=sat_timing,
        reg_ela_exists=reg_ela_exists,
        tamper_loc_exists=tamper_loc_exists,
        geojson=geojson,
        is_officer=(session.get("role") == "officer"),
        legacy_reflectance_warning=_has_legacy_reflectance_warning(c),
        decide_error=request.args.get("err"),
        decide_saved=request.args.get("saved") == "1",
    )


@app.get("/claim/<cid>/pdf")
def claim_pdf(cid):
    if session.get("role") not in ("farmer", "officer"):
        return redirect(f"/login?next=/claim/{cid}/pdf")
    c = next((r for r in load() if r["id"] == cid), None) or abort(404)
    if not _can_access_claim(c):
        abort(403)
    pdf_bytes = pdf_report.build_claim_pdf(c, UP)
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f"attachment; filename=cropverify_{cid}.pdf"},
    )


@app.get("/claim/<cid>/geojson")
def claim_geojson(cid):
    if session.get("role") not in ("farmer", "officer"):
        return jsonify(error="Authentication required"), 401
    c = next((r for r in load() if r["id"] == cid), None) or abort(404)
    if not _can_access_claim(c):
        abort(403)
    return jsonify(build_claim_geojson(c))


@app.get("/claim/<cid>/asset/<asset_name>")
def claim_asset(cid, asset_name):
    if session.get("role") not in ("farmer", "officer"):
        return jsonify(error="Authentication required"), 401
    if not _CLAIM_ID_RE.fullmatch(cid or ""):
        abort(404)
    c = next((r for r in load() if r["id"] == cid), None) or abort(404)
    if not _can_access_claim(c):
        abort(403)
    if (
        not asset_name
        or "/" in asset_name
        or "\\" in asset_name
        or ".." in asset_name
        or not _ASSET_NAME_RE.fullmatch(asset_name)
        or asset_name not in _allowed_claim_assets(c)
    ):
        abort(404)
    base_dir = os.path.realpath(UP)
    full_path = os.path.realpath(os.path.join(base_dir, asset_name))
    try:
        inside = os.path.commonpath([base_dir, full_path]) == base_dir
    except ValueError:
        inside = False
    if not inside or not os.path.isfile(full_path):
        abort(404)
    resp = send_from_directory(base_dir, asset_name)
    resp.headers["Cache-Control"] = "private, no-store"
    return resp


# --- Officer Portal ---
@app.post("/claim/<cid>/decide")
@officer_required
def decide(cid):
    decision_val = (request.form.get("d") or "").strip()
    if decision_val not in DECISION_TO_STATUS:
        return redirect(f"/claim/{cid}?err={urllib.parse.quote('Invalid officer decision selection.')}"), 400
    remarks = (request.form.get("remarks") or "").strip()
    rows = None
    with _CLAIMS_LOCK:
        rows = load()
        c = next((r for r in rows if r["id"] == cid), None) or abort(404)
        prev_status = claim_workflow_status(c)
        new_status = DECISION_TO_STATUS[decision_val]
        officer_id = session.get("officer_user") or "officer"
        ts = dt.datetime.now().isoformat(timespec="seconds")

        history = list(c.get("decision_history") or [])
        history.append({
            "claim_id": cid,
            "officer_id": officer_id,
            "previous_status": prev_status,
            "new_status": new_status,
            "decision": decision_val,
            "remarks": remarks,
            "timestamp": ts,
        })

        c["status"] = new_status
        c["decision"] = decision_val
        c["officer_remarks"] = remarks
        c["decided_at"] = ts
        c["decided_by"] = officer_id
        c["decision_history"] = history
        save(rows)
    return redirect(f"/claim/{cid}?saved=1")


@app.get("/dashboard")
@officer_required
def dashboard():
    dev = DEV_MODE or request.args.get("show_test") == "1"
    raw_rows = load()
    all_rows = raw_rows if dev else [r for r in raw_rows if not _is_test_or_demo_claim(r)]
    hidden_test_count = len(raw_rows) - len(all_rows)
    order = {"High": 0, "Medium": 1, "Low": 2}
    enriched = [
        {
            **r,
            "workflow_status": claim_workflow_status(r),
            "sat_timing": satellite.describe_acquisition_timing((r.get("satellite") or {}).get("selected_date"), r.get("damage_date")),
        }
        for r in all_rows
    ]
    all_sorted = sorted(enriched, key=lambda r: (order[r["result"]["level"]], -r["result"]["score"]))

    flt = request.args.get("filter", "All")
    if flt in ("High", "Medium", "Low"):
        filtered = [r for r in all_sorted if r["result"]["level"] == flt]
    elif flt == "Pending":
        filtered = [r for r in all_sorted if r["workflow_status"] in ("Submitted", "Under Review", "Additional Evidence Required")]
    else:
        flt = "All"
        filtered = all_sorted

    status_flt = request.args.get("status", "All")
    if status_flt in WORKFLOW_STATUSES:
        filtered = [r for r in filtered if r["workflow_status"] == status_flt]
    else:
        status_flt = "All"

    q = (request.args.get("q") or "").strip()
    if q:
        ql = q.lower()
        filtered = [
            r for r in filtered
            if ql in (r.get("id") or "").lower()
            or ql in (r.get("farmer_name") or "").lower()
            or ql in (r.get("farmer_phone") or "").lower()
            or ql in (r.get("district") or "").lower()
            or ql in (r.get("field_name") or "").lower()
            or ql in (r.get("crop_type") or "").lower()
        ]

    stats = {
        "total": len(all_rows),
        "high": sum(1 for r in all_rows if r["result"]["level"] == "High"),
        "medium": sum(1 for r in all_rows if r["result"]["level"] == "Medium"),
        "low": sum(1 for r in all_rows if r["result"]["level"] == "Low"),
        "pending": sum(1 for r in enriched if r["workflow_status"] in ("Submitted", "Under Review", "Additional Evidence Required")),
        "approved": sum(1 for r in enriched if r["workflow_status"] == "Approved"),
        "rejected": sum(1 for r in enriched if r["workflow_status"] == "Rejected"),
    }
    return render_template(
        "dashboard.html",
        tab="dashboard",
        rows=filtered,
        stats=stats,
        active_filter=flt,
        active_status=status_flt,
        search_q=q,
        workflow_statuses=WORKFLOW_STATUSES,
        dev_mode=dev,
        hidden_test_count=hidden_test_count,
    )


@app.get("/dashboard/export.csv")
@officer_required
def export_csv():
    dev = DEV_MODE or request.args.get("show_test") == "1"
    rows = load() if dev else [r for r in load() if not _is_test_or_demo_claim(r)]
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow([
        "claim_id", "farmer_name", "farmer_phone", "district", "crop_type", "created", "field_name", "damage_date",
        "review_priority", "score", "source", "phone_distance_m", "satellite_data_mode",
        "satellite_source", "selected_date", "mean_ndvi", "trend_status",
        "workflow_status", "decision", "officer_remarks", "decided_by", "decided_at", "decision_count",
    ])
    for r in rows:
        sat = r.get("satellite", {})
        row_vals = [
            r["id"], r.get("farmer_name") or "", r.get("farmer_phone") or "", r.get("district") or "", r.get("crop_type") or "",
            r["created"], r.get("field_name") or "Submitted GPS", r["damage_date"],
            r["result"].get("review_priority", r["result"]["level"]), r["result"]["score"], r["source"],
            r["gps"].get("phone_distance_m"), sat.get("data_mode") or ("UNAVAILABLE DATA" if sat.get("unavailable") else "LIVE SATELLITE DATA"),
            sat.get("source"), sat.get("selected_date"), sat.get("mean_ndvi"),
            sat.get("trend", {}).get("status"), claim_workflow_status(r),
            r.get("decision") or "Pending", r.get("officer_remarks") or "",
            r.get("decided_by") or "", r.get("decided_at") or "", len(r.get("decision_history") or []),
        ]
        w.writerow([_safe_csv_cell(v) for v in row_vals])
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": "attachment; filename=cropverify_claims.csv"})


@app.get("/udupi-csv/<slug>")
@farmer_required
def udupi_csv(slug):
    allowed = {
        "kundapura_drop": "kundapura_drop_ndvi.csv",
        "brahmavar_healthy": "brahmavar_healthy_ndvi.csv",
        "barkur_cloudy": "barkur_cloudy_ndvi.csv",
    }
    fname = allowed.get(slug) or abort(404)
    path = os.path.join(BASE, "data", "udupi_real_datasets", fname)
    if not os.path.exists(path):
        abort(404)
    with open(path, encoding="utf-8") as fh:
        return Response(fh.read(), mimetype="text/plain")


if __name__ == "__main__":
    kw = {"host": "0.0.0.0", "port": 5000}
    if "--https" in sys.argv:
        kw["ssl_context"] = "adhoc"
    app.run(**kw)

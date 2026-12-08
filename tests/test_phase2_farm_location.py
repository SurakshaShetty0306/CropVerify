"""Isolated tests for Phase 2 Exact Farm Location, Polygon Verification, Satellite & Photo GPS Integration."""
import io
import json
import os
import sys
import urllib.request

import numpy as np
import pytest
import rasterio
from PIL import Image, ImageDraw
from rasterio.transform import from_origin
from rasterio.windows import Window

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as A
from core import fusion, gps, satellite


def _sample_jpeg(exif_latlon=None, seed=0):
    im = Image.new("RGB", (320, 240), ((60 + seed * 37) % 255, (125 + seed * 29) % 255, 55))
    d = ImageDraw.Draw(im)
    d.rectangle([20 + seed * 5, 20, 200, 180], fill=(120, (160 + seed * 19) % 255, 70))
    ex = Image.Exif()
    ex[271] = "TestCam"
    ex[272] = "ModelX"
    ex[306] = "2026:10:20 11:00:00"
    if exif_latlon is not None:
        from PIL.TiffImagePlugin import IFDRational
        lat, lon = exif_latlon
        def _dms(val):
            v = abs(val)
            deg = int(v)
            rem = (v - deg) * 60.0
            mins = int(rem)
            secs = round((rem - mins) * 60.0, 4)
            return (IFDRational(deg, 1), IFDRational(mins, 1), IFDRational(int(secs * 10000), 10000))
        gps_ifd = {
            1: "N" if lat >= 0 else "S",
            2: _dms(lat),
            3: "E" if lon >= 0 else "W",
            4: _dms(lon),
        }
        ex[0x8825] = gps_ifd
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92, exif=ex)
    return buf.getvalue()


@pytest.fixture
def isolated_client(tmp_path):
    old_db, old_up, old_allow, old_stac = A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac
    old_geots = A._LAST_GEOCODE_TS
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path / "uploads")
    os.makedirs(A.UP, exist_ok=True)
    A.ALLOW_UPLOAD = True
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline unit test"))
    try:
        A.clear_rate_limits()
        cl = A.app.test_client()
        orig_post = cl.post

        def _post_with_csrf(*args, **kwargs):
            headers = dict(kwargs.pop("headers", None) or {})
            if not any(k.lower() == "x-csrf-token" for k in headers):
                with cl.session_transaction() as sess:
                    tok = sess.get("_csrf_token")
                    if not tok:
                        import secrets
                        tok = secrets.token_urlsafe(32)
                        sess["_csrf_token"] = tok
                headers["X-CSRF-Token"] = tok
            return orig_post(*args, headers=headers, **kwargs)

        cl.post = _post_with_csrf
        assert cl.post("/register", data={
            "name": "Phase2 Boundary Farmer",
            "phone": "9845550001",
            "district": "Udupi",
            "village": "Brahmavar",
            "preferred_crop": "Paddy",
            "password": "fieldpass1",
        }).status_code == 302
        yield cl, tmp_path
    finally:
        A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac = old_db, old_up, old_allow, old_stac
        A._LAST_GEOCODE_TS = old_geots


def test_coordinate_search_and_city_vs_farm_granularity(isolated_client, monkeypatch):
    cl, _ = isolated_client

    # Exact coordinate lookup works offline and distinguishes coordinate point from polygon
    assert gps.parse_coordinate_query("13.413500, 74.728500") == (13.4135, 74.7285)
    assert gps.parse_coordinate_query("95.1, 74.7") is None
    assert gps.parse_coordinate_query("Brahmavar, Udupi") is None

    r_coord = cl.get("/api/geocode?q=13.4135,%2074.7285")
    assert r_coord.status_code == 200
    j_coord = r_coord.get_json()
    assert j_coord["is_coordinate_query"] is True
    res0 = j_coord["results"][0]
    assert res0["is_exact_coordinate"] is True and res0["granularity"] == "exact_coordinates"
    assert res0["center_only"] is True and abs(res0["lat"] - 13.4135) < 1e-6

    # Mocked Nominatim distinguishes city/district match vs village match
    fake_items = [
        {"display_name": "Udupi, Karnataka, India", "lat": "13.3409", "lon": "74.7421", "addresstype": "city", "category": "boundary"},
        {"display_name": "Brahmavar, Udupi, Karnataka", "lat": "13.4330", "lon": "74.7450", "addresstype": "village", "category": "place"},
    ]
    class _FakeResp:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def read(self): return json.dumps(fake_items).encode("utf-8")

    monkeypatch.setattr(urllib.request, "urlopen", lambda *a, **k: _FakeResp())
    A._LAST_GEOCODE_TS = 0.0
    r_place = cl.get("/api/geocode?q=Udupi")
    assert r_place.status_code == 200
    items = r_place.get_json()["results"]
    assert items[0]["granularity"] == "city_or_region" and items[0]["center_only"] is True
    assert items[1]["granularity"] == "village_or_locality"


def test_polygon_validation_area_and_city_point_rejection(isolated_client):
    cl, _ = isolated_client

    # Single point (e.g. city coordinate) or 2 points MUST NOT be accepted as a verified field polygon
    for bad_pts in ([[13.3409, 74.7421]], [[13.3409, 74.7421], [13.3415, 74.7425]]):
        r = cl.post("/fields", json={"name": "City Center Only", "polygon": bad_pts})
        assert r.status_code == 400 and "at least 3" in r.get_json()["error"].lower()
        rv = cl.post("/api/fields/validate", json={"polygon": bad_pts}).get_json()
        assert rv["ok"] is False and rv["boundary_status"] == "INCOMPLETE"

    # Degenerate collinear polygon rejected
    collinear = [[13.4100, 74.7200], [13.4105, 74.7200], [13.4110, 74.7200]]
    assert cl.post("/fields", json={"name": "Line", "polygon": collinear}).status_code == 400

    # Self-intersecting bowtie rejected
    bowtie = [[13.414, 74.728], [13.413, 74.729], [13.414, 74.729], [13.413, 74.728]]
    assert cl.post("/fields", json={"name": "Bowtie", "polygon": bowtie}).status_code == 400

    # ~100m x ~100m square polygon area calculation ~ 1.0 ha
    sq_lat = 100.0 / 111320.0
    sq_lon = 100.0 / (111320.0 * abs(__import__("math").cos(__import__("math").radians(13.4135))))
    sq = [
        [13.4135, 74.7285],
        [13.4135, 74.7285 + sq_lon],
        [13.4135 + sq_lat, 74.7285 + sq_lon],
        [13.4135 + sq_lat, 74.7285],
    ]
    area = gps.polygon_area_ha(sq)
    assert 0.95 <= area <= 1.05


def test_polygon_storage_edit_preserves_historical_claims(isolated_client):
    cl, tmp_path = isolated_client

    orig_poly = [[13.4139, 74.7281], [13.4139, 74.7289], [13.4131, 74.7289], [13.4131, 74.7281]]
    rf = cl.post("/fields", json={"name": "Farm A", "crop": "Paddy", "polygon": orig_poly})
    assert rf.status_code == 200
    fid = rf.get_json()["id"]
    assert rf.get_json()["boundary_status"] == "verified_polygon"

    # Reopen via ?edit=<fid>
    fields_html = cl.get(f"/fields?edit={fid}").data.decode("utf-8")
    assert "Editing Registered Field" in fields_html and "Farm A" in fields_html

    # Submit Claim 1 using original Farm A boundary
    sub1 = cl.post("/submit", data={
        "photo": (io.BytesIO(_sample_jpeg()), "farm_a.jpg"),
        "field_id": fid,
        "field_lat": "13.4135", "field_lon": "74.7285",
        "phone_lat": "13.4135", "phone_lon": "74.7285",
        "damage_date": "2026-10-20", "source": "live", "claim_id": "CLM-SNAP-1",
    }, content_type="multipart/form-data")
    assert sub1.status_code == 200

    # Edit Farm A boundary to a larger polygon -> fields.json updated, Claim 1 snapshot untouched
    new_poly = [[13.4145, 74.7278], [13.4145, 74.7295], [13.4128, 74.7295], [13.4128, 74.7278]]
    ru = cl.post(f"/fields/{fid}/update", json={"name": "Farm A Expanded", "crop": "Paddy", "polygon": new_poly})
    assert ru.status_code == 200 and ru.get_json()["area_ha"] > rf.get_json()["area_ha"]

    flds = json.loads((tmp_path / "fields.json").read_text())
    assert flds[0]["name"] == "Farm A Expanded" and flds[0]["polygon"] == new_poly
    claims = json.loads((tmp_path / "claims.json").read_text())
    assert claims[0]["id"] == "CLM-SNAP-1" and claims[0]["field_polygon"] == orig_poly

    # Cross-farmer protection on update route
    cl.post("/logout")
    cl.post("/register", data={"name": "Other Farmer", "phone": "9845550002", "password": "fieldpass2"})
    assert cl.post(f"/fields/{fid}/update", json={"name": "Hijack", "polygon": new_poly}).status_code == 403


def test_satellite_polygon_fallback_and_unusable_geometry(tmp_path):
    csv_txt = "date,ndvi,clear_frac\n2026-09-01,0.72,0.95\n2026-09-10,0.74,0.90\n2026-09-20,0.40,0.92\n2026-09-30,0.38,0.88\n"
    poly = [(13.4139, 74.7281), (13.4139, 74.7289), (13.4131, 74.7289), (13.4131, 74.7281)]

    # 1. Valid registered polygon
    s_poly = satellite.get_claim_satellite_evidence("2026-09-15", 13.4135, 74.7285, polygon=poly, csv_text=csv_txt)
    assert s_poly["analysis_area_mode"] == "polygon"
    assert s_poly["analysis_geometry"]["verified_boundary"] is True
    assert s_poly["analysis_geometry"]["status_label"] == "Verified registered polygon"

    # 2. Pixel mask excludes pixels outside registered polygon
    tf = from_origin(74.7275, 13.4145, 0.0001, 0.0001)
    tif = str(tmp_path / "p.tif")
    with rasterio.open(tif, "w", driver="GTiff", height=20, width=20, count=1, dtype="uint8", crs="EPSG:4326", transform=tf) as dst:
        dst.write(np.ones((1, 20, 20), dtype="uint8"))
    with rasterio.open(tif) as ds:
        mask = satellite._build_pixel_geometry_mask(ds, Window(0, 0, 20, 20), 13.4135, 74.7285, polygon=poly)
        assert not mask[0, 0] and mask[10, 10]

    # 3. Approximate 30 m buffer fallback warning when polygon is absent
    s_buf = satellite.get_claim_satellite_evidence("2026-09-15", 13.4135, 74.7285, polygon=None, csv_text=csv_txt)
    assert s_buf["analysis_area_mode"] == "30m_gps_buffer"
    assert s_buf["analysis_geometry"]["status_label"] == "Approximate GPS buffer"
    assert any("approximate 30 m gps buffer" in w.lower() for w in s_buf["warnings"])

    # 4. City-scale (>5000 ha) polygon must NOT be analyzed as a single farm polygon
    city_poly = [(13.0, 74.0), (13.0, 75.5), (14.5, 75.5), (14.5, 74.0)]
    s_city = satellite.get_claim_satellite_evidence("2026-09-15", 13.4135, 74.7285, polygon=city_poly, csv_text=csv_txt)
    assert s_city["analysis_area_mode"] == "30m_gps_buffer"
    assert s_city["analysis_geometry"]["verified_boundary"] is False
    assert any("could not be used as a verified farm boundary" in w.lower() for w in s_city["warnings"])

    # 5. Missing/invalid coordinates & no polygon -> no usable geometry
    s_none = satellite.get_claim_satellite_evidence("2026-09-15", None, None, polygon=None)
    assert s_none["unavailable"] is True and s_none["analysis_area_mode"] == "no_usable_geometry"
    assert s_none["analysis_geometry"]["status_label"] == "No usable geometry"


def test_photo_gps_scenarios_a_through_f(isolated_client):
    import pymupdf
    cl, _ = isolated_client

    # Register Farm A & Farm B (~5 km apart)
    poly_a = [[13.4139, 74.7281], [13.4139, 74.7289], [13.4131, 74.7289], [13.4131, 74.7281]]
    poly_b = [[13.4694, 74.7316], [13.4694, 74.7324], [13.4686, 74.7324], [13.4686, 74.7316]]
    fa = cl.post("/fields", json={"name": "Farm A", "polygon": poly_a}).get_json()["id"]
    fb = cl.post("/fields", json={"name": "Farm B", "polygon": poly_b}).get_json()["id"]
    assert fa != fb

    # Scenario A: Photo EXIF GPS inside Farm A (upload from office) -> Location match
    sub_a = cl.post("/submit", data={
        "photo": (io.BytesIO(_sample_jpeg((13.4135, 74.7285), seed=1)), "inside.jpg"),
        "field_id": fa, "field_lat": "13.4135", "field_lon": "74.7285",
        "phone_lat": "13.4135", "phone_lon": "74.7285",
        "damage_date": "2026-10-20", "source": "upload", "claim_id": "SCN-A",
    }, content_type="multipart/form-data")
    assert sub_a.status_code == 200
    html_a = cl.get("/claim/SCN-A").data.decode("utf-8")
    assert "Location match" in html_a and "does not independently prove" in html_a

    # Scenario B & E: Registered Farm A, uploaded photo taken at Farm B (EXIF GPS outside Farm A) -> Mismatch warning
    sub_be = cl.post("/submit", data={
        "photo": (io.BytesIO(_sample_jpeg((13.4690, 74.7320), seed=2)), "farm_b.jpg"),
        "field_id": fa, "field_lat": "13.4135", "field_lon": "74.7285",
        "phone_lat": "13.4135", "phone_lon": "74.7285",
        "damage_date": "2026-10-20", "source": "upload", "claim_id": "SCN-BE",
    }, content_type="multipart/form-data")
    assert sub_be.status_code == 200
    html_be = cl.get("/claim/SCN-BE").data.decode("utf-8")
    assert "Location mismatch warning" in html_be
    assert "Coordinate mismatch warning" in html_be
    with pymupdf.open(stream=cl.get("/claim/SCN-BE/pdf").data, filetype="pdf") as doc:
        pdf_be = "\n".join(pg.get_text("text") for pg in doc)
    assert "Location mismatch warning" in pdf_be and "Coordinate mismatch warning" in pdf_be

    # Scenario C: Photo has NO EXIF GPS -> Location cannot be verified; never treated as fraud
    sub_c = cl.post("/submit", data={
        "photo": (io.BytesIO(_sample_jpeg(None, seed=3)), "no_exif_gps.jpg"),
        "field_id": fa, "field_lat": "13.4135", "field_lon": "74.7285",
        "damage_date": "2026-10-20", "source": "upload", "claim_id": "SCN-C",
    }, content_type="multipart/form-data")
    assert sub_c.status_code == 200
    html_c = cl.get("/claim/SCN-C").data.decode("utf-8")
    assert "Location cannot be verified" in html_c and "NOT_ASSESSED" in html_c

    # Scenario D: Direct gps.check & fusion check when EXIF GPS differs from live phone GPS
    g_d = gps.check((13.4135, 74.7285), phone=(13.4135, 74.7285), exif=(13.4690, 74.7320), polygon=poly_a)
    assert g_d["exif_matches_phone"] is False and g_d["exif_phone_distance_m"] > 5000
    f_d = fusion.fuse(
        {"provenance_flags": [], "editing_software": False, "ela_flag": False, "missing_metadata": False},
        g_d, {"unavailable": True, "trend": {"status": "UNAVAILABLE"}}, source="live"
    )
    assert any("coordinate mismatch warning" in r["text"].lower() for r in f_d["reasons"])

    # Scenario F: Live camera capture without EXIF GPS preserves existing live policy (0 missing-EXIF penalty)
    sub_f = cl.post("/submit", data={
        "photo": (io.BytesIO(_sample_jpeg(None, seed=4)), "live_cam.jpg"),
        "field_id": fa, "field_lat": "13.4135", "field_lon": "74.7285",
        "phone_lat": "13.4135", "phone_lon": "74.7285",
        "damage_date": "2026-10-20", "source": "live", "claim_id": "SCN-F",
    }, content_type="multipart/form-data")
    assert sub_f.status_code == 200
    claims_saved = json.loads((_ / "claims.json").read_text())
    scn_f = next(x for x in claims_saved if x["id"] == "SCN-F")
    assert scn_f["gps"]["exif_inside"] is None and scn_f["gps"]["exif_status"] == "NO_EXIF_GPS"
    assert not any("metadata" in r["text"].lower() for r in scn_f["result"]["reasons"])
    assert not any("exif" in r["text"].lower() for r in scn_f["result"]["reasons"])

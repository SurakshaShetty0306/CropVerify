import datetime as dt
import io
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image, ImageDraw, PngImagePlugin
from core import forensics, fusion, gps, satellite, trend


def ser(vals, start="2026-09-01", step=5, clear=0.9):
    d0 = dt.date.fromisoformat(start)
    return [{"date": str(d0 + dt.timedelta(days=step * i)), "ndvi": v, "clear_frac": clear} for i, v in enumerate(vals)]


def photo_img(size=(640, 480)):
    im = Image.new("RGB", size, (60, 120, 50))
    d = ImageDraw.Draw(im)
    for i in range(0, size[0], 40):
        d.rectangle([i, i % 200, i + 25, size[1] - 10 - i // 4], fill=(30 + i % 200, 160, 70))
    d.ellipse([200, 100, 420, 300], fill=(190, 150, 60))
    return im


def jpeg(im, **kw):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92, **kw)
    return b.getvalue()


# --- trend (test inputs are hand-made, not real data)
def test_persistent_drop():
    t = trend.analyse_trend(ser([0.7, 0.72, 0.71, 0.4, 0.38, 0.37]), "2026-09-16")
    assert t["significant_drop"] and t["persistent_drop"]


def test_no_drop_healthy():
    t = trend.analyse_trend(ser([0.7, 0.72, 0.71, 0.7, 0.69, 0.72]), "2026-09-16")
    assert t["status"] == "OK" and not t["significant_drop"]


def test_temporary_dip_not_persistent():
    t = trend.analyse_trend(ser([0.7, 0.72, 0.71, 0.4, 0.7, 0.71]), "2026-09-16")
    assert t["significant_drop"] and not t["persistent_drop"]


def test_insufficient():
    res = trend.analyse_trend(ser([0.7, 0.4]), "2026-09-06")
    assert res["status"] == "INSUFFICIENT_DATA" and "before" in res["reason"]
    # 9 observations all before damage_date -> n_before=9, n_after=0 -> INSUFFICIENT_DATA
    pre_only = trend.analyse_trend(ser([0.7] * 9, start="2026-09-01"), "2026-12-01")
    assert pre_only["status"] == "INSUFFICIENT_DATA" and pre_only["n_before"] == 9 and pre_only["n_after"] == 0


def test_unreliable_ignored():
    s = ser([0.7, 0.72, 0.71, 0.1, 0.1, 0.1])
    for x in s[3:]:
        x["clear_frac"] = 0.1
    assert trend.analyse_trend(s, "2026-09-16")["status"] == "INSUFFICIENT_DATA"


# --- gps (point radius and field polygon boundary)
def test_gps():
    r = gps.check((13.34, 74.74), (13.3401, 74.7401), (13.3401, 74.7401))
    assert r["phone_inside"] and r["exif_matches_phone"]
    r = gps.check((13.34, 74.74), (13.40, 74.80))
    assert r["phone_inside"] is False
    assert gps.check((13.34, 74.74))["phone_inside"] is None


def test_gps_polygon():
    poly = [(13.341, 74.741), (13.341, 74.742), (13.340, 74.742), (13.340, 74.741)]
    r_in = gps.check((13.3405, 74.7415), (13.3405, 74.7415), polygon=poly)
    assert r_in["boundary_mode"] == "polygon" and r_in["phone_inside"] is True and r_in["phone_distance_m"] == 0
    assert r_in["area_ha"] > 0.5
    r_out = gps.check((13.3405, 74.7415), (13.3450, 74.7450), polygon=poly)
    assert r_out["phone_inside"] is False and r_out["phone_distance_m"] > 300


# --- satellite CSV import
def test_csv_satellite():
    csv_txt = "date,ndvi,clear_frac\n2026-09-01,0.72,0.95\n2026-09-10,0.74,0.90\n2026-09-20,0.40,0.92\n2026-09-30,0.38,0.88\n"
    res = satellite.get_claim_satellite_evidence("2026-09-15", 13.34, 74.74, csv_text=csv_txt)
    assert res["simulated"] is False
    assert "Uploaded GEE/Satellite CSV" in res["source"]
    assert res["data_mode"] == "OFFLINE TEST DATA"
    assert res["trend"]["significant_drop"] and res["trend"]["persistent_drop"]


def test_pixel_geometry_mask_polygon_vs_buffer(tmp_path):
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.windows import Window

    # 20x20 grid at 0.0001 deg (~11m) resolution around (13.4135, 74.7285)
    tf = from_origin(74.7275, 13.4145, 0.0001, 0.0001)
    tif_path = str(tmp_path / "grid.tif")
    with rasterio.open(tif_path, "w", driver="GTiff", height=20, width=20, count=1, dtype="uint8", crs="EPSG:4326", transform=tf) as dst:
        dst.write(np.ones((1, 20, 20), dtype="uint8"))
    poly = [(13.4139, 74.7281), (13.4139, 74.7289), (13.4131, 74.7289), (13.4131, 74.7281)]
    with rasterio.open(tif_path) as ds:
        win = Window(0, 0, 20, 20)
        pmask = satellite._build_pixel_geometry_mask(ds, win, 13.4135, 74.7285, polygon=poly)
        bmask = satellite._build_pixel_geometry_mask(ds, win, 13.4135, 74.7285, polygon=None)
        # Corners outside polygon (0,0) must be False
        assert not pmask[0, 0] and pmask[10, 10]
        # 30m radius buffer (~28m^2/120m^2) covers fewer pixels than 88m x 88m polygon
        assert 0 < int(bmask.sum()) < int(pmask.sum()) < 400


# --- forensics
def test_duplicate_and_near_duplicate():
    im = photo_img()
    a = jpeg(im)
    ra, ela_im = forensics.analyse(a)
    assert ra["regional_ela"]["total_regions"] == 16
    assert len(ra["phash_hex"]) == 16
    reg_im = forensics.render_regional_ela(ela_im, ra["regional_ela"])
    assert reg_im.size == ela_im.size

    known = [{"id": "old", "sha": ra["sha256"], "dhash": ra["dhash"], "phash": ra["phash"]}]
    assert forensics.analyse(a, known)[0]["exact_duplicate_of"] == "old"
    resized = jpeg(im.resize((400, 300)))
    assert forensics.analyse(resized, known)[0]["near_duplicate_of"] == "old"

    # Verify pHash matches independently even if dHash is omitted
    known_phash_only = [{"id": "old_p", "sha": "0" * 64, "dhash": None, "phash": ra["phash"]}]
    r_p = forensics.analyse(resized, known_phash_only)[0]
    assert r_p["near_duplicate_of"] == "old_p"
    assert "pHash" in (r_p["near_duplicate_method"] or "")

    other = jpeg(Image.new("RGB", (640, 480), (200, 10, 10)))
    r = forensics.analyse(other, known)[0]
    assert not r["exact_duplicate_of"] and not r["near_duplicate_of"]


def test_ai_tag_and_stock():
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Midjourney v6")
    b = io.BytesIO()
    photo_img((1024, 1024)).save(b, "PNG", pnginfo=meta)
    r, _ = forensics.analyse(b.getvalue())
    f = r["provenance_flags"]
    assert "ai_tool_name" in f and "non_camera_file_type" in f and "ai_typical_size" in f
    b = io.BytesIO()
    m = PngImagePlugin.PngInfo()
    m.add_text("Source", "Shutterstock")
    photo_img().save(b, "PNG", pnginfo=m)
    assert "stock_or_web_name" in forensics.analyse(b.getvalue())[0]["provenance_flags"]


def test_editing_software_tag():
    ex = Image.Exif()
    ex[305] = "Adobe Photoshop 25"
    assert forensics.analyse(jpeg(photo_img(), exif=ex))[0]["editing_software"]


# --- fusion
def clean_photo():
    return {
        "exact_duplicate_of": None,
        "near_duplicate_of": None,
        "provenance_flags": [],
        "editing_software": False,
        "ela_flag": False,
        "missing_metadata": False,
    }


G0 = gps.check((13.34, 74.74), (13.34, 74.74))
SAT_OK = {"simulated": False, "trend": {"status": "OK", "significant_drop": True, "persistent_drop": True, "worst_drop_pct": 40}}
SAT_NODROP = {"simulated": False, "trend": {"status": "OK", "significant_drop": False, "persistent_drop": False, "worst_drop_pct": 2}}


def test_low_case():
    r = fusion.fuse(clean_photo(), G0, SAT_OK, "live")
    assert r["level"] == "Low" and r["score"] == 0


def test_single_weak_signals_stay_low():
    for k, v in (("missing_metadata", True), ("ela_flag", True)):
        p = clean_photo()
        p[k] = v
        assert fusion.fuse(p, G0, SAT_OK, "live")["level"] == "Low"
    assert fusion.fuse(clean_photo(), G0, SAT_NODROP, "live")["level"] == "Low"
    assert fusion.fuse(clean_photo(), G0, SAT_OK, "upload")["level"] == "Low"


def test_medium_case():
    p = clean_photo()
    p["editing_software"] = True
    p["ela_flag"] = True
    assert fusion.fuse(p, G0, SAT_OK, "live")["level"] == "Medium"


def test_high_case():
    p = clean_photo()
    p["exact_duplicate_of"] = "x"
    p["provenance_flags"] = ["ai_tool_name"]
    assert fusion.fuse(p, G0, SAT_OK, "upload")["level"] == "High"


def test_simulated_and_unreliable_add_nothing():
    sim = {"simulated": True, "trend": {"status": "SIMULATED"}}
    assert fusion.fuse(clean_photo(), G0, sim, "live")["score"] == 0
    unr = {"simulated": False, "trend": {"status": "INSUFFICIENT_DATA"}}
    assert fusion.fuse(clean_photo(), G0, unr, "live")["score"] == 0


def test_low_spatial_pixel_coverage_warning():
    pkg = satellite._package_success(
        [{"date": "2026-10-10", "ndvi": 0.4, "min_ndvi": 0.3, "max_ndvi": 0.5, "clear_frac": 1.0,
          "valid_pixel_count": 3, "total_pixel_count": 3, "cloud_pct": 10.0}],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2026, 10, 10), [], 13.34, 74.74,
        polygon=[(13.3420, 74.7463), (13.3419, 74.7465), (13.3418, 74.7464)],
    )
    assert pkg["selected_valid_pixel_pct"] == 100.0
    assert pkg["spatial_coverage"] == "LOW_SAMPLE" and pkg["low_spatial_coverage"] is True
    assert any("low spatial coverage" in w.lower() for w in pkg["warnings"])
    fres = fusion.fuse(clean_photo(), G0, pkg, "live")
    assert fres["score"] == 0 and any("too small" in n.lower() for n in fres["notes"])


# --- end to end through Flask (satellite forced to UNAVAILABLE: no network in unit tests)
def test_flask_end_to_end(tmp_path):
    import app as A

    A.DB = str(tmp_path / "c.json")
    A.UP = str(tmp_path)
    A.ALLOW_UPLOAD = True
    orig_stac = satellite._stac
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test"))
    try:
        c = A.app.test_client()

        # Public simplified homepage & removed guide link
        home_html = c.get("/").data
        assert b"AI-Assisted Crop Insurance Claim Verification" in home_html
        assert b"Submit and track crop insurance claims with supporting evidence for verification." in home_html
        assert b"Methodology &amp; Guide" not in home_html and b"/guide" not in home_html
        assert c.get("/guide").status_code == 404

        # Unauthenticated redirects to login
        assert c.get("/farmer/dashboard").status_code == 302
        assert c.get("/dashboard").status_code == 302

        # Register Farmer 1
        reg1 = c.post("/register", data={
            "name": "Ramesh Shetty",
            "phone": "9845012345",
            "district": "Udupi",
            "village": "Brahmavar",
            "preferred_crop": "Paddy",
            "password": "farmerpass1",
        })
        assert reg1.status_code == 302
        assert c.get("/farmer/dashboard").status_code == 200
        assert c.post("/farmer/profile", data={
            "name": "Ramesh B Shetty", "district": "Udupi", "village": "Kundapura", "preferred_crop": "Paddy"
        }).status_code == 302
        assert b"Ramesh B Shetty" in c.get("/farmer/dashboard").data

        # OTP without Twilio env vars returns 503 honestly
        otp_resp = c.post("/auth/otp/request", json={"phone": "9845012345"})
        assert otp_resp.status_code == 503 and b"not configured" in otp_resp.data

        # Register multiple polygon fields under Farmer 1
        rf1 = c.post("/fields", json={
            "name": "Test Paddy 1",
            "crop": "Paddy",
            "polygon": [[13.341, 74.741], [13.341, 74.742], [13.340, 74.742], [13.340, 74.741]],
        })
        rf2 = c.post("/fields", json={
            "name": "Test Paddy 2",
            "crop": "Paddy",
            "polygon": [[13.343, 74.743], [13.343, 74.744], [13.342, 74.744], [13.342, 74.743]],
        })
        assert rf1.status_code == 200 and rf1.get_json()["ok"]
        assert rf2.status_code == 200 and rf2.get_json()["ok"]
        flds = json.loads((tmp_path / "fields.json").read_text())
        assert len(flds) == 2
        fld_id = flds[0]["id"]
        assert c.get("/fields").status_code == 200 and c.get("/claim/new").status_code == 200

        # Farmer cannot access Officer Dashboard
        assert c.get("/dashboard").status_code == 403

        def post(data, src, extra=None):
            d = {
                "photo": (io.BytesIO(data), "p.jpg"),
                "field_lat": "13.3405",
                "field_lon": "74.7415",
                "field_id": fld_id,
                "damage_date": "2026-10-20",
                "source": src,
                "phone_lat": "13.3405",
                "phone_lon": "74.7415",
            }
            d.update(extra or {})
            return c.post("/submit", data=d, content_type="multipart/form-data")

        ex = Image.Exif()
        ex[271] = "Samsung"
        ex[306] = "2026:10:21 10:00:00"
        good = jpeg(photo_img(), exif=ex)
        r1 = post(good, "live", {
            "claim_id": "CLM-TEST-01",
            "farmer_name": "Ramesh B Shetty",
            "district": "Udupi",
            "crop_type": "Paddy",
        }).get_json()
        assert r1["id"] == "CLM-TEST-01" and r1["url"] == "/claim/CLM-TEST-01"
        r1_html = c.get(r1["url"]).data
        assert c.get(r1["url"]).status_code == 200
        assert b"Combined Evidence Assessment" in r1_html and b"LOW PRIORITY" in r1_html
        assert b"SATELLITE DATA UNAVAILABLE" in r1_html
        assert b"Approve Claim" not in r1_html  # Farmer cannot see officer decision buttons
        assert c.post(r1["url"] + "/decide", data={"d": "Approved"}).status_code == 403

        # Duplicate claim ID is rejected
        assert post(good, "live", {"claim_id": "CLM-TEST-01"}).status_code == 400

        # PDF report & GeoJSON verification
        pdf_resp = c.get(r1["url"] + "/pdf")
        assert pdf_resp.status_code == 200 and pdf_resp.data.startswith(b"%PDF-")
        gj = c.get(r1["url"] + "/geojson").get_json()
        roles = {feat["properties"]["role"] for feat in gj["features"]}
        assert "approx_30m_buffer" in roles and "registered_field_polygon" in roles
        assert (tmp_path / "CLM-TEST-01_reg_ela.png").exists()

        r2 = post(good, "upload").get_json()
        assert b"Exact same file" in c.get(r2["url"]).data
        r3 = post(good, "live", {"phone_lat": "13.9", "phone_lon": "75.2"}).get_json()
        assert b"from the registered field" in c.get(r3["url"]).data

        # Upload without any phone GPS or EXIF GPS (real camera EXIF vs AI PNG)
        im2 = Image.new("RGB", (640, 480), (90, 140, 60))
        ImageDraw.Draw(im2).rectangle([10, 10, 300, 460], fill=(30, 80, 180))
        good2 = jpeg(im2, exif=ex)
        r_no_gps_real = c.post(
            "/submit",
            data={"photo": (io.BytesIO(good2), "real.jpg"), "field_lat": "13.3405", "field_lon": "74.7415",
                  "damage_date": "2026-10-20", "source": "upload"},
            content_type="multipart/form-data",
        ).get_json()
        real_html = c.get(r_no_gps_real["url"]).data
        assert b"Camera EXIF present" in real_html
        assert b"Not provided (uploaded without live GPS)" in real_html

        # Single-observation CSV must NOT generate a temporal NDVI line chart
        r_single = c.post(
            "/submit",
            data={"photo": (io.BytesIO(good2), "single.jpg"), "field_lat": "13.3405", "field_lon": "74.7415",
                  "damage_date": "2026-10-20", "source": "upload", "csv_text": "date,ndvi,clear_frac\n2026-10-20,0.61,0.95\n"},
            content_type="multipart/form-data",
        ).get_json()
        single_html = c.get(r_single["url"]).data
        assert b"OFFLINE TEST DATA" in single_html and b"new Chart(" not in single_html

        meta = PngImagePlugin.PngInfo()
        meta.add_text("Software", "Midjourney v6")
        ai_buf = io.BytesIO()
        photo_img((1024, 1024)).save(ai_buf, "PNG", pnginfo=meta)
        r_no_gps_ai = c.post(
            "/submit",
            data={"photo": (io.BytesIO(ai_buf.getvalue()), "ai.png"), "field_lat": "13.3405", "field_lon": "74.7415",
                  "damage_date": "2026-10-20", "source": "upload"},
            content_type="multipart/form-data",
        ).get_json()
        ai_html = c.get(r_no_gps_ai["url"]).data
        assert b"AI-generator metadata indicator" in ai_html and b"HIGH PRIORITY" in ai_html

        assert post(b"not an image", "live").status_code == 400
        A.ALLOW_UPLOAD = False
        assert post(good, "upload").status_code == 400
        assert c.post(
            "/submit",
            data={"photo": (io.BytesIO(good), "p.jpg"), "field_lat": "13.34", "field_lon": "74.74", "damage_date": "2026-10-20", "source": "live"},
            content_type="multipart/form-data",
        ).status_code == 400
        A.ALLOW_UPLOAD = True

        # Cross-farmer isolation: Farmer 2 cannot view Farmer 1's claim, PDF, delete field, or submit using Farmer 1's field_id
        c.get("/logout")
        assert c.post("/register", data={
            "name": "Other Farmer", "phone": "9845099999", "password": "otherpass1"
        }).status_code == 302
        assert c.get(r1["url"]).status_code == 403
        assert c.get(r1["url"] + "/pdf").status_code == 403
        assert c.post(f"/fields/{fld_id}/delete").status_code == 403
        assert post(good, "live").status_code == 403
        assert b"CLM-TEST-01" not in c.get("/farmer/dashboard").data

        # Officer login, dashboard access, test-data separation, and manual decision
        c.get("/logout")
        assert c.post("/officer/login", data={"username": "officer", "password": "wrong"}).status_code == 200
        assert c.post("/officer/login", data={"username": "officer", "password": "cropverify-officer"}).status_code == 302
        assert c.get("/dashboard").status_code == 200
        assert c.get("/dashboard?filter=High").status_code == 200
        assert c.get("/dashboard/export.csv").status_code == 200
        assert r_single["id"].encode() not in c.get("/dashboard").data
        assert r_single["id"].encode() in c.get("/dashboard?show_test=1").data
        assert b"Approve Claim" in c.get(r1["url"]).data
        assert c.post(r1["url"] + "/decide", data={"d": "Approved", "remarks": "Verified"}).status_code == 302
    finally:
        satellite._stac = orig_stac


# --- Sentinel-2 BOA reflectance, observation quality, boundary validation & GEE regression
def test_stac_boa_false_true_and_baselines():
    import numpy as np

    red_dn = np.array([[574, 706]], dtype=np.uint16)
    nir_dn = np.array([[2470, 2442]], dtype=np.uint16)
    scl = np.array([[4, 4]], dtype=np.uint8)
    rb_pb05 = {"raster:bands": [{"nodata": 0, "data_type": "uint16", "scale": 0.0001, "offset": -0.1}]}
    rb_pre04 = {"raster:bands": [{"nodata": 0, "data_type": "uint16", "scale": 0.0001, "offset": 0}]}

    # Earth Search sentinel-2-l2a with boa=False (PB 05.11 bug): must NOT double-subtract 1000
    r_false = satellite.compute_valid_ndvi(
        red_dn, nir_dn, scl, red_asset=rb_pb05, nir_asset=rb_pb05,
        properties={"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": False},
        collection="sentinel-2-l2a",
    )
    assert np.allclose(r_false["red"], [[0.0574, 0.0706]], atol=1e-6)
    assert np.allclose(r_false["ndvi"], [[0.62286465, 0.55146125]], atol=1e-4)

    # Earth Search sentinel-2-l2a with boa=True (PB 05.11): identical reflectance & NDVI
    r_true = satellite.compute_valid_ndvi(
        red_dn, nir_dn, scl, red_asset=rb_pb05, nir_asset=rb_pb05,
        properties={"s2:processing_baseline": "05.11", "earthsearch:boa_offset_applied": True},
        collection="sentinel-2-l2a",
    )
    assert np.allclose(r_true["ndvi"], r_false["ndvi"], atol=1e-6)

    # Pre-PB04 imagery (pb=02.11, boa=False, offset=0): no -1000 shift
    r_pre = satellite.compute_valid_ndvi(
        red_dn, nir_dn, scl, red_asset=rb_pre04, nir_asset=rb_pre04,
        properties={"s2:processing_baseline": "02.11", "earthsearch:boa_offset_applied": False},
        collection="sentinel-2-l2a",
    )
    assert np.allclose(r_pre["red"], [[0.0574, 0.0706]], atol=1e-6)

    # Collection-1 (sentinel-2-c1-l2a) post-PB04 keeps native +1000 shift; must apply offset=-0.1
    r_c1 = satellite.compute_valid_ndvi(
        red_dn + 1000, nir_dn + 1000, scl, red_asset=rb_pb05, nir_asset=rb_pb05,
        properties={"s2:processing_baseline": "05.11"},
        collection="sentinel-2-c1-l2a",
    )
    assert np.allclose(r_c1["red"], [[0.0574, 0.0706]], atol=1e-6)
    assert np.allclose(r_c1["ndvi"], r_false["ndvi"], atol=1e-6)


def test_ndvi_nodata_negative_zero_denom_nonfinite_and_range(tmp_path):
    import numpy as np

    rb_c1 = {"raster:bands": [{"nodata": 0, "data_type": "uint16", "scale": 0.0001, "offset": -0.1}]}
    rb_v1 = {"raster:bands": [{"nodata": 0, "data_type": "uint16", "scale": 0.0001, "offset": 0}]}

    # Case A: Collection-1 negative reflectance (DN=800 -> -0.02) must NOT be clamped to 0 to create NDVI=1.0
    red_neg = np.array([[800, 1574, 0, 1000]], dtype=float)
    nir_neg = np.array([[2500, 3470, 2500, 1000]], dtype=float)
    scl = np.array([[4, 4, 4, 4]], dtype=np.uint8)
    out = satellite.compute_valid_ndvi(
        red_neg, nir_neg, scl, red_asset=rb_c1, nir_asset=rb_c1, collection="sentinel-2-c1-l2a"
    )
    assert out["stats"]["neg_refl_px"] == 1
    assert out["stats"]["nodata_px"] == 1
    assert out["stats"]["zero_denom_px"] == 1
    assert out["stats"]["valid_px"] == 1
    assert bool(out["ok_mask"][0, 1]) and not bool(out["ok_mask"][0, 0])
    assert -1.0 <= float(out["ndvi"][0, 1]) <= 1.0

    # Case B: Non-finite values and SCL cloud/shadow filtering (SCL=3,8,9 masked; SCL=5 retained)
    red_mix = np.array([[np.nan, 700.0, 700.0, 4000.0, 0.0]], dtype=float)
    nir_mix = np.array([[2500.0, np.inf, 2400.0, 5800.0, 0.0]], dtype=float)
    scl_mix = np.array([[4, 4, 8, 5, 4]], dtype=np.uint8)
    out2 = satellite.compute_valid_ndvi(
        red_mix, nir_mix, scl_mix, red_asset=rb_v1, nir_asset=rb_v1, collection="sentinel-2-l2a"
    )
    assert out2["stats"]["valid_px"] == 1  # only SCL=5 valid pixel survives
    assert bool(out2["ok_mask"][0, 3])
    assert 0.15 < float(out2["ndvi"][0, 3]) < 0.25

    # Matching statistics and visualization path use exact same values on masked pixels
    geom_mask = np.array([[False, False, True, True, False]])
    stat_calc = satellite.compute_valid_ndvi(
        red_mix, nir_mix, scl_mix, red_asset=rb_v1, nir_asset=rb_v1, collection="sentinel-2-l2a", extra_mask=geom_mask
    )
    vis_calc = satellite.compute_valid_ndvi(
        red_mix, nir_mix, scl_mix, red_asset=rb_v1, nir_asset=rb_v1, collection="sentinel-2-l2a"
    )
    assert np.allclose(stat_calc["ndvi"][stat_calc["ok_mask"]], vis_calc["ndvi"][geom_mask & vis_calc["ok_mask"]])
    # Rendering colorize NDVI with NaNs in masked cells must work cleanly
    out_png = str(tmp_path / "vis_test.png")
    satellite._colorize_ndvi(vis_calc["ndvi"], vis_calc["ok_mask"], out_png)
    assert os.path.exists(out_png)


def test_boundary_validation_and_low_coverage_fusion():
    # Out-of-range / reversed lat-lon (>90 lat) rejected
    bad_rev = gps.validate_polygon([[74.741, 13.341], [74.742, 13.341], [74.742, 13.340], [74.741, 13.340]])
    # Note: 74.741 <= 90 is valid WGS84, so test explicit > 90 reversed coordinates
    bad_gt90 = gps.validate_polygon([[95.0, 13.341], [95.1, 13.341], [95.1, 13.340]])
    assert not bad_gt90["ok"] and any("reversed" in e.lower() for e in bad_gt90["errors"])

    # Self-intersecting bowtie rejected
    bowtie = gps.validate_polygon([[13.341, 74.741], [13.340, 74.742], [13.341, 74.742], [13.340, 74.741]])
    assert not bowtie["ok"] and bowtie["self_intersecting"]

    # Implausibly huge polygon (> 5000 ha) rejected
    huge = gps.validate_polygon([[13.0, 74.0], [13.0, 75.5], [14.5, 75.5], [14.5, 74.0]])
    assert not huge["ok"] and any("5000" in e for e in huge["errors"])

    # Very small polygon (< 0.09 ha) allowed with warning
    tiny = gps.validate_polygon([[13.5268, 74.8733], [13.5269, 74.8733], [13.52685, 74.8734]])
    assert tiny["ok"] and tiny["area_ha"] < 0.09 and any("9 sentinel-2" in w.lower() for w in tiny["warnings"])


def test_trend_single_spike_low_baseline_and_fusion_integration():
    # Single unusual dip with recovery must NOT trigger persistent decline or penalty points
    series = ser([0.53, 0.54, 0.52, 0.50, 0.18, 0.49, 0.46], start="2025-02-20", step=7)
    series[4]["observation_flag"] = "POSSIBLE_HAZE_OR_BARE_SOIL"
    tr = trend.analyse_trend(series, "2025-03-12", crop_type="Paddy")
    assert tr["status"] == "OK"
    assert tr["significant_drop"] is True
    assert tr["persistent_drop"] is False
    assert tr["single_spike_only"] is True
    assert "non-persistent" in tr["classification"].lower()

    sat_pkg = satellite._package_success(
        [{**x, "valid_pixel_count": 12, "total_pixel_count": 12} for x in series],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2025, 3, 12), [], 13.34, 74.74, crop_type="Paddy",
    )
    fres = fusion.fuse(clean_photo(), G0, sat_pkg, "live")
    assert fres["score"] == 0 and fres["level"] == "Low"
    assert any("recovered later" in n.lower() for n in fres["notes"])

    # Non-vegetated low baseline (<= 0.05) avoids misleading relative drop penalty
    low_base_tr = trend.analyse_trend(ser([0.02, 0.03, 0.02, 0.02], start="2025-02-01"), "2025-02-12")
    assert low_base_tr["status"] == "OK" and low_base_tr["significant_drop"] is False
    sat_low = {"simulated": False, "trend": low_base_tr}
    assert fusion.fuse(clean_photo(), G0, sat_low, "live")["score"] == 0


def test_gee_regression(tmp_path):
    import types
    import numpy as np

    # Build a minimal mock 'ee' module verifying GEE uses COPERNICUS/S2_SR_HARMONIZED independently of STAC BOA rules
    captured = {}

    class FakeObj:
        def __init__(self, val=None):
            self.val = val
        def __getattr__(self, name):
            def fn(*a, **k):
                if name == "ImageCollection":
                    captured["collection"] = a[0]
                return FakeObj(self.val)
            return fn
        def getInfo(self):
            return self.val if self.val is not None else {
                "features": [
                    {"properties": {"ee_id": "S2A_1", "date": "2025-02-20", "ndvi": 0.54, "min_ndvi": 0.45, "max_ndvi": 0.62, "valid_px": 12, "total_px": 12, "clear": 1.0, "cloud_pct": 1.0}},
                    {"properties": {"ee_id": "S2B_2", "date": "2025-03-01", "ndvi": 0.55, "min_ndvi": 0.46, "max_ndvi": 0.63, "valid_px": 12, "total_px": 12, "clear": 1.0, "cloud_pct": 2.0}},
                    {"properties": {"ee_id": "S2B_3", "date": "2025-03-20", "ndvi": 0.30, "min_ndvi": 0.22, "max_ndvi": 0.38, "valid_px": 12, "total_px": 12, "clear": 1.0, "cloud_pct": 3.0}},
                    {"properties": {"ee_id": "S2A_4", "date": "2025-03-30", "ndvi": 0.28, "min_ndvi": 0.20, "max_ndvi": 0.35, "valid_px": 12, "total_px": 12, "clear": 1.0, "cloud_pct": 4.0}},
                ]
            }

    fake_ee = types.ModuleType("ee")
    fake_ee.Initialize = lambda project=None: captured.setdefault("project", project)
    fake_ee.Geometry = types.SimpleNamespace(
        Polygon=lambda coords: ("poly", coords),
        Point=lambda pt: types.SimpleNamespace(buffer=lambda m: ("buf", pt, m)),
        Rectangle=lambda b: ("rect", b),
    )
    fake_ee.Reducer = types.SimpleNamespace(mean=lambda: FakeObj(), count=lambda: FakeObj())
    fake_ee.ImageCollection = lambda cid: captured.setdefault("collection", cid) and FakeObj()
    fake_ee.Image = lambda path: FakeObj({"properties": {
        "nd": [[0.5, 0.55], [0.52, 0.53]], "clear": [[1, 1], [1, 1]],
        "B4": [[0.06, 0.07], [0.06, 0.08]], "B3": [[0.08, 0.09], [0.08, 0.09]], "B2": [[0.05, 0.05], [0.05, 0.06]],
    }})
    fake_ee.Feature = lambda g, d: d

    orig_ee = sys.modules.get("ee")
    orig_proj = os.environ.get("GEE_PROJECT")
    sys.modules["ee"] = fake_ee
    os.environ["GEE_PROJECT"] = "test-gee-proj"
    try:
        nd_path = str(tmp_path / "gee_ndvi.png")
        rgb_path = str(tmp_path / "gee_rgb.png")
        res = satellite.get_claim_satellite_evidence(
            "2025-03-12", 13.34, 74.74,
            polygon=[[13.341, 74.741], [13.341, 74.742], [13.340, 74.742], [13.340, 74.741]],
            ndvi_map_path=nd_path, rgb_map_path=rgb_path,
        )
        assert captured.get("project") == "test-gee-proj"
        assert captured.get("collection") == "COPERNICUS/S2_SR_HARMONIZED"
        assert res["collection"] == "COPERNICUS/S2_SR_HARMONIZED"
        assert res["reflectance_pipeline"] == "gee_harmonized"
        assert res["trend"]["persistent_drop"] is True
        assert os.path.exists(nd_path) and os.path.exists(rgb_path)
    finally:
        if orig_ee is not None:
            sys.modules["ee"] = orig_ee
        else:
            sys.modules.pop("ee", None)
        if orig_proj is not None:
            os.environ["GEE_PROJECT"] = orig_proj
        else:
            os.environ.pop("GEE_PROJECT", None)


def test_boundary_api_and_legacy_warning(tmp_path):
    import app as A

    orig_db, orig_up = A.DB, A.UP
    A.DB = str(tmp_path / "c.json")
    A.UP = str(tmp_path)
    try:
        c = A.app.test_client()
        assert c.post("/register", data={
            "name": "Boundary Test Farmer", "phone": "9845077777", "password": "password1"
        }).status_code == 302

        # Reversed lat>90 or self-intersecting bowtie rejected with 400
        bad_resp = c.post("/fields", json={"name": "Bad", "polygon": [[95.0, 13.34], [95.1, 13.34], [95.1, 13.35]]})
        assert bad_resp.status_code == 400
        bowtie_resp = c.post("/fields", json={"name": "Bowtie", "polygon": [[13.341, 74.741], [13.340, 74.742], [13.341, 74.742], [13.340, 74.741]]})
        assert bowtie_resp.status_code == 400

        # Small valid polygon (<0.09 ha) succeeds with non-blocking spatial coverage warning
        tiny_resp = c.post("/fields", json={"name": "Tiny", "polygon": [[13.5268, 74.8733], [13.5269, 74.8733], [13.52685, 74.8734]]})
        assert tiny_resp.status_code == 200 and tiny_resp.get_json()["warnings"]

        # Legacy pre-fix claim record triggers dynamic render warning without altering stored JSON
        farmer = json.loads((tmp_path / "farmers.json").read_text())[0]
        legacy_claim = {
            "id": "LEGACY-01",
            "farmer_id": farmer["id"],
            "created": "2025-03-15T10:00:00",
            "damage_date": "2025-03-12",
            "cause": "Flood / Waterlogging",
            "field": [13.5268, 74.8733],
            "phone": None,
            "source": "upload",
            "photo": {"format": "JPEG", "size": [640, 480], "exif": {}, "sha256": "a" * 64, "ela_score": 0.1},
            "gps": {"boundary_mode": "point_radius"},
            "satellite": {
                "source": "Sentinel-2 L2A (Earth Search STAC)",
                "collection": "sentinel-2-l2a",
                "mean_ndvi": 0.983,
                "min_ndvi": 0.933,
                "max_ndvi": 1.0,
                "series": [{"date": "2025-03-11", "ndvi": 0.983, "clear_frac": 1.0, "status": "VALID"}],
                "trend": {"status": "OK", "baseline": 1.0, "significant_drop": True, "persistent_drop": True, "worst_drop_pct": 81.8, "n_before": 6, "n_after": 6},
                "warnings": [],
                "errors": [],
            },
            "result": {"level": "High", "review_priority": "HIGH", "score": 60, "reasons": [], "notes": []},
            "decision": "Approved",
            "officer_remarks": "Historical test",
        }
        (tmp_path / "c.json").write_text(json.dumps([legacy_claim]))
        html = c.get("/claim/LEGACY-01").data
        assert b"Historical Record Notice" in html
        assert c.get("/claim/LEGACY-01/pdf").data.startswith(b"%PDF-")
        # Stored JSON remains untouched
        reloaded = json.loads((tmp_path / "c.json").read_text())[0]
        assert reloaded["satellite"]["mean_ndvi"] == 0.983 and reloaded["decision"] == "Approved"
    finally:
        A.DB, A.UP = orig_db, orig_up


# --- Photo forensics enhancements & CNN integration
def test_exif_capture_date_ela_interpretation_and_closest_duplicate():
    # Capture date >30 days before damage date -> flagged; plausible window -> not flagged; missing -> not flagged
    ex_old = Image.Exif()
    ex_old[271] = "Nikon"
    ex_old[306] = "2024:01:10 09:00:00"
    r_old, _ = forensics.analyse(jpeg(photo_img(), exif=ex_old), damage_date="2025-03-12", run_cnn=False)
    assert r_old["capture_date_check"]["status"] == "BEFORE_DAMAGE_WINDOW" and r_old["capture_date_check"]["flag"] is True
    assert r_old["fusion_date_ok"] if "fusion_date_ok" in r_old else True

    ex_ok = Image.Exif()
    ex_ok[271] = "Nikon"
    ex_ok[306] = "2025:03:11 10:30:00"
    r_ok, _ = forensics.analyse(jpeg(photo_img(), exif=ex_ok), damage_date="2025-03-12", run_cnn=False)
    assert r_ok["capture_date_check"]["status"] == "PLAUSIBLE" and r_ok["capture_date_check"]["flag"] is False

    # Missing EXIF must never raise capture date flag or fraud
    r_miss, _ = forensics.analyse(jpeg(photo_img()), damage_date="2025-03-12", run_cnn=False)
    assert r_miss["capture_date_check"]["status"] == "UNAVAILABLE" and r_miss["capture_date_check"]["flag"] is False
    assert "ela_interpretation" in r_miss and isinstance(r_miss["regional_ela"]["localized_anomaly"], bool)

    # Closest near-duplicate match picked by lowest Hamming distance + confidence
    im = photo_img()
    ra, _ = forensics.analyse(jpeg(im), run_cnn=False)
    known = [
        {"id": "far_match", "sha": "0" * 64, "dhash": str(int(ra["dhash"]) ^ 0b11111), "phash": None},
        {"id": "exact_resize_match", "sha": "1" * 64, "dhash": ra["dhash"], "phash": ra["phash"]},
    ]
    res_dup, _ = forensics.analyse(jpeg(im.resize((480, 360))), known=known, run_cnn=False)
    assert res_dup["near_duplicate_of"] == "exact_resize_match"
    assert res_dup["near_duplicate_confidence"] in ("HIGH", "MODERATE")


def test_cnn_preprocessing_unavailable_error_and_fusion_guards(tmp_path):
    import numpy as np
    from core import cnn_detector

    im = photo_img((320, 240))
    arr = cnn_detector.compute_rgb_ela_array(im, size=224, ela_quality=90)
    assert arr.shape == (6, 224, 224) and arr.dtype == np.float32 and np.isfinite(arr).all()
    assert float(arr[:3].min()) >= -3.0 and float(arr[:3].max()) <= 3.0
    assert float(arr[3:].min()) >= -1.0 and float(arr[3:].max()) <= 1.0

    # Missing weights -> graceful UNAVAILABLE (never crashes claim submission)
    cnn_detector.clear_cache()
    missing = cnn_detector.predict(im, model_path=str(tmp_path / "none.pt"), meta_path=str(tmp_path / "none.json"))
    assert missing["status"] == "UNAVAILABLE" and missing["flagged"] is False

    # Corrupt model file -> graceful UNAVAILABLE / ERROR (0 fusion points)
    bad_pt = tmp_path / "bad.pt"
    bad_meta = tmp_path / "bad.json"
    bad_pt.write_bytes(b"corrupt")
    bad_meta.write_text('{"in_channels": 6}')
    err_res = cnn_detector.predict(im, model_path=str(bad_pt), meta_path=str(bad_meta))
    assert err_res["status"] in ("UNAVAILABLE", "ERROR") and err_res["flagged"] is False

    # Fusion: CNN UNAVAILABLE adds 0 points; CNN manipulated alone stays LOW (< 30) and never marks fraud
    p_unavail = {**clean_photo(), "cnn": missing}
    f_unavail = fusion.fuse(p_unavail, G0, SAT_OK, "live")
    assert f_unavail["score"] == 0 and f_unavail["level"] == "Low"

    p_cnn_only = {**clean_photo(), "cnn": {"status": "OK", "prediction": "manipulated", "flagged": True, "raw_score": 0.85, "decision_threshold": 0.5, "confidence_band": "HIGH"}}
    f_cnn = fusion.fuse(p_cnn_only, G0, SAT_OK, "live")
    assert f_cnn["level"] == "Low" and f_cnn["score"] == 10 and f_cnn["fraud_assessment"] == "NOT_ASSESSED"

    # If trained model exists in core/models, verify end-to-end inference runs cleanly on authentic & edited sample images
    if os.path.exists(cnn_detector.DEFAULT_MODEL_PATH):
        live_res = cnn_detector.predict(im, return_mask=True)
        assert live_res["status"] == "OK" and live_res["prediction"] in ("authentic", "manipulated")
        assert 0.0 <= live_res["raw_score"] <= 1.0
        if live_res.get("localization_available"):
            assert live_res.get("mask_array") is not None and live_res["mask_array"].shape == (112, 112)


def test_advanced_forensics_localization_calibration_and_report(tmp_path):
    import numpy as np
    import app as A
    from core import cnn_detector

    im = photo_img((320, 240))
    u8 = cnn_detector.extract_forensic_channels_u8(im, size=224, ela_quality=90)
    assert u8.shape == (6, 224, 224) and u8.dtype == np.uint8
    assert float(u8[3].std()) > 0.0 and float(u8[4].std()) > 0.0

    # Tamper overlay highlights masked cells visibly without mutating unmasked background
    mask = np.zeros((112, 112), dtype=np.float32)
    mask[20:60, 20:60] = 0.90
    ov = cnn_detector.render_tamper_overlay(im, mask, mask_thresh=0.50)
    assert ov.size == im.size and ov.mode == "RGB"
    ov_arr = np.asarray(ov, dtype=np.float32)
    orig_arr = np.asarray(im.convert("RGB"), dtype=np.float32)
    assert float(np.abs(ov_arr[70:110, 80:120] - orig_arr[70:110, 80:120]).mean()) > 15.0
    assert float(np.abs(ov_arr[200:, 240:] - orig_arr[200:, 240:]).mean()) < 1.0

    # forensics.analyse(return_overlay=True) keeps mask_array out of JSON report and sets privacy-safe reverse-search metadata
    rep, _ela_im, ov_ret = forensics.analyse(jpeg(im), run_cnn=True, return_overlay=True)
    assert "mask_array" not in rep["cnn"]
    rev = rep.get("reverse_image_search") or {}
    assert rev.get("external_status") == "PENDING_EXTERNAL_AUTH"
    assert "SHA-256" in rev.get("internal_cross_claim_status", "")
    if rep["cnn"].get("status") == "OK" and rep["cnn"].get("localization_available"):
        assert ov_ret is not None and ov_ret.size == im.size

    # Calibrated CNN in fusion still stays Low by itself and preserves calibration domain disclaimer
    p_cal = {
        **clean_photo(),
        "cnn": {
            "status": "OK",
            "prediction": "manipulated",
            "flagged": True,
            "raw_score": 0.91,
            "calibrated_score": 0.74,
            "is_calibrated": True,
            "decision_threshold": 0.50,
            "confidence_band": "MODERATE",
            "localization_available": True,
            "tampered_area_pct": 12.5,
        },
    }
    f_cal = fusion.fuse(p_cal, G0, SAT_OK, "live")
    assert f_cal["score"] == 10 and f_cal["level"] == "Low" and f_cal["fraud_assessment"] == "NOT_ASSESSED"
    assert any("benchmark-calibrated probability" in r["text"] and "not crop photos" in r["text"] for r in f_cal["reasons"])

    # Isolated Flask report & PDF verification including _tamper_loc.png when model is present
    old_db, old_up, old_allow, old_stac = A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    A.ALLOW_UPLOAD = True
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test"))
    try:
        cl = A.app.test_client()
        cl.post("/register", data={
            "name": "Test Farmer", "phone": "9800001111", "district": "Udupi",
            "village": "Kaup", "preferred_crop": "Paddy", "password": "pass1234",
        })
        sub = cl.post("/submit", data={
            "photo": (io.BytesIO(jpeg(im)), "crop.jpg"),
            "field_lat": "13.3405", "field_lon": "74.7415",
            "damage_date": "2026-10-20", "source": "live",
            "phone_lat": "13.3405", "phone_lon": "74.7415",
            "claim_id": "CLM-LOC-01",
        }, content_type="multipart/form-data").get_json()
        assert sub["id"] == "CLM-LOC-01"
        html = cl.get(sub["url"]).data
        assert b"PENDING_EXTERNAL_AUTH" in html
        if os.path.exists(cnn_detector.DEFAULT_MODEL_PATH):
            with open(cnn_detector.DEFAULT_META_PATH, encoding="utf-8") as mf:
                arch = json.load(mf).get("arch")
            if arch == "unet_resnet18_6ch":
                assert (tmp_path / "CLM-LOC-01_tamper_loc.png").exists()
                assert b"CLM-LOC-01_tamper_loc.png" in html
        pdf = cl.get(sub["url"] + "/pdf")
        assert pdf.status_code == 200 and pdf.data.startswith(b"%PDF-")
    finally:
        A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac = old_db, old_up, old_allow, old_stac


def test_gps_clarity_upload_policy_and_cnn_low_zero_warning(tmp_path):
    import pymupdf
    import app as A

    def _pdf_text(pdf_bytes: bytes) -> str:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return "\n".join(page.get_text("text") for page in doc)

    field_pt = (13.417409, 74.859031)
    poly = [(13.417485, 74.858725), (13.417517, 74.859184), (13.417224, 74.859184)]
    far_phone = (12.978600, 77.364000)

    # 1 & 2. Live capture near vs far from registered field
    g_live_near = gps.check(field_pt, field_pt, polygon=poly)
    f_live_near = fusion.fuse(clean_photo(), g_live_near, SAT_OK, "live")
    assert g_live_near["phone_inside"] is True and f_live_near["score"] == 0

    g_live_far = gps.check(field_pt, far_phone, polygon=poly)
    f_live_far = fusion.fuse(clean_photo(), g_live_far, SAT_OK, "live")
    assert g_live_far["phone_inside"] is False and f_live_far["score"] == 30
    assert any("from the registered field" in r["text"] for r in f_live_far["reasons"])

    # 3. Gallery upload while physically away -> contextual only, 0 phone-distance penalty (still +10 upload)
    f_up_far = fusion.fuse(clean_photo(), g_live_far, SAT_OK, "upload")
    assert f_up_far["score"] == 10 and f_up_far["level"] == "Low"
    assert any("Gallery upload GPS context" in n and "0 distance-penalty points" in n for n in f_up_far["notes"])

    # 4. Gallery upload with EXIF GPS: inside field adds 0 (despite far phone), outside field adds +20
    g_up_exif_in = gps.check(field_pt, far_phone, exif=field_pt, polygon=poly)
    f_up_exif_in = fusion.fuse(clean_photo(), g_up_exif_in, SAT_OK, "upload")
    assert g_up_exif_in["exif_inside"] is True and g_up_exif_in["exif_matches_phone"] is False
    assert f_up_exif_in["score"] == 10  # only +10 upload, NOT +30 phone or +20 exif_matches_phone
    assert any("EXIF GPS is evaluated independently" in n for n in f_up_exif_in["notes"])

    g_up_exif_out = gps.check(field_pt, far_phone, exif=(12.980000, 77.360000), polygon=poly)
    f_up_exif_out = fusion.fuse(clean_photo(), g_up_exif_out, SAT_OK, "upload")
    assert g_up_exif_out["exif_inside"] is False and f_up_exif_out["score"] == 30  # +10 upload + +20 exif_inside

    # 5. CNN MANIPULATED + LOW confidence + 0.0% localization vs nonzero / authentic / unavailable
    cnn_low_zero = {
        "status": "OK",
        "prediction": "manipulated",
        "flagged": True,
        "raw_score": 0.595,
        "calibrated_score": 0.574,
        "is_calibrated": True,
        "decision_threshold": 0.50,
        "confidence_band": "LOW",
        "localization_available": True,
        "tampered_area_pct": 0.0,
        "mask_peak_prob": 0.33,
        "disclaimer": "Supporting CNN screening indicator only.",
    }
    f_cnn_lz = fusion.fuse({**clean_photo(), "cnn": cnn_low_zero}, g_live_near, SAT_OK, "live")
    assert f_cnn_lz["fraud_assessment"] == "NOT_ASSESSED"
    assert any("Low-confidence CNN screening flag" in n and "No localized edited region was identified" in n for n in f_cnn_lz["notes"])

    # Render HTML & PDF via isolated Flask client and check all coordinate sources & conditional warnings
    old_db, old_up, old_allow = A.DB, A.UP, A.ALLOW_UPLOAD
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    A.ALLOW_UPLOAD = True
    try:
        im = photo_img((320, 240))
        img_bytes = jpeg(im)
        for cid, cnn_case, phone_pt, exif_pt, src_mode in [
            ("CLM-CASE-LZ", cnn_low_zero, [12.9786, 77.364], None, "upload"),
            ("CLM-CASE-NZ", {**cnn_low_zero, "confidence_band": "MODERATE", "tampered_area_pct": 14.5, "mask_peak_prob": 0.88}, None, [13.417409, 74.859031], "upload"),
            ("CLM-CASE-AUTH", {**cnn_low_zero, "prediction": "authentic", "flagged": False, "calibrated_score": 0.31}, [13.417409, 74.859031], None, "live"),
            ("CLM-CASE-UNAV", {"status": "UNAVAILABLE", "flagged": False, "note": "weights missing"}, None, None, "upload"),
        ]:
            with open(tmp_path / f"{cid}.jpg", "wb") as fh:
                fh.write(img_bytes)
            im.save(tmp_path / f"{cid}_ela.png")
            g_res = gps.check(field_pt, tuple(phone_pt) if phone_pt else None, tuple(exif_pt) if exif_pt else None, polygon=poly)
            photo_obj = {
                **clean_photo(),
                "format": "JPEG",
                "size": [320, 240],
                "exif": {"make": "", "model": "", "datetime": "", "software": "", "gps": exif_pt},
                "ela_score": 0.05,
                "sha256": "a" * 64,
                "dhash_hex": "0" * 16,
                "phash_hex": "0" * 16,
                "cnn": cnn_case,
                "verdict": "Missing camera EXIF metadata",
            }
            res_obj = fusion.fuse(photo_obj, g_res, SAT_OK, src_mode, True, claim_id=cid)
            rows = A.load() if os.path.exists(A.DB) else []
            rows.append({
                "id": cid,
                "farmer_id": "f_iso",
                "farmer_name": "Iso Farmer",
                "district": "Udupi",
                "crop_type": "Paddy",
                "created": "2026-12-04T07:30:00",
                "damage_date": "2026-10-06",
                "cause": "Flood",
                "field_id": "fld1",
                "field_name": "Haluvalli",
                "field_polygon": [list(p) for p in poly],
                "field": list(field_pt),
                "submitted_gps": list(field_pt),
                "phone": phone_pt,
                "source": src_mode,
                "photo": photo_obj,
                "gps": g_res,
                "satellite": {"unavailable": True, "source": "Sentinel-2 L2A", "trend": {"status": "UNAVAILABLE"}},
                "result": res_obj,
                "decision": None,
                "officer_remarks": "",
            })
            A.save(rows)

        cl = A.app.test_client()
        cl.post("/officer/login", data={"username": "officer", "password": "cropverify-officer"})

        # Case 1: MANIPULATED + LOW + 0% + remote upload phone GPS, missing EXIF
        html_lz = cl.get("/claim/CLM-CASE-LZ").data.decode("utf-8")
        pdf_lz = _pdf_text(cl.get("/claim/CLM-CASE-LZ/pdf").data)
        for body_txt in (html_lz, pdf_lz):
            assert "13.417409, 74.859031" in body_txt
            assert "12.978600, 77.364000" in body_txt
            assert "Not Available" in body_txt
            assert "Gallery Upload GPS Policy" in body_txt
            assert "Low-confidence CNN screening flag:" in body_txt
            assert "0.595" in body_txt and "0.574" in body_txt and "0.5" in body_txt and "0.0%" in body_txt and "0.33" in body_txt
        assert "Submitted Farmer GPS" not in html_lz
        assert "Registered Field Center:" in html_lz and "Submitted Phone GPS:" in html_lz

        # Nonzero localization, AUTHENTIC, and UNAVAILABLE must NOT trigger Low-confidence CNN 0%-loc banner
        for other_cid, exp_coord_str in [
            ("CLM-CASE-NZ", "13.417409, 74.859031"),
            ("CLM-CASE-AUTH", "13.417409, 74.859031"),
            ("CLM-CASE-UNAV", "Not Available"),
        ]:
            h_other = cl.get(f"/claim/{other_cid}").data.decode("utf-8")
            p_other = _pdf_text(cl.get(f"/claim/{other_cid}/pdf").data)
            assert "Low-confidence CNN screening flag:" not in h_other
            assert "Low-confidence CNN screening flag:" not in p_other
            assert exp_coord_str in h_other and exp_coord_str in p_other
    finally:
        A.DB, A.UP, A.ALLOW_UPLOAD = old_db, old_up, old_allow


def test_phase1_portals_otp_workflow_and_audit_trail(tmp_path):
    import time
    import pymupdf
    import app as A
    from core import auth as auth_mod

    old_db, old_up, old_allow, old_stac = A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac
    old_twilio = auth_mod._twilio_verify_request
    old_env = {k: os.environ.get(k) for k in ("TWILIO_ACCOUNT_SID", "TWILIO_AUTH_TOKEN", "TWILIO_VERIFY_SERVICE_SID")}
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    A.ALLOW_UPLOAD = True
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline test"))
    auth_mod.clear_otp_rate_limits()

    try:
        cl = A.app.test_client()

        # Public officer registration must not exist
        assert cl.get("/officer/register").status_code == 404
        assert cl.get("/dashboard").status_code == 302
        assert cl.get("/dashboard/export.csv").status_code == 302

        # Register Farmer A & Farmer B; confirm hashed passwords (never plaintext)
        assert cl.post("/register", data={
            "name": "Farmer One", "phone": "9845111111", "district": "Udupi",
            "village": "Kaup", "preferred_crop": "Paddy", "password": "secretOne1",
        }).status_code == 302
        cl.get("/logout")
        assert cl.post("/login", data={"phone": "9845111111", "password": "wrongpass"}).status_code == 200
        assert cl.get("/farmer/dashboard").status_code == 302
        assert cl.post("/login", data={"phone": "9845111111", "password": "secretOne1"}).status_code == 302

        farmers_raw = json.loads((tmp_path / "farmers.json").read_text())
        assert len(farmers_raw) == 1 and "secretOne1" not in json.dumps(farmers_raw)
        assert farmers_raw[0]["password_hash"].startswith(("scrypt:", "pbkdf2:"))

        # Farmer A submits a claim
        im = photo_img((320, 240))
        sub = cl.post("/submit", data={
            "photo": (io.BytesIO(jpeg(im)), "crop.jpg"),
            "field_lat": "13.3405", "field_lon": "74.7415",
            "damage_date": "2026-10-20", "source": "live",
            "phone_lat": "13.3405", "phone_lon": "74.7415",
            "claim_id": "CLM-P1-01",
            "farmer_name": "Farmer One",
            "district": "Udupi",
        }, content_type="multipart/form-data").get_json()
        assert sub["id"] == "CLM-P1-01"
        assert b"Submitted" in cl.get("/farmer/dashboard").data

        # Farmer cannot access officer pages or decide route
        assert cl.get("/dashboard").status_code == 403
        assert cl.get("/dashboard/export.csv").status_code == 403
        assert cl.post("/claim/CLM-P1-01/decide", data={"d": "Approved"}).status_code == 403

        # OTP rate-limit, cooldown, expiry, and attempt lock checks (mocked Twilio adapter)
        cl.get("/logout")
        os.environ["TWILIO_ACCOUNT_SID"] = "AC_TEST"
        os.environ["TWILIO_AUTH_TOKEN"] = "TOK_TEST"
        os.environ["TWILIO_VERIFY_SERVICE_SID"] = "VA_TEST"
        auth_mod._twilio_verify_request = lambda ep, fd: (
            (True, {"status": "pending"}) if ep == "Verifications"
            else (True, {"status": "approved" if fd.get("Code") == "123456" else "pending"})
        )
        r_req1 = cl.post("/auth/otp/request", json={"phone": "9845111111"})
        assert r_req1.status_code == 200 and r_req1.get_json()["cooldown_sec"] == 60
        # Immediate resend hits cooldown -> 429
        r_req2 = cl.post("/auth/otp/request", json={"phone": "9845111111"})
        assert r_req2.status_code == 429 and "wait" in r_req2.get_json()["error"].lower()
        # Wrong OTP attempts lock after max_verify_attempts (5) -> 429
        for _ in range(5):
            assert cl.post("/auth/otp/verify", json={"phone": "9845111111", "code": "000000"}).status_code == 401
        assert cl.post("/auth/otp/verify", json={"phone": "9845111111", "code": "123456"}).status_code == 429
        # Expiry check
        auth_mod.clear_otp_rate_limits()
        assert cl.post("/auth/otp/request", json={"phone": "9845111111"}).status_code == 200
        k_hash = auth_mod._phone_key("9845111111")
        auth_mod._OTP_STATE[k_hash]["sent_at"] = time.monotonic() - (auth_mod.OTP_TTL_SEC + 10)
        r_exp = cl.post("/auth/otp/verify", json={"phone": "9845111111", "code": "123456"})
        assert r_exp.status_code == 401 and "expired" in r_exp.get_json()["error"].lower()
        # Valid fresh OTP logs in
        auth_mod.clear_otp_rate_limits()
        assert cl.post("/auth/otp/request", json={"phone": "9845111111"}).status_code == 200
        r_ok = cl.post("/auth/otp/verify", json={"phone": "9845111111", "code": "123456"})
        assert r_ok.status_code == 200 and r_ok.get_json()["url"] == "/farmer/dashboard"
        cl.get("/logout")

        # Cross-farmer isolation
        assert cl.post("/register", data={
            "name": "Farmer Two", "phone": "9845222222", "password": "secretTwo2",
        }).status_code == 302
        assert cl.get("/claim/CLM-P1-01").status_code == 403
        assert cl.get("/claim/CLM-P1-01/pdf").status_code == 403
        assert cl.get("/claim/CLM-P1-01/geojson").status_code == 403
        assert b"CLM-P1-01" not in cl.get("/farmer/dashboard").data
        cl.get("/logout")

        # Officer login, dashboard search/status filter, multi-step workflow decisions & audit trail
        assert cl.post("/officer/login", data={"username": "officer", "password": "cropverify-officer"}).status_code == 302
        assert b"CLM-P1-01" in cl.get("/dashboard?q=CLM-P1-01").data
        assert b"CLM-P1-01" in cl.get("/dashboard?status=Submitted").data
        assert b"CLM-P1-01" not in cl.get("/dashboard?status=Approved").data
        assert cl.post("/claim/CLM-P1-01/decide", data={"d": "InvalidAction"}).status_code == 400

        # Step 1 -> Under Review
        assert cl.post("/claim/CLM-P1-01/decide", data={"d": "Under Review", "remarks": "Initial inspection"}).status_code == 302
        # Step 2 -> Additional Evidence Required
        assert cl.post("/claim/CLM-P1-01/decide", data={"d": "Additional Evidence Required", "remarks": "Upload clearer wide plot view"}).status_code == 302
        assert b"CLM-P1-01" in cl.get("/dashboard?status=Additional+Evidence+Required").data

        # Verify Farmer One sees Additional Evidence Required alert & officer remarks
        cl.get("/logout")
        cl.post("/login", data={"phone": "9845111111", "password": "secretOne1"})
        fd_html = cl.get("/farmer/dashboard").data.decode("utf-8")
        assert "Additional Evidence Required" in fd_html and "Upload clearer wide plot view" in fd_html

        # Officer approves finally -> audit trail records all 3 transitions + NOT_ASSESSED preserved
        cl.get("/logout")
        cl.post("/officer/login", data={"username": "officer", "password": "cropverify-officer"})
        assert cl.post("/claim/CLM-P1-01/decide", data={"d": "Approved", "remarks": "Additional evidence verified"}).status_code == 302

        stored = json.loads((tmp_path / "claims.json").read_text())[0]
        assert stored["status"] == "Approved" and stored["decision"] == "Approved"
        assert stored["result"]["fraud_assessment"] == "NOT_ASSESSED"
        hist = stored["decision_history"]
        assert len(hist) == 3
        assert [(h["previous_status"], h["new_status"], h["officer_id"]) for h in hist] == [
            ("Submitted", "Under Review", "officer"),
            ("Under Review", "Additional Evidence Required", "officer"),
            ("Additional Evidence Required", "Approved", "officer"),
        ]

        rpt_html = cl.get("/claim/CLM-P1-01").data.decode("utf-8")
        assert "Officer Decision Audit Trail (3)" in rpt_html and "Additional evidence verified" in rpt_html
        with pymupdf.open(stream=cl.get("/claim/CLM-P1-01/pdf").data, filetype="pdf") as doc:
            ptxt = "\n".join(p.get_text("text") for p in doc)
        assert "5. Officer Decision & Audit Trail" in ptxt and "Additional evidence verified" in ptxt

        csv_txt = cl.get("/dashboard/export.csv").data.decode("utf-8")
        assert "workflow_status" in csv_txt and "Approved" in csv_txt and "officer" in csv_txt
    finally:
        A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac = old_db, old_up, old_allow, old_stac
        auth_mod._twilio_verify_request = old_twilio
        auth_mod.clear_otp_rate_limits()
        for k, v in old_env.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def test_farmer_dashboard_kpi_and_status_consistency(tmp_path):
    import re
    import app as A

    def _kpi_map(html_text: str) -> dict:
        pairs = re.findall(
            r'<div class="val"[^>]*>(\d+)</div><div class="lbl">([^<]+)</div>',
            html_text,
        )
        return {lbl: int(val) for val, lbl in pairs}

    def _mk_claim(cid: str, farmer_id: str, status=None, decision=None):
        rec = {
            "id": cid,
            "farmer_id": farmer_id,
            "farmer_name": "KPI Farmer",
            "district": "Udupi",
            "crop_type": "Paddy",
            "created": "2026-12-04T10:00:00",
            "damage_date": "2026-10-06",
            "field_name": "Test Plot",
            "field": [13.417409, 74.859031],
            "source": "live",
            "photo": {"ela_score": 0.04},
            "gps": {},
            "satellite": {"unavailable": True, "source": "Sentinel-2 L2A", "trend": {"status": "UNAVAILABLE"}},
            "result": {"level": "Low", "review_priority": "LOW", "score": 0},
            "decision": decision,
            "officer_remarks": "",
        }
        if status is not None:
            rec["status"] = status
        return rec

    # Verify mapping logic directly
    assert A.claim_workflow_status({"decision": None}) == "Submitted"
    assert A.claim_workflow_status({"decision": "Field visit"}) == "Under Review"
    assert A.claim_workflow_status({"status": "Additional Evidence Required"}) == "Additional Evidence Required"

    old_db, old_up = A.DB, A.UP
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    try:
        cl = A.app.test_client()
        cl.post("/register", data={
            "name": "KPI Farmer", "phone": "9845333333", "password": "kpipass123",
        })
        farmers = json.loads((tmp_path / "farmers.json").read_text())
        fid = farmers[0]["id"]

        # Scenario A: 5 Submitted historical claims (no decision, no explicit status)
        A.save([_mk_claim(f"CLM-S{i}", fid, status=None, decision=None) for i in range(1, 6)])
        html_a = cl.get("/farmer/dashboard").data.decode("utf-8")
        kpis_a = _kpi_map(html_a)
        assert kpis_a["Total Submitted Claims"] == 5
        assert kpis_a["Awaiting Review (Submitted)"] == 5
        assert kpis_a["In Review / Action Needed"] == 0
        assert kpis_a["Approved Claims"] == 0
        assert kpis_a["Rejected Claims"] == 0

        # Scenario B: All 5 workflow statuses + legacy 'Field visit' decision mapped to Under Review
        A.save([
            _mk_claim("CLM-M1", fid, status=None, decision=None),
            _mk_claim("CLM-M2", fid, status="Under Review", decision="Under Review"),
            _mk_claim("CLM-M3", fid, status=None, decision="Field visit"),
            _mk_claim("CLM-M4", fid, status="Additional Evidence Required", decision="Additional Evidence Required"),
            _mk_claim("CLM-M5", fid, status="Approved", decision="Approved"),
            _mk_claim("CLM-M6", fid, status="Rejected", decision="Rejected"),
        ])
        html_b = cl.get("/farmer/dashboard").data.decode("utf-8")
        kpis_b = _kpi_map(html_b)
        assert kpis_b["Total Submitted Claims"] == 6
        assert kpis_b["Awaiting Review (Submitted)"] == 1
        assert kpis_b["In Review / Action Needed"] == 3  # Under Review + legacy Field visit + Additional Evidence Required
        assert kpis_b["Approved Claims"] == 1
        assert kpis_b["Rejected Claims"] == 1
        assert (
            kpis_b["Awaiting Review (Submitted)"]
            + kpis_b["In Review / Action Needed"]
            + kpis_b["Approved Claims"]
            + kpis_b["Rejected Claims"]
            == kpis_b["Total Submitted Claims"]
        )
        for txt in ("Submitted", "Under Review", "Decision: Field visit", "Additional Evidence Required", "Approved", "Rejected"):
            assert txt in html_b
    finally:
        A.DB, A.UP = old_db, old_up


def test_phase2_integration_validation_and_complete_workflow(tmp_path):
    import pymupdf
    import app as A

    # Coordinate range & finite validation in ll()
    assert A.ll("13.417409", "74.859031") == (13.417409, 74.859031)
    assert A.ll("95.0", "74.0") is None
    assert A.ll("13.0", "190.0") is None
    assert A.ll("nan", "74.0") is None
    assert A.ll("inf", "74.0") is None

    old_db, old_up, old_allow, old_stac = A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    A.ALLOW_UPLOAD = True
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(
        RuntimeError("5 STAC candidate scene(s) found, but Sentinel-2 COG raster reads failed/timed out (timeout)")
    )
    try:
        cl = A.app.test_client()
        assert cl.post("/register", data={
            "name": "Phase2 Farmer", "phone": "9845444444", "district": "Udupi",
            "village": "Brahmavar", "preferred_crop": "Paddy", "password": "phase2pass",
        }).status_code == 302

        # Verify camera close, retake, file-size limit, and accuracy capture script controls in /claim/new
        new_claim_html = cl.get("/claim/new").data.decode("utf-8")
        for token in ("stopCamStream", "retakeBtn", "closeCamBtn", "MAX_PHOTO_BYTES", "phone_accuracy_m"):
            assert token in new_claim_html

        # Reject invalid coordinates, empty file, and >15 MB photo safely
        im = photo_img((640, 480))
        img_bytes = jpeg(im)
        assert cl.post("/submit", data={
            "photo": (io.BytesIO(img_bytes), "p.jpg"),
            "field_lat": "999", "field_lon": "74.74", "damage_date": "2026-10-20", "source": "live",
        }, content_type="multipart/form-data").status_code == 400
        assert cl.post("/submit", data={
            "photo": (io.BytesIO(b""), "empty.jpg"),
            "field_lat": "13.4135", "field_lon": "74.7285", "damage_date": "2026-10-20", "source": "live",
        }, content_type="multipart/form-data").status_code == 400
        assert cl.post("/submit", data={
            "photo": (io.BytesIO(b"x" * (A.MAX_PHOTO_BYTES + 1)), "huge.jpg"),
            "field_lat": "13.4135", "field_lon": "74.7285", "damage_date": "2026-10-20", "source": "upload",
        }, content_type="multipart/form-data").status_code == 400

        # Register polygon field then submit complete claim with live phone GPS & accuracy
        rf = cl.post("/fields", json={
            "name": "Phase2 Paddy", "crop": "Paddy",
            "polygon": [[13.4139, 74.7281], [13.4139, 74.7289], [13.4131, 74.7289], [13.4131, 74.7281]],
        })
        assert rf.status_code == 200 and rf.get_json()["ok"]
        fld_id = rf.get_json()["id"]

        sub = cl.post("/submit", data={
            "photo": (io.BytesIO(img_bytes), "live_capture.jpg"),
            "field_id": fld_id,
            "field_lat": "13.413500", "field_lon": "74.728500",
            "phone_lat": "13.413500", "phone_lon": "74.728500",
            "phone_accuracy_m": "12.5",
            "phone_time": dt.datetime.now(dt.timezone.utc).isoformat(),
            "damage_date": "2026-10-20",
            "cause": "Flood / Waterlogging",
            "source": "live",
            "claim_id": "CLM-P2-E2E",
        }, content_type="multipart/form-data").get_json()
        assert sub["id"] == "CLM-P2-E2E"

        # Farmer verifies claim report, UNAVAILABLE satellite note (0 pts), GPS accuracy, and PDF
        h_claim = cl.get("/claim/CLM-P2-E2E").data.decode("utf-8")
        assert "13.413500, 74.728500" in h_claim and "12.5 m" in h_claim
        assert "SATELLITE DATA UNAVAILABLE" in h_claim and "raster reads failed/timed out" in h_claim
        assert "NOT_ASSESSED" in h_claim
        with pymupdf.open(stream=cl.get("/claim/CLM-P2-E2E/pdf").data, filetype="pdf") as doc:
            p_claim = "\n".join(pg.get_text("text") for pg in doc)
        assert "CLM-P2-E2E" in p_claim and "12.5 m" in p_claim and "SATELLITE DATA UNAVAILABLE" in p_claim

        # Officer reviews and updates status -> Farmer observes update
        cl.get("/logout")
        assert cl.post("/officer/login", data={"username": "officer", "password": "cropverify-officer"}).status_code == 302
        assert b"CLM-P2-E2E" in cl.get("/dashboard?q=CLM-P2-E2E&status=Submitted").data
        assert cl.post("/claim/CLM-P2-E2E/decide", data={"d": "Additional Evidence Required", "remarks": "Need close-up leaf photo"}).status_code == 302
        assert cl.post("/claim/CLM-P2-E2E/decide", data={"d": "Approved", "remarks": "Officer field verification complete"}).status_code == 302

        cl.get("/logout")
        cl.post("/login", data={"phone": "9845444444", "password": "phase2pass"})
        f_dash = cl.get("/farmer/dashboard").data.decode("utf-8")
        assert "Approved" in f_dash and "Officer field verification complete" in f_dash
    finally:
        A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac = old_db, old_up, old_allow, old_stac


def test_batch3a_pdf_section3_geometry_and_acquisition_timing_labels(tmp_path):
    """Fix 1 & Fix 2: PDF Section 3 accurately describes analysis geometry, and Pre-claim/Claim-date/Post-claim labels work consistently."""
    import app as A
    import pymupdf
    from core import pdf_report

    assert satellite.describe_acquisition_timing("2026-10-10", "2026-10-20")["timing"] == "Pre-claim"
    assert satellite.describe_acquisition_timing("2026-10-20", "2026-10-20")["timing"] == "Claim-date"
    assert satellite.describe_acquisition_timing("2026-10-25", "2026-10-20")["timing"] == "Post-claim"

    # Pre-claim selected image yields clear timing metadata & warning while keeping selected_date untouched
    pkg_pre = satellite._package_success(
        [
            {"date": "2026-10-01", "ndvi": 0.65, "min_ndvi": 0.60, "max_ndvi": 0.70, "clear_frac": 1.0, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-10-10", "ndvi": 0.68, "min_ndvi": 0.62, "max_ndvi": 0.72, "clear_frac": 1.0, "valid_pixel_count": 16, "total_pixel_count": 16},
        ],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2026, 10, 20), [], 13.4135, 74.7285,
        polygon=[[13.414, 74.728], [13.414, 74.729], [13.413, 74.729], [13.413, 74.728]],
    )
    assert pkg_pre["selected_date"] == "2026-10-10"
    assert pkg_pre["selected_date_timing"] == "Pre-claim"
    assert pkg_pre["selected_date_offset_days"] == -10
    assert any("pre-claim" in w.lower() for w in pkg_pre["warnings"])

    img_path = tmp_path / "CLM_B3A.jpg"
    ela_path = tmp_path / "CLM_B3A_ela.png"
    photo_img().save(img_path, "JPEG")
    photo_img().save(ela_path, "PNG")

    poly = [[13.414, 74.728], [13.414, 74.729], [13.413, 74.729], [13.413, 74.728]]
    claim_poly = {
        "id": "CLM_B3A",
        "farmer_id": "f1",
        "farmer_name": "Audit Farmer",
        "district": "Udupi",
        "crop_type": "Paddy",
        "damage_date": "2026-10-20",
        "cause": "Flood",
        "field_name": "Plot A",
        "field_polygon": poly,
        "field_area_ha": 1.18,
        "field": [13.4135, 74.7285],
        "phone": [13.4135, 74.7285],
        "source": "live",
        "photo": {
            "exif": {"make": "Canon", "model": "S", "gps": [13.4135, 74.7285], "datetime": "2026:10:20 10:00:00"},
            "size": [640, 480], "format": "JPEG", "ela_score": 1.0, "ela_flag": False,
            "sha256": "a" * 64, "dhash": "b" * 16, "phash_hex": "c" * 16,
            "provenance_flags": [], "editing_software": False,
        },
        "gps": gps.check((13.4135, 74.7285), (13.4135, 74.7285), (13.4135, 74.7285), polygon=poly),
        "satellite": pkg_pre,
        "result": fusion.fuse(clean_photo(), G0, pkg_pre, "live", claim_id="CLM_B3A"),
    }
    pdf_poly = pdf_report.build_claim_pdf(claim_poly, str(tmp_path))
    with pymupdf.open(stream=pdf_poly, filetype="pdf") as doc:
        txt_poly = "\n".join(pg.get_text("text") for pg in doc)
    assert "Registered Field Polygon (" in txt_poly and "30 m approximate GPS buffer; Registered Field Polygon" not in txt_poly
    assert "Pre-claim" in txt_poly and "2026-10-10" in txt_poly

    # Buffer-only claim explicitly labels Approximate 30 m GPS buffer only in Section 3
    pkg_buf = satellite._package_success(
        [{"date": "2026-10-24", "ndvi": 0.42, "min_ndvi": 0.35, "max_ndvi": 0.50, "clear_frac": 1.0, "valid_pixel_count": 16, "total_pixel_count": 16}],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2026, 10, 20), [], 13.4135, 74.7285, polygon=None,
    )
    claim_buf = {**claim_poly, "field_polygon": None, "field_area_ha": None, "gps": gps.check((13.4135, 74.7285)), "satellite": pkg_buf}
    pdf_buf = pdf_report.build_claim_pdf(claim_buf, str(tmp_path))
    with pymupdf.open(stream=pdf_buf, filetype="pdf") as doc:
        txt_buf = "\n".join(pg.get_text("text") for pg in doc)
    assert "Approximate 30 m GPS buffer only" in txt_buf and "Post-claim" in txt_buf

    # Verify HTML report and officer dashboard render timing badge cleanly
    old_db, old_up = A.DB, A.UP
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path)
    (tmp_path / "claims.json").write_text(json.dumps([claim_poly]), encoding="utf-8")
    try:
        cl = A.app.test_client()
        with cl.session_transaction() as sess:
            sess["role"] = "officer"
            sess["officer_user"] = "officer"
        rep_html = cl.get("/claim/CLM_B3A").data.decode("utf-8")
        dash_html = cl.get("/dashboard").data.decode("utf-8")
        assert "Pre-claim" in rep_html and "2026-10-10" in rep_html
        assert "Pre-claim" in dash_html and "2026-10-10" in dash_html
    finally:
        A.DB, A.UP = old_db, old_up


def test_batch3a_trend_excludes_low_pixel_observations():
    """Fix 3: Multi-date observations failing minimum valid pixel count must not silently influence trend conclusions."""
    # Case 1: All dates clear_frac=1.0 (VALID) yet only 4 valid pixels (<9) -> INSUFFICIENT_DATA, excluded count = 4
    low_all = [
        {"date": "2026-09-01", "ndvi": 0.72, "clear_frac": 1.0, "valid_pixel_count": 4, "total_pixel_count": 4},
        {"date": "2026-09-10", "ndvi": 0.74, "clear_frac": 1.0, "valid_pixel_count": 4, "total_pixel_count": 4},
        {"date": "2026-09-20", "ndvi": 0.25, "clear_frac": 1.0, "valid_pixel_count": 4, "total_pixel_count": 4},
        {"date": "2026-09-28", "ndvi": 0.22, "clear_frac": 1.0, "valid_pixel_count": 4, "total_pixel_count": 4},
    ]
    tr_all = trend.analyse_trend(low_all, "2026-09-15")
    assert tr_all["status"] == "INSUFFICIENT_DATA"
    assert tr_all["n_before"] == 0 and tr_all["n_after"] == 0
    assert tr_all["excluded_low_pixel_count"] == 4
    assert "fewer than 9" in tr_all["reason"]

    # Case 2: Mixed multi-date series: healthy post-claim dates have >=9 px, noisy low dips have only 3 px (<9) -> excluded!
    mixed = [
        {"date": "2026-09-01", "ndvi": 0.70, "clear_frac": 1.0, "valid_pixel_count": 14},
        {"date": "2026-09-10", "ndvi": 0.72, "clear_frac": 0.90, "valid_pixel_count": 12},
        {"date": "2026-09-18", "ndvi": 0.15, "clear_frac": 0.40, "valid_pixel_count": 3},
        {"date": "2026-09-24", "ndvi": 0.14, "clear_frac": 0.45, "valid_pixel_count": 5},
        {"date": "2026-09-28", "ndvi": 0.69, "clear_frac": 0.95, "valid_pixel_count": 15},
    ]
    tr_mix = trend.analyse_trend(mixed, "2026-09-15")
    assert tr_mix["status"] == "OK"
    assert tr_mix["excluded_low_pixel_count"] == 2
    assert tr_mix["significant_drop"] is False and tr_mix["persistent_drop"] is False


def test_batch3a_stac_utm_reprojection_to_4326_and_error_diagnostics(tmp_path):
    """Fix 4: UTM Sentinel-2 rasters reproject cleanly to EPSG:4326 for Leaflet vis_bounds, and vis errors are recorded safely."""
    import numpy as np
    import rasterio
    from rasterio.transform import from_origin
    from rasterio.warp import transform_bounds
    import urllib.request

    # Build synthetic UTM Zone 43N (EPSG:32643) 10m bands around (13.4135, 74.7285)
    lon_c, lat_c = 74.7285, 13.4135
    l_utm, b_utm, r_utm, t_utm = transform_bounds("EPSG:4326", "EPSG:32643", lon_c - 0.005, lat_c - 0.005, lon_c + 0.005, lat_c + 0.005)
    tf_utm = from_origin(l_utm, t_utm, 10.0, 10.0)
    w = max(80, int((r_utm - l_utm) / 10.0))
    h = max(80, int((t_utm - b_utm) / 10.0))

    def write_utm(name, val):
        p = str(tmp_path / f"{name}.tif")
        with rasterio.open(p, "w", driver="GTiff", height=h, width=w, count=1, dtype="uint16", crs="EPSG:32643", transform=tf_utm, nodata=0) as dst:
            dst.write(np.full((1, h, w), val, dtype="uint16"))
        return p

    red_p = write_utm("red", 800)
    nir_p = write_utm("nir", 3600)
    grn_p = write_utm("green", 900)
    blu_p = write_utm("blue", 500)
    scl_p = write_utm("scl", 4)

    poly = [[13.4140, 74.7280], [13.4140, 74.7290], [13.4130, 74.7290], [13.4130, 74.7280]]
    feat_resp = {
        "features": [{
            "id": "S2A_UTM_TEST",
            "collection": "sentinel-2-l2a",
            "properties": {"datetime": "2026-10-20T05:00:00Z", "eo:cloud_cover": 2.0},
            "assets": {
                "red": {"href": red_p},
                "nir": {"href": nir_p},
                "green": {"href": grn_p},
                "blue": {"href": blu_p},
                "scl": {"href": scl_p},
            },
        }]
    }

    orig_urlopen = urllib.request.urlopen
    class FakeResp:
        def read(self):
            return json.dumps(feat_resp).encode("utf-8")
        def __enter__(self): return self
        def __exit__(self, *a): return False

    urllib.request.urlopen = lambda req, timeout=30: FakeResp()
    try:
        nd_out = str(tmp_path / "out_ndvi.png")
        rgb_out = str(tmp_path / "out_rgb.png")
        errs = []
        series, src, coll, vis_b = satellite._stac(
            dt.date(2026, 10, 20), lat_c, lon_c, polygon=poly, ndvi_map_path=nd_out, rgb_map_path=rgb_out, errors_out=errs
        )
        assert len(series) == 1 and errs == []
        assert series[0]["valid_pixel_count"] >= 9
        assert 0.55 < series[0]["ndvi"] < 0.70  # (3600-800)/(3600+800) = 0.636
        assert os.path.exists(nd_out) and os.path.exists(rgb_out)

        # Force visualization failure (missing green/blue href while NDVI works) and ensure diagnostic captured safely
        feat_resp["features"][0]["assets"]["green"]["href"] = str(tmp_path / "missing_green.tif")
        errs_vis = []
        series2, _, _, _ = satellite._stac(
            dt.date(2026, 10, 20), lat_c, lon_c, polygon=poly, ndvi_map_path=None, rgb_map_path=str(tmp_path / "bad_rgb.png"), errors_out=errs_vis
        )
        assert len(series2) == 1
        assert any("visualization (" in e for e in errs_vis)
    finally:
        urllib.request.urlopen = orig_urlopen


def test_batch3a_fusion_offline_csv_vs_live_simulated_and_unavailable():
    """Fix 5: Offline-test CSV, simulated, and unavailable satellite observations add 0 points; genuine live adds +15 only without drop."""
    p = clean_photo()

    # 1. Offline healthy CSV (no NDVI drop) via get_claim_satellite_evidence MUST add 0 points
    csv_healthy = (
        "date,ndvi,clear_frac\n"
        "2026-09-01,0.70,0.95\n"
        "2026-09-10,0.72,0.95\n"
        "2026-09-20,0.71,0.95\n"
        "2026-09-28,0.73,0.95\n"
    )
    sat_csv_ok = satellite.get_claim_satellite_evidence("2026-09-15", 13.4135, 74.7285, csv_text=csv_healthy)
    assert sat_csv_ok["data_mode"] == "OFFLINE TEST DATA"
    assert sat_csv_ok["trend"]["status"] == "OK" and sat_csv_ok["trend"]["significant_drop"] is False
    f_csv_ok = fusion.fuse(p, G0, sat_csv_ok, "live")
    assert f_csv_ok["score"] == 0 and any("offline test data" in n.lower() for n in f_csv_ok["notes"])

    # 2. Offline drop CSV also adds 0 points
    csv_drop = (
        "date,ndvi,clear_frac\n"
        "2026-09-01,0.72,0.95\n"
        "2026-09-10,0.74,0.95\n"
        "2026-09-20,0.35,0.95\n"
        "2026-09-28,0.32,0.95\n"
    )
    sat_csv_drop = satellite.get_claim_satellite_evidence("2026-09-15", 13.4135, 74.7285, csv_text=csv_drop)
    assert fusion.fuse(p, G0, sat_csv_drop, "live")["score"] == 0

    # 3. Simulated & Unavailable add 0 points even if trend reports no drop
    sim_no_drop = {"simulated": True, "data_mode": "OFFLINE TEST DATA", "trend": {"status": "SIMULATED", "significant_drop": False}}
    assert fusion.fuse(p, G0, sim_no_drop, "live")["score"] == 0
    unavail = {"unavailable": True, "simulated": False, "data_mode": "UNAVAILABLE DATA", "processing_status": "UNAVAILABLE", "trend": {"status": "UNAVAILABLE"}}
    assert fusion.fuse(p, G0, unavail, "live")["score"] == 0

    # 4. Genuine LIVE satellite WITHOUT NDVI drop & adequate pixels -> +15 points
    live_healthy = satellite._package_success(
        [
            {"date": "2026-09-01", "ndvi": 0.70, "min_ndvi": 0.65, "max_ndvi": 0.75, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-09-10", "ndvi": 0.72, "min_ndvi": 0.67, "max_ndvi": 0.76, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-09-20", "ndvi": 0.71, "min_ndvi": 0.66, "max_ndvi": 0.75, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
        ],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2026, 9, 15), [], 13.4135, 74.7285,
    )
    f_live_ok = fusion.fuse(p, G0, live_healthy, "live")
    assert f_live_ok["score"] == 15 and any(r["points"] == 15 for r in f_live_ok["reasons"])

    # 5. Genuine LIVE satellite WITH persistent NDVI drop & adequate pixels -> 0 points
    live_drop = satellite._package_success(
        [
            {"date": "2026-09-01", "ndvi": 0.72, "min_ndvi": 0.65, "max_ndvi": 0.78, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-09-10", "ndvi": 0.74, "min_ndvi": 0.68, "max_ndvi": 0.79, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-09-20", "ndvi": 0.36, "min_ndvi": 0.29, "max_ndvi": 0.42, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
            {"date": "2026-09-28", "ndvi": 0.33, "min_ndvi": 0.27, "max_ndvi": 0.40, "clear_frac": 0.95, "valid_pixel_count": 16, "total_pixel_count": 16},
        ],
        "Sentinel-2 L2A (Earth Search STAC)", "sentinel-2-l2a", "LIVE SATELLITE DATA", "PROCESSED_OK",
        dt.date(2026, 9, 15), [], 13.4135, 74.7285,
    )
    assert fusion.fuse(p, G0, live_drop, "live")["score"] == 0


if __name__ == "__main__":
    import pathlib
    import tempfile

    n = 0
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(pathlib.Path(tempfile.mkdtemp())) if f.__code__.co_argcount else f()
            n += 1
            print("ok", k)
    print(n, "tests passed")

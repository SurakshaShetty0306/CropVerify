"""Optional demo data seeder: populates Udupi paddy fields and 3 clearly labeled demo claims (Low, Medium, High).
Usage: python scripts/seed_demo.py
"""
import datetime as dt
import io
import os
import sys
from PIL import Image, ImageDraw, PngImagePlugin

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as A
from core import forensics, fusion, gps, trend


def _field_photo(damaged=True, variant=0):
    im = Image.new("RGB", (640, 480), (74, 118, 52) if variant == 0 else (62, 102, 74))
    d = ImageDraw.Draw(im)
    if variant == 0:
        for x in range(0, 640, 28):
            col = (140, 115, 58) if damaged and x % 56 == 0 else (55, 145, 65)
            d.rectangle([x, 40, x + 18, 450], fill=col)
        if damaged:
            d.ellipse([180, 160, 460, 360], fill=(120, 95, 50))
    else:
        for y in range(20, 460, 36):
            d.rectangle([20, y, 620, y + 18], fill=(155, 125, 60) if y % 72 == 0 else (60, 138, 70))
        d.rectangle([120, 100, 360, 290], fill=(180, 150, 75))
    return im


def _to_bytes(im, fmt="JPEG", **kw):
    b = io.BytesIO()
    im.save(b, fmt, **kw)
    return b.getvalue()


def _box_poly(lat, lon, d=0.0005):
    return [
        [round(lat + d, 6), round(lon - d, 6)],
        [round(lat + d, 6), round(lon + d, 6)],
        [round(lat - d, 6), round(lon + d, 6)],
        [round(lat - d, 6), round(lon - d, 6)],
    ]


def main():
    udupi_fields = [
        ("udupi_kund", "Udupi - Kundapura Paddy (NDVI Drop Area)", "Kundapura Field", "Paddy", 13.6180, 74.6980),
        ("udupi_brah", "Udupi - Brahmavar Paddy (Healthy Area)", "Brahmavar Field", "Paddy", 13.4135, 74.7285),
        ("udupi_bark", "Udupi - Barkur Paddy (Cloudy/Mixed)", "Barkur Field", "Paddy", 13.4690, 74.7320),
        ("demo_fld", "[DEMO] Plot A - Udupi Paddy", "Ramesh Shetty (Demo)", "Paddy", 13.34085, 74.7422),
    ]
    seed_ids = {f[0] for f in udupi_fields}
    fields = [f for f in A.load_fields() if f["id"] not in seed_ids]
    for fid, name, farmer, crop, lat, lon in udupi_fields:
        poly = _box_poly(lat, lon, d=0.0004 if fid != "demo_fld" else 0.00035)
        center = list(gps.polygon_centroid(poly))
        fields.append({
            "id": fid,
            "name": name,
            "farmer": farmer,
            "crop": crop,
            "center": [round(center[0], 6), round(center[1], 6)],
            "polygon": poly,
            "area_ha": gps.polygon_area_ha(poly),
            "created": dt.datetime.now().isoformat(timespec="seconds"),
        })
    A.save_fields(fields)

    poly = _box_poly(13.34085, 74.7422, d=0.00035)
    center = list(gps.polygon_centroid(poly))

    sat_drop = {
        "source": "SIMULATED (demo data, NOT real)",
        "simulated": True,
        "series": [
            {"date": "2026-09-20", "ndvi": 0.72, "clear_frac": 0.92, "status": "VALID"},
            {"date": "2026-09-30", "ndvi": 0.74, "clear_frac": 0.90, "status": "VALID"},
            {"date": "2026-10-10", "ndvi": 0.71, "clear_frac": 0.88, "status": "VALID"},
            {"date": "2026-10-20", "ndvi": 0.41, "clear_frac": 0.85, "status": "VALID"},
            {"date": "2026-10-30", "ndvi": 0.36, "clear_frac": 0.91, "status": "VALID"},
        ],
        "trend": trend.analyse_trend([
            {"date": "2026-09-20", "ndvi": 0.72, "clear_frac": 0.92},
            {"date": "2026-09-30", "ndvi": 0.74, "clear_frac": 0.90},
            {"date": "2026-10-10", "ndvi": 0.71, "clear_frac": 0.88},
            {"date": "2026-10-20", "ndvi": 0.41, "clear_frac": 0.85},
            {"date": "2026-10-30", "ndvi": 0.36, "clear_frac": 0.91},
        ], "2026-10-15"),
        "errors": [],
    }

    rows = [r for r in A.load() if not r["id"].startswith("demo_")]
    clean_bytes = _to_bytes(_field_photo(damaged=True, variant=0), "JPEG", quality=92)
    ex_ps = Image.Exif()
    ex_ps[305] = "Adobe Photoshop 25"
    edited_bytes = _to_bytes(_field_photo(damaged=True, variant=1), "JPEG", quality=92, exif=ex_ps)
    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Midjourney v6")
    ai_bytes = _to_bytes(_field_photo(damaged=True, variant=0).resize((1024, 1024)), "PNG", pnginfo=meta)

    cases = [
        ("demo_low", clean_bytes, "live", tuple(center), None),
        ("demo_med", edited_bytes, "upload", tuple(center), None),
        ("demo_hig", ai_bytes, "upload", (13.3500, 74.7520), None),
    ]
    for cid, data, src, phone, exif_gps in cases:
        photo, ela_img = forensics.analyse(data, A.rows_hashes(rows))
        gres = gps.check(tuple(center), phone, exif_gps, polygon=poly)
        gres["time_ok"] = True
        res = fusion.fuse(photo, gres, sat_drop, src, True)
        with open(os.path.join(A.UP, cid + ".jpg"), "wb") as f:
            f.write(data)
        ela_img.save(os.path.join(A.UP, cid + "_ela.png"))
        rows.append({
            "id": cid,
            "is_demo": True,
            "created": dt.datetime.now().isoformat(timespec="seconds"),
            "damage_date": "2026-10-15",
            "cause": "Flood / Waterlogging",
            "field_id": "demo_fld",
            "field_name": "[DEMO] Plot A - Udupi Paddy",
            "field_polygon": poly,
            "field": center,
            "phone": list(phone),
            "phone_time": dt.datetime.now(dt.timezone.utc).isoformat(),
            "source": src,
            "photo": photo,
            "gps": gres,
            "satellite": sat_drop,
            "result": res,
            "decision": None,
            "officer_remarks": "",
            "decided_at": None,
        })
    A.save(rows)
    print("Seeded 4 Udupi fields and 3 demo claims (Low, Medium, High).")


if __name__ == "__main__":
    main()

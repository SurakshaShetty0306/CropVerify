"""Measure detection on YOUR real photos:  python scripts/evaluate.py my_photos
A signal means score > 0; a single weak signal stays Low by design. Makes attack versions of each photo
(duplicate, resized copy, edited, Photoshop-tagged, AI-tagged) and counts how often each raises a signal.
Report these as results on your own small test set, not as general accuracy.
"""
import csv
import glob
import io
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from PIL import Image, ImageDraw, PngImagePlugin
from core import forensics, gps, fusion

if len(sys.argv) < 2:
    print("Usage: python scripts/evaluate.py <photo_dir>")
    sys.exit(1)

SAT = {"simulated": False, "trend": {"status": "OK", "significant_drop": True, "persistent_drop": True, "worst_drop_pct": 40}}
G = gps.check((13.34, 74.74), (13.34, 74.74))


def jpg(im, **k):
    b = io.BytesIO()
    im.save(b, "JPEG", quality=92, **k)
    return b.getvalue()


def run(data, known, src):
    p, _ = forensics.analyse(data, known)
    return fusion.fuse(p, G, SAT, src)["score"]


files = sorted({p for p in glob.glob(os.path.join(sys.argv[1], "*")) if p.lower().endswith((".jpg", ".jpeg"))})
if not files:
    print(f"No JPEG photos found in {sys.argv[1]}")
    sys.exit(1)

res = {
    k: [0, 0]
    for k in (
        "genuine live photo scores 0 (no false alarm)",
        "exact duplicate raises a signal",
        "resized copy raises a signal",
        "edited (pasted patch) raises a signal",
        "Photoshop-tagged raises a signal",
        "AI-tagged PNG raises a signal",
    )
}

for f in files:
    raw = Image.open(f)
    im = raw.convert("RGB")
    orig = jpg(im, exif=raw.getexif())
    rp, _ = forensics.analyse(orig)
    known = [{"id": "old", "sha": rp["sha256"], "dhash": rp["dhash"]}]

    def rec(k, ok):
        res[k][0] += int(bool(ok))
        res[k][1] += 1

    rec("genuine live photo scores 0 (no false alarm)", run(orig, [], "live") == 0)
    rec("exact duplicate raises a signal", run(orig, known, "live") > 0)
    rec("resized copy raises a signal", run(jpg(im.resize((max(64, im.width * 2 // 3), max(64, im.height * 2 // 3)))), known, "live") > 0)
    ed = im.copy()
    w, h = ed.size
    ed.paste(im.crop((0, 0, w // 4, h // 4)).rotate(180), (w // 2, h // 2))
    ImageDraw.Draw(ed).ellipse([w // 3, h // 3, w // 2, h // 2], fill=(90, 60, 30))
    rec("edited (pasted patch) raises a signal", run(jpg(ed), [], "live") > 0)
    ex = Image.Exif()
    ex[305] = "Adobe Photoshop 25"
    rec("Photoshop-tagged raises a signal", run(jpg(im, exif=ex), [], "live") > 0)
    m = PngImagePlugin.PngInfo()
    m.add_text("Software", "Midjourney")
    b = io.BytesIO()
    im.save(b, "PNG", pnginfo=m)
    rec("AI-tagged PNG raises a signal", run(b.getvalue(), [], "upload") > 0)

print(f"Evaluated on {len(files)} real photos:")
for k, (a, n) in res.items():
    print(f"  {k:45s} {a}/{n}" + (f"  ({100 * a / n:.0f}%)" if n else ""))

out_csv = os.path.join(sys.argv[1], "evaluation_results.csv")
with open(out_csv, "w", newline="", encoding="utf-8") as fh:
    w = csv.writer(fh)
    w.writerow(["Check", "Passed", "Total", "Rate_Pct"])
    for k, (a, n) in res.items():
        w.writerow([k, a, n, round(100 * a / n, 1) if n else 0])
print(f"Saved report table to {out_csv}")

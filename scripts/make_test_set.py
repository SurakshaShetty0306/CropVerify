"""Generate labeled attack variants from your real phone photos for report evaluation.
Usage: python scripts/make_test_set.py my_photos test_set
"""
import glob
import os
import sys
from PIL import Image, ImageDraw, PngImagePlugin

if len(sys.argv) < 3:
    print("Usage: python scripts/make_test_set.py <input_photo_dir> <output_test_set_dir>")
    sys.exit(1)

src_dir, out_dir = sys.argv[1], sys.argv[2]
os.makedirs(out_dir, exist_ok=True)
files = sorted({p for p in glob.glob(os.path.join(src_dir, "*")) if p.lower().endswith((".jpg", ".jpeg"))})
if not files:
    print(f"No JPEG photos found in {src_dir}")
    sys.exit(1)

for idx, path in enumerate(files, 1):
    stem = f"p{idx:02d}"
    im = Image.open(path).convert("RGB")
    exif = Image.open(path).getexif()

    im.save(os.path.join(out_dir, f"{stem}_clean.jpg"), "JPEG", quality=92, exif=exif)
    im.save(os.path.join(out_dir, f"{stem}_duplicate.jpg"), "JPEG", quality=92, exif=exif)
    im.resize((max(64, im.width * 2 // 3), max(64, im.height * 2 // 3))).save(
        os.path.join(out_dir, f"{stem}_resized.jpg"), "JPEG", quality=88
    )

    ed = im.copy()
    w, h = ed.size
    ed.paste(im.crop((0, 0, w // 4, h // 4)).rotate(180), (w // 2, h // 2))
    ImageDraw.Draw(ed).ellipse([w // 3, h // 3, w // 2, h // 2], fill=(90, 60, 30))
    ed.save(os.path.join(out_dir, f"{stem}_edited.jpg"), "JPEG", quality=92)

    ex_ps = Image.Exif()
    ex_ps[305] = "Adobe Photoshop 25"
    im.save(os.path.join(out_dir, f"{stem}_photoshop.jpg"), "JPEG", quality=92, exif=ex_ps)

    im.save(os.path.join(out_dir, f"{stem}_no_metadata.jpg"), "JPEG", quality=92)

    meta = PngImagePlugin.PngInfo()
    meta.add_text("Software", "Midjourney v6")
    im.resize((1024, 1024)).save(os.path.join(out_dir, f"{stem}_ai_tagged.png"), "PNG", pnginfo=meta)

print(f"Created {len(files) * 7} labeled test images in {out_dir} from {len(files)} source photos.")

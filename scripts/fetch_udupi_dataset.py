"""Fetch and save real Sentinel-2 L2A NDVI datasets for 3 Udupi-region locations.
Usage: python scripts/fetch_udupi_dataset.py
"""
import csv
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.satellite import get_claim_satellite_evidence

LOCATIONS = [
    ("brahmavar_healthy", 13.4135, 74.7285, "2026-10-20"),
    ("kundapura_drop", 13.6180, 74.6980, "2026-10-20"),
    ("barkur_cloudy", 13.4690, 74.7320, "2026-10-20"),
]

out_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "udupi_real_datasets")
os.makedirs(out_dir, exist_ok=True)

for slug, lat, lon, claim_date in LOCATIONS:
    res = get_claim_satellite_evidence(claim_date, lat, lon)
    out_path = os.path.join(out_dir, f"{slug}_ndvi.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "ndvi", "clear_frac", "quality_status", "lat", "lon", "source", "simulated"])
        for s in res["series"]:
            w.writerow([s["date"], s["ndvi"], s["clear_frac"], s["status"], lat, lon, res["source"], res["simulated"]])
    print(f"{slug}: saved {len(res['series'])} rows -> {out_path} | source={res['source']} | simulated={res['simulated']} | trend={res['trend']}")

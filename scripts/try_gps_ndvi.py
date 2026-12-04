"""Test real satellite data FIRST on your laptop:  python scripts/try_gps_ndvi.py 13.3409 74.7421 2026-11-10"""
import sys, os, json
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from core.satellite import get_claim_satellite_evidence
lat, lon, date = float(sys.argv[1]), float(sys.argv[2]), sys.argv[3]
r = get_claim_satellite_evidence(date, lat, lon)
print("SOURCE:", r["source"], "| SIMULATED" if r["simulated"] else "| REAL")
for s in r["series"]: print(s)
print(json.dumps(r["trend"], indent=1)); print("errors:", r["errors"])

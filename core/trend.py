"""Vegetation trend analysis. Thresholds are tunable settings: agree on them with your guide and report them."""
import datetime as dt
import math

DROP_FRACTION = 0.20      # significant drop = NDVI >= 20% below healthy baseline
PERSIST_COUNT = 2         # persistent = this many consecutive low images, still low at the end
MIN_BASELINE = 2          # minimum usable images before the damage date
MIN_CLEAR = 0.70          # VALID if >= 70% clear pixels
MIN_PARTIAL = 0.30        # PARTIAL if >= 30%, else UNRELIABLE
MIN_VEG_BASELINE = 0.05   # minimum positive NDVI baseline for meaningful percentage drop comparisons
MIN_VALID_PIXELS = 9      # minimum clear 10m pixels (~0.09 ha) for an observation to enter trend math

# Broad Indian seasonal crop harvest/senescence month windows (supporting context only, not conclusive)
CROP_HARVEST_MONTHS = {
    "paddy": (10, 11, 12, 3, 4),
    "wheat": (3, 4),
    "maize": (9, 10, 2, 3),
    "groundnut": (10, 11, 3, 4),
    "cotton": (11, 12, 1),
    "sugarcane": (11, 12, 1, 2, 3),
}


def quality(clear_frac):
    return "VALID" if clear_frac >= MIN_CLEAR else "PARTIAL" if clear_frac >= MIN_PARTIAL else "UNRELIABLE"


def _median(v):
    s = sorted(v)
    n = len(s)
    return s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2


def _passes_quality_check(s):
    nd = s.get("ndvi")
    cf = s.get("clear_frac")
    if nd is None or cf is None:
        return False
    try:
        nd_f = float(nd)
        cf_f = float(cf)
    except (TypeError, ValueError):
        return False
    if not (math.isfinite(nd_f) and -1.0 <= nd_f <= 1.0 and math.isfinite(cf_f)):
        return False
    return quality(cf_f) != "UNRELIABLE"


def _has_sufficient_pixels(s, min_valid_pixels=MIN_VALID_PIXELS):
    """Verify sufficient valid 10 m pixel count when pixel telemetry is recorded."""
    vpx = s.get("valid_pixel_count")
    if vpx is None:
        return True
    try:
        v_f = float(vpx)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v_f) and int(v_f) >= int(min_valid_pixels)


def _is_usable_obs(s, min_valid_pixels=MIN_VALID_PIXELS):
    return _passes_quality_check(s) and _has_sufficient_pixels(s, min_valid_pixels=min_valid_pixels)


def _seasonality_note(damage_date, crop_type=None):
    try:
        m = dt.date.fromisoformat(str(damage_date)[:10]).month
    except ValueError:
        m = None
    ckey = (crop_type or "").strip().lower()
    if m and ckey in CROP_HARVEST_MONTHS and m in CROP_HARVEST_MONTHS[ckey]:
        return (
            f"Note: {damage_date} falls within typical {crop_type} senescence/harvest months in India; "
            "natural harvest or crop-calendar transition can also reduce NDVI."
        )
    return (
        "Seasonal phenology, crop harvesting, and local planting dates are not verified automatically; "
        "interpret NDVI decline alongside crop-calendar context."
    )


def analyse_trend(series, damage_date, crop_type=None, min_valid_pixels=MIN_VALID_PIXELS):
    """series: [{'date','ndvi','clear_frac'}]. UNRELIABLE/invalid or low-pixel observations are excluded."""
    qual_ok = [s for s in series if _passes_quality_check(s)]
    use = sorted([s for s in qual_ok if _has_sufficient_pixels(s, min_valid_pixels=min_valid_pixels)], key=lambda s: s["date"])
    excluded_low_px = len(qual_ok) - len(use)
    low_px_note = (
        f" Excluded {excluded_low_px} observation(s) with fewer than {int(min_valid_pixels)} valid 10 m pixels from trend math."
        if excluded_low_px
        else ""
    )
    before = [float(s["ndvi"]) for s in use if s["date"] < damage_date]
    after = [s for s in use if s["date"] >= damage_date]
    if len(before) < MIN_BASELINE or not after:
        parts = []
        if len(before) < MIN_BASELINE:
            parts.append(f"found {len(before)} usable pre-claim observation(s), need at least {MIN_BASELINE}")
        if not after:
            parts.append(f"found 0 usable observation(s) on/after claim date {damage_date} (need at least 1)")
        reason = (
            f"{len(before)} usable observation(s) before {damage_date} and {len(after)} on/after {damage_date}; "
            + "; ".join(parts)
            + "."
            + low_px_note
        )
        return {
            "status": "INSUFFICIENT_DATA",
            "classification": "Insufficient satellite evidence",
            "baseline": None,
            "significant_drop": None,
            "persistent_drop": None,
            "single_spike_only": False,
            "worst_drop_pct": None,
            "n_before": len(before),
            "n_after": len(after),
            "excluded_low_pixel_count": excluded_low_px,
            "min_valid_pixels": int(min_valid_pixels),
            "seasonality_note": _seasonality_note(damage_date, crop_type),
            "reason": reason,
        }

    base = _median(before)
    snote = _seasonality_note(damage_date, crop_type)
    if base <= MIN_VEG_BASELINE:
        return {
            "status": "OK",
            "classification": "No significant vegetation decline detected",
            "baseline": round(base, 3),
            "significant_drop": False,
            "persistent_drop": False,
            "single_spike_only": False,
            "worst_drop_pct": 0.0,
            "n_before": len(before),
            "n_after": len(after),
            "excluded_low_pixel_count": excluded_low_px,
            "min_valid_pixels": int(min_valid_pixels),
            "seasonality_note": snote,
            "reason": (
                f"Pre-claim median NDVI baseline ({round(base, 3)}) is at or below {MIN_VEG_BASELINE} "
                f"(non-vegetated/fallow baseline); relative percentage drop is not reliable.{low_px_note}"
            ),
        }

    low = [float(s["ndvi"]) <= base * (1 - DROP_FRACTION) for s in after]
    run = best = 0
    for x in low:
        run = run + 1 if x else 0
        best = max(best, run)
    worst = max(0.0, max((base - float(s["ndvi"])) / base for s in after))
    sig_drop = any(low)
    pers_drop = best >= PERSIST_COUNT and low[-1]
    single_spike = (sum(1 for x in low if x) == 1) and len(after) >= 2 and not low[-1]

    if pers_drop:
        classification = "Persistent vegetation decline detected"
    elif sig_drop:
        classification = "Vegetation decline detected (non-persistent)"
    else:
        classification = "No significant vegetation decline detected"

    extra = ""
    if single_spike:
        flagged = [s["date"] for s, is_low in zip(after, low) if is_low and s.get("observation_flag")]
        if flagged:
            extra = f" Single low observation ({flagged[0]}) was flagged for SCL=5 bright/haze uncertainty and recovered later."
        else:
            extra = " Only a single unusual post-claim dip occurred and NDVI later recovered."

    return {
        "status": "OK",
        "classification": classification,
        "baseline": round(base, 3),
        "significant_drop": sig_drop,
        "persistent_drop": pers_drop,
        "single_spike_only": single_spike,
        "worst_drop_pct": round(worst * 100, 1),
        "n_before": len(before),
        "n_after": len(after),
        "excluded_low_pixel_count": excluded_low_px,
        "min_valid_pixels": int(min_valid_pixels),
        "seasonality_note": snote,
        "reason": (
            f"Computed from {len(before)} pre-claim observation(s) (median baseline {round(base, 3)}) "
            f"and {len(after)} post-claim observation(s).{extra}{low_px_note}"
        ),
    }

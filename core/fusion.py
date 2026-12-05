"""Evidence fusion. Rule: no single weak signal reaches Medium. Missing/UNAVAILABLE/UNRELIABLE evidence adds 0 points.
Review priority is NOT a fraud probability; human officer review is always required.
"""
MEDIUM, HIGH = 30, 60

SETTINGS = {
    "medium_threshold": MEDIUM,
    "high_threshold": HIGH,
    "exact_duplicate": 50,
    "near_duplicate": 35,
    "ai_tool_name": 40,
    "stock_or_web_name": 40,
    "phone_outside_field": 30,
    "editing_software": 25,
    "exif_outside_field": 20,
    "exif_phone_mismatch": 20,
    "clock_drift": 20,
    "ela_flag": 15,
    "exif_capture_date_mismatch": 15,
    "cnn_flagged": 10,
    "no_satellite_drop": 15,
    "missing_metadata_upload": 10,
    "gallery_upload": 10,
    "non_camera_file_type": 10,
    "ai_typical_size": 10,
}


_AI_SW_HINT_TOKENS = (
    "midjourney", "dall-e", "dall·e", "stable diffusion", "firefly", "openai",
    "dreamstudio", "leonardo", "gemini", "imagen", "comfyui", "automatic1111", "flux", "ideogram",
    "chatgpt", "gpt-4o", "trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia",
    "compositewithalgorithmicmedia",
    "made with google ai", "bing image", "copilot", "craiyon", "nightcafe", "krea", "grok",
)


def _is_low_conf_zero_loc_cnn(cnn: dict) -> bool:
    if not cnn or cnn.get("status") != "OK":
        return False
    return (
        str(cnn.get("prediction", "")).lower() == "manipulated"
        and str(cnn.get("confidence_band", "")).upper() == "LOW"
        and cnn.get("localization_available") is True
        and cnn.get("tampered_area_pct") is not None
        and float(cnn.get("tampered_area_pct")) == 0.0
    )


LOW_CONF_ZERO_LOC_CNN_WARNING = (
    "Low-confidence CNN screening flag: The image-level classifier detected patterns associated with manipulated images, "
    "but the localization model did not identify any region above its detection threshold. No localized edited region was "
    "identified. This result is an experimental supporting signal, not proof of image manipulation or insurance fraud. "
    "Manual officer verification is required."
)


def fuse(photo, gps_res, sat, source="upload", damage_claimed=True, claim_id=None, settings=None):
    cfg = {**SETTINGS, **(settings or {})}
    med_thresh = cfg.get("medium_threshold", MEDIUM)
    high_thresh = cfg.get("high_threshold", HIGH)
    pts, why, notes = 0, [], []

    def add(p, text):
        nonlocal pts
        pts += p
        why.append({"points": p, "text": text})

    if photo.get("exact_duplicate_of"):
        add(cfg["exact_duplicate"], f"Exact same file (SHA-256) as earlier claim {photo['exact_duplicate_of']}.")
        if photo.get("exact_duplicate_same_farmer"):
            prior_st = photo.get("exact_duplicate_prior_status")
            st_lbl = f" (prior status: {prior_st})" if prior_st else ""
            notes.append(
                f"Duplicate context: claim {photo['exact_duplicate_of']}{st_lbl} belongs to the same farmer account; "
                "verify whether this is a resubmission rather than cross-farmer reuse."
            )
    elif photo.get("near_duplicate_of") and photo.get("near_duplicate_match_type") != "WEAK_SINGLE_HASH":
        m = photo.get("near_duplicate_method") or "dHash/pHash"
        conf = photo.get("near_duplicate_confidence")
        conf_lbl = f", {conf} similarity" if conf else ""
        is_mirrored = bool(photo.get("near_duplicate_is_mirrored") or "mirrored" in str(m).lower())
        if is_mirrored:
            add(cfg["near_duplicate"], f"Mirrored / horizontally flipped visually similar copy ({m}{conf_lbl}) of earlier claim {photo['near_duplicate_of']}.")
        else:
            add(cfg["near_duplicate"], f"Visually similar copy ({m}{conf_lbl}) of earlier claim {photo['near_duplicate_of']}.")
        if photo.get("near_duplicate_same_farmer"):
            prior_st = photo.get("near_duplicate_prior_status")
            st_lbl = f" (prior status: {prior_st})" if prior_st else ""
            notes.append(
                f"Similarity context: visually similar claim {photo['near_duplicate_of']}{st_lbl} belongs to the same farmer account."
            )

    mir_id = photo.get("mirrored_duplicate_of")
    if mir_id and mir_id not in (photo.get("exact_duplicate_of"), photo.get("near_duplicate_of")):
        notes.append(
            f"Additional mirrored similarity note (0 additional points): horizontally flipped view resembles earlier claim {mir_id}."
        )

    for wm in (photo.get("weak_duplicate_matches") or [])[:3]:
        wcid = wm.get("claim_id")
        if not wcid or wcid in (photo.get("exact_duplicate_of"), photo.get("near_duplicate_of")):
            continue
        wm_m = wm.get("method") or "single-hash"
        d_txt = f"dHash={wm.get('dhash_distance')}" if wm.get("dhash_distance") is not None else "dHash=n/a"
        p_txt = f"pHash={wm.get('phash_distance')}" if wm.get("phash_distance") is not None else "pHash=n/a"
        notes.append(
            f"Informational single-hash similarity note (0 points added; insufficient alone for duplicate flag): "
            f"claim {wcid} matched on {wm_m} ({d_txt}, {p_txt})."
        )

    fl = photo.get("provenance_flags", [])
    has_ai = "ai_tool_name" in fl
    has_edit = bool(photo.get("editing_software"))
    sw_text = (photo.get("editing_software_name") or (photo.get("exif") or {}).get("software") or "").lower()
    same_sw_overlap = bool(
        has_ai
        and has_edit
        and (
            photo.get("ai_tool_in_software") is True
            or (photo.get("ai_tool_in_software") is None and any(tok in sw_text for tok in _AI_SW_HINT_TOKENS))
        )
    )
    if same_sw_overlap:
        ai_p, ed_p = cfg["ai_tool_name"], cfg["editing_software"]
        if ai_p >= ed_p:
            add(ai_p, "File contains the name of an AI image tool.")
            notes.append(
                "Editing software tag also matched an AI-tool indicator in the same Software string "
                "(0 additional editing points added to avoid double counting)."
            )
        else:
            add(ed_p, "Editing software is recorded in the photo.")
            notes.append(
                "AI-tool tag also matched an editing-software indicator in the same Software string "
                "(0 additional AI-tool points added to avoid double counting)."
            )
    else:
        if has_ai:
            add(cfg["ai_tool_name"], "File contains the name of an AI image tool.")
        if has_edit:
            add(cfg["editing_software"], "Editing software is recorded in the photo.")

    if "stock_or_web_name" in fl:
        add(cfg["stock_or_web_name"], "File contains a stock-photo or website name.")

    # Correlated absent-camera-metadata / export hints count once instead of stacking multiple +10 penalties
    meta_hints = []
    if "non_camera_file_type" in fl:
        meta_hints.append((cfg["non_camera_file_type"], "File type is not what a phone camera produces and it has no camera details."))
    if "ai_typical_size" in fl:
        meta_hints.append((cfg["ai_typical_size"], "Image size is typical of AI generators and it has no camera details."))
    if photo.get("missing_metadata") and source != "live":
        meta_hints.append((cfg["missing_metadata_upload"], "Photo has no camera metadata (flagged for manual review, not proof of manipulation)."))
    elif photo.get("missing_metadata"):
        notes.append("Live browser camera capture strips EXIF headers by default (0 points added; not treated as fraud).")

    if meta_hints:
        best_idx = max(range(len(meta_hints)), key=lambda i: meta_hints[i][0])
        top_p, top_txt = meta_hints[best_idx]
        add(top_p, top_txt)
        for i, (_, extra_txt) in enumerate(meta_hints):
            if i != best_idx:
                notes.append(f"Correlated metadata indicator (0 additional points; combined with missing camera metadata): {extra_txt}")

    if photo.get("ela_flag"):
        add(cfg["ela_flag"], "Error Level Analysis shows elevated compression residuals (supporting indicator only).")
    if photo.get("regional_ela", {}).get("flagged_regions") and not photo.get("ela_flag"):
        notes.append(
            "Regional ELA highlighted localized zones ("
            + ", ".join(photo["regional_ela"]["flagged_regions"][:6])
            + ") for manual inspection."
        )
    date_chk = photo.get("capture_date_check") or {}
    if date_chk.get("flag"):
        add(cfg["exif_capture_date_mismatch"], date_chk.get("note") or "EXIF capture timestamp is inconsistent with the claimed damage window.")
    elif date_chk.get("status") == "MALFORMED_TIMESTAMP":
        notes.append(date_chk.get("note") or "EXIF capture timestamp is malformed (0 points added; inspect manually).")
    if (photo.get("exif") or {}).get("gps_status") in ("MALFORMED_GPS", "NULL_ISLAND_GPS"):
        notes.append(f"Photo EXIF GPS tag status is {photo['exif']['gps_status']} (ignored safely; 0 points added).")
    if source == "upload":
        add(cfg["gallery_upload"], "Photo was uploaded from device storage rather than captured live in-app.")

    cnn = photo.get("cnn") or {}
    if cnn.get("status") == "OK":
        eff_score = (
            cnn.get("calibrated_score")
            if cnn.get("is_calibrated") and cnn.get("calibrated_score") is not None
            else cnn.get("raw_score")
        )
        score_lbl = "benchmark-calibrated probability" if cnn.get("is_calibrated") else "uncalibrated score"
        loc_str = (
            f", localized ~{cnn.get('tampered_area_pct')}%"
            if cnn.get("localization_available") and cnn.get("tampered_area_pct") is not None
            else ""
        )
        if cnn.get("flagged"):
            add(
                cfg["cnn_flagged"],
                f"Supporting CNN manipulation screen predicted '{cnn.get('prediction')}' "
                f"({score_lbl} {eff_score} vs {cnn.get('decision_threshold')}{loc_str}; "
                "calibrated on public benchmarks only, not crop photos — requires manual verification).",
            )
            if _is_low_conf_zero_loc_cnn(cnn):
                notes.append(LOW_CONF_ZERO_LOC_CNN_WARNING)
        else:
            notes.append(
                f"Supporting CNN screen predicted 'authentic' ({score_lbl} {eff_score}{loc_str}; "
                "trained on public digital forgery benchmarks, not agricultural crop imagery)."
            )
    elif cnn.get("status") in ("UNAVAILABLE", "ERROR"):
        notes.append(f"CNN manipulation screen unavailable ({cnn.get('status')}): 0 points added; manual review relies on EXIF/ELA/hash checks.")

    if gps_res.get("phone_inside") is False:
        if source == "live":
            add(cfg["phone_outside_field"], f"Phone was {gps_res['phone_distance_m']} m from the registered field.")
        else:
            notes.append(
                f"Gallery upload GPS context: browser phone location at upload time was {gps_res['phone_distance_m']} m "
                "from the registered field (0 distance-penalty points added because existing gallery photos may be uploaded remotely)."
            )
    ep_dist = gps_res.get("exif_phone_distance_m")
    ep_dist_lbl = f" ({ep_dist} m apart)" if ep_dist is not None else ""
    if gps_res.get("exif_inside") is False:
        add(cfg["exif_outside_field"], f"Location mismatch warning: location saved in the photo EXIF is {gps_res['exif_distance_m']} m from the registered field.")
    elif gps_res.get("exif_inside") is True:
        notes.append(
            "Photo EXIF GPS location match (supporting evidence): photo EXIF coordinates fall within the registered field boundary/tolerance; "
            "GPS agreement alone does not prove photo authenticity."
        )
    elif gps_res.get("exif_status") == "NO_EXIF_GPS" and source != "live":
        notes.append(
            "Photo EXIF GPS unavailable: photo location cannot be verified from EXIF GPS tags (0 location points added; not automatically treated as fraud)."
        )
    if gps_res.get("exif_matches_phone") is False:
        if source == "live":
            add(cfg["exif_phone_mismatch"], f"Coordinate mismatch warning: location saved in the photo EXIF does not match the phone's location{ep_dist_lbl}.")
        else:
            notes.append(
                f"Gallery upload GPS context (coordinate mismatch warning): location saved in photo EXIF differs from browser upload location{ep_dist_lbl} "
                "(0 points added; EXIF GPS is evaluated independently against the registered field)."
            )
    if gps_res.get("time_ok") is False:
        add(cfg["clock_drift"], "Phone clock differs from the server by more than 10 minutes, so the capture time is doubtful.")

    t = sat.get("trend", {})
    data_mode = sat.get("data_mode") or ("UNAVAILABLE DATA" if sat.get("unavailable") else "LIVE SATELLITE DATA")
    is_offline_test = (
        data_mode == "OFFLINE TEST DATA"
        or sat.get("processing_status") == "OFFLINE_TEST_CSV"
        or sat.get("collection") == "offline-csv"
        or sat.get("reflectance_pipeline") == "offline_csv"
    )
    low_spatial = sat.get("low_spatial_coverage") or (
        sat.get("selected_valid_pixel_count") is not None and sat.get("selected_valid_pixel_count") < 9
    )
    if (
        sat.get("unavailable")
        or sat.get("simulated")
        or sat.get("processing_status") == "UNAVAILABLE"
        or t.get("status") in ("UNAVAILABLE", "SIMULATED")
    ):
        notes.append("SATELLITE DATA UNAVAILABLE or unverified: treated as missing evidence (0 points added; not evidence of fraud); manual verification recommended.")
    elif is_offline_test:
        notes.append("OFFLINE TEST DATA (uploaded sample CSV): treated as non-live test evidence (0 points added; not scored as live satellite verification).")
    elif low_spatial:
        notes.append(
            f"Satellite spatial sample is too small ({sat.get('selected_valid_pixel_count')} valid 10 m pixel(s); minimum 9 recommended): "
            "treated as low-coverage evidence (0 points added; insufficient coverage is not evidence of fraud); manual verification recommended."
        )
    elif t.get("status") != "OK":
        notes.append("Satellite observations are insufficient for multi-date trend: treated as missing evidence (0 points added; manual verification recommended).")
    elif t.get("baseline") is not None and t["baseline"] <= 0.05:
        notes.append("Pre-claim NDVI baseline (<= 0.05) is non-vegetated/inconclusive: treated as neutral evidence (0 points added).")
    elif damage_claimed and not t.get("significant_drop"):
        add(cfg["no_satellite_drop"], "Satellite NDVI shows no significant drop after the claimed damage date.")
    elif t.get("significant_drop") and not t.get("persistent_drop"):
        if t.get("single_spike_only"):
            notes.append("NDVI dropped on a single unusual observation and recovered later (not persistent decline): inconclusive without manual inspection (0 points added).")
        else:
            notes.append("NDVI dropped temporarily and recovered: possible temporary stress rather than persistent damage (0 points added).")
    else:
        notes.append(f"Satellite supports persistent vegetation decline: NDVI stayed up to {t.get('worst_drop_pct')}% below baseline (does not prove cause or exclude harvesting/phenology).")

    if t.get("seasonality_note") and t["seasonality_note"] not in notes:
        notes.append(t["seasonality_note"])

    for w in sat.get("warnings", []):
        if w not in notes:
            notes.append(w)

    level = "High" if pts >= high_thresh else "Medium" if pts >= med_thresh else "Low"
    priority = level.upper()
    cid_lbl = f"Claim {claim_id}: " if claim_id else ""
    summary = (
        f"{cid_lbl}Review priority {priority} ({pts} pts) combining photo forensics "
        f"({len(why)} flagged signal(s)) and satellite status ({t.get('status', 'UNAVAILABLE')} / {data_mode}). "
        "Manual officer verification is required before any claim decision."
    )
    return {
        "claim_id": claim_id,
        "level": level,
        "review_priority": priority,
        "score": pts,
        "reasons": why,
        "notes": notes,
        "satellite_data_mode": data_mode,
        "combined_summary": summary,
        "manual_review_required": True,
        "fraud_assessment": "NOT_ASSESSED",
        "disclaimer": "Decision support only. Review priority is not a fraud probability; the claim officer decides.",
    }

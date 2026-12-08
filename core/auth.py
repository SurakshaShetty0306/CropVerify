"""Authentication, farmer profile management, officer authorization, and SMS OTP provider adapter."""
import base64
import datetime as dt
import hashlib
import hmac
import json
import logging
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from werkzeug.security import check_password_hash, generate_password_hash
from . import security

LOGGER = logging.getLogger("cropverify.auth")

OTP_RESEND_COOLDOWN_SEC = 60
OTP_WINDOW_SEC = 900
OTP_MAX_REQUESTS_PER_WINDOW = 5
OTP_TTL_SEC = 600
OTP_MAX_VERIFY_ATTEMPTS = 5

_OTP_LOCK = threading.Lock()
_OTP_STATE = {}


def clear_otp_rate_limits():
    """Clear in-memory OTP rate-limit and attempt counters (for tests)."""
    with _OTP_LOCK:
        _OTP_STATE.clear()


def _phone_key(norm_phone: str) -> str:
    return hashlib.sha256(norm_phone.encode("utf-8")).hexdigest()


def normalize_phone(raw: str) -> str:
    """Normalize mobile number digits (keeps last 10 digits for local numbers or +E.164)."""
    s = (raw or "").strip()
    digits = re.sub(r"\D", "", s)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    return digits


def is_valid_phone(digits: str) -> bool:
    return bool(re.fullmatch(r"\d{10,15}", digits or ""))


def to_e164(digits: str) -> str:
    if len(digits) == 10:
        return f"+91{digits}"
    return f"+{digits}"


def load_farmers(path: str) -> list:
    return security.load_json_list(path)


def save_farmers(path: str, rows: list):
    security.save_json_atomic(path, rows)


def find_farmer_by_phone(path: str, phone: str):
    norm = normalize_phone(phone)
    return next((f for f in load_farmers(path) if f.get("phone") == norm), None)


def get_farmer(path: str, farmer_id: str):
    if not farmer_id:
        return None
    return next((f for f in load_farmers(path) if f.get("id") == farmer_id), None)


def create_farmer(path: str, phone: str, name: str, password: str, district: str = "", village: str = "", preferred_crop: str = "Paddy"):
    norm = normalize_phone(phone)
    if not is_valid_phone(norm):
        return None, "Enter a valid 10-digit mobile number."
    if not (name or "").strip():
        return None, "Farmer name is required."
    if len(password or "") < 6:
        return None, "Password must be at least 6 characters."
    with security.locked_json_file(path):
        rows = load_farmers(path)
        if any(r.get("phone") == norm for r in rows):
            return None, "This mobile number is already registered. Please log in."
        now = dt.datetime.now().isoformat(timespec="seconds")
        farmer = {
            "id": uuid.uuid4().hex[:8],
            "phone": norm,
            "name": name.strip(),
            "district": (district or "").strip(),
            "village": (village or "").strip(),
            "preferred_crop": (preferred_crop or "Paddy").strip(),
            "password_hash": generate_password_hash(password),
            "created": now,
            "updated": now,
        }
        rows.append(farmer)
        save_farmers(path, rows)
    LOGGER.info("Farmer registered id=%s phone=%s", farmer["id"], security.mask_phone_for_log(norm))
    return farmer, None


def authenticate_farmer(path: str, phone: str, password: str):
    farmer = find_farmer_by_phone(path, phone)
    if not farmer or not check_password_hash(farmer.get("password_hash", ""), password or ""):
        LOGGER.warning("Farmer login failed phone=%s", security.mask_phone_for_log(normalize_phone(phone)))
        return None
    LOGGER.info("Farmer login succeeded id=%s", farmer.get("id"))
    return farmer


def update_farmer_profile(path: str, farmer_id: str, name: str, district: str = "", village: str = "", preferred_crop: str = "Paddy"):
    if not (name or "").strip():
        return None, "Farmer name cannot be empty."
    with security.locked_json_file(path):
        rows = load_farmers(path)
        target = next((f for f in rows if f.get("id") == farmer_id), None)
        if not target:
            return None, "Farmer profile not found."
        target["name"] = name.strip()
        target["district"] = (district or "").strip()
        target["village"] = (village or "").strip()
        target["preferred_crop"] = (preferred_crop or "Paddy").strip()
        target["updated"] = dt.datetime.now().isoformat(timespec="seconds")
        save_farmers(path, rows)
    return target, None


# --- Officer Authorization ---
_PLACEHOLDER_OFFICER_PASSWORDS = {"", "replace-with-strong-officer-password", "cropverify-officer"}


def officer_env_configured() -> bool:
    u = (os.environ.get("CROPVERIFY_OFFICER_USER") or "").strip()
    p = os.environ.get("CROPVERIFY_OFFICER_PASS") or ""
    if not u or not p:
        return False
    if security.is_strict_prod_mode() and p in _PLACEHOLDER_OFFICER_PASSWORDS:
        return False
    return True


def officer_auth_blocked() -> bool:
    return security.is_strict_prod_mode() and not officer_env_configured()


def verify_officer(username: str, password: str) -> bool:
    if officer_auth_blocked():
        LOGGER.warning("Officer login blocked: strict prod auth enabled without valid env credentials.")
        return False
    expected_user = (os.environ.get("CROPVERIFY_OFFICER_USER") or "officer").strip()
    expected_pass = os.environ.get("CROPVERIFY_OFFICER_PASS") or "cropverify-officer"
    u_ok = hmac.compare_digest((username or "").strip(), expected_user)
    p_ok = hmac.compare_digest(password or "", expected_pass)
    ok = u_ok and p_ok
    if ok:
        LOGGER.info("Officer login succeeded user=%s", expected_user)
    else:
        LOGGER.warning("Officer login failed user=%s", (username or "").strip()[:32] or "<empty>")
    return ok


# --- Real SMS OTP Provider Integration (Twilio Verify v2) ---
def otp_provider_status() -> dict:
    sid = os.environ.get("TWILIO_ACCOUNT_SID", "").strip()
    tok = os.environ.get("TWILIO_AUTH_TOKEN", "").strip()
    vsid = os.environ.get("TWILIO_VERIFY_SERVICE_SID", "").strip()
    configured = bool(sid and tok and vsid)
    missing = [
        name for name, val in (
            ("TWILIO_ACCOUNT_SID", sid),
            ("TWILIO_AUTH_TOKEN", tok),
            ("TWILIO_VERIFY_SERVICE_SID", vsid),
        ) if not val
    ]
    return {
        "configured": configured,
        "provider": "Twilio Verify v2",
        "missing_env": missing,
        "resend_cooldown_sec": OTP_RESEND_COOLDOWN_SEC,
        "max_verify_attempts": OTP_MAX_VERIFY_ATTEMPTS,
        "code_ttl_sec": OTP_TTL_SEC,
    }


def _twilio_verify_request(endpoint: str, form_data: dict):
    status = otp_provider_status()
    if not status["configured"]:
        return False, (
            "SMS OTP provider is not configured. Missing environment variables: "
            + ", ".join(status["missing_env"])
            + ". Use mobile number + password login until Twilio Verify credentials are configured."
        )
    sid = os.environ["TWILIO_ACCOUNT_SID"].strip()
    tok = os.environ["TWILIO_AUTH_TOKEN"].strip()
    vsid = os.environ["TWILIO_VERIFY_SERVICE_SID"].strip()
    url = f"https://verify.twilio.com/v2/Services/{vsid}/{endpoint}"
    body = urllib.parse.urlencode(form_data).encode("utf-8")
    creds = base64.b64encode(f"{sid}:{tok}".encode("utf-8")).decode("ascii")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Basic {creds}",
            "Content-Type": "application/x-www-form-urlencoded",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
            return True, payload
    except urllib.error.HTTPError as e:
        return False, f"Twilio Verify HTTP {e.code}: {e.reason}"
    except Exception as e:
        return False, f"SMS provider error: {type(e).__name__}: {str(e)[:120]}"


def request_otp(phone: str):
    norm = normalize_phone(phone)
    if not is_valid_phone(norm):
        return False, "Enter a valid 10-digit mobile number."
    if not otp_provider_status()["configured"]:
        return _twilio_verify_request("Verifications", {})

    key = _phone_key(norm)
    now = time.monotonic()
    with _OTP_LOCK:
        st = _OTP_STATE.get(key, {"reqs": [], "sent_at": None, "attempts": 0})
        recent = [t for t in st.get("reqs", []) if (now - t) <= OTP_WINDOW_SEC]
        sent_at = st.get("sent_at")
        if sent_at is not None and (now - sent_at) < OTP_RESEND_COOLDOWN_SEC:
            wait_s = max(1, int(OTP_RESEND_COOLDOWN_SEC - (now - sent_at)))
            return False, f"Please wait {wait_s}s before requesting another OTP."
        if len(recent) >= OTP_MAX_REQUESTS_PER_WINDOW:
            return False, "Too many OTP requests for this number. Please try again later."

    ok, res = _twilio_verify_request("Verifications", {"To": to_e164(norm), "Channel": "sms"})
    if not ok:
        return False, res

    now_done = time.monotonic()
    with _OTP_LOCK:
        st = _OTP_STATE.get(key, {"reqs": [], "sent_at": None, "attempts": 0})
        recent = [t for t in st.get("reqs", []) if (now_done - t) <= OTP_WINDOW_SEC]
        recent.append(now_done)
        _OTP_STATE[key] = {"reqs": recent, "sent_at": now_done, "attempts": 0}
    return True, {"status": res.get("status"), "to": to_e164(norm), "cooldown_sec": OTP_RESEND_COOLDOWN_SEC}


def verify_otp(phone: str, code: str):
    norm = normalize_phone(phone)
    if not is_valid_phone(norm) or not (code or "").strip():
        return False, "Mobile number and verification code are required."
    if not otp_provider_status()["configured"]:
        return _twilio_verify_request("VerificationCheck", {})

    key = _phone_key(norm)
    now = time.monotonic()
    with _OTP_LOCK:
        st = _OTP_STATE.get(key)
        if st:
            if st.get("sent_at") is not None and (now - st["sent_at"]) > OTP_TTL_SEC:
                return False, "OTP has expired. Please request a new verification code."
            if int(st.get("attempts", 0)) >= OTP_MAX_VERIFY_ATTEMPTS:
                return False, "Too many invalid OTP verification attempts. Please request a new OTP."

    ok, res = _twilio_verify_request("VerificationCheck", {"To": to_e164(norm), "Code": code.strip()})
    if not ok:
        return False, res
    if res.get("status") == "approved":
        with _OTP_LOCK:
            if key in _OTP_STATE:
                _OTP_STATE[key]["sent_at"] = None
                _OTP_STATE[key]["attempts"] = 0
        return True, {"status": "approved", "phone": norm}

    with _OTP_LOCK:
        st = _OTP_STATE.setdefault(key, {"reqs": [], "sent_at": now, "attempts": 0})
        st["attempts"] = int(st.get("attempts", 0)) + 1
        rem = max(0, OTP_MAX_VERIFY_ATTEMPTS - st["attempts"])
    return False, f"OTP verification failed ({res.get('status', 'invalid')}). {rem} attempt(s) remaining."

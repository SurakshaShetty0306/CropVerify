"""Targeted Phase 4B (Security Hardening) and Phase 4C (Reliability, Auditability, Reporting) tests."""
import csv as pycsv
import datetime as dt
import io
import json
import logging
import os
import re
import sys
import threading

import pymupdf
import pytest
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import app as A
from core import auth, pdf_report, satellite, security


def _sample_jpeg_bytes(seed=0):
    im = Image.new("RGB", (320, 240), (70 + seed * 10, 140, 60))
    d = ImageDraw.Draw(im)
    d.rectangle([20, 20, 200, 180], fill=(120, 175, 80))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def _extract_input_csrf(html: str) -> str:
    m = re.search(r'name="csrf_token"\s+value="([^"]+)"', html)
    assert m, "Hidden csrf_token input missing from HTML form"
    return m.group(1)


def _extract_meta_csrf(html: str) -> str:
    m = re.search(r'<meta\s+name="csrf-token"\s+content="([^"]+)"', html)
    assert m, "Meta csrf-token tag missing from HTML head"
    return m.group(1)


@pytest.fixture
def isolated_env(tmp_path):
    old_db, old_up, old_allow, old_stac = A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac
    old_geots = A._LAST_GEOCODE_TS
    A.DB = str(tmp_path / "claims.json")
    A.UP = str(tmp_path / "uploads")
    os.makedirs(A.UP, exist_ok=True)
    A.ALLOW_UPLOAD = True
    A.clear_rate_limits()
    satellite._stac = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("offline unit test"))
    try:
        yield tmp_path
    finally:
        A.clear_rate_limits()
        A.DB, A.UP, A.ALLOW_UPLOAD, satellite._stac = old_db, old_up, old_allow, old_stac
        A._LAST_GEOCODE_TS = old_geots


def test_phase4b_secret_key_and_prod_auth_guards(isolated_env, monkeypatch):
    # Ephemeral local dev key must never match legacy hardcoded literal
    assert A.app.secret_key
    assert A.app.secret_key != "cropverify-local-dev-session-key"

    # Officer login HTML must not leak default dev password literal
    cl = A.app.test_client()
    r_off_page = cl.get("/officer/login")
    assert r_off_page.status_code == 200
    assert "cropverify-officer" not in r_off_page.data.decode("utf-8")

    # Explicitly configured short or placeholder secret keys are rejected even in dev mode without leaking the secret
    monkeypatch.setenv("CROPVERIFY_REQUIRE_PROD_AUTH", "0")
    monkeypatch.setenv("CROPVERIFY_SECRET_KEY", "short-dev-key")
    with pytest.raises(RuntimeError) as exc_short:
        security.resolve_secret_key()
    assert "short-dev-key" not in str(exc_short.value)

    monkeypatch.setenv("CROPVERIFY_SECRET_KEY", "dev")
    with pytest.raises(RuntimeError):
        security.resolve_secret_key()

    # Dev mode without CROPVERIFY_SECRET_KEY works via generated ephemeral secret
    monkeypatch.delenv("CROPVERIFY_SECRET_KEY", raising=False)
    dev_key, is_dev_ephem = security.resolve_secret_key()
    assert is_dev_ephem is True and len(dev_key) >= 32

    # Strict prod mode rejects missing or weak placeholder secret keys
    monkeypatch.setenv("CROPVERIFY_REQUIRE_PROD_AUTH", "1")
    monkeypatch.delenv("CROPVERIFY_SECRET_KEY", raising=False)
    with pytest.raises(RuntimeError):
        security.resolve_secret_key()

    monkeypatch.setenv("CROPVERIFY_SECRET_KEY", "replace-with-strong-random-secret")
    with pytest.raises(RuntimeError):
        security.resolve_secret_key()

    # Strict prod mode rejects placeholder officer credentials
    monkeypatch.setenv("CROPVERIFY_OFFICER_USER", "officer")
    monkeypatch.setenv("CROPVERIFY_OFFICER_PASS", "cropverify-officer")
    assert auth.officer_auth_blocked() is True
    assert auth.verify_officer("officer", "cropverify-officer") is False

    # Valid random prod secret and custom officer credentials succeed
    monkeypatch.setenv("CROPVERIFY_SECRET_KEY", "9f4b2a8d1e7c6304b9a812c4e5f6a7b8c9d0e1f2")
    monkeypatch.setenv("CROPVERIFY_OFFICER_USER", "prod_officer")
    monkeypatch.setenv("CROPVERIFY_OFFICER_PASS", "StrongOfficer!998")
    key, is_ephem = security.resolve_secret_key()
    assert is_ephem is False and key.startswith("9f4b2a")
    assert auth.officer_auth_blocked() is False
    assert auth.verify_officer("prod_officer", "StrongOfficer!998") is True


def test_phase4b_csrf_enforcement_rotation_and_post_logout(isolated_env):
    cl = A.app.test_client()

    # GET /logout is rejected (405 Method Not Allowed) to prevent GET logout CSRF
    assert cl.get("/logout").status_code == 405

    # Missing CSRF token is blocked across state-changing POST routes
    assert cl.post("/register", data={"name": "X", "phone": "9845001122", "password": "pass123"}).status_code == 403
    assert cl.post("/login", data={"phone": "9845001122", "password": "pass123"}).status_code == 403
    assert cl.post("/officer/login", data={"username": "officer", "password": "bad"}).status_code == 403
    assert cl.post("/logout").status_code == 403
    assert cl.post("/auth/otp/request", json={"phone": "9845001122"}).status_code == 403
    assert cl.post("/auth/otp/verify", json={"phone": "9845001122", "code": "000000"}).status_code == 403
    assert cl.post("/submit", data={}).status_code == 403
    assert cl.post("/fields", json={"name": "Plot"}).status_code == 403

    # Real browser flow: extract hidden form token on GET /login and register
    login_html = cl.get("/login").data.decode("utf-8")
    pre_tok = _extract_input_csrf(login_html)

    # Forged token rejected even with valid session cookie
    assert cl.post("/register", data={
        "csrf_token": "forged-bad-token",
        "name": "Ravi",
        "phone": "9845001122",
        "password": "pass1234",
    }).status_code == 403

    # Valid CSRF succeeds and rotates session CSRF token post-authentication
    r_reg = cl.post("/register", data={
        "csrf_token": pre_tok,
        "name": "Ravi",
        "phone": "9845001122",
        "password": "pass1234",
    })
    assert r_reg.status_code == 302
    dash_html = cl.get("/farmer/dashboard").data.decode("utf-8")
    post_tok = _extract_meta_csrf(dash_html)
    assert post_tok != pre_tok

    # Reusing stale pre-login CSRF token must fail (token rotation check)
    assert cl.post("/farmer/profile", data={
        "csrf_token": pre_tok,
        "name": "Ravi Updated",
    }).status_code == 403

    # Valid AJAX X-CSRF-Token header works on JSON field validation & creation
    poly = [[13.4130, 74.7280], [13.4130, 74.7292], [13.4142, 74.7292], [13.4142, 74.7280]]
    r_val = cl.post("/api/fields/validate", headers={"X-CSRF-Token": post_tok}, json={"polygon": poly})
    assert r_val.status_code == 200 and r_val.get_json()["ok"] is True

    r_fld = cl.post("/fields", headers={"X-CSRF-Token": post_tok}, json={"name": "Field One", "polygon": poly})
    assert r_fld.status_code == 200 and r_fld.get_json()["ok"] is True
    fid = r_fld.get_json()["id"]

    # Unauthorized profile / field mutations without CSRF fail 403 even when logged in
    assert cl.post(f"/fields/{fid}/delete").status_code == 403
    assert cl.post("/logout").status_code == 403

    # POST /logout with valid CSRF clears session cleanly
    r_out = cl.post("/logout", data={"csrf_token": post_tok})
    assert r_out.status_code == 302
    assert cl.get("/farmer/dashboard").status_code == 302


def test_phase4b_session_cookies_and_security_headers(isolated_env):
    assert A.app.config["SESSION_COOKIE_HTTPONLY"] is True
    assert A.app.config["SESSION_COOKIE_SAMESITE"] == "Lax"
    assert A.app.config["SESSION_COOKIE_NAME"] == "cropverify_session"
    assert A.app.config["PERMANENT_SESSION_LIFETIME"] == dt.timedelta(hours=8)

    cl = A.app.test_client()
    r_home = cl.get("/")
    assert r_home.status_code == 200
    assert r_home.headers.get("X-Content-Type-Options") == "nosniff"
    assert r_home.headers.get("X-Frame-Options") == "SAMEORIGIN"
    assert r_home.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    perm = r_home.headers.get("Permissions-Policy") or ""
    assert "camera=(self)" in perm and "geolocation=(self)" in perm
    csp = r_home.headers.get("Content-Security-Policy") or ""
    assert "frame-ancestors 'self'" in csp
    assert "https://unpkg.com" in csp
    assert "https://cdn.jsdelivr.net" in csp
    assert "https://tile.openstreetmap.org" in csp
    assert "https://server.arcgisonline.com" in csp

    set_cookie = "\n".join(r_home.headers.getlist("Set-Cookie"))
    assert "HttpOnly" in set_cookie
    assert "SameSite=Lax" in set_cookie


def test_phase4b_rate_limiting_login_endpoints(isolated_env):
    import time
    from core import auth as auth_mod

    auth_mod.create_farmer(A._farmers_path(), "9845998800", "Valid Farmer", "validpass1")
    cl = A.app.test_client()
    tok = _extract_input_csrf(cl.get("/login").data.decode("utf-8"))

    # 10 failed farmer logins for phone A triggers 429 on phone A
    for _ in range(10):
        r = cl.post("/login", data={"csrf_token": tok, "phone": "9845998877", "password": "wrong"})
        assert r.status_code == 200
    r_blocked = cl.post("/login", data={"csrf_token": tok, "phone": "9845998877", "password": "wrong"})
    assert r_blocked.status_code == 429

    # Another farmer behind the same NAT IP is NOT blocked by phone A's failures
    # And successful login clears phone B's prior failure count
    assert cl.post("/login", data={"csrf_token": tok, "phone": "9845998800", "password": "wrong"}).status_code == 200
    r_b_ok = cl.post("/login", data={"csrf_token": tok, "phone": "9845998800", "password": "validpass1"})
    assert r_b_ok.status_code == 302
    assert A._RATE_LIMITER.is_limited("farmer_login_fail", security.login_rate_key("127.0.0.1", "9845998800"), 10, 300)[0] is False
    tok = _extract_meta_csrf(cl.get("/farmer/dashboard").data.decode("utf-8"))
    cl.post("/logout", data={"csrf_token": tok})

    # Officer login uses account+IP scoping and clears on success
    off_tok = _extract_input_csrf(cl.get("/officer/login").data.decode("utf-8"))
    for _ in range(10):
        r = cl.post("/officer/login", data={"csrf_token": off_tok, "username": "bad_officer", "password": "wrong"})
        assert r.status_code == 200
    assert cl.post("/officer/login", data={"csrf_token": off_tok, "username": "bad_officer", "password": "wrong"}).status_code == 429

    off_user = os.environ.get("CROPVERIFY_OFFICER_USER") or "officer"
    off_pass = os.environ.get("CROPVERIFY_OFFICER_PASS") or "cropverify-officer"
    assert cl.post("/officer/login", data={"csrf_token": off_tok, "username": off_user, "password": "wrong"}).status_code == 200
    assert cl.post("/officer/login", data={"csrf_token": off_tok, "username": off_user, "password": off_pass}).status_code == 302

    # Limiter prunes expired buckets automatically to bound memory growth
    lim = security.SlidingWindowLimiter()
    for i in range(70):
        lim.record("prune_test", f"k{i}", 5, 0.01)
    time.sleep(0.025)
    lim.record("prune_test", "fresh", 5, 60.0)
    assert lim.bucket_count() == 1


def test_phase4b_concurrent_farmer_and_officer_login_rate_limits(isolated_env, monkeypatch):
    auth.create_farmer(A._farmers_path(), "9845998811", "Concurrent Farmer", "validpass1")

    # Instrument authenticate_farmer & verify_officer to count actual password checks executed
    eval_lock = threading.Lock()
    farmer_evals = 0
    officer_evals = 0
    orig_auth_farmer = auth.authenticate_farmer
    orig_verify_officer = auth.verify_officer

    def _counted_farmer(*args, **kwargs):
        nonlocal farmer_evals
        with eval_lock:
            farmer_evals += 1
        return orig_auth_farmer(*args, **kwargs)

    def _counted_officer(*args, **kwargs):
        nonlocal officer_evals
        with eval_lock:
            officer_evals += 1
        return orig_verify_officer(*args, **kwargs)

    monkeypatch.setattr(auth, "authenticate_farmer", _counted_farmer)
    monkeypatch.setattr(auth, "verify_officer", _counted_officer)

    # 1. 25 simultaneous wrong-password farmer logins must only permit 10 evaluations & return 15 HTTP 429s
    N = 25
    barrier_f = threading.Barrier(N)
    f_clients = []
    for _ in range(N):
        c = A.app.test_client()
        t = _extract_input_csrf(c.get("/login").data.decode("utf-8"))
        f_clients.append((c, t))
    f_statuses = []
    slock = threading.Lock()

    def _f_worker(c, t):
        barrier_f.wait()
        r = c.post("/login", data={"csrf_token": t, "phone": "9845998811", "password": "wrong"})
        with slock:
            f_statuses.append(r.status_code)

    f_threads = [threading.Thread(target=_f_worker, args=pair) for pair in f_clients]
    for th in f_threads:
        th.start()
    for th in f_threads:
        th.join()

    assert farmer_evals == 10
    assert f_statuses.count(200) == 10
    assert f_statuses.count(429) == 15
    f_acct_key = security.login_rate_key("127.0.0.1", "9845998811")
    assert A._RATE_LIMITER.inflight_count("farmer_login_fail", f_acct_key) == 0
    assert A._RATE_LIMITER.inflight_count("farmer_login_ip_fail", "127.0.0.1") == 0

    # 2. 25 simultaneous wrong-password officer logins must only permit 10 evaluations & return 15 HTTP 429s
    A.clear_rate_limits()
    barrier_o = threading.Barrier(N)
    o_clients = []
    for _ in range(N):
        c = A.app.test_client()
        t = _extract_input_csrf(c.get("/officer/login").data.decode("utf-8"))
        o_clients.append((c, t))
    o_statuses = []

    def _o_worker(c, t):
        barrier_o.wait()
        r = c.post("/officer/login", data={"csrf_token": t, "username": "officer", "password": "wrong"})
        with slock:
            o_statuses.append(r.status_code)

    o_threads = [threading.Thread(target=_o_worker, args=pair) for pair in o_clients]
    for th in o_threads:
        th.start()
    for th in o_threads:
        th.join()

    assert officer_evals == 10
    assert o_statuses.count(200) == 10
    assert o_statuses.count(429) == 15
    o_acct_key = security.login_rate_key("127.0.0.1", "officer")
    assert A._RATE_LIMITER.inflight_count("officer_login_fail", o_acct_key) == 0
    assert A._RATE_LIMITER.inflight_count("officer_login_ip_fail", "127.0.0.1") == 0


def test_phase4b_login_reservation_exception_cleanup_and_nonblocking(isolated_env, monkeypatch):
    import time

    auth.create_farmer(A._farmers_path(), "9845998822", "Slow Farmer", "validpass1")
    auth.create_farmer(A._farmers_path(), "9845998833", "Fast Farmer", "validpass2")

    # 1. Unexpected exception during password check releases inflight slot without leaking or adding failure
    orig_auth = auth.authenticate_farmer
    monkeypatch.setattr(auth, "authenticate_farmer", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("hash backend error")))

    cl = A.app.test_client()
    tok = _extract_input_csrf(cl.get("/login").data.decode("utf-8"))
    r_err = cl.post("/login", data={"csrf_token": tok, "phone": "9845998822", "password": "validpass1"})
    assert r_err.status_code == 500
    k_slow = security.login_rate_key("127.0.0.1", "9845998822")
    assert A._RATE_LIMITER.inflight_count("farmer_login_fail", k_slow) == 0
    assert A._RATE_LIMITER.inflight_count("farmer_login_ip_fail", "127.0.0.1") == 0
    assert ("farmer_login_fail", k_slow) not in A._RATE_LIMITER._hits

    # 2. Global limiter lock is NOT held during slow password hashing (Account B succeeds while Account A is slow)
    slow_entered = threading.Event()
    release_slow = threading.Event()

    def _delayed_auth(path, phone, password):
        if auth.normalize_phone(phone) == "9845998822":
            slow_entered.set()
            release_slow.wait(timeout=3.0)
        return orig_auth(path, phone, password)

    monkeypatch.setattr(auth, "authenticate_farmer", _delayed_auth)

    cl_a = A.app.test_client()
    tok_a = _extract_input_csrf(cl_a.get("/login").data.decode("utf-8"))
    cl_b = A.app.test_client()
    tok_b = _extract_input_csrf(cl_b.get("/login").data.decode("utf-8"))
    res_a = []

    t_slow = threading.Thread(target=lambda: res_a.append(
        cl_a.post("/login", data={"csrf_token": tok_a, "phone": "9845998822", "password": "wrong"}).status_code
    ))
    t_slow.start()
    assert slow_entered.wait(timeout=2.0)

    t0 = time.monotonic()
    r_fast = cl_b.post("/login", data={"csrf_token": tok_b, "phone": "9845998833", "password": "validpass2"})
    elapsed = time.monotonic() - t0
    assert r_fast.status_code == 302
    assert elapsed < 1.0  # Proves Account B did not block behind Account A hashing

    release_slow.set()
    t_slow.join(timeout=3.0)
    assert res_a == [200]
    assert A._RATE_LIMITER.inflight_count("farmer_login_fail", k_slow) == 0
    assert A._RATE_LIMITER.inflight_count("farmer_login_ip_fail", "127.0.0.1") == 0


def test_phase4b_upload_validation_and_malformed_cid_guards(isolated_env, monkeypatch):
    cl = A.app.test_client()
    tok = _extract_input_csrf(cl.get("/login").data.decode("utf-8"))
    cl.post("/register", data={"csrf_token": tok, "name": "Sec Farmer", "phone": "9845003344", "password": "pass1234"})
    csrf = _extract_meta_csrf(cl.get("/farmer/dashboard").data.decode("utf-8"))

    # Disallowed script/executable extension
    r_svg = cl.post("/submit", headers={"X-CSRF-Token": csrf}, data={
        "photo": (io.BytesIO(b"<svg></svg>"), "evil.svg"),
        "field_lat": "13.34",
        "field_lon": "74.74",
        "damage_date": "2026-10-20",
        "source": "upload",
    }, content_type="multipart/form-data")
    assert r_svg.status_code == 400 and "extension" in r_svg.get_json()["error"].lower()

    # Non-image payload renamed as .jpg
    r_fake = cl.post("/submit", headers={"X-CSRF-Token": csrf}, data={
        "photo": (io.BytesIO(b"<html><script>alert(1)</script></html>"), "fake.jpg"),
        "field_lat": "13.34",
        "field_lon": "74.74",
        "damage_date": "2026-10-20",
        "source": "upload",
    }, content_type="multipart/form-data")
    assert r_fake.status_code == 400

    # Decompression bomb protection rejects giant resolution images safely
    real_img = _sample_jpeg_bytes()
    monkeypatch.setattr(security, "_MAX_IMAGE_PIXELS", 1000)
    r_bomb = cl.post("/submit", headers={"X-CSRF-Token": csrf}, data={
        "photo": (io.BytesIO(real_img), "bomb.jpg"),
        "field_lat": "13.34",
        "field_lon": "74.74",
        "damage_date": "2026-10-20",
        "source": "upload",
    }, content_type="multipart/form-data")
    assert r_bomb.status_code == 400 and ("limit" in r_bomb.get_json()["error"].lower() or "decompression" in r_bomb.get_json()["error"].lower())
    monkeypatch.undo()

    # Malformed claim IDs fail cleanly with 404 across HTML, PDF, GeoJSON
    assert cl.get("/claim/bad$id!").status_code == 404
    assert cl.get("/claim/bad$id!/pdf").status_code == 404
    assert cl.get("/claim/bad$id!/geojson").status_code == 404


def test_phase4b_lock_file_fixed_size_and_concurrent_image_validation(isolated_env):
    # Issue 4: Lock file must not grow across repeated acquisitions
    store_path = str(isolated_env / "lock_growth.json")
    for i in range(25):
        security.save_json_atomic(store_path, [{"step": i}])
    lock_size = os.path.getsize(store_path + ".lock")
    assert lock_size <= 1

    # Issue 5: Concurrent image validation threads must not race on Image.MAX_IMAGE_PIXELS
    orig_max_px = Image.MAX_IMAGE_PIXELS
    good_bytes = _sample_jpeg_bytes(seed=3)
    results = []

    def _worker():
        results.append(security.validate_uploaded_image_bytes(good_bytes, "ok.jpg"))

    threads = [threading.Thread(target=_worker) for _ in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(results) == 12 and all(ok and err is None for ok, err in results)
    assert Image.MAX_IMAGE_PIXELS == orig_max_px


def test_phase4c_atomic_json_storage_and_concurrency(isolated_env, monkeypatch):
    # 1. Interrupted atomic write preserves existing records cleanly
    target_path = str(isolated_env / "claims.json")
    seed = [{"id": "SAFE_1", "status": "Submitted"}]
    security.save_json_atomic(target_path, seed)

    monkeypatch.setattr(security.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("simulated disk error")))
    with pytest.raises(security.StorageError):
        security.save_json_atomic(target_path, [{"id": "CORRUPT_ATTEMPT"}])
    monkeypatch.undo()

    # Original file remains readable and intact; zero stale .tmp files left behind
    assert security.load_json_list(target_path) == seed
    leftover_tmp = [p for p in os.listdir(isolated_env) if ".tmp" in p]
    assert leftover_tmp == []

    # 2. Corrupted JSON raises clean StorageError rather than silent overwrite
    bad_path = str(isolated_env / "bad.json")
    with open(bad_path, "w", encoding="utf-8") as fh:
        fh.write("{not-valid-json")
    with pytest.raises(security.StorageError):
        security.load_json_list(bad_path)

    # 3. Concurrent farmer registrations lose zero accounts
    farmers_path = str(isolated_env / "farmers.json")
    errors = []

    def _reg_worker(idx):
        _, err = auth.create_farmer(farmers_path, f"9845100{idx:03d}", f"Farmer {idx}", "secretpass1")
        if err:
            errors.append(err)

    threads = [threading.Thread(target=_reg_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errors == []
    assert len(auth.load_farmers(farmers_path)) == 12


def test_phase4c_audit_trail_remarks_and_report_consistency(isolated_env, caplog):
    caplog.set_level(logging.INFO, logger="cropverify")
    up_dir = isolated_env / "uploads"
    (up_dir / "CLM_LEG.jpg").write_bytes(_sample_jpeg_bytes(seed=1))
    # Corrupt PNG to verify PDF report skips unreadable auxiliary image instead of crashing
    (up_dir / "CLM_LEG_ela.png").write_bytes(b"corrupt-png-bytes")

    # Seed legacy record with prior decision but empty decision_history + simulated satellite without explicit data_mode
    A.save([
        {
            "id": "CLM_LEG",
            "farmer_id": "f_legacy",
            "farmer_name": "Kaveri =Test",
            "farmer_phone": "9845778899",
            "district": "Udupi",
            "crop_type": "Paddy",
            "created": "2026-10-15T09:00:00",
            "damage_date": "2026-10-14",
            "source": "upload",
            "field": [13.34, 74.74],
            "photo": {"verdict": "Camera EXIF present", "ela_score": 0.03, "ela_flag": False, "size": [320, 240], "format": "JPEG", "exif": {}, "sha256": "c" * 64},
            "gps": {"phone_inside": True, "phone_distance_m": 15},
            "satellite": {
                "unavailable": False,
                "simulated": True,
                "data_mode": None,
                "source": "Archived Test CSV",
                "selected_date": "2026-10-16",
                "mean_ndvi": 0.31,
                "series": [{"date": "2026-10-16", "ndvi": 0.31, "clear_frac": 0.9, "status": "VALID"}],
                "trend": {"status": "OK"},
            },
            "result": {"score": 15, "level": "Low", "review_priority": "LOW", "reasons": [], "notes": [], "fraud_assessment": "NOT_ASSESSED"},
            "decision": "Field visit",
            "officer_remarks": "Legacy visit scheduled",
            "decided_at": "2026-10-16T10:00:00",
            "decided_by": "old_officer",
        },
        {
            "id": "CLM_SPARSE",
            "farmer_id": "f_legacy",
            "created": "2026-10-16T09:00:00",
            "damage_date": "2026-10-15",
            "source": "live",
            "field": None,
            "photo": {"exif": {}},
            "gps": {},
            "satellite": {"unavailable": True, "trend": {"status": "UNAVAILABLE"}},
            "result": {"score": 0, "level": "Low"},
        },
    ])

    cl = A.app.test_client()
    off_user = os.environ.get("CROPVERIFY_OFFICER_USER") or "officer"
    off_pass = os.environ.get("CROPVERIFY_OFFICER_PASS") or "cropverify-officer"
    off_tok = _extract_input_csrf(cl.get("/officer/login").data.decode("utf-8"))
    assert cl.post("/officer/login", data={"csrf_token": off_tok, "username": off_user, "password": off_pass}).status_code == 302
    dash_html = cl.get("/dashboard?show_test=1").data.decode("utf-8")
    csrf = _extract_meta_csrf(dash_html)

    # Rejecting or requesting evidence without remarks returns browser-followable 303 redirect to ?err=...
    r_no_rem = cl.post("/claim/CLM_LEG/decide", data={"csrf_token": csrf, "d": "Rejected", "remarks": "   "})
    assert r_no_rem.status_code == 303 and "/claim/CLM_LEG?err=" in (r_no_rem.headers.get("Location") or "")
    r_no_rem_follow = cl.post(
        "/claim/CLM_LEG/decide",
        data={"csrf_token": csrf, "d": "Rejected", "remarks": "   "},
        follow_redirects=True,
    )
    assert r_no_rem_follow.status_code == 200
    assert "Officer remarks are required when rejecting" in r_no_rem_follow.data.decode("utf-8")

    r_ev_rem = cl.post("/claim/CLM_LEG/decide", data={"csrf_token": csrf, "d": "Additional Evidence Required", "remarks": ""})
    assert r_ev_rem.status_code == 303 and "/claim/CLM_LEG?err=" in (r_ev_rem.headers.get("Location") or "")

    # Recording new decision preserves prior legacy decision snapshot + adds UTC timestamp
    r_ok = cl.post("/claim/CLM_LEG/decide", data={"csrf_token": csrf, "d": "Approved", "remarks": "Field inspection confirmed"})
    assert r_ok.status_code == 302

    rows = A.load()
    leg = next(r for r in rows if r["id"] == "CLM_LEG")
    hist = leg["decision_history"]
    assert len(hist) == 2
    assert hist[0]["legacy_snapshot"] is True and hist[0]["decision"] == "Field visit" and hist[0]["officer_id"] == "old_officer"
    assert hist[1]["previous_status"] == "Under Review" and hist[1]["new_status"] == "Approved" and hist[1]["utc_timestamp"]

    # Consistency across HTML, CSV (show_test=1), and PDF: all classify CLM_LEG as OFFLINE TEST DATA
    rep_html = cl.get("/claim/CLM_LEG").data.decode("utf-8")
    assert "OFFLINE TEST DATA" in rep_html

    csv_resp = cl.get("/dashboard/export.csv?show_test=1")
    assert csv_resp.status_code == 200
    assert "charset=utf-8" in (csv_resp.headers.get("Content-Type") or "").lower()
    csv_rows = list(pycsv.reader(io.StringIO(csv_resp.data.decode("utf-8"))))
    hdr = csv_rows[0]
    row_leg = next(r for r in csv_rows[1:] if r[0] == "CLM_LEG")
    assert row_leg[hdr.index("satellite_data_mode")] == "OFFLINE TEST DATA"
    assert row_leg[hdr.index("decision_count")] == "2"

    pdf_resp = cl.get("/claim/CLM_LEG/pdf")
    assert pdf_resp.status_code == 200
    doc = pymupdf.open(stream=pdf_resp.data, filetype="pdf")
    pdf_txt = "\n".join(pg.get_text() for pg in doc)
    assert "OFFLINE TEST DATA" in pdf_txt
    assert "Field visit" in pdf_txt and "Approved" in pdf_txt

    # Sparse record renders cleanly in GeoJSON and PDF without KeyError
    assert cl.get("/claim/CLM_SPARSE/geojson").status_code == 200
    assert cl.get("/claim/CLM_SPARSE/pdf").status_code == 200

    # Logs record decision & export without exposing secrets/passwords
    log_text = "\n".join(rec.getMessage() for rec in caplog.records)
    assert "CLM_LEG" in log_text
    assert off_pass not in log_text
    assert A.app.secret_key not in log_text


def test_phase4b_upload_format_extension_mime_and_legacy_compat(isolated_env):
    cl = A.app.test_client()
    tok = _extract_input_csrf(cl.get("/login").data.decode("utf-8"))
    cl.post("/register", data={"csrf_token": tok, "name": "Format Farmer", "phone": "9845007788", "password": "pass1234"})
    csrf = _extract_meta_csrf(cl.get("/farmer/dashboard").data.decode("utf-8"))

    def _encode_fmt(fmt: str, seed: int) -> bytes:
        im = Image.new("RGB", (320, 240), (60 + seed * 20, 140, 70))
        d = ImageDraw.Draw(im)
        d.rectangle([25, 25, 190, 175], fill=(130, 180, 90))
        buf = io.BytesIO()
        im.save(buf, fmt)
        return buf.getvalue()

    cases = [
        ("CLM_FMT_JPG", _encode_fmt("JPEG", 0), "field.jpg", ".jpg", "image/jpeg"),
        ("CLM_FMT_PNG", _encode_fmt("PNG", 1), "field.png", ".png", "image/png"),
        ("CLM_FMT_PNG_REN", _encode_fmt("PNG", 2), "spoofed_name.jpg", ".png", "image/png"),
        ("CLM_FMT_WEBP", _encode_fmt("WEBP", 3), "field.webp", ".webp", "image/webp"),
    ]

    for cid, payload, upload_name, exp_ext, exp_mime in cases:
        r_sub = cl.post("/submit", headers={"X-CSRF-Token": csrf}, data={
            "claim_id": cid,
            "photo": (io.BytesIO(payload), upload_name),
            "field_lat": "13.34",
            "field_lon": "74.74",
            "damage_date": "2026-10-20",
            "source": "upload",
        }, content_type="multipart/form-data")
        assert r_sub.status_code == 200, f"Submit failed for {cid}: {r_sub.data}"

        exp_fname = f"{cid}{exp_ext}"
        stored_path = os.path.join(A.UP, exp_fname)
        assert os.path.isfile(stored_path) and open(stored_path, "rb").read() == payload
        if exp_ext != ".jpg":
            assert not os.path.exists(os.path.join(A.UP, f"{cid}.jpg"))

        saved_row = next(r for r in A.load() if r["id"] == cid)
        assert saved_row["photo"]["photo_file"] == exp_fname

        rep_html = cl.get(f"/claim/{cid}").data.decode("utf-8")
        assert f"/claim/{cid}/asset/{exp_fname}" in rep_html

        r_asset = cl.get(f"/claim/{cid}/asset/{exp_fname}")
        assert r_asset.status_code == 200 and r_asset.data == payload
        assert (r_asset.headers.get("Content-Type") or "").lower().startswith(exp_mime)
        assert r_asset.headers.get("X-Content-Type-Options") == "nosniff"
        if exp_ext != ".jpg":
            assert cl.get(f"/claim/{cid}/asset/{cid}.jpg").status_code == 404

        r_pdf = cl.get(f"/claim/{cid}/pdf")
        assert r_pdf.status_code == 200
        doc = pymupdf.open(stream=r_pdf.data, filetype="pdf")
        assert len(doc) >= 1 and cid in "\n".join(p.get_text() for p in doc)

    # Backward compatibility: legacy claim missing photo_file key still serves <cid>.jpg and renders PDF
    legacy_jpg = _encode_fmt("JPEG", 4)
    (isolated_env / "uploads" / "CLM_OLD_JPG.jpg").write_bytes(legacy_jpg)
    rows = A.load()
    me = next(r for r in A.load() if r["id"] == "CLM_FMT_JPG")["farmer_id"]
    rows.append({
        "id": "CLM_OLD_JPG",
        "farmer_id": me,
        "created": "2026-10-01T10:00:00",
        "damage_date": "2026-10-01",
        "source": "upload",
        "field": [13.34, 74.74],
        "photo": {"verdict": "Camera EXIF present", "ela_score": 0.02, "ela_flag": False, "size": [320, 240], "format": "JPEG", "exif": {}, "sha256": "d" * 64},
        "gps": {"phone_inside": True},
        "satellite": {"unavailable": True, "trend": {"status": "UNAVAILABLE"}},
        "result": {"score": 0, "level": "Low", "reasons": [], "notes": []},
    })
    A.save(rows)
    assert f"/claim/CLM_OLD_JPG/asset/CLM_OLD_JPG.jpg" in cl.get("/claim/CLM_OLD_JPG").data.decode("utf-8")
    assert cl.get("/claim/CLM_OLD_JPG/asset/CLM_OLD_JPG.jpg").data == legacy_jpg
    assert cl.get("/claim/CLM_OLD_JPG/pdf").status_code == 200

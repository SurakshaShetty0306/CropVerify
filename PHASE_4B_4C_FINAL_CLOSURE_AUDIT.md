# CropVerify — Final Phase 4B & 4C Closure Audit

**1. Audit Date:** `2026-12-08` (`19:20 IST`)  
**Project Root:** `C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify`  
**Base Commit:** `1c1215115e0b5982fed798e01123c389a88d3b20` (`master`)  
**Audit Scope:** Independent read-only code inspection, empirical rate-limiter probing (temporary isolated directory), SHA-256 preservation verification, and full automated regression execution. Zero source files were modified during this audit.

---

## 2. Verification of the Five Final Corrections

| # | Correction | Code Evidence Verified | Verification Result | Status |
| :---: | :--- | :--- | :--- | :---: |
| **1** | **Decision Validation Response (`POST /claim/<cid>/decide`)** | `app.py:1182-1189` (`code=303` on invalid decision and missing remarks for `Rejected` / `Additional Evidence Required`); `app.py:1191-1231` (valid workflow intact) | Verified `303` + `Location: /claim/<cid>?err=...`, `follow_redirects=True` renders `200 OK` with error banner, valid decisions save & redirect `302`. | **VERIFIED** |
| **2** | **Secret Key Validation** | `core/security.py:173-195` (`resolve_secret_key()`) | Verified short (`"short-dev-key"`) and placeholder (`"dev"`, `"replace-with-strong-random-secret"`) keys raise `RuntimeError` in **both** dev & prod without leaking secret text; unset `CROPVERIFY_SECRET_KEY` in dev generates 64-hex `secrets.token_hex(32)`. | **VERIFIED** |
| **3** | **Login Rate Limiting** | `app.py:434-460` (`farmer_login`), `app.py:547-574` (`officer_login`), `core/security.py:227-342` | Account-specific limits (`10/300s`), success clears `farmer_login_fail`/`officer_login_fail`, expired bucket pruning (`_prune_locked`), and registration/submit/geocode/OTP limits work sequentially. **However**, concurrent login TOCTOU bypass (`PROBE_2B`) and shared-IP lockout trade-off (`PROBE_2A`) found below. | **PARTIAL / ISSUE FOUND** |
| **4** | **Windows Lock Files** | `core/security.py:66-107` (`_cross_process_lock`) | Opens via `os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)` + `os.fdopen(fd, "r+b")`; writes `b"0"` once only when `st_size == 0`; preserves `_LOCK_DEPTH` thread re-entrancy + Windows `msvcrt` / POSIX `fcntl`. Verified `.lock` stays `<= 1 B` across `25` consecutive writes (`0` corruption in `12`-thread test). | **VERIFIED** |
| **5** | **Pillow Concurrency** | `core/security.py:23, 236-276` (`_PIL_PIXELS_LOCK`, `validate_uploaded_image_bytes`) | Serializes `Image.MAX_IMAGE_PIXELS` inside `_PIL_PIXELS_LOCK` with explicit `(w * h) > pixel_limit` check and `finally:` restoration; `12` concurrent validation threads pass and restore `Image.MAX_IMAGE_PIXELS`. | **VERIFIED** |

---

## 3. Investigation A — Shared-IP Rate-Limit Findings (Empirical Probe `PROBE_2A`)

Executed an isolated temporary-directory probe against `app.app.test_client()` (`127.0.0.1`) using two farmer accounts (`Acct A = 9800000001`, `Acct B = 9800000002`):

1. **Account A Locked (`10` failures + 11th `429`):**
   - `a_11_attempts = [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 429]` -> Account A locked at 11th attempt.
   - `b_after_a_lock = 302` -> Account B logged in normally despite Account A being locked on the same IP.
2. **Account Bucket Clear vs IP Bucket Persistence:**
   - After `9` failed attempts for Account B followed by valid login (`302`):
   - `acct_b_bucket_present_after_ok = False` (Account B failure bucket cleared cleanly at `app.py:449`).
   - `ip_hits_before_ok = 9` -> `ip_hits_after_ok = 9` (shared IP spray bucket `farmer_login_ip_fail` was **not** decremented on valid login).
3. **Shared-IP Spray Cap Reached (`40` failures across `5` dummy accounts, `8` fails each):**
   - `ip_hits_40 = 40` (none of the 5 dummy numbers hit their per-account `10`-fail limit).
   - `b_legit_after_ip_cap = 429` -> **Legitimate Account B attempting to log in with the exact right password from `127.0.0.1` was blocked with `HTTP 429`** for the remainder of the `300 s` window (`retry_s = 299`).
   - `officer_same_ip_status = 302` -> Officer portal uses separate scopes (`officer_login_fail` / `officer_login_ip_fail`) and stayed unaffected.

**Assessment:** Blocking all farmer logins for `300 s` after `40` failures on one IP protects against distributed password spraying (`> 4` accounts from one IP), **but introduces a concrete multi-user availability risk on shared carrier NAT (CGNAT), Common Service Centres (CSCs), village kiosks, college hostels, or public Wi-Fi**, especially because prior failed attempts on an IP are never subtracted even when those users subsequently succeed. This should be explicitly recognized as an operational trade-off (and could be mitigated later by allowing valid passwords through up to an abusive threshold or decaying IP counters upon successful logins).

---

## 4. Investigation B — Concurrent Login Requests Findings (Empirical Probe `PROBE_2B`)

### Code Inspection
In `app.py:435-460` (`farmer_login`) and `app.py:548-574` (`officer_login`):
- `_RATE_LIMITER.is_limited(...)` acquires `SlidingWindowLimiter._lock` and immediately releases it (`core/security.py:310-324`).
- `auth.authenticate_farmer(...)` (Werkzeug PBKDF2/scrypt verification + `farmers.json` load) and `auth.verify_officer(...)` execute **outside any rate-limit lock or per-account mutex**.
- `_RATE_LIMITER.record(...)` runs afterward (`app.py:457-458`, `572-573`), and its `(allowed, retry_after)` return tuple is ignored.

### Reproducible Concurrent Test Result
Launched `N = 25` simultaneous threads behind a `threading.Barrier(25)` against `POST /login` with wrong passwords for a single account (`Acct A`, limit = `10`):
- `concurrent_threads`: **`25`**
- `status_200_auth_evaluated`: **`25`** *(all 25 wrong-password login requests entered `authenticate_farmer()` and returned `200`, logging 25 `Farmer login failed` warnings)*
- `status_429_blocked`: **`0`** *(ZERO requests blocked during the concurrent burst despite threshold = `10`!)*
- `recorded_acct_failures_in_bucket`: **`10`** *(`record()` stopped appending after 10 timestamps)*

### Finding
- **Thread-safety of `SlidingWindowLimiter` internal dict:** Yes (no dict corruption).
- **Thread-safety of login rate-limit enforcement:** **NO — reproducible TOCTOU race condition.** Simultaneous requests bypass the `10`-attempt brute-force threshold in a concurrent burst (`25` password guesses evaluated when max configured limit was `10`). The same TOCTOU pattern exists on `POST /officer/login` (`app.py:548-574`).

---

## 5. Phase 4B Security Coverage Findings

| Control | Location(s) Audited | Finding |
| :--- | :--- | :--- |
| **CSRF Protection** | `app.py:254-275`, `templates/*.html` | Enforced via `@app.before_request _enforce_csrf()` across all `POST`/`PUT`/`PATCH`/`DELETE` routes using constant-time `hmac.compare_digest` (`X-CSRF-Token` or `csrf_token`), rotating tokens on login/register/OTP/logout. Protected on all forms and `fetch()` calls. |
| **POST-Only Logout** | `app.py:584-590`, `templates/base.html` | Restricted to `@app.post("/logout")` with CSRF token; `GET /logout` returns `405`. |
| **Session Cookies** | `app.py:39-46` | `HttpOnly=True`, `SameSite="Lax"`, `cropverify_session`, `PERMANENT_SESSION_LIFETIME=8h`, conditional `Secure=True` (`--https` / `CROPVERIFY_REQUIRE_HTTPS=1`). |
| **Prod Auth & Secret Guards** | `core/security.py:165-195`, `core/auth.py:137-155` | Rejects weak/placeholder secrets (`< 24` chars) in all modes when explicit; blocks officer default creds when `CROPVERIFY_REQUIRE_PROD_AUTH=1`. |
| **Endpoint Rate Limits** | `app.py:435, 467, 548, 823, 912`; `core/auth.py:210-275` | `/register`, `/submit`, `/api/geocode`, and `/auth/otp/*` use atomic check-and-record inside lock; `/login` & `/officer/login` fail counts suffer TOCTOU concurrency gap (`Section 4`). *(Low-risk note: `/register` key uses `ip` only without `/submit`-style auth; acceptable for public signup).* |
| **Upload Validation & Claim Asset Access** | `app.py:224-228, 953-960, 1140-1172`; `core/security.py:236-276` | Rejects `> 16 MiB` / `> 15 MiB`, invalid extensions, non-JPEG/MPO/PNG/WEBP payloads, and `> 45M` pixel bombs; blocks direct `/static/uploads/` case-insensitively (`403`); enforces `_CLAIM_ID_RE`, `_ASSET_NAME_RE`, `_can_access_claim`, and `os.path.commonpath` on `/claim/<cid>/asset/*`. *(Minor pre-existing nuance: non-JPEG PNG/WebP uploads saved as `{cid}.jpg` with `X-Content-Type-Options: nosniff`).* |
| **Claim ID Validation** | `app.py:1076, 1114, 1134, 1152, 1179` | `_CLAIM_ID_RE` enforced on `/claim/<cid>`, `/pdf`, `/geojson`, `/asset/*`, `/decide` -> `404` on invalid IDs. |
| **Error Responses & Logging** | `app.py:19-24, 294-311`; `core/auth.py` | Masked phones (`******0001`), officer/farmer IDs logged without passwords, OTP codes, or `secret_key`; `StorageError` & `500` return safe error payloads. *(Note: `CROPVERIFY_USE_X_FORWARDED_FOR` / `ProxyFix` not used, so `request.remote_addr` assumes direct WSGI IP).* |

---

## 6. Phase 4C Reliability & Reporting Findings

- **Atomic JSON Persistence (`core/security.py:44-162`, `core/auth.py:59-133`, `app.py:104-119, 683-814`):** `temp file + flush + os.fsync + os.replace` under re-entrant thread lock + non-growing `<= 1 B` OS `.lock` file protects `claims.json`, `fields.json`, and `farmers.json`.
- **Preservation of Historical Records & Audit Trail (`app.py:1181-1231`):** Non-empty `remarks` enforced for `Rejected` and `Additional Evidence Required`; updating legacy claims lacking `decision_history` preserves a `legacy_snapshot=True` entry alongside new entries (`timestamp` + `utc_timestamp`); historical records not touched automatically.
- **Label & Export Consistency (`core/satellite.py:26-36`, `app.py:1309-1340`, `core/pdf_report.py:310-690`):** Shared `derive_data_mode()` produces identical `LIVE SATELLITE DATA` / `OFFLINE TEST DATA` / `UNAVAILABLE DATA` classification across HTML, CSV (`charset=utf-8`, `_safe_csv_cell` formula neutralization), and PDF.
- **Resilience on Missing Fields / Corrupt Images:** Eager `PILImage.verify()` in `_oriented_rl_image()` skips corrupt auxiliary images cleanly; defensive `.get(...)` guards protect sparse claims across `dashboard()`, `export_csv()`, `build_claim_geojson()`, and `build_claim_pdf()`; `claim_pdf()` catches PDF exceptions cleanly (`500` HTML error + diagnostic log).

---

## 7. Actual Full Test Results & `git diff --check`

**Executed Command:**  
`python -m pytest "C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\tests" "C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\experiments\agri_benchmark_v1\tests" -v`

- **Passed:** **`65`** (`47` in `tests/test_core.py`, `5` in `tests/test_phase2_farm_location.py`, `8` in `tests/test_phase4b_4c.py`, `5` in `experiments/agri_benchmark_v1/tests/test_agri_benchmark_v1.py`)
- **Failed:** **`0`**
- **Skipped:** **`0`**
- **Warnings:** **`149`** *(pre-existing `rasterio` `Affine *` `PendingDeprecationWarning` + Pillow `Image.getdata()` `DeprecationWarning` at `core/forensics.py:35`)*
- **Runtime:** **`56.24 s`**
- **`git diff --check`:** **`exit code 0`** (no whitespace errors or conflict markers)

---

## 8. Data Preservation Verification (`backups\phase4b_4c_corrections_20261208_185000` & `1c12151`)

| Target | Verification Method | Result |
| :--- | :--- | :--- |
| `data/claims.json` | SHA-256 vs pre-correction backup | **UNCHANGED** (`90496c929df06e470103bf301d39352bc0d65ff60a5bdffce9b3af90fb5e38c9`) |
| `data/farmers.json` | SHA-256 vs pre-correction backup | **UNCHANGED** (`2b08ecb018a661a4f1bde5c7c8aa31e26ad7c50c259d3cbb88388f53038fe36e`) |
| `data/fields.json` | SHA-256 vs pre-correction backup | **UNCHANGED** (`bf3c8d6eaeab9a280a97eaab1f869b2278bbc8d1f72ae4d773d1d9bc8eece885`) |
| `static/uploads/` (`63` files) | File count, 0-byte check, mtime audit vs `2026-12-08`, tree SHA-256 | **UNCHANGED** (`63` files; newest `2026-12-07T13:45:58`; `0` files modified `2026-12-08`; `0` empty files; tree SHA-256 `f87aa85f6f5fc1ea2e45352a17b5b903d8d099a0c4d4eac6c9f2db4d24d17b88`; `0` tracked files in `1c12151`) |
| `core/models/forensic_cnn.pt` | SHA-256 & `git hash-object` vs `1c12151` | **UNCHANGED** (`53,972,135` B; Git blob `5b5b8cf...`; SHA-256 `b69655866be11acae1895f2b287a76566bc83a02f9322a445bbbe3d58b89cec0`) |
| `core/models/forensic_cnn_meta.json` | SHA-256 & `git hash-object` vs `1c12151` | **UNCHANGED** (`9,868` B; Git blob `d798382...`; SHA-256 `e5fba6feeb16b3b0b21eb0a2811e0cdbfb4e151062ed6b9936728b1052704216`) |

---

## 9. Git Hygiene and Route Parity

- **Tracked Modified (`15` files):** `.gitignore`, `app.py`, `core/auth.py`, `core/pdf_report.py`, `core/satellite.py`, `static/style.css`, `templates/{base,farmer_dashboard,fields,index,login,officer_login,report}.html`, `tests/{test_core,test_phase2_farm_location}.py`. Zero deletions; zero modifications to parent directory.
- **New / Untracked Phase 4B+4C Files:** `core/security.py`, `tests/test_phase4b_4c.py`, `PHASE_4B_4C_IMPLEMENTATION_REPORT.md`, `PHASE_4B_4C_FINAL_REVIEW.diff`, `PHASE_4B_4C_FINAL_CORRECTION_REPORT.md`, `PHASE_4B_4C_FINAL_CLOSURE_AUDIT.md`.
- **Pre-Existing Untracked Outside Phase 4B/4C:** `CROPVERIFY_COMPLETE_VIVA_PREPARATION.md`, `experiments/agri_benchmark_v1/*`.
- **Route Parity:** **`25 / 25` Flask routes preserved**. The sole signature change is intentional: `@app.route("/logout", methods=["GET", "POST"])` -> `@app.post("/logout")` (`templates/base.html` updated to a CSRF-protected `POST` navbar form so `GET /logout` CSRF attacks are eliminated).

---

## 10. Environment & Scaling Limitations Classification

| Area | Classification | Details |
| :--- | :---: | :--- |
| **Live Twilio SMS OTP** | **NOT TESTED** | `TWILIO_*` env vars unset; code calls verified mocked/error-handled (`503` unconfigured path tested). |
| **Live Google Earth Engine Queries** | **NOT TESTED** | `GEE_PROJECT` unset; unit-tested with fake `ee` module in `test_gee_regression` only. |
| **Interactive HTTPS / CSP Browser Execution** | **NOT TESTED** | HTTP headers (`CSP`, `HttpOnly`, `SameSite`) verified on `test_client()` responses; live Chromium/mobile `--https` test of `SESSION_COOKIE_SECURE`, Leaflet Esri/OSM tiles, Chart.js, and webcam UI under CSP not executed in this closure audit. |
| **Multi-Worker Process Rate Limiting** | **NOT TESTED / NOT APPLICABLE (In-Memory)** | `SlidingWindowLimiter` keeps per-process memory buckets; separate OS WSGI workers do not share counters without Redis or reverse-proxy limits. |

---

## 11. Unresolved Issues With Severity, Evidence & Minimal Recommended Fixes

| Severity | Issue | Exact File & Lines | Reproducible Evidence | Minimal Recommended Fix *(Wait for Approval)* |
| :---: | :--- | :--- | :--- | :--- |
| **Medium** | **Concurrent Login Rate-Limiter TOCTOU Bypass** | `app.py:435-460` (`farmer_login`), `app.py:548-574` (`officer_login`), `core/security.py:310-342` | `PROBE_2B`: `25` simultaneous wrong-password threads behind a `Barrier` for one farmer account (`max_hits=10`) yielded **`25` HTTP `200` password evaluations (`0` `429` blocks)**. `is_limited()` and `record()` lock/unlock independently around unlocked password hashing. | Add an atomic per-account serialization/reservation helper in `SlidingWindowLimiter` (e.g., per-account mutex or pre-attempt slot reservation `reserve_slot` released on valid login) so concurrent requests cannot exceed `10` active/failed checks. |
| **Low / Medium** | **Shared-IP NAT Availability Lockout (`farmer_login_ip_fail`)** | `app.py:436-458, 549-573` | `PROBE_2A`: After `40` failures across `5` dummy accounts (`8` fails each), legitimate `Acct B` with the **correct** password got **`429`** for `299 s`; successful logins did not decay/clear `farmer_login_ip_fail`. | Raise IP-spray threshold significantly or exempt/decrement IP spray count upon valid authentication (or apply IP blocking only when failed ratio/burst clearly exceeds NAT norms). |
| **Low** | **Non-JPEG PNG/WebP Assets Stored as `{cid}.jpg` with `nosniff`** | `app.py:1006, 1170` (`_apply_security_headers` sets `X-Content-Type-Options: nosniff`) | Valid PNG/WebP uploads saved as `{cid}.jpg` trigger `Content-Type: image/jpeg` + `nosniff` via `send_from_directory`. | Normalize stored bytes to JPEG (preserving EXIF via sidecar/original check) or serve with actual detected image extension/MIME type. |

---

## 12. Final Closure Verdict

**Verdict: `NOT READY TO CLOSE`**

While all `65` automated regression tests pass (`0` failed, `0` skipped), `git diff --check` is clean, historical data/uploads/models are verified preserved via SHA-256, and Corrections 1, 2, 4, and 5 are cleanly implemented, the independent empirical concurrency probe (`PROBE_2B`) proved a **reproducible Medium-severity TOCTOU race condition** allowing simultaneous login bursts (`25 / 25` wrong-password threads evaluated instead of blocking after `10`) to bypass the Phase 4B login rate limiter on both `POST /login` and `POST /officer/login`.

Per audit rules, **no application files were edited**. Await your approval before applying the minimal atomic per-account login-rate-limit serialization fix and adding a concurrent brute-force regression test.

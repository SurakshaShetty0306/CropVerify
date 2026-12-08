# CropVerify — Phase 4B & 4C Concurrent Login Rate-Limiter Fix Report

**Date:** `2026-12-08`  
**Project Root:** `C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify`  
**Base Commit:** `1c1215115e0b5982fed798e01123c389a88d3b20` (`master`)  
**Pre-Fix Backup Location:** `C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\backups\phase4b_4c_login_race_20261208_192400`  
**Status:** Ready for final closure review (Phase 4B/4C not auto-closed).

---

## 1. Files Changed (Targeted Scope Only)

Only the three files strictly required for the atomic concurrent login fix and its regression tests were modified:

| File | Purpose of Modification |
| :--- | :--- |
| `core/security.py` | Added `_LoginAttemptGuard`, `SlidingWindowLimiter._inflight`, `_finish_reservation()`, `inflight_count()`, and atomic context manager `reserve_login()` inside `SlidingWindowLimiter` |
| `app.py` | Updated `POST /login` (`farmer_login`) and `POST /officer/login` (`officer_login`) to execute inside `with _RATE_LIMITER.reserve_login(...):` calling `guard.mark_success()` / `guard.mark_failure()` |
| `tests/test_phase4b_4c.py` | Added `test_phase4b_concurrent_farmer_and_officer_login_rate_limits` and `test_phase4b_login_reservation_exception_cleanup_and_nonblocking` |

No unrelated routes, CSRF/session/upload/storage logic, shared-IP spray thresholds (`40 / 300 s`), or filename/MIME behaviors were modified.

---

## 2. Implementation Details (Atomic Reservation Without Global Lock Blocking)

1. **Root Cause Addressed:** Previously, `farmer_login` and `officer_login` called `is_limited()` (acquiring and releasing `_RATE_LIMITER._lock`), then verified credentials outside the lock, then called `record()` — allowing simultaneous requests behind a barrier to all pass `is_limited()` concurrently before failures were recorded.
2. **Atomic In-Flight Reservation (`core/security.py`):**
   - Inside `SlidingWindowLimiter.reserve_login(checks, clear_on_success)`:
     - Acquires `_lock` briefly in memory, prunes stale entries (`len(_hits) >= 64`), and checks `(len(recent) + _inflight[bkey]) >= max_hits` across both `(acct_scope, acct_key)` (`10 / 300 s`) and `(ip_scope, ip)` (`40 / 300 s`).
     - If any check is at/above `max_hits`, returns `_LoginAttemptGuard(..., allowed=False, retry_after=...)` without holding `_lock` or decrementing/incrementing slots (`retry_after` falls back to `window_sec` cleanly if all active slots are currently in-flight with `recent == []`).
     - Otherwise atomically increments `_inflight[bkey] += 1` for every check and **immediately releases `_lock`** before yielding `guard`.
3. **Expensive Password Hashing Runs Unlocked:**
   - `auth.authenticate_farmer(...)` and `auth.verify_officer(...)` run completely outside `_RATE_LIMITER._lock`, so slow password verification on Account A never blocks Account B (`elapsed < 1.0 s` verified while Account A paused `<= 3 s`).
4. **Guaranteed Finalization & Cleanup (`_LoginAttemptGuard`):**
   - **Valid login (`guard.mark_success()`):** Releases inflight reservations and clears ONLY the account failure bucket (`farmer_login_fail` / `officer_login_fail`), preserving the existing shared-IP bucket policy unchanged.
   - **Invalid credentials (`guard.mark_failure()`):** Releases inflight reservations and records failure timestamps atomically across both the account and IP buckets.
   - **Unexpected exceptions (`finally: guard._release_on_exception()`):** Releases inflight reservations without recording spurious failures (`blocked` officer auth path also releases cleanly without poisoning failure counts).

---

## 3. Concurrent & Edge-Case Verification Results

Executed inside `tests/test_phase4b_4c.py` (`10 passed in 8.19 s`):

| Test | Scenario Verified | Exact Measured Result |
| :--- | :--- | :--- |
| `test_phase4b_concurrent_farmer_and_officer_login_rate_limits` | `25` simultaneous wrong-password threads (`threading.Barrier(25)`) hitting `POST /login` (threshold `10`) | `authenticate_farmer` executed **`10`** times (not `25`); HTTP statuses: **`10 × 200`**, **`15 × 429`**; final `inflight_count == 0` |
| `test_phase4b_concurrent_farmer_and_officer_login_rate_limits` | `25` simultaneous wrong-password threads (`threading.Barrier(25)`) hitting `POST /officer/login` (threshold `10`) | `verify_officer` executed **`10`** times; HTTP statuses: **`10 × 200`**, **`15 × 429`**; final `inflight_count == 0` |
| `test_phase4b_login_reservation_exception_cleanup_and_nonblocking` | Exception inside `authenticate_farmer` (`RuntimeError`) + slow Account A hashing concurrent with valid Account B login | HTTP `500` returned safely, `inflight_count == 0`, zero failure recorded on exception; Account B logged in (`302`) in `< 1.0 s` while Account A waited on hashing event |
| `test_phase4b_rate_limiting_login_endpoints` | Sequential account lockouts, NAT B independence, valid-login account clear, `70` expired bucket pruning | All sequential assertions & expired-bucket cleanup (`bucket_count() == 1`) passed |

---

## 4. Complete Regression Test Results

Executed fresh after all edits via:  
`python -m pytest "C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\tests" "C:\Users\HP\OneDrive\Documents\crop-insurance-ai\cropverify\experiments\agri_benchmark_v1\tests" -v`

- **Passed:** **`67`** (`47` in `tests/test_core.py`, `5` in `tests/test_phase2_farm_location.py`, `10` in `tests/test_phase4b_4c.py`, `5` in `experiments/agri_benchmark_v1/tests/test_agri_benchmark_v1.py`)
- **Failed:** **`0`**
- **Skipped:** **`0`**
- **Warnings:** **`149`** *(pre-existing `rasterio` `Affine *` `PendingDeprecationWarning` and Pillow `Image.getdata()` `DeprecationWarning` at `core/forensics.py:35`)*
- **Runtime:** **`56.93 s`**

---

## 5. Git Hygiene & Data Preservation Verification

- **`git diff --check`:** Passed (**`exit code 0`**, zero whitespace or conflict issues).
- **`git diff --stat`:** `15` tracked files changed (`526 insertions(+), 184 deletions(-)` vs `1c12151`).
- **`data/claims.json`:** Unchanged (`match=True`, SHA-256 `90496c929df06e470103bf301d39352bc0d65ff60a5bdffce9b3af90fb5e38c9`).
- **`data/farmers.json`:** Unchanged (`match=True`, SHA-256 `2b08ecb018a661a4f1bde5c7c8aa31e26ad7c50c259d3cbb88388f53038fe36e`).
- **`data/fields.json`:** Unchanged (`match=True`, SHA-256 `bf3c8d6eaeab9a280a97eaab1f869b2278bbc8d1f72ae4d773d1d9bc8eece885`).
- **`static/uploads/`:** **`63` files preserved** (`tree_sha256=f87aa85f6f5fc1ea2e45352a17b5b903d8d099a0c4d4eac6c9f2db4d24d17b88`).
- **`core/models/`:** **`forensic_cnn.pt`** (`git_match=True`, SHA-256 `b69655866be11acae1895f2b287a76566bc83a02f9322a445bbbe3d58b89cec0`) and **`forensic_cnn_meta.json`** (`git_match=True`, SHA-256 `e5fba6feeb16b3b0b21eb0a2811e0cdbfb4e151062ed6b9936728b1052704216`) untouched.

---

## 6. Remaining Documented Limitations

1. **Shared-IP NAT Availability Trade-off (Unchanged Policy):** Reaching `40` failures across multiple accounts from a single IP within `300 s` still triggers `HTTP 429` for subsequent logins on that IP (`farmer_login_ip_fail` / `officer_login_ip_fail`), and successful logins clear only the account bucket (`farmer_login_fail` / `officer_login_fail`).
2. **Per-Process In-Memory Limiter:** Limits apply per Python worker process; multi-process WSGI deployments require reverse-proxy or Redis-backed limiting for cross-worker synchronization.
3. **Untested Live Environments & Unrelated Minor Notes:** Live Twilio SMS OTP, live Google Earth Engine, interactive `--https`/CSP browser E2E testing, and non-JPEG PNG/WebP `{cid}.jpg` + `nosniff` MIME handling remain as previously documented.

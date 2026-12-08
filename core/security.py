"""Security, CSRF protection, rate limiting, secret configuration, and atomic JSON storage helpers."""
import contextlib
import hashlib
import hmac
import json
import os
import secrets
import tempfile
import threading
import time

PLACEHOLDER_SECRETS = {
    "",
    "replace-with-strong-random-secret",
    "cropverify-local-dev-session-key",
    "dev",
    "secret",
    "changeme",
}

_FILE_LOCKS_GUARD = threading.Lock()
_FILE_LOCKS: dict[str, threading.RLock] = {}
_LOCK_DEPTH = threading.local()
_PIL_PIXELS_LOCK = threading.Lock()

_SAFE_UPLOAD_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".mpo", ".jfif"}
_SAFE_IMAGE_FORMATS = {"JPEG", "MPO", "PNG", "WEBP"}
_FORMAT_TO_EXTENSION = {
    "JPEG": ".jpg",
    "MPO": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}
_MAX_IMAGE_PIXELS = 45_000_000


class StorageError(RuntimeError):
    """Raised when persistent JSON storage cannot be read or written safely."""


def _path_lock(path: str) -> threading.RLock:
    key = os.path.abspath(path)
    with _FILE_LOCKS_GUARD:
        lock = _FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.RLock()
            _FILE_LOCKS[key] = lock
        return lock


@contextlib.contextmanager
def _cross_process_lock(path: str):
    """Acquire a re-entrant thread + advisory cross-process OS lock on `<path>.lock`."""
    abs_path = os.path.abspath(path)
    rlock = _path_lock(abs_path)
    depths = getattr(_LOCK_DEPTH, "counts", None)
    if depths is None:
        depths = {}
        _LOCK_DEPTH.counts = depths

    with rlock:
        if depths.get(abs_path, 0) > 0:
            depths[abs_path] += 1
            try:
                yield
            finally:
                depths[abs_path] -= 1
            return

        parent = os.path.dirname(abs_path)
        os.makedirs(parent, exist_ok=True)
        lock_path = abs_path + ".lock"
        fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
        fh = os.fdopen(fd, "r+b")
        locked = False
        try:
            if os.name == "nt":
                import msvcrt
                if os.fstat(fh.fileno()).st_size == 0:
                    fh.seek(0)
                    fh.write(b"0")
                    fh.flush()
                fh.seek(0)
                for _ in range(500):
                    try:
                        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                        locked = True
                        break
                    except OSError:
                        time.sleep(0.01)
                if not locked:
                    fh.seek(0)
                    msvcrt.locking(fh.fileno(), msvcrt.LK_LOCK, 1)
                    locked = True
            else:
                import fcntl
                fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
                locked = True
            depths[abs_path] = 1
            yield
        finally:
            depths.pop(abs_path, None)
            try:
                if locked:
                    if os.name == "nt":
                        import msvcrt
                        fh.seek(0)
                        try:
                            msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                        except OSError:
                            pass
                    else:
                        import fcntl
                        fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            finally:
                fh.close()


def load_json_list(path: str) -> list:
    """Safely read a JSON list under file lock; returns [] if file does not exist yet."""
    if not os.path.exists(path):
        return []
    with _cross_process_lock(path):
        if not os.path.exists(path):
            return []
        try:
            with open(path, encoding="utf-8") as fh:
                data = json.load(fh)
        except json.JSONDecodeError as exc:
            raise StorageError(f"Corrupted JSON store at {os.path.basename(path)}: {exc}") from exc
        except OSError as exc:
            raise StorageError(f"Unable to read JSON store {os.path.basename(path)}: {exc}") from exc
        if not isinstance(data, list):
            raise StorageError(f"Invalid root type in JSON store {os.path.basename(path)}: expected list.")
        return data


def save_json_atomic(path: str, rows: list):
    """Write a JSON list atomically via sibling temp file + flush/fsync + os.replace."""
    abs_path = os.path.abspath(path)
    parent = os.path.dirname(abs_path)
    os.makedirs(parent, exist_ok=True)
    with _cross_process_lock(abs_path):
        tmp_path = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w",
                encoding="utf-8",
                dir=parent,
                prefix=f".{os.path.basename(abs_path)}.",
                suffix=".tmp",
                delete=False,
            ) as tmp_fh:
                tmp_path = tmp_fh.name
                json.dump(rows, tmp_fh, indent=2)
                tmp_fh.flush()
                try:
                    os.fsync(tmp_fh.fileno())
                except OSError:
                    pass
            os.replace(tmp_path, abs_path)
            tmp_path = None
        except Exception as exc:
            raise StorageError(f"Failed atomic write for {os.path.basename(abs_path)}: {exc}") from exc
        finally:
            if tmp_path and os.path.exists(tmp_path):
                try:
                    os.remove(tmp_path)
                except OSError:
                    pass


@contextlib.contextmanager
def locked_json_file(path: str):
    """Hold the cross-process + thread lock around multi-step read-modify-write JSON updates."""
    with _cross_process_lock(path):
        yield


def is_strict_prod_mode() -> bool:
    return (
        os.environ.get("CROPVERIFY_REQUIRE_PROD_AUTH") == "1"
        or os.environ.get("CROPVERIFY_ENV", "").strip().lower() == "production"
    )


def resolve_secret_key() -> tuple[str, bool]:
    """Return (secret_key, is_ephemeral_dev_key).

    Rejects missing keys in strict production mode, and rejects explicitly supplied
    weak or short (< 24 chars) secrets in all modes without exposing the value.
    When CROPVERIFY_SECRET_KEY is unset in local dev mode, generates a secure runtime key.
    """
    raw = (os.environ.get("CROPVERIFY_SECRET_KEY") or "").strip()
    strict = is_strict_prod_mode()
    if raw:
        if len(raw) < 24 or raw.lower() in PLACEHOLDER_SECRETS:
            raise RuntimeError(
                "CROPVERIFY_SECRET_KEY must be at least 24 characters and must not use a known placeholder value."
            )
        return raw, False
    if strict:
        raise RuntimeError(
            "CROPVERIFY_SECRET_KEY must be set to a random secret (>= 24 chars) when "
            "CROPVERIFY_REQUIRE_PROD_AUTH=1 or CROPVERIFY_ENV=production."
        )
    return secrets.token_hex(32), True


def get_or_create_csrf_token(sess) -> str:
    tok = sess.get("_csrf_token")
    if not isinstance(tok, str) or len(tok) < 16:
        tok = secrets.token_urlsafe(32)
        sess["_csrf_token"] = tok
    return tok


def rotate_csrf_token(sess) -> str:
    tok = secrets.token_urlsafe(32)
    sess["_csrf_token"] = tok
    return tok


def verify_csrf_token(sess, candidate: str | None) -> bool:
    expected = sess.get("_csrf_token")
    if not isinstance(expected, str) or not isinstance(candidate, str):
        return False
    if not expected or not candidate:
        return False
    return hmac.compare_digest(expected, candidate.strip())


def mask_phone_for_log(phone: str | None) -> str:
    digits = "".join(ch for ch in str(phone or "") if ch.isdigit())
    if len(digits) <= 4:
        return "****"
    return ("*" * (len(digits) - 4)) + digits[-4:]


def login_rate_key(ip: str, identifier: str | None = None) -> str:
    """Build a non-PII composite bucket key combining client IP and hashed normalized identifier."""
    ident = (identifier or "").strip().lower()
    if not ident:
        return f"{ip}:anon"
    digest = hashlib.sha256(ident.encode("utf-8")).hexdigest()[:16]
    return f"{ip}:{digest}"


def validate_uploaded_image_bytes(data: bytes, filename: str | None = None) -> tuple[bool, str | None]:
    """Validate uploaded bytes represent a supported non-bomb image file safely across threads."""
    if not data:
        return False, "Photograph file is empty."
    if filename:
        ext = os.path.splitext(str(filename).strip().lower())[1]
        if ext and ext not in _SAFE_UPLOAD_EXTENSIONS:
            return False, "Unsupported image file extension. Upload a JPEG, PNG, or WebP photograph."

    import io
    from PIL import Image

    with _PIL_PIXELS_LOCK:
        pixel_limit = _MAX_IMAGE_PIXELS
        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = pixel_limit
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "").upper()
                if fmt not in _SAFE_IMAGE_FORMATS:
                    return False, f"Unsupported image format ({fmt or 'unknown'}). Upload a JPEG, PNG, or WebP photograph."
                w, h = img.size
                if w <= 0 or h <= 0 or (w * h) > pixel_limit:
                    return False, "Image dimensions exceed safe processing limits."
                img.verify()
            with Image.open(io.BytesIO(data)) as img2:
                img2.load()
        except Image.DecompressionBombError:
            return False, "Image resolution exceeds safe decompression limit."
        except Exception:
            return False, "File is not a readable image"
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max
    return True, None


def detect_validated_image_extension(data: bytes) -> str:
    """Return canonical file extension ('.jpg', '.png', '.webp') matching actual decoded image format."""
    if not data:
        return ".jpg"
    import io
    from PIL import Image

    with _PIL_PIXELS_LOCK:
        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = _MAX_IMAGE_PIXELS
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "").upper()
                return _FORMAT_TO_EXTENSION.get(fmt, ".jpg")
        except Exception:
            return ".jpg"
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max


class _LoginAttemptGuard:
    """Per-request login reservation handle that tracks completion and guarantees cleanup."""

    def __init__(self, limiter, checks, clear_on_success, allowed: bool, retry_after: int = 0):
        self._limiter = limiter
        self._checks = checks
        self._clear_on_success = clear_on_success
        self.allowed = allowed
        self.retry_after = retry_after
        self._finalized = not allowed

    def mark_success(self):
        if self._finalized:
            return
        self._finalized = True
        self._limiter._finish_reservation(self._checks, failed=False, clear_key=self._clear_on_success)

    def mark_failure(self):
        if self._finalized:
            return
        self._finalized = True
        self._limiter._finish_reservation(self._checks, failed=True, clear_key=None)

    def _release_on_exception(self):
        if self._finalized:
            return
        self._finalized = True
        self._limiter._finish_reservation(self._checks, failed=False, clear_key=None)


class SlidingWindowLimiter:
    """Thread-safe in-memory sliding-window rate limiter with automatic expired-bucket pruning."""

    def __init__(self):
        self._lock = threading.Lock()
        self._hits: dict[tuple[str, str], tuple[float, list[float]]] = {}
        self._inflight: dict[tuple[str, str], int] = {}

    def clear(self):
        with self._lock:
            self._hits.clear()
            self._inflight.clear()

    def clear_key(self, scope: str, key: str):
        with self._lock:
            self._hits.pop((scope, key), None)
            self._inflight.pop((scope, key), None)

    def _prune_locked(self, now: float):
        stale_keys = []
        for bkey, (win, timestamps) in self._hits.items():
            cutoff = now - win
            fresh = [ts for ts in timestamps if ts > cutoff]
            if not fresh:
                stale_keys.append(bkey)
            elif len(fresh) != len(timestamps):
                self._hits[bkey] = (win, fresh)
        for bkey in stale_keys:
            del self._hits[bkey]
        stale_inflight = [k for k, v in self._inflight.items() if v <= 0]
        for k in stale_inflight:
            del self._inflight[k]

    def bucket_count(self) -> int:
        with self._lock:
            return len(self._hits)

    def inflight_count(self, scope: str, key: str) -> int:
        with self._lock:
            return self._inflight.get((scope, key), 0)

    def _finish_reservation(self, checks, failed: bool, clear_key):
        now = time.monotonic()
        with self._lock:
            for scope, key, _max_hits, window_sec in checks:
                bkey = (scope, key)
                rem = self._inflight.get(bkey, 0) - 1
                if rem > 0:
                    self._inflight[bkey] = rem
                else:
                    self._inflight.pop(bkey, None)
                if failed:
                    cutoff = now - window_sec
                    entry = self._hits.get(bkey)
                    recent = [ts for ts in (entry[1] if entry else []) if ts > cutoff]
                    recent.append(now)
                    self._hits[bkey] = (window_sec, recent)
            if clear_key is not None:
                self._hits.pop(clear_key, None)

    @contextlib.contextmanager
    def reserve_login(self, checks: list[tuple[str, str, int, float]], clear_on_success: tuple[str, str] | None = None):
        """Atomically check limits and reserve in-flight slots without holding _lock during hashing."""
        now = time.monotonic()
        blocked_retry = 0
        with self._lock:
            if len(self._hits) >= 64:
                self._prune_locked(now)
            for scope, key, max_hits, window_sec in checks:
                bkey = (scope, key)
                cutoff = now - window_sec
                entry = self._hits.get(bkey)
                recent = [ts for ts in (entry[1] if entry else []) if ts > cutoff]
                if not recent:
                    self._hits.pop(bkey, None)
                else:
                    self._hits[bkey] = (window_sec, recent)
                inflight = self._inflight.get(bkey, 0)
                if (len(recent) + inflight) >= max_hits:
                    retry_s = max(1, int(window_sec - (now - recent[0]))) if recent else max(1, int(window_sec))
                    blocked_retry = max(blocked_retry, retry_s)
            if blocked_retry > 0:
                guard = _LoginAttemptGuard(self, checks, clear_on_success, allowed=False, retry_after=blocked_retry)
                yield guard
                return
            for scope, key, _max_hits, _window_sec in checks:
                bkey = (scope, key)
                self._inflight[bkey] = self._inflight.get(bkey, 0) + 1
            guard = _LoginAttemptGuard(self, checks, clear_on_success, allowed=True, retry_after=0)
        try:
            yield guard
        finally:
            guard._release_on_exception()

    def is_limited(self, scope: str, key: str, max_hits: int, window_sec: float) -> tuple[bool, int]:
        now = time.monotonic()
        cutoff = now - window_sec
        bucket_key = (scope, key)
        with self._lock:
            entry = self._hits.get(bucket_key)
            recent = [ts for ts in (entry[1] if entry else []) if ts > cutoff]
            if not recent:
                self._hits.pop(bucket_key, None)
                return False, 0
            self._hits[bucket_key] = (window_sec, recent)
            if (len(recent) + self._inflight.get(bucket_key, 0)) >= max_hits:
                retry_after = max(1, int(window_sec - (now - recent[0])))
                return True, retry_after
            return False, 0

    def record(self, scope: str, key: str, max_hits: int, window_sec: float) -> tuple[bool, int]:
        """Record an event; returns (allowed, retry_after_sec)."""
        now = time.monotonic()
        cutoff = now - window_sec
        bucket_key = (scope, key)
        with self._lock:
            if len(self._hits) >= 64:
                self._prune_locked(now)
            entry = self._hits.get(bucket_key)
            recent = [ts for ts in (entry[1] if entry else []) if ts > cutoff]
            if len(recent) >= max_hits:
                self._hits[bucket_key] = (window_sec, recent)
                retry_after = max(1, int(window_sec - (now - recent[0])))
                return False, retry_after
            recent.append(now)
            self._hits[bucket_key] = (window_sec, recent)
            return True, 0

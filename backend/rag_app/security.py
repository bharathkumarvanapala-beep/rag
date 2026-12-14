import base64
import hashlib
import hmac
import secrets
import time
from collections import defaultdict

from fastapi import Request

SESSION_COOKIE_NAME = "rag_session"
SESSION_TTL_SECONDS = 60 * 60 * 12  # 12 hours
MAX_LOGIN_ATTEMPTS = 8
LOGIN_WINDOW_SECONDS = 60


class LoginRateLimiter:
    """In-memory per-IP login failure limiter to deter password brute forcing."""

    def __init__(
        self,
        max_attempts: int = MAX_LOGIN_ATTEMPTS,
        window_seconds: int = LOGIN_WINDOW_SECONDS,
    ):
        self.max_attempts = max_attempts
        self.window_seconds = window_seconds
        self._failures: dict[str, list[float]] = defaultdict(list)

    def _prune(self, key: str, now: float) -> list[float]:
        cutoff = now - self.window_seconds
        recent = [ts for ts in self._failures[key] if ts > cutoff]
        if recent:
            self._failures[key] = recent
        else:
            self._failures.pop(key, None)
        return recent

    def retry_after(self, key: str) -> int:
        now = time.monotonic()
        recent = self._prune(key, now)
        if len(recent) < self.max_attempts:
            return 0
        oldest = recent[0]
        return max(1, int(self.window_seconds - (now - oldest)) + 1)

    def record_failure(self, key: str) -> None:
        now = time.monotonic()
        recent = self._prune(key, now)
        recent.append(now)
        self._failures[key] = recent

    def reset(self, key: str) -> None:
        self._failures.pop(key, None)


class AuthManager:
    """Handles password verification and HMAC-signed HttpOnly session cookies."""

    def __init__(self, settings):
        self.settings = settings
        self._secret = (
            settings.app_session_secret.encode("utf-8")
            if settings.app_session_secret
            else secrets.token_bytes(32)
        )
        self.rate_limiter = LoginRateLimiter()

    @property
    def enabled(self) -> bool:
        return self.settings.auth_enabled

    def client_key(self, request: Request) -> str:
        forwarded = request.headers.get("x-forwarded-for", "")
        if forwarded:
            return forwarded.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def verify_credentials(self, password: str, username: str | None = None) -> bool:
        if not self.enabled or not password:
            return False
        password_ok = hmac.compare_digest(password, self.settings.app_password)
        if username is not None and username != "":
            username_ok = hmac.compare_digest(username, self.settings.app_username)
            return password_ok and username_ok
        return password_ok

    def create_session_token(self) -> str:
        expires_at = int(time.time()) + SESSION_TTL_SECONDS
        nonce = secrets.token_hex(8)
        payload = f"{expires_at}.{nonce}"
        signature = hmac.new(
            self._secret, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        return f"{payload}.{signature}"

    def verify_session_token(self, token: str | None) -> bool:
        if not token or not self.enabled:
            return False
        parts = token.split(".")
        if len(parts) != 3:
            return False
        expires_str, nonce, signature = parts
        if not expires_str.isdigit() or not nonce:
            return False
        payload = f"{expires_str}.{nonce}"
        expected = hmac.new(
            self._secret, payload.encode("utf-8"), hashlib.sha256
        ).hexdigest()
        if not hmac.compare_digest(signature, expected):
            return False
        return int(expires_str) > int(time.time())

    def is_authenticated(self, request: Request) -> bool:
        if not self.enabled:
            return True
        if self.verify_session_token(request.cookies.get(SESSION_COOKIE_NAME)):
            return True
        auth_header = request.headers.get("authorization", "")
        if auth_header.startswith("Bearer "):
            token = auth_header[7:].strip()
            return bool(token) and hmac.compare_digest(token, self.settings.app_password)
        if auth_header.startswith("Basic "):
            encoded = auth_header[6:].strip()
            try:
                decoded = base64.b64decode(encoded, validate=True).decode("utf-8")
            except Exception:
                return False
            if ":" not in decoded:
                return False
            username, password = decoded.split(":", 1)
            return self.verify_credentials(password, username=username)
        return False

    @staticmethod
    def is_https_request(request: Request) -> bool:
        forwarded_proto = request.headers.get("x-forwarded-proto", "")
        if forwarded_proto:
            return forwarded_proto.split(",")[0].strip().lower() == "https"
        return request.url.scheme == "https"

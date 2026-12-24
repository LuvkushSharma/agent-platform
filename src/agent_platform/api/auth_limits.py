"""Small in-process throttle for public local account entry points."""

from collections import deque
from threading import Lock
from time import monotonic

_WINDOW_SECONDS = 60.0
_MAX_ATTEMPTS = 10
_MAX_CLIENT_BUCKETS = 10_000
_attempts: dict[str, deque[float]] = {}
_lock = Lock()


def auth_request_limited(client_id: str) -> bool:
    """Allow at most ten signup/login attempts per client in a rolling minute."""
    now = monotonic()
    with _lock:
        if len(_attempts) >= _MAX_CLIENT_BUCKETS and client_id not in _attempts:
            expired_before = now - _WINDOW_SECONDS
            for key in [key for key, values in _attempts.items() if not values or values[-1] <= expired_before]:
                _attempts.pop(key, None)
            if len(_attempts) >= _MAX_CLIENT_BUCKETS:
                return True
        bucket = _attempts.setdefault(client_id, deque())
        while bucket and bucket[0] <= now - _WINDOW_SECONDS:
            bucket.popleft()
        if len(bucket) >= _MAX_ATTEMPTS:
            return True
        bucket.append(now)
        return False

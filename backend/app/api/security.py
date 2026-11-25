"""Access-code gate and per-IP rate limit for the public live mode.

Both are off by default (local development). A single shared access code is enough for a
portfolio demo: it keeps strangers from spending the API budget. Real multi-user auth
would replace this.
"""

import hmac
import time
from collections import defaultdict, deque

from fastapi import HTTPException, Request


def client_ip(request: Request) -> str:
    # Behind Render/Vercel the real client is the first X-Forwarded-For entry.
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def check_access_code(request: Request, expected: str | None) -> None:
    if not expected:
        return
    given = request.headers.get("x-access-code", "")
    # compare_digest: constant-time, so the code cannot be guessed via response timing.
    if not hmac.compare_digest(given.encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="invalid access code")


class RateLimiter:
    """Sliding window: at most `limit` hits per `window_s` per key. limit=0 disables it.

    In-memory, so it is per process — fine for one small instance. Several instances
    would need a shared store such as Redis.
    """

    def __init__(self, limit: int, window_s: float = 3600.0):
        self.limit = limit
        self.window_s = window_s
        self._hits: dict[str, deque[float]] = defaultdict(deque)

    def hit(self, key: str, now: float | None = None) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic() if now is None else now
        hits = self._hits[key]
        while hits and now - hits[0] >= self.window_s:
            hits.popleft()
        if len(hits) >= self.limit:
            return False
        hits.append(now)
        return True

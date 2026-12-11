"""Polite HTTP for public APIs: one rate limiter per host, retries with back-off, stdlib only."""

from __future__ import annotations

import http.client
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable
from typing import Any

USER_AGENT = "coach-rag/0.3 (research prototype; +https://github.com/simonecarduccii/coach-rag)"
RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class HttpError(RuntimeError):
    """Raised when a request still fails after all retries."""


class RateLimiter:
    """Guarantees at least ``min_interval`` seconds between consecutive calls."""

    def __init__(
        self,
        min_interval: float,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.min_interval = min_interval
        self._clock, self._sleep = clock, sleep
        self._last: float | None = None

    def wait(self) -> None:
        """Block until the next call is allowed."""
        now = self._clock()
        if self._last is not None:
            delay = self._last + self.min_interval - now
            if delay > 0:
                self._sleep(delay)
                now += delay
        self._last = now


class Client:
    """GET/POST with a shared rate limit, retries on 429/5xx/network errors."""

    def __init__(
        self,
        min_interval: float,
        retries: int = 4,
        timeout: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        opener: Callable[..., Any] | None = None,
    ) -> None:
        self.limiter = RateLimiter(min_interval, sleep=sleep)
        self.retries, self.timeout, self._sleep = retries, timeout, sleep
        self._open = opener or urllib.request.urlopen

    def request(self, url: str, params: dict[str, str] | None = None, post: bool = False) -> bytes:
        """Return the response body; ``post`` sends ``params`` form-encoded in the body."""
        query = urllib.parse.urlencode(params or {})
        if post:
            req = urllib.request.Request(url, data=query.encode(), method="POST")
        else:
            req = urllib.request.Request(f"{url}?{query}" if query else url)
        req.add_header("User-Agent", USER_AGENT)
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            try:
                with self._open(req, timeout=self.timeout) as resp:
                    return bytes(resp.read())
            except urllib.error.HTTPError as exc:
                if exc.code not in RETRY_STATUS:
                    raise HttpError(f"{url}: HTTP {exc.code}") from exc
                last = exc
            except (urllib.error.URLError, TimeoutError, OSError, http.client.HTTPException) as exc:
                last = exc
            if attempt < self.retries:
                self._sleep(min(60.0, 2.0 ** (attempt + 1)))
        raise HttpError(f"{url}: failed after {self.retries + 1} attempts: {last}")

    def get_json(self, url: str, params: dict[str, str] | None = None) -> Any:
        """GET and decode JSON."""
        try:
            return json.loads(self.request(url, params))
        except json.JSONDecodeError as exc:
            raise HttpError(f"{url}: invalid JSON: {exc}") from exc

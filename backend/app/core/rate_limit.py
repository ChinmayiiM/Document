"""Configurable thread-safe in-memory per-IP API rate limiting for single-instance deploys.

Note:
    Rate-limit counters are stored in process memory for a single Uvicorn worker/instance
    and reset on container restart. Multi-instance horizontal scaling would require a
    shared store such as Redis.
"""

from __future__ import annotations

import ipaddress
import logging
import math
import re
import threading
import time
from collections import deque
from dataclasses import dataclass

from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.requests import Request
from starlette.responses import JSONResponse, Response

from app.core.config import Settings
from app.schemas.common import ErrorResponse

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class RateLimitRule:
    """Route-specific rate limit rule."""

    bucket: str
    method: str
    path_pattern: re.Pattern[str]
    limit: int
    window_seconds: int


@dataclass(frozen=True, slots=True)
class RateLimitDecision:
    """Outcome of a rate-limit evaluation."""

    allowed: bool
    limit: int
    remaining: int
    retry_after_seconds: int
    window_seconds: int


class InMemorySlidingWindowRateLimiter:
    """Thread-safe sliding-window rate limiter keyed by (bucket, client_ip)."""

    def __init__(self, *, max_tracked_keys: int = 10_000) -> None:
        self._max_tracked_keys = max(100, max_tracked_keys)
        self._buckets: dict[tuple[str, str], deque[float]] = {}
        self._lock = threading.Lock()

    def check(
        self,
        *,
        bucket: str,
        client_ip: str,
        limit: int,
        window_seconds: int,
        now: float | None = None,
    ) -> RateLimitDecision:
        """Record a request if within limit, or return retry-after when exceeded."""
        current_time = time.monotonic() if now is None else now
        cutoff = current_time - window_seconds
        key = (bucket, client_ip)

        with self._lock:
            timestamps = self._buckets.get(key)
            if timestamps is None:
                if len(self._buckets) >= self._max_tracked_keys:
                    self._evict_stale(cutoff)
                timestamps = deque()
                self._buckets[key] = timestamps

            while timestamps and timestamps[0] <= cutoff:
                timestamps.popleft()

            if len(timestamps) >= limit:
                oldest = timestamps[0]
                retry_after = max(1, math.ceil((oldest + window_seconds) - current_time))
                return RateLimitDecision(
                    allowed=False,
                    limit=limit,
                    remaining=0,
                    retry_after_seconds=retry_after,
                    window_seconds=window_seconds,
                )

            timestamps.append(current_time)
            remaining = max(0, limit - len(timestamps))
            return RateLimitDecision(
                allowed=True,
                limit=limit,
                remaining=remaining,
                retry_after_seconds=0,
                window_seconds=window_seconds,
            )

    def _evict_stale(self, cutoff: float) -> None:
        """Remove empty/stale entries to bound memory under IP churn."""
        stale_keys = [
            key
            for key, timestamps in self._buckets.items()
            if not timestamps or timestamps[-1] <= cutoff
        ]
        for key in stale_keys:
            del self._buckets[key]
        if len(self._buckets) >= self._max_tracked_keys:
            # Drop the oldest inserted key as a final bound.
            first_key = next(iter(self._buckets))
            del self._buckets[first_key]

    def reset(self) -> None:
        """Clear all tracked rate-limit state (useful in tests)."""
        with self._lock:
            self._buckets.clear()


def _parse_valid_ip(candidate: str) -> str | None:
    """Parse and normalize an IPv4/IPv6 string (stripping optional port), or return None."""
    cleaned = candidate.strip()
    if not cleaned:
        return None
    if cleaned.startswith("[") and "]" in cleaned:
        cleaned = cleaned[1 : cleaned.index("]")]
    elif cleaned.count(":") == 1:
        host_part, port_part = cleaned.rsplit(":", 1)
        if port_part.isdigit():
            cleaned = host_part
    try:
        return str(ipaddress.ip_address(cleaned))
    except ValueError:
        return None


def extract_client_ip(
    request: Request,
    *,
    trust_proxy_headers: bool,
    trusted_proxy_hops: int = 1,
) -> str:
    """Extract the client IP address safely without permitting X-Forwarded-For spoofing.

    When `trust_proxy_headers` is False, `X-Forwarded-For` is ignored completely and
    `request.client.host` is always returned.

    When `trust_proxy_headers` is True (e.g., behind Render's reverse proxy), the proxy
    appends the real connecting client IP to the right of `X-Forwarded-For`. Selecting
    the valid IP `trusted_proxy_hops` positions from the right prevents clients from
    bypassing rate limits by prepending arbitrary spoofed IPs on the left. Malformed
    header entries are ignored and fall back safely to `request.client.host`.
    """
    direct_host = request.client.host if request.client and request.client.host else "unknown"
    if not trust_proxy_headers:
        return direct_host

    xff = request.headers.get("x-forwarded-for", "").strip()
    if not xff:
        return direct_host

    valid_ips: list[str] = []
    for raw_part in xff.split(","):
        parsed = _parse_valid_ip(raw_part)
        if parsed is not None:
            valid_ips.append(parsed)
    if not valid_ips:
        return direct_host

    hops = max(1, trusted_proxy_hops)
    index = max(0, len(valid_ips) - hops)
    return valid_ips[index]


class UploadContentLengthLimitMiddleware(BaseHTTPMiddleware):
    """Reject obviously oversized document uploads before multipart body buffering."""

    _MULTIPART_OVERHEAD_BYTES = 1 * 1024 * 1024  # 1 MiB margin for multipart headers/boundaries

    def __init__(self, app, *, settings: Settings) -> None:
        super().__init__(app)
        self.settings = settings
        prefix = re.escape(settings.api_v1_prefix)
        self._upload_pattern = re.compile(rf"^{prefix}/documents/upload/?$")

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if request.method.upper() == "POST" and self._upload_pattern.match(request.url.path):
            raw_length = request.headers.get("content-length")
            if raw_length is not None:
                try:
                    content_length = int(raw_length)
                except ValueError:
                    content_length = -1
                max_allowed = self.settings.max_upload_size_bytes + self._MULTIPART_OVERHEAD_BYTES
                if content_length > max_allowed:
                    payload = ErrorResponse(
                        error_code="payload_too_large",
                        message=(
                            f"Uploaded file exceeds the maximum allowed size of "
                            f"{self.settings.effective_max_upload_size_mb} MB."
                        ),
                    )
                    return JSONResponse(status_code=413, content=payload.model_dump())
        return await call_next(request)


def build_rate_limit_rules(settings: Settings) -> list[RateLimitRule]:
    """Build exact route-matching rate-limit rules from application settings."""
    prefix = re.escape(settings.api_v1_prefix)
    window = settings.rate_limit_window_seconds
    return [
        RateLimitRule(
            bucket="answers",
            method="POST",
            path_pattern=re.compile(rf"^{prefix}/answers/?$"),
            limit=settings.effective_rate_limit_answers_per_minute,
            window_seconds=window,
        ),
        RateLimitRule(
            bucket="conversation_messages",
            method="POST",
            path_pattern=re.compile(rf"^{prefix}/conversations/[^/]+/messages/?$"),
            limit=settings.effective_rate_limit_messages_per_minute,
            window_seconds=window,
        ),
        RateLimitRule(
            bucket="document_upload",
            method="POST",
            path_pattern=re.compile(rf"^{prefix}/documents/upload/?$"),
            limit=settings.effective_rate_limit_uploads_per_minute,
            window_seconds=window,
        ),
        RateLimitRule(
            bucket="document_reindex",
            method="POST",
            path_pattern=re.compile(rf"^{prefix}/documents/[^/]+/reindex/?$"),
            limit=settings.effective_rate_limit_reindex_per_minute,
            window_seconds=window,
        ),
    ]


class RateLimitMiddleware(BaseHTTPMiddleware):
    """Per-IP sliding-window rate-limiting middleware for high-cost API endpoints."""

    def __init__(
        self,
        app,
        *,
        settings: Settings,
        limiter: InMemorySlidingWindowRateLimiter | None = None,
    ) -> None:
        super().__init__(app)
        self.settings = settings
        self.limiter = limiter or InMemorySlidingWindowRateLimiter()
        self.rules = build_rate_limit_rules(settings)

    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        if not self.settings.effective_rate_limit_enabled:
            return await call_next(request)

        method = request.method.upper()
        path = request.url.path

        matched_rule: RateLimitRule | None = None
        for rule in self.rules:
            if rule.method == method and rule.path_pattern.match(path):
                matched_rule = rule
                break

        if matched_rule is None:
            return await call_next(request)

        client_ip = extract_client_ip(
            request,
            trust_proxy_headers=self.settings.trust_proxy_headers,
            trusted_proxy_hops=self.settings.trusted_proxy_hops,
        )
        decision = self.limiter.check(
            bucket=matched_rule.bucket,
            client_ip=client_ip,
            limit=matched_rule.limit,
            window_seconds=matched_rule.window_seconds,
        )

        if not decision.allowed:
            logger.warning(
                "Rate limit exceeded (bucket=%s, limit=%d/%ds).",
                matched_rule.bucket,
                decision.limit,
                decision.window_seconds,
            )
            payload = ErrorResponse(
                error_code="rate_limit_exceeded",
                message="Rate limit exceeded. Please try again later.",
                details={
                    "limit": decision.limit,
                    "window_seconds": decision.window_seconds,
                    "retry_after_seconds": decision.retry_after_seconds,
                },
            )
            return JSONResponse(
                status_code=429,
                content=payload.model_dump(),
                headers={
                    "Retry-After": str(decision.retry_after_seconds),
                    "X-RateLimit-Limit": str(decision.limit),
                    "X-RateLimit-Remaining": "0",
                },
            )

        response = await call_next(request)
        response.headers["X-RateLimit-Limit"] = str(decision.limit)
        response.headers["X-RateLimit-Remaining"] = str(decision.remaining)
        return response

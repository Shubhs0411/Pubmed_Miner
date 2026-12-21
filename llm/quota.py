# llm/quota.py - Shared helpers for provider rate limits and quota errors.
#
# Why this exists: a 13-paper batch was dying partway through. Every paper is
# 1-4 LLM calls (one per chunk), and the Gemini free tier caps requests per
# minute AND per day. The old code never retried a 429, so one per-minute
# limit hit killed the whole paper, and once the daily cap was reached every
# remaining paper failed one after another.
#
# This module tells the two cases apart:
#   * per-minute limit / transient server error -> wait and retry
#   * per-day quota exhausted                   -> stop the batch cleanly,
#                                                  keep finished papers

from __future__ import annotations

import re
import threading
from typing import Optional


class QuotaExhaustedError(RuntimeError):
    """Raised when a provider's daily quota is used up. Retrying won't help today."""

    quota_exhausted = True


_RETRY_IN_RE = re.compile(r"retry in\s+([\d.]+)\s*s", re.IGNORECASE)
_RETRY_DELAY_RE = re.compile(r"retry_delay\s*\{\s*seconds:\s*(\d+)", re.IGNORECASE)


def _status_code(exc: BaseException) -> Optional[int]:
    code = getattr(exc, "code", None)
    if isinstance(code, int):
        return code
    # google.api_core exceptions expose an int via .code; some wrap grpc codes
    try:
        return int(code)  # type: ignore[arg-type]
    except Exception:
        pass
    m = re.match(r"\s*(\d{3})\b", str(exc))
    return int(m.group(1)) if m else None


def is_rate_limit_error(exc: BaseException) -> bool:
    name = type(exc).__name__
    msg = str(exc)
    return (
        name in {"ResourceExhausted", "TooManyRequests", "RateLimitError"}
        or _status_code(exc) == 429
        or "RESOURCE_EXHAUSTED" in msg
        or "exceeded your current quota" in msg.lower()
    )


def is_daily_quota_error(exc: BaseException) -> bool:
    """True when the 429 is a per-day quota (no point retrying until reset)."""
    if not is_rate_limit_error(exc):
        return False
    msg = str(exc)
    return bool(re.search(r"PerDay|per[_ ]day|requests_per_day|daily", msg, re.IGNORECASE))


def is_transient_error(exc: BaseException) -> bool:
    """Server-side hiccups worth retrying (overloaded, timeout, 5xx)."""
    name = type(exc).__name__
    if name in {"ServiceUnavailable", "InternalServerError", "DeadlineExceeded", "GatewayTimeout"}:
        return True
    code = _status_code(exc)
    return code in {500, 502, 503, 504}


def retry_delay_seconds(exc: BaseException) -> Optional[float]:
    """Use the delay the API asks for, when it tells us one."""
    msg = str(exc)
    for rx in (_RETRY_IN_RE, _RETRY_DELAY_RE):
        m = rx.search(msg)
        if m:
            try:
                return float(m.group(1))
            except ValueError:
                pass
    return None


class UsageCounter:
    """Thread-safe running totals so each batch can report what it cost."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with getattr(self, "_lock", threading.Lock()):
            self.calls = 0
            self.retries = 0
            self.input_tokens = 0
            self.output_tokens = 0
            self.truncated_outputs = 0

    def add(self, *, calls: int = 0, retries: int = 0, input_tokens: int = 0,
            output_tokens: int = 0, truncated_outputs: int = 0) -> None:
        with self._lock:
            self.calls += calls
            self.retries += retries
            self.input_tokens += input_tokens
            self.output_tokens += output_tokens
            self.truncated_outputs += truncated_outputs

    def snapshot(self) -> dict:
        with self._lock:
            return {
                "calls": self.calls,
                "retries": self.retries,
                "input_tokens": self.input_tokens,
                "output_tokens": self.output_tokens,
                "truncated_outputs": self.truncated_outputs,
            }


__all__ = [
    "QuotaExhaustedError",
    "UsageCounter",
    "is_rate_limit_error",
    "is_daily_quota_error",
    "is_transient_error",
    "retry_delay_seconds",
]

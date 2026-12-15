"""Small helpers for session-isolated UI feedback and processing caches."""

from __future__ import annotations

from collections.abc import Callable, MutableMapping
from typing import TypeVar

T = TypeVar("T")


def upload_dataset_key(fingerprint: str, sheet_name: str | None) -> str:
    """Distinguish workbook worksheets while keeping uploaded data session-local."""
    return f"upload:{fingerprint}:{sheet_name or 'default'}"


def session_cached_load(
    session_state: MutableMapping[str, object], cache_slot: str, cache_key: str,
    loader: Callable[[], T],
) -> tuple[T, bool]:
    """Cache one computed value in the caller's session and report cache misses."""
    cached = session_state.get(cache_slot)
    if isinstance(cached, dict) and cached.get("key") == cache_key:
        return cached["value"], False  # type: ignore[return-value]
    value = loader()
    session_state[cache_slot] = {"key": cache_key, "value": value}
    return value, True

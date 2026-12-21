"""Bounded daemon-thread HTTP GET helper with per-request and wall-clock caps."""
from __future__ import annotations

import threading
from typing import Any, Callable
import requests

# Bound concurrent hung daemon HTTP threads so repeated timeouts cannot pile up.
_MAX_INFLIGHT_HTTP = threading.BoundedSemaphore(8)


def get_capped(
    url: str,
    *,
    params: dict[str, Any] | None = None,
    headers: dict[str, str] | None = None,
    timeout: tuple[float, float] = (3.0, 5.0),
    max_wall: float = 4.5,
    requester: Callable[..., requests.Response] | None = None,
) -> requests.Response:
    """Run an HTTP GET in a bounded daemon thread with strict wall-clock cap across DNS IPs."""
    if not _MAX_INFLIGHT_HTTP.acquire(timeout=0.5):
        raise TimeoutError(f"HTTP worker limit reached before requesting {url}")

    fn = requester or requests.get
    result: dict[str, Any] = {}
    done = threading.Event()

    def _worker() -> None:
        try:
            resp = fn(url, params=params, headers=headers, timeout=timeout)
            resp.raise_for_status()
            result["resp"] = resp
        except Exception as exc:
            result["err"] = exc
        finally:
            _MAX_INFLIGHT_HTTP.release()
            done.set()

    threading.Thread(target=_worker, daemon=True).start()
    if not done.wait(max_wall):
        raise TimeoutError(f"Request to {url} exceeded {max_wall}s wall-clock cap")
    if "err" in result:
        raise result["err"]
    return result["resp"]

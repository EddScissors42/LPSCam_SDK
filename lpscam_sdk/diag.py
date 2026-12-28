"""
Lightweight injectable diagnostics for LPSCam SDK.
Supports throttling noisy 60 Hz stream messages and forwarding logs to optional UI/file sinks.
"""
from __future__ import annotations

import threading
import time
from typing import Callable, Optional

LogSink = Callable[[str, str], None]

_lock = threading.Lock()
_sink: Optional[LogSink] = None
_last_logged: dict[str, float] = {}


def set_log_sink(sink: Optional[LogSink]) -> None:
    """Registers (or clears) a callback receiving `(level, message)` for SDK diagnostic events."""
    global _sink
    with _lock:
        _sink = sink


def ps4_log(level: str, message: str, key: Optional[str] = None, interval_s: float = 5.0) -> None:
    """Prints `message` and forwards it to the configured sink (throttled when `key` is given)."""
    now = time.monotonic()
    with _lock:
        if key:
            prev = _last_logged.get(key)
            if prev is not None and (now - prev) < float(interval_s):
                return
            _last_logged[key] = now
        sink = _sink

    print(message)
    if sink is not None:
        try:
            sink(str(level).upper(), str(message))
        except Exception:
            pass


__all__ = ["LogSink", "ps4_log", "set_log_sink"]

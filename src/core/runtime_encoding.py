"""Runtime helpers for consistent UTF-8 behavior across entry points."""

from __future__ import annotations

import os
import sys


def configure_utf8_runtime() -> None:
    """Best-effort UTF-8 configuration for Windows console/subprocess usage."""
    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")

    if sys.platform != "win32":
        return

    for stream_name in ("stdin", "stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is None or not hasattr(stream, "reconfigure"):
            continue

        kwargs = {"encoding": "utf-8"}
        if stream_name != "stdin":
            kwargs["errors"] = "replace"

        try:
            stream.reconfigure(**kwargs)
        except Exception:
            continue

"""Convenience launcher for the RAGNexus Dashboard.

Usage::

    python scripts/start_dashboard.py
    python scripts/start_dashboard.py --port 8502
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.core.runtime_encoding import configure_utf8_runtime


configure_utf8_runtime()


def _is_port_available(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        return sock.connect_ex((host, port)) != 0


def _find_available_port(host: str, start_port: int, max_tries: int = 20) -> int | None:
    for port in range(start_port, start_port + max_tries):
        if _is_port_available(host, port):
            return port
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Start the RAGNexus Dashboard")
    parser.add_argument("--port", type=int, default=8501, help="Port to serve the dashboard on")
    parser.add_argument("--host", type=str, default="localhost", help="Host to bind to")
    parser.add_argument(
        "--strict-port",
        action="store_true",
        help="Fail instead of automatically selecting the next available port",
    )
    args = parser.parse_args()

    app_path = PROJECT_ROOT / "src" / "observability" / "dashboard" / "app.py"
    if not app_path.exists():
        print(f"Error: Dashboard app not found at {app_path}")
        sys.exit(1)

    port = args.port
    if not _is_port_available(args.host, port):
        if args.strict_port:
            print(
                f"Error: Port {port} is already in use on {args.host}. "
                "Close the existing process or rerun with a different --port."
            )
            sys.exit(1)

        fallback_port = _find_available_port(args.host, port + 1)
        if fallback_port is None:
            print(
                f"Error: Port {port} is in use and no free port was found in the next 20 candidates."
            )
            sys.exit(1)

        print(f"Port {port} is already in use on {args.host}, switching to {fallback_port}.")
        port = fallback_port

    cmd = [
        sys.executable, "-m", "streamlit", "run",
        str(app_path),
        "--server.port", str(port),
        "--server.address", args.host,
    ]
    print(f"Starting Dashboard: {' '.join(cmd)}")
    env = os.environ.copy()
    env.setdefault("PYTHONUTF8", "1")
    env.setdefault("PYTHONIOENCODING", "utf-8")
    result = subprocess.run(cmd, env=env)
    sys.exit(result.returncode)


if __name__ == "__main__":
    main()

"""
MCP Server Layer - Interface layer for MCP protocol.

This package contains the MCP Server implementation that exposes
tools via JSON-RPC 2.0 over Stdio Transport.
"""

from .server import main, run_stdio_server, run_stdio_server_async

__all__ = ["main", "run_stdio_server", "run_stdio_server_async"]

"""Entrypoint for this MCP server."""

import logging
import os

from src.security.mcp_auth import build_auth_middleware

from rfi_ingesting_mcp import mcp


class _SuppressSSEWriterFilter(logging.Filter):
    """Suppress benign 'Error in standalone SSE writer' from MCP SDK.

    The MCP Python SDK logs ClosedResourceError when a client disconnects
    before the SSE writer loop reads the next event. All requests succeed;
    the error is a harmless race condition in streamable_http.py.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        if "standalone SSE writer" in record.getMessage():
            return False
        return True


logging.getLogger("mcp.server.streamable_http").addFilter(_SuppressSSEWriterFilter())

# AgentOS platform authentication: every tool call must present a valid
# platform session (`login-token` header -> Redis session -> RS256 JWT ->
# role gate: Super Admin / Admin / Pro code developer). Installed HERE, in the
# deterministic entrypoint, so it applies no matter what the generated server
# module contains — and there is no configuration that removes it. A server
# missing its JWT public key or Redis credentials starts and denies every
# call (fail closed) rather than serving tools anonymously.
mcp.add_middleware(build_auth_middleware("rfi-ingesting"))

if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=os.getenv("MCP_HOST", "0.0.0.0"),
        port=int(os.getenv("MCP_PORT", "8080")),
    )

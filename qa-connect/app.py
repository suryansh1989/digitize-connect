"""Entrypoint for this MCP server."""

import logging
import os

from src.security.mcp_auth import build_auth_middleware

from rfi_qa_mcp import mcp


class _SuppressSSEWriterFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        if "standalone SSE writer" in record.getMessage():
            return False
        return True


logging.getLogger("mcp.server.streamable_http").addFilter(_SuppressSSEWriterFilter())

mcp.add_middleware(build_auth_middleware("rfi-qa"))

if __name__ == "__main__":
    mcp.run(
        transport="http",
        host=os.getenv("MCP_HOST", "0.0.0.0"),
        port=int(os.getenv("MCP_PORT", "8080")),
    )

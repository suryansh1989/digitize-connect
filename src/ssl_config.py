"""SSL context for outbound HTTPS requests.

Builds a context that trusts:
  1. System CA store (/etc/ssl/certs on Debian, updated by update-ca-certificates)
  2. certifi's CA bundle (ships with httpx)
  3. Any file pointed to by SSL_CERT_FILE or EXTRA_CA_CERTS env vars

This lets corporate TLS-intercepting proxies work when their root CA is
added to the container's system store or supplied via environment variable,
while keeping SSL verification fully enabled.
"""

from __future__ import annotations

import logging
import os
import ssl
from functools import lru_cache

import certifi

log = logging.getLogger(__name__)

_SYSTEM_CA_PATHS = (
    "/etc/ssl/certs/ca-certificates.crt",
    "/etc/pki/tls/certs/ca-bundle.crt",
)


@lru_cache(maxsize=1)
def ssl_context() -> ssl.SSLContext:
    ctx = ssl.create_default_context()

    try:
        ctx.load_verify_locations(certifi.where())
    except ssl.SSLError:
        log.debug("certifi CA bundle already loaded or empty; skipping")

    for path in _SYSTEM_CA_PATHS:
        if os.path.isfile(path):
            try:
                ctx.load_verify_locations(path)
            except ssl.SSLError:
                log.debug("system CA %s already loaded; skipping", path)
            break

    custom = os.environ.get("SSL_CERT_FILE", "")
    if custom and os.path.isfile(custom):
        try:
            ctx.load_verify_locations(custom)
            log.info("loaded custom CA bundle from SSL_CERT_FILE=%s", custom)
        except ssl.SSLError as exc:
            log.warning("SSL_CERT_FILE=%s failed to load: %s", custom, exc)

    extras = os.environ.get("EXTRA_CA_CERTS", "")
    if extras:
        for entry in extras.split(os.pathsep):
            entry = entry.strip()
            if entry and os.path.isfile(entry):
                try:
                    ctx.load_verify_locations(entry)
                    log.info("loaded extra CA cert from %s", entry)
                except ssl.SSLError as exc:
                    log.warning("EXTRA_CA_CERTS entry %s failed: %s", entry, exc)

    return ctx

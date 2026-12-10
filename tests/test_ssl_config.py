"""Tests for src/ssl_config.py — SSL context builder."""

from __future__ import annotations

import os
import ssl
from unittest.mock import patch

import pytest

from src.ssl_config import ssl_context


class TestSslContext:

    def setup_method(self) -> None:
        ssl_context.cache_clear()

    def test_returns_ssl_context(self) -> None:
        ctx = ssl_context()
        assert isinstance(ctx, ssl.SSLContext)

    def test_verification_enabled(self) -> None:
        ctx = ssl_context()
        assert ctx.verify_mode == ssl.CERT_REQUIRED
        assert ctx.check_hostname is True

    def test_cached(self) -> None:
        ctx1 = ssl_context()
        ctx2 = ssl_context()
        assert ctx1 is ctx2

    def test_ssl_cert_file_loaded(self, tmp_path) -> None:
        ssl_context.cache_clear()
        cert_file = tmp_path / "custom-ca.crt"
        cert_file.write_text("")
        with patch.dict(os.environ, {"SSL_CERT_FILE": str(cert_file)}):
            ssl_context.cache_clear()
            ctx = ssl_context()
            assert isinstance(ctx, ssl.SSLContext)

    def test_extra_ca_certs_loaded(self, tmp_path) -> None:
        ssl_context.cache_clear()
        cert_file = tmp_path / "extra.crt"
        cert_file.write_text("")
        sep = os.pathsep
        with patch.dict(os.environ, {"EXTRA_CA_CERTS": str(cert_file)}):
            ssl_context.cache_clear()
            ctx = ssl_context()
            assert isinstance(ctx, ssl.SSLContext)

    def test_missing_ssl_cert_file_ignored(self) -> None:
        ssl_context.cache_clear()
        with patch.dict(os.environ, {"SSL_CERT_FILE": "/nonexistent/ca.crt"}):
            ssl_context.cache_clear()
            ctx = ssl_context()
            assert isinstance(ctx, ssl.SSLContext)

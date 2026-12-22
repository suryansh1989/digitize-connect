"""Service-layer unit tests for RfiQaService with mocked Azure dependencies."""

from __future__ import annotations

import json
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from src.service import RfiQaService


@pytest.fixture
def svc() -> RfiQaService:
    return RfiQaService()


class TestUtilities:
    def test_normalize_endpoint(self, svc: RfiQaService) -> None:
        assert svc._normalize_endpoint("https://example.com/") == "https://example.com"

    def test_normalize_endpoint_invalid(self, svc: RfiQaService) -> None:
        with pytest.raises(ValueError):
            svc._normalize_endpoint("not-a-url")

    def test_require_non_empty(self, svc: RfiQaService) -> None:
        assert svc._require_non_empty("hello", "fail") == "hello"

    def test_require_non_empty_raises(self, svc: RfiQaService) -> None:
        with pytest.raises(ValueError):
            svc._require_non_empty("", "empty")

    def test_clamp_int(self, svc: RfiQaService) -> None:
        assert svc._clamp_int(5, 1, 10, 7) == 5
        assert svc._clamp_int(0, 1, 10, 7) == 1
        assert svc._clamp_int(99, 1, 10, 7) == 10
        assert svc._clamp_int("bad", 1, 10, 7) == 7

    def test_resolve_embeddings_url(self, svc: RfiQaService) -> None:
        url = svc._resolve_embeddings_url("https://apim.example.com/openai/embeddings")
        assert "api-version" in url

    def test_resolve_embeddings_url_keeps_existing_version(self, svc: RfiQaService) -> None:
        url = svc._resolve_embeddings_url(
            "https://apim.example.com/openai/embeddings?api-version=2024-06-01"
        )
        assert url.count("api-version") == 1

    def test_resolve_chat_url(self, svc: RfiQaService) -> None:
        url = svc._resolve_chat_url("https://apim.example.com/openai/chat/completions")
        assert "api-version" in url


class TestShaping:
    def test_shape_search_results_concise(self, svc: RfiQaService) -> None:
        results = [
            {
                "@search.score": 0.95,
                "chunk_id": "c1",
                "title": "Test Doc",
                "text": "Some text content",
            }
        ]
        shaped = svc._shape_search_results(results, "concise")
        assert len(shaped) == 1
        assert shaped[0]["id"] == "c1"
        assert "text_preview" in shaped[0]

    def test_shape_search_results_detailed(self, svc: RfiQaService) -> None:
        results = [
            {
                "@search.score": 0.95,
                "chunk_id": "c1",
                "title": "Test Doc",
                "text": "Some text content",
                "embedding": [0.1, 0.2],
            }
        ]
        shaped = svc._shape_search_results(results, "detailed")
        assert len(shaped) == 1
        assert "text" in shaped[0]
        meta = shaped[0].get("metadata", {})
        assert "embedding" not in meta

    def test_build_context(self, svc: RfiQaService) -> None:
        results = [
            {"title": "Doc A", "text": "Content A"},
            {"title": "Doc B", "text": "Content B"},
        ]
        context = svc._build_context(results)
        assert "Doc A" in context
        assert "Doc B" in context
        assert "---" in context

    def test_build_context_empty(self, svc: RfiQaService) -> None:
        context = svc._build_context([])
        assert "No relevant documents" in context

    def test_extract_sources(self, svc: RfiQaService) -> None:
        results = [
            {"chunk_id": "c1", "title": "Doc", "@search.score": 0.9},
        ]
        sources = svc._extract_sources(results)
        assert len(sources) == 1
        assert sources[0]["id"] == "c1"

    def test_shape_document_concise(self, svc: RfiQaService) -> None:
        doc = {"chunk_id": "c1", "title": "Test", "text": "Content"}
        shaped = svc._shape_document(doc, "concise")
        assert "text_preview" in shaped

    def test_shape_document_detailed(self, svc: RfiQaService) -> None:
        doc = {"chunk_id": "c1", "title": "Test", "text": "Content", "embedding": []}
        shaped = svc._shape_document(doc, "detailed")
        assert "text" in shaped


def _mock_response(status: int, body: dict) -> httpx.Response:
    resp = MagicMock(spec=httpx.Response)
    resp.status_code = status
    resp.json.return_value = body
    resp.text = json.dumps(body)
    return resp


class TestEntraToken:
    @pytest.mark.asyncio
    async def test_get_entra_token_success(self, svc: RfiQaService) -> None:
        mock_resp = _mock_response(200, {"access_token": "test-token-123"})
        with patch("src.service.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            token = await svc._get_entra_token("tenant", "client", "secret", 30)
            assert token == "test-token-123"

    @pytest.mark.asyncio
    async def test_get_entra_token_failure(self, svc: RfiQaService) -> None:
        mock_resp = _mock_response(401, {"error": "invalid_client"})
        with patch("src.service.httpx.AsyncClient") as mock_client_cls:
            mock_client = AsyncMock()
            mock_client.post.return_value = mock_resp
            mock_client.__aenter__ = AsyncMock(return_value=mock_client)
            mock_client.__aexit__ = AsyncMock(return_value=False)
            mock_client_cls.return_value = mock_client

            with pytest.raises(PermissionError):
                await svc._get_entra_token("tenant", "client", "secret", 30)


class TestErrorHandlers:
    def test_raise_for_embedding_401(self, svc: RfiQaService) -> None:
        resp = _mock_response(401, {})
        with pytest.raises(PermissionError):
            svc._raise_for_embedding_response(resp)

    def test_raise_for_embedding_404(self, svc: RfiQaService) -> None:
        resp = _mock_response(404, {})
        with pytest.raises(FileNotFoundError):
            svc._raise_for_embedding_response(resp)

    def test_raise_for_embedding_429(self, svc: RfiQaService) -> None:
        resp = _mock_response(429, {})
        with pytest.raises(RuntimeError, match="rate limit"):
            svc._raise_for_embedding_response(resp)

    def test_raise_for_chat_401(self, svc: RfiQaService) -> None:
        resp = _mock_response(401, {})
        with pytest.raises(PermissionError):
            svc._raise_for_chat_response(resp)

    def test_raise_for_chat_429(self, svc: RfiQaService) -> None:
        resp = _mock_response(429, {})
        with pytest.raises(RuntimeError, match="rate limit"):
            svc._raise_for_chat_response(resp)

    def test_raise_for_search(self, svc: RfiQaService) -> None:
        resp = _mock_response(500, {"error": {"message": "internal"}})
        with pytest.raises(RuntimeError, match="Search"):
            svc._raise_for_search_response(resp)


class TestCursor:
    def test_encode_decode_roundtrip(self, svc: RfiQaService) -> None:
        state = {"skip": 50, "index": "test"}
        encoded = svc._encode_cursor(state)
        decoded = svc._decode_cursor(encoded)
        assert decoded["skip"] == 50
        assert decoded["index"] == "test"

    def test_decode_empty(self, svc: RfiQaService) -> None:
        assert svc._decode_cursor("") == {}

    def test_decode_invalid(self, svc: RfiQaService) -> None:
        with pytest.raises(ValueError):
            svc._decode_cursor("not-valid-base64!!!")

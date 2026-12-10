"""Tool adapter tests for the rfi-ingesting MCP server.

These tests mock the service layer only: no Azure network calls, credentials, or
live datasource configuration are required.
"""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from typing import Any
from unittest.mock import AsyncMock

from pydantic import SecretStr

import rfi_ingesting_mcp


def _accepted_kwargs(
    tool: Callable[..., Awaitable[dict[str, Any]]],
    **overrides: Any,
) -> dict[str, Any]:
    """Return test kwargs accepted by a tool's current signature."""
    values: dict[str, Any] = {
        "document_intelligence_endpoint": "https://example.cognitiveservices.azure.com",
        "document_intelligence_key": SecretStr("secret-key"),
        "chunk_store_container_url": "https://storage.example/container",
        "chunk_store_sas_token": SecretStr("sas-token"),
        "document_model_id": "prebuilt-layout",
        "document_intelligence_api_version": "2024-11-30",
        "chunk_store_prefix": "rfi-digitize",
        "resource_type": "chunks",
        "resource_id": "chunk-set-1",
        "resource": {
            "source": {
                "document_id": "doc-1",
                "extraction_id": "ext-1",
                "extracted_content": {"content": "Section 1\nFire alarm requirements"},
            }
        },
        "query": "fire alarm",
        "pdf_upload": {
            "filename": "rfi.pdf",
            "content_base64": "JVBERi0xLjQK",
        },
        "source": {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "extracted_content": {
                "document_id": "doc-1",
                "extraction_id": "ext-1",
                "content": "Section 1\nFire alarm requirements",
            },
        },
        "document_id": "doc-1",
        "extraction_id": "ext-1",
        "chunk_set_id": "chunk-set-1",
        "chunk_id": "chunk-1",
        "metadata": {"project": "test"},
        "max_file_mb": 5,
        "max_poll_seconds": 5,
        "timeout_seconds": 5,
        "max_chars": 16000,
        "chunk_size_tokens": 200,
        "chunk_overlap_tokens": 20,
        "limit": 10,
        "cursor": "",
        "offset": 0,
        "response_format": "concise",
    }
    values.update(overrides)
    parameters = inspect.signature(tool).parameters
    return {name: values[name] for name in parameters if name in values}


async def test_test_connection_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "service": "azure-ai-document-intelligence",
            "model_id": "prebuilt-layout",
            "api_version": "2024-11-30",
            "check": {"reachable": True, "http_status": 200},
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "test_connection", mocked)

    result = await rfi_ingesting_mcp.test_connection(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com",
        document_intelligence_key=SecretStr("secret-key"),
        document_model_id="prebuilt-layout",
        document_intelligence_api_version="2024-11-30",
        timeout_seconds=10,
    )

    assert result["status"] == "success"
    assert result["service"] == "azure-ai-document-intelligence"
    assert result["model_id"] == "prebuilt-layout"
    assert result["api_version"] == "2024-11-30"
    assert result["check"]["reachable"] is True

    mocked.assert_awaited_once_with(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com",
        document_intelligence_key="secret-key",
        document_model_id="prebuilt-layout",
        document_intelligence_api_version="2024-11-30",
        timeout_seconds=10,
    )


async def test_test_connection_failure_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        side_effect=RuntimeError(
            "Document Intelligence connection failed; check the endpoint and key."
        )
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "test_connection", mocked)

    result = await rfi_ingesting_mcp.test_connection(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com",
        document_intelligence_key=SecretStr("bad-secret"),
    )

    assert result["status"] == "failed"
    assert (
        result["message"]
        == "Document Intelligence connection failed; check the endpoint and key."
    )
    assert "bad-secret" not in str(result)


async def test_list_resources_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "chunk_sets",
            "items": [
                {
                    "id": "chunk-set-1",
                    "resource_type": "chunk_sets",
                    "blob_key": "rfi-digitize/chunk_sets/chunk-set-1.json",
                    "document_id": "doc-1",
                    "chunk_set_id": "chunk-set-1",
                    "processing_state": "succeeded",
                    "chunk_count": 3,
                    "updated_at": "2026-01-01T00:00:00Z",
                    "filename": "rfi.pdf",
                }
            ],
            "next_cursor": "next-page",
            "truncated": True,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "list_resources", mocked)

    result = await rfi_ingesting_mcp.list_resources(
        chunk_store_container_url="https://storage.example/container",
        chunk_store_sas_token=SecretStr("sas-token"),
        resource_type="chunk_sets",
        chunk_store_prefix="rfi-digitize",
        limit=25,
        cursor="",
        response_format="concise",
    )

    assert result["status"] == "success"
    assert result["resource_type"] == "chunk_sets"
    assert result["next_cursor"] == "next-page"
    assert result["truncated"] is True
    assert result["items"][0]["id"] == "chunk-set-1"
    assert result["items"][0]["chunk_count"] == 3
    assert "sas-token" not in str(result)

    mocked.assert_awaited_once_with(
        chunk_store_container_url="https://storage.example/container",
        chunk_store_sas_token="sas-token",
        resource_type="chunk_sets",
        chunk_store_prefix="rfi-digitize",
        limit=25,
        cursor="",
        response_format="concise",
    )


async def test_list_resources_failure_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        side_effect=RuntimeError(
            "Listing resources failed; check the blob container URL and SAS token."
        )
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "list_resources", mocked)

    result = await rfi_ingesting_mcp.list_resources(
        chunk_store_container_url="https://storage.example/container",
        chunk_store_sas_token=SecretStr("bad-sas-token"),
        resource_type="documents",
    )

    assert result["status"] == "failed"
    assert (
        result["message"]
        == "Listing resources failed; check the blob container URL and SAS token."
    )
    assert "bad-sas-token" not in str(result)


async def test_get_resource_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "chunk_set",
            "resource": {
                "id": "chunk-set-1",
                "document_id": "doc-1",
                "chunk_set_id": "chunk-set-1",
                "chunk_count": 1,
            },
            "truncated": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "get_resource", mocked)

    result = await rfi_ingesting_mcp.get_resource(
        **_accepted_kwargs(
            rfi_ingesting_mcp.get_resource,
            resource_type="chunk_set",
            resource_id="chunk-set-1",
        )
    )

    assert result["status"] == "success"
    assert result["resource_type"] == "chunk_set"
    assert result["resource"]["chunk_set_id"] == "chunk-set-1"
    assert result["truncated"] is False


async def test_search_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "chunks",
            "items": [
                {
                    "id": "chunk-1",
                    "resource_type": "chunks",
                    "document_id": "doc-1",
                    "chunk_set_id": "chunk-set-1",
                    "chunk_id": "chunk-1",
                    "match_count": 2,
                    "snippet": "Fire alarm requirements",
                    "page_range": "1-2",
                    "heading_path": "Section 1",
                    "blob_key": "rfi-digitize/chunk_sets/chunk-set-1.json",
                }
            ],
            "total_scanned": 1,
            "truncated": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "search", mocked)

    result = await rfi_ingesting_mcp.search(
        **_accepted_kwargs(
            rfi_ingesting_mcp.search,
            resource_type="chunks",
            query="fire alarm",
        )
    )

    assert result["status"] == "success"
    assert result["resource_type"] == "chunks"
    assert result["items"][0]["chunk_id"] == "chunk-1"
    assert result["items"][0]["match_count"] == 2
    assert result["total_scanned"] == 1


async def test_create_resource_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "chunk_set",
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "chunk_set_id": "chunk-set-1",
            "chunk_count": 1,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "create_resource", mocked)

    result = await rfi_ingesting_mcp.create_resource(
        **_accepted_kwargs(
            rfi_ingesting_mcp.create_resource,
            resource_type="chunk_set",
        )
    )

    assert result["status"] == "success"
    assert result["resource_type"] == "chunk_set"
    assert result["document_id"] == "doc-1"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunk_count"] == 1


async def test_extract_pdf_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "rfi.pdf",
            "extraction": {"content": "Fire alarm requirements"},
            "truncated": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "extract_pdf", mocked)

    result = await rfi_ingesting_mcp.extract_pdf(
        **_accepted_kwargs(rfi_ingesting_mcp.extract_pdf)
    )

    assert result["status"] == "success"
    assert result["document_id"] == "doc-1"
    assert result["extraction_id"] == "ext-1"
    assert result["filename"] == "rfi.pdf"
    assert result["truncated"] is False


async def test_create_chunks_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "chunk_set_id": "chunk-set-1",
            "chunk_count": 1,
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "text": "Fire alarm requirements",
                    "heading_path": "Section 1",
                }
            ],
            "truncated": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "create_chunks", mocked)

    result = await rfi_ingesting_mcp.create_chunks(
        **_accepted_kwargs(rfi_ingesting_mcp.create_chunks)
    )

    assert result["status"] == "success"
    assert result["document_id"] == "doc-1"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunk_count"] == 1
    assert result["chunks"][0]["chunk_id"] == "chunk-1"


async def test_digitize_pdf_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "chunk_set_id": "chunk-set-1",
            "chunk_count": 1,
            "transfer_manifest": {
                "status_blob": "rfi-digitize/status/doc-1.json",
                "chunk_set_blob": "rfi-digitize/chunk_sets/chunk-set-1.json",
            },
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "digitize_pdf", mocked)

    result = await rfi_ingesting_mcp.digitize_pdf(
        **_accepted_kwargs(rfi_ingesting_mcp.digitize_pdf)
    )

    assert result["status"] == "success"
    assert result["document_id"] == "doc-1"
    assert result["extraction_id"] == "ext-1"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunk_count"] == 1


async def test_get_chunks_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "chunk_set_id": "chunk-set-1",
            "chunks": [
                {
                    "chunk_id": "chunk-1",
                    "document_id": "doc-1",
                    "text": "Fire alarm requirements",
                }
            ],
            "truncated": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "get_chunks", mocked)

    result = await rfi_ingesting_mcp.get_chunks(
        **_accepted_kwargs(rfi_ingesting_mcp.get_chunks)
    )

    assert result["status"] == "success"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunks"][0]["chunk_id"] == "chunk-1"
    assert result["truncated"] is False


async def test_get_digitization_status_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "document_id": "doc-1",
            "processing_state": "succeeded",
            "extraction_id": "ext-1",
            "chunk_set_id": "chunk-set-1",
            "chunk_count": 1,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "get_digitization_status", mocked)

    result = await rfi_ingesting_mcp.get_digitization_status(
        **_accepted_kwargs(rfi_ingesting_mcp.get_digitization_status)
    )

    assert result["status"] == "success"
    assert result["document_id"] == "doc-1"
    assert result["processing_state"] == "succeeded"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunk_count"] == 1
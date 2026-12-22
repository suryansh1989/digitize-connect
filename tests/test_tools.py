"""Tool adapter tests for the rfi-ingesting MCP server.

These tests mock the service layer only: no Azure network calls, credentials, or
live datasource configuration are required.
"""

from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import AsyncMock

from pydantic import SecretStr

import rfi_ingesting_mcp


def _fn(tool: Any) -> Any:
    """Extract the underlying async function from a FastMCP FunctionTool."""
    return getattr(tool, "fn", tool)


def _accepted_kwargs(tool: Any, **overrides: Any) -> dict[str, Any]:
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
        "identifier": "doc-1",
        "identifier_type": "document_id",
        "apim_endpoint": "https://apim.example.com",
        "apim_subscription_key": SecretStr("apim-key"),
        "entra_tenant_id": "tenant-id",
        "entra_client_id": "client-id",
        "entra_client_secret": SecretStr("client-secret"),
        "search_endpoint": "https://search.example.com",
        "search_api_key": SecretStr("search-key"),
        "entra_scope": "",
        "embeddings_url": "",
        "embedding_deployment": "text-embedding-ada-002",
        "search_index_name": "rfi-articles",
        "embedding_api_version": "2024-02-01",
        "search_api_version": "2024-07-01",
        "expected_dimensions": 3072,
        "embedding_batch_size": 16,
        "texts": ["test text"],
        "documents": [{"id": "doc-1", "text": "test", "embedding": [0.1] * 10}],
        "metadata": {"project": "test"},
        "max_file_mb": 5,
        "max_poll_seconds": 5,
        "timeout_seconds": 5,
        "max_chars": 16000,
        "chunk_size_tokens": 200,
        "chunk_overlap_tokens": 20,
        "max_preview_chunks": 10,
        "limit": 10,
        "cursor": "",
        "offset": 0,
        "response_format": "concise",
    }
    values.update(overrides)
    parameters = inspect.signature(_fn(tool)).parameters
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

    result = await _fn(rfi_ingesting_mcp.test_connection)(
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

    result = await _fn(rfi_ingesting_mcp.test_connection)(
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

    result = await _fn(rfi_ingesting_mcp.list_resources)(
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

    result = await _fn(rfi_ingesting_mcp.list_resources)(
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

    result = await _fn(rfi_ingesting_mcp.get_resource)(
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

    result = await _fn(rfi_ingesting_mcp.search)(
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

    result = await _fn(rfi_ingesting_mcp.create_resource)(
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

    result = await _fn(rfi_ingesting_mcp.extract_pdf)(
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

    result = await _fn(rfi_ingesting_mcp.create_chunks)(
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

    result = await _fn(rfi_ingesting_mcp.digitize_pdf)(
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

    result = await _fn(rfi_ingesting_mcp.get_chunks)(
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

    result = await _fn(rfi_ingesting_mcp.get_digitization_status)(
        **_accepted_kwargs(rfi_ingesting_mcp.get_digitization_status)
    )

    assert result["status"] == "success"
    assert result["document_id"] == "doc-1"
    assert result["processing_state"] == "succeeded"
    assert result["chunk_set_id"] == "chunk-set-1"
    assert result["chunk_count"] == 1


async def test_secret_values_not_leaked(monkeypatch: Any) -> None:
    """Verify SecretStr values are unwrapped before service calls and never appear in results."""
    captured: dict[str, Any] = {}

    async def capture_kwargs(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"check": {"reachable": True}}

    monkeypatch.setattr(rfi_ingesting_mcp.service, "test_connection", capture_kwargs)
    result = await _fn(rfi_ingesting_mcp.test_connection)(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com",
        document_intelligence_key=SecretStr("my-secret-key"),
    )

    assert captured["document_intelligence_key"] == "my-secret-key"
    assert isinstance(captured["document_intelligence_key"], str)
    assert "my-secret-key" not in str(result)


async def test_error_envelope_no_credentials(monkeypatch: Any) -> None:
    """Verify error messages do not contain credential values."""
    mocked = AsyncMock(side_effect=RuntimeError("auth failed"))
    monkeypatch.setattr(rfi_ingesting_mcp.service, "extract_pdf", mocked)

    result = await _fn(rfi_ingesting_mcp.extract_pdf)(
        document_intelligence_endpoint="https://example.cognitiveservices.azure.com",
        document_intelligence_key=SecretStr("leaked-key"),
        chunk_store_container_url="https://storage.example/container",
        chunk_store_sas_token=SecretStr("leaked-sas"),
        pdf_upload={"filename": "test.pdf", "content_base64": "JVBERi0xLjQK"},
    )

    assert result["status"] == "failed"
    assert "leaked-key" not in str(result)
    assert "leaked-sas" not in str(result)


async def test_test_ingestion_connection_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "service": "rfi-ingestion-pipeline",
            "entra_auth": {"reachable": True, "token_acquired": True},
            "embeddings": {"reachable": True, "dimensions": 3072, "model": "text-embedding-3-large"},
            "search": {"reachable": True, "index_name": "rfi-articles", "field_count": 9},
            "all_ok": True,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "test_ingestion_connection", mocked)

    result = await _fn(rfi_ingesting_mcp.test_ingestion_connection)(
        **_accepted_kwargs(rfi_ingesting_mcp.test_ingestion_connection)
    )

    assert result["status"] == "success"
    assert result["all_ok"] is True
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)
    assert "search-key" not in str(result)

    mocked.assert_awaited_once()
    call_kwargs = mocked.call_args.kwargs
    assert call_kwargs["apim_subscription_key"] == "apim-key"
    assert call_kwargs["entra_client_secret"] == "client-secret"
    assert call_kwargs["search_api_key"] == "search-key"
    assert isinstance(call_kwargs["apim_subscription_key"], str)


async def test_generate_embeddings_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "model": "text-embedding-3-large",
            "dimensions": 3072,
            "count": 1,
            "embeddings": [[0.1] * 3072],
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "generate_embeddings", mocked)

    result = await _fn(rfi_ingesting_mcp.generate_embeddings)(
        **_accepted_kwargs(rfi_ingesting_mcp.generate_embeddings)
    )

    assert result["status"] == "success"
    assert result["model"] == "text-embedding-3-large"
    assert result["dimensions"] == 3072
    assert result["count"] == 1
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)


async def test_generate_embeddings_failure_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        side_effect=PermissionError("Entra OAuth token acquisition failed")
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "generate_embeddings", mocked)

    result = await _fn(rfi_ingesting_mcp.generate_embeddings)(
        **_accepted_kwargs(rfi_ingesting_mcp.generate_embeddings)
    )

    assert result["status"] == "failed"
    assert "Entra OAuth" in result["message"]
    assert "client-secret" not in str(result)


async def test_index_document_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "index_name": "rfi-articles",
            "total_documents": 1,
            "succeeded": 1,
            "failed": 0,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "index_document", mocked)

    result = await _fn(rfi_ingesting_mcp.index_document)(
        **_accepted_kwargs(rfi_ingesting_mcp.index_document)
    )

    assert result["status"] == "success"
    assert result["index_name"] == "rfi-articles"
    assert result["succeeded"] == 1
    assert result["failed"] == 0
    assert "search-key" not in str(result)


async def test_ingest_pdf_success_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "ingested_pdf",
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "chunk_set_id": "cs-1",
            "chunk_count": 5,
            "embedding_model": "text-embedding-3-large",
            "embedding_dimensions": 3072,
            "search_index_name": "rfi-articles",
            "indexing_result": {"succeeded": 5, "failed": 0},
            "blob_storage_used": False,
        }
    )
    monkeypatch.setattr(rfi_ingesting_mcp.service, "ingest_pdf", mocked)

    result = await _fn(rfi_ingesting_mcp.ingest_pdf)(
        **_accepted_kwargs(rfi_ingesting_mcp.ingest_pdf)
    )

    assert result["status"] == "success"
    assert result["resource_type"] == "ingested_pdf"
    assert result["chunk_count"] == 5
    assert result["search_index_name"] == "rfi-articles"
    assert result["indexing_result"]["succeeded"] == 5
    assert result["blob_storage_used"] is False
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)
    assert "search-key" not in str(result)


async def test_ingest_pdf_failure_envelope(monkeypatch: Any) -> None:
    mocked = AsyncMock(side_effect=RuntimeError("Document Intelligence unreachable"))
    monkeypatch.setattr(rfi_ingesting_mcp.service, "ingest_pdf", mocked)

    result = await _fn(rfi_ingesting_mcp.ingest_pdf)(
        **_accepted_kwargs(rfi_ingesting_mcp.ingest_pdf)
    )

    assert result["status"] == "failed"
    assert "unreachable" in result["message"]


async def test_all_expected_tools_registered() -> None:
    """Verify all 18 expected tools are registered on the MCP server."""
    tool_names = {tool.name for tool in rfi_ingesting_mcp.mcp._tool_manager._tools.values()}
    expected = {
        "test_connection",
        "extract_pdf",
        "create_chunks",
        "digitize_pdf",
        "get_digitization_status",
        "get_chunks",
        "list_resources",
        "get_resource",
        "search",
        "create_resource",
        "test_ingestion_connection",
        "generate_embeddings",
        "index_document",
        "ingest_pdf",
        "upload_pdf",
        "test_mongo_connection",
        "list_ingested_documents",
        "get_ingestion_status",
    }
    for name in expected:
        assert name in tool_names, f"Expected tool {name!r} not registered"
    assert len(tool_names) == 18, f"Expected 18 tools, got {len(tool_names)}: {tool_names}"

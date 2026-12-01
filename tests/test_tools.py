"""Tool adapter tests for the RFI digitization MCP server.

These tests call async tool functions directly and mock the service layer so
they never require network access, credentials, or a configured datasource.
"""

from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import AsyncMock

from pydantic import SecretStr

import rfi_digitize_mcp


def _secret(value: str = "secret") -> SecretStr:
    return SecretStr(value)


def _connection_kwargs() -> dict[str, Any]:
    return {
        "document_intelligence_endpoint": "https://document-intelligence.example.test",
        "embedding_endpoint": "https://apim.example.test/openai/deployments/embed/embeddings",
        "search_endpoint": "https://search.example.test",
        "search_api_key": _secret("search-key"),
        "embedding_api_key": _secret("embedding-key"),
        "document_intelligence_key": _secret("document-key"),
    }


def _value_for_parameter(name: str) -> Any:
    values: dict[str, Any] = {
        **_connection_kwargs(),
        "section_markers": ["Scope", "Requirements"],
        "document_model_id": "prebuilt-layout",
        "search_index_name": "rfi-articles",
        "search_api_version": "2024-07-01",
        "embedding_model_name": "text-embedding-3-large",
        "max_chunk_characters": 1800,
        "embedding_api_version": "2024-06-01",
        "embedding_auth_header": "Ocp-Apim-Subscription-Key",
        "chunk_overlap_characters": 200,
        "document_intelligence_api_version": "2024-11-30",
        "timeout_seconds": 30,
        "document_id": "DOC_123",
        "document_name": "RFI.pdf",
        "sharepoint_url": "https://sharepoint.example.test/sites/rfi/RFI.pdf",
        "last_modified": "2025-01-01T00:00:00Z",
        "access_groups": ["RFI Readers"],
        "file_base64": "JVBERi0xLjQK",
        "file_url": "",
        "doc_type": "RFI",
        "department": "Procurement",
        "force": False,
        "max_file_mb": 20,
        "preview_max_chars": 6000,
        "poll_timeout_seconds": 300,
        "batch_size": 16,
        "schema": "default",
        "table": "rfi-articles",
        "table_name": "rfi-articles",
        "index_name": "rfi-articles",
        "query": "*",
        "sql": "select * from rfi-articles",
        "search_text": "*",
        "filter": "",
        "limit": 50,
        "cursor": None,
        "offset": 0,
        "response_format": "concise",
    }
    if name in values:
        return values[name]
    if "key" in name or "password" in name or "token" in name or "secret" in name:
        return _secret(f"{name}-value")
    if name.startswith("is_") or name.startswith("has_"):
        return False
    if name.startswith("max_") or name.endswith("_seconds") or name in {"limit", "offset"}:
        return 1
    if name.endswith("s") or name in {"columns", "fields"}:
        return []
    return f"test-{name}"


def _kwargs_for_tool(tool_func: Any, **overrides: Any) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    for name, parameter in inspect.signature(tool_func).parameters.items():
        if parameter.kind in {
            inspect.Parameter.VAR_POSITIONAL,
            inspect.Parameter.VAR_KEYWORD,
        }:
            continue
        kwargs[name] = overrides.get(name, _value_for_parameter(name))
    return kwargs


async def test_test_connection_success_envelope(monkeypatch) -> None:
    expected_data = {
        "overall_passed": True,
        "services": {
            "document_intelligence": {"passed": True, "route_used": "documentintelligence"},
            "embeddings": {"passed": True, "embedding_dimensions": 3072},
            "search": {"passed": True, "search_embedding_dimensions": 3072},
        },
    }
    mock_test_connection = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "test_connection", mock_test_connection)

    result = await rfi_digitize_mcp.test_connection(**_connection_kwargs())

    assert result["status"] == "success"
    assert result["data"]["overall_passed"] is True
    assert result["data"]["services"]["embeddings"]["embedding_dimensions"] == 3072

    mock_test_connection.assert_awaited_once()
    call_kwargs = mock_test_connection.await_args.kwargs
    assert call_kwargs["search_api_key"] == "search-key"
    assert call_kwargs["embedding_api_key"] == "embedding-key"
    assert call_kwargs["document_intelligence_key"] == "document-key"


async def test_test_connection_failure_envelope(monkeypatch) -> None:
    mock_test_connection = AsyncMock(
        side_effect=RuntimeError("Search probe failed; check the endpoint, index name, and API key")
    )
    monkeypatch.setattr(rfi_digitize_mcp.service, "test_connection", mock_test_connection)

    result = await rfi_digitize_mcp.test_connection(**_connection_kwargs())

    assert result["status"] == "failed"
    assert "Search probe failed" in result["message"]
    assert "check the endpoint" in result["message"]


async def test_digitize_document_success_envelope(monkeypatch) -> None:
    expected_data = {
        "document_id": "DOC_123",
        "status": "ingested",
        "page_count": 3,
        "chunk_count": 2,
        "content_hash": "abc123",
        "section_titles": ["Overview", "Requirements"],
        "cleanup_failed": False,
        "preview": "Short extracted preview.",
    }
    mock_digitize_document = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "digitize_document", mock_digitize_document)

    result = await rfi_digitize_mcp.digitize_document(
        **_connection_kwargs(),
        document_id="DOC_123",
        document_name="RFI.pdf",
        sharepoint_url="https://sharepoint.example.test/sites/rfi/RFI.pdf",
        last_modified="2025-01-01T00:00:00Z",
        access_groups=["RFI Readers"],
        file_base64="JVBERi0xLjQK",
    )

    assert result["status"] == "success"
    assert result["data"]["document_id"] == "DOC_123"
    assert result["data"]["status"] == "ingested"
    assert result["data"]["chunk_count"] == 2
    assert result["data"]["cleanup_failed"] is False

    mock_digitize_document.assert_awaited_once()
    call_kwargs = mock_digitize_document.await_args.kwargs
    assert call_kwargs["document_id"] == "DOC_123"
    assert call_kwargs["file_base64"] == "JVBERi0xLjQK"
    assert call_kwargs["search_api_key"] == "search-key"
    assert call_kwargs["embedding_api_key"] == "embedding-key"
    assert call_kwargs["document_intelligence_key"] == "document-key"


async def test_digitize_document_failure_envelope(monkeypatch) -> None:
    mock_digitize_document = AsyncMock(
        side_effect=ValueError("PDF ingestion failed; provide exactly one readable file_base64 or file_url")
    )
    monkeypatch.setattr(rfi_digitize_mcp.service, "digitize_document", mock_digitize_document)

    result = await rfi_digitize_mcp.digitize_document(
        **_connection_kwargs(),
        document_id="DOC_123",
        document_name="RFI.pdf",
        sharepoint_url="https://sharepoint.example.test/sites/rfi/RFI.pdf",
        last_modified="2025-01-01T00:00:00Z",
        access_groups=["RFI Readers"],
        file_base64="",
        file_url="",
    )

    assert result["status"] == "failed"
    assert "PDF ingestion failed" in result["message"]
    assert "file_base64 or file_url" in result["message"]


async def test_list_schemas_success_envelope(monkeypatch) -> None:
    expected_data = {
        "schema": "rfi-articles",
        "fields": [
            {"name": "id", "type": "Edm.String", "key": True},
            {"name": "embedding", "type": "Collection(Edm.Single)", "dimensions": 3072},
        ],
        "next_cursor": None,
        "truncated": False,
    }
    mock_list_schemas = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "list_schemas", mock_list_schemas)

    result = await rfi_digitize_mcp.list_schemas(**_connection_kwargs(), limit=50)

    assert result["status"] == "success"
    assert result["data"]["schema"] == "rfi-articles"
    assert result["data"]["fields"][0]["name"] == "id"
    assert result["data"]["truncated"] is False

    mock_list_schemas.assert_awaited_once()
    assert mock_list_schemas.await_args.kwargs["limit"] == 50


async def test_list_schemas_failure_envelope(monkeypatch) -> None:
    mock_list_schemas = AsyncMock(
        side_effect=RuntimeError("Schema lookup failed; check the search endpoint, index name, and API key")
    )
    monkeypatch.setattr(rfi_digitize_mcp.service, "list_schemas", mock_list_schemas)

    result = await rfi_digitize_mcp.list_schemas(**_connection_kwargs())

    assert result["status"] == "failed"
    assert "Schema lookup failed" in result["message"]
    assert "check the search endpoint" in result["message"]


async def test_list_tables_success_envelope(monkeypatch) -> None:
    expected_data = {
        "schema": "default",
        "tables": [{"name": "rfi-articles", "type": "search_index"}],
        "next_cursor": None,
        "truncated": False,
    }
    mock_list_tables = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "list_tables", mock_list_tables)

    result = await rfi_digitize_mcp.list_tables(
        **_kwargs_for_tool(rfi_digitize_mcp.list_tables, schema="default")
    )

    assert result["status"] == "success"
    assert result["data"]["schema"] == "default"
    assert result["data"]["tables"][0]["name"] == "rfi-articles"
    assert result["data"]["truncated"] is False
    mock_list_tables.assert_awaited_once()


async def test_describe_table_success_envelope(monkeypatch) -> None:
    expected_data = {
        "schema": "default",
        "table": "rfi-articles",
        "columns": [
            {"name": "id", "type": "Edm.String"},
            {"name": "content", "type": "Edm.String"},
        ],
        "truncated": False,
    }
    mock_describe_table = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "describe_table", mock_describe_table)

    result = await rfi_digitize_mcp.describe_table(
        **_kwargs_for_tool(
            rfi_digitize_mcp.describe_table,
            schema="default",
            table="rfi-articles",
            table_name="rfi-articles",
        )
    )

    assert result["status"] == "success"
    assert result["data"]["table"] == "rfi-articles"
    assert result["data"]["columns"][0]["name"] == "id"
    mock_describe_table.assert_awaited_once()


async def test_execute_query_success_envelope(monkeypatch) -> None:
    expected_data = {
        "rows": [{"id": "chunk-1", "document_id": "DOC_123"}],
        "next_cursor": None,
        "truncated": False,
    }
    mock_execute_query = AsyncMock(return_value=expected_data)
    monkeypatch.setattr(rfi_digitize_mcp.service, "execute_query", mock_execute_query)

    result = await rfi_digitize_mcp.execute_query(
        **_kwargs_for_tool(
            rfi_digitize_mcp.execute_query,
            query="*",
            sql="select * from rfi-articles",
            search_text="*",
        )
    )

    assert result["status"] == "success"
    assert result["data"]["rows"][0]["id"] == "chunk-1"
    assert result["data"]["truncated"] is False
    mock_execute_query.assert_awaited_once()
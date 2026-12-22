"""Tool adapter tests for the rfi-qa MCP server.

Mock service layer only: no Azure network calls or credentials required.
"""

from __future__ import annotations

import inspect
from typing import Any
from unittest.mock import AsyncMock

from pydantic import SecretStr

import rfi_qa_mcp


def _fn(tool: Any) -> Any:
    return getattr(tool, "fn", tool)


def _accepted_kwargs(tool: Any, **overrides: Any) -> dict[str, Any]:
    values: dict[str, Any] = {
        "apim_subscription_key": SecretStr("apim-key"),
        "entra_tenant_id": "tenant-id",
        "entra_client_id": "client-id",
        "entra_client_secret": SecretStr("client-secret"),
        "search_endpoint": "https://search.example.com",
        "search_api_key": SecretStr("search-key"),
        "entra_scope": "",
        "embeddings_url": "https://apim.example.com/openai/embeddings",
        "chat_completion_url": "https://apim.example.com/openai/chat/completions",
        "search_index_name": "rfi-articles",
        "resource_type": "documents",
        "resource_id": "doc-1",
        "query": "fire alarm",
        "question": "What are the fire alarm requirements?",
        "content": "This answer was helpful",
        "top": 5,
        "search_mode": "hybrid",
        "max_tokens": 2048,
        "system_prompt": "",
        "limit": 10,
        "skip": 0,
        "timeout_seconds": 30,
        "max_chars": 16000,
        "response_format": "concise",
    }
    values.update(overrides)
    parameters = inspect.signature(_fn(tool)).parameters
    return {name: values[name] for name in parameters if name in values}


async def test_test_connection_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "service": "rfi-qa-pipeline",
            "entra_auth": {"reachable": True, "token_acquired": True},
            "embeddings": {"reachable": True, "dimensions": 3072},
            "chat_completion": {"reachable": True},
            "search": {"reachable": True, "index_name": "rfi-articles"},
            "all_ok": True,
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "test_connection", mocked)

    result = await _fn(rfi_qa_mcp.test_connection)(
        **_accepted_kwargs(rfi_qa_mcp.test_connection)
    )

    assert result["status"] == "success"
    assert result["all_ok"] is True
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)


async def test_test_connection_failure(monkeypatch: Any) -> None:
    mocked = AsyncMock(side_effect=RuntimeError("Entra token failed"))
    monkeypatch.setattr(rfi_qa_mcp.service, "test_connection", mocked)

    result = await _fn(rfi_qa_mcp.test_connection)(
        **_accepted_kwargs(rfi_qa_mcp.test_connection)
    )

    assert result["status"] == "failed"
    assert "Entra" in result["message"]


async def test_list_resources_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_type": "documents",
            "index_name": "rfi-articles",
            "total_count": 10,
            "returned": 5,
            "documents": [{"id": "doc-1", "title": "Test Doc"}],
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "list_resources", mocked)

    result = await _fn(rfi_qa_mcp.list_resources)(
        **_accepted_kwargs(rfi_qa_mcp.list_resources)
    )

    assert result["status"] == "success"
    assert result["total_count"] == 10
    assert "search-key" not in str(result)


async def test_get_resource_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "resource_id": "doc-1",
            "index_name": "rfi-articles",
            "document": {"id": "doc-1", "title": "Test", "text": "Content"},
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "get_resource", mocked)

    result = await _fn(rfi_qa_mcp.get_resource)(
        **_accepted_kwargs(rfi_qa_mcp.get_resource)
    )

    assert result["status"] == "success"
    assert result["resource_id"] == "doc-1"


async def test_search_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "query": "fire alarm",
            "search_mode": "hybrid",
            "total_results": 3,
            "results": [
                {"id": "c1", "score": 0.95, "text_preview": "Fire alarm..."},
            ],
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "search", mocked)

    result = await _fn(rfi_qa_mcp.search_kb)(
        **_accepted_kwargs(rfi_qa_mcp.search_kb)
    )

    assert result["status"] == "success"
    assert result["total_results"] == 3
    assert "apim-key" not in str(result)


async def test_answer_question_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "question": "What are fire alarm requirements?",
            "answer": "Fire alarms must be installed per NFPA 72.",
            "sources": [{"id": "c1", "title": "Fire Safety", "score": 0.95}],
            "search_mode": "hybrid",
            "results_used": 3,
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "answer_question", mocked)

    result = await _fn(rfi_qa_mcp.answer_question)(
        **_accepted_kwargs(rfi_qa_mcp.answer_question)
    )

    assert result["status"] == "success"
    assert "NFPA 72" in result["answer"]
    assert len(result["sources"]) == 1
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)


async def test_answer_question_failure(monkeypatch: Any) -> None:
    mocked = AsyncMock(side_effect=RuntimeError("Chat completion failed"))
    monkeypatch.setattr(rfi_qa_mcp.service, "answer_question", mocked)

    result = await _fn(rfi_qa_mcp.answer_question)(
        **_accepted_kwargs(rfi_qa_mcp.answer_question)
    )

    assert result["status"] == "failed"
    assert "Chat completion" in result["message"]


async def test_create_resource_success(monkeypatch: Any) -> None:
    mocked = AsyncMock(
        return_value={
            "status": "saved",
            "inserted_id": "abc123",
            "resource_type": "feedback",
        }
    )
    monkeypatch.setattr(rfi_qa_mcp.service, "create_resource", mocked)

    result = await _fn(rfi_qa_mcp.create_resource)(
        content="This was helpful",
        resource_type="feedback",
        question="What is RFI?",
    )

    assert result["status"] == "success"
    assert result["inserted_id"] == "abc123"


async def test_secret_values_not_leaked(monkeypatch: Any) -> None:
    captured: dict[str, Any] = {}

    async def capture(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {"all_ok": True}

    monkeypatch.setattr(rfi_qa_mcp.service, "test_connection", capture)
    result = await _fn(rfi_qa_mcp.test_connection)(
        **_accepted_kwargs(rfi_qa_mcp.test_connection)
    )

    assert captured["apim_subscription_key"] == "apim-key"
    assert isinstance(captured["apim_subscription_key"], str)
    assert captured["entra_client_secret"] == "client-secret"
    assert captured["search_api_key"] == "search-key"
    assert "apim-key" not in str(result)
    assert "client-secret" not in str(result)
    assert "search-key" not in str(result)


async def test_all_expected_tools_registered() -> None:
    tool_names = {tool.name for tool in rfi_qa_mcp.mcp._tool_manager._tools.values()}
    expected = {
        "test_connection",
        "list_resources",
        "get_resource",
        "search",
        "create_resource",
        "answer_question",
        "test_mongo_connection",
        "list_qa_history",
    }
    for name in expected:
        assert name in tool_names, f"Expected tool {name!r} not registered"
    assert len(tool_names) == 8, f"Expected 8 tools, got {len(tool_names)}: {tool_names}"

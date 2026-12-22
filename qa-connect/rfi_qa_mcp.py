"""FastMCP tools for the rfi-qa server."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import Field, SecretStr

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text
from src.service import RfiQaService

mcp = FastMCP("rfi-qa")

service = RfiQaService()

_PASSWORD_SCHEMA = {"format": "password", "ui_type": "password"}


def _secret(value: SecretStr) -> str:
    return value.get_secret_value()


def _success(result: dict[str, Any]) -> dict[str, Any]:
    envelope: dict[str, Any] = {"status": "success"}
    envelope.update({key: value for key, value in result.items() if key != "status"})
    return fit_result(envelope)


def _error(exc: Exception) -> dict[str, Any]:
    message = " ".join(str(exc).split()).strip()
    if not message:
        message = "The request failed; check the supplied parameters and try again."
    return fit_result({"status": "failed", "message": message})


# ── Standard MCP Builder Tools ───────────────────────────────────────


@mcp.tool(
    name="test_connection",
    title="Test Connection",
    description=(
        "Validates APIM, embeddings, chat completion, and Azure AI Search connectivity. "
        "Use before querying the knowledge base or when diagnosing configuration."
    ),
)
async def test_connection(
    apim_subscription_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_tenant_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_secret: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    search_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_scope: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    embeddings_url: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    chat_completion_url: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    timeout_seconds: int = Field(30, description="HTTP timeout per request."),
) -> dict[str, Any]:
    try:
        result = await service.test_connection(
            apim_subscription_key=_secret(apim_subscription_key),
            entra_tenant_id=entra_tenant_id,
            entra_client_id=entra_client_id,
            entra_client_secret=_secret(entra_client_secret),
            search_endpoint=search_endpoint,
            search_api_key=_secret(search_api_key),
            entra_scope=entra_scope,
            embeddings_url=embeddings_url,
            chat_completion_url=chat_completion_url,
            search_index_name=search_index_name,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_resources",
    title="List Resources",
    description=(
        "Lists documents in the RFI knowledge base (Azure AI Search index). "
        "Use to discover available documents before searching or asking questions."
    ),
)
async def list_resources(
    search_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    resource_type: str = Field(
        "documents", description="Resource category to list."
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    limit: int = Field(50, description="Maximum items to return."),
    skip: int = Field(0, description="Number of items to skip for pagination."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.list_resources(
            search_endpoint=search_endpoint,
            search_api_key=_secret(search_api_key),
            resource_type=resource_type,
            search_index_name=search_index_name,
            limit=limit,
            skip=skip,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_resource",
    title="Get Resource",
    description=(
        "Retrieves a specific document from the RFI knowledge base by its ID. "
        "Use after list_resources or search to get full document details."
    ),
)
async def get_resource(
    resource_id: str = Field(
        ..., description="Document key/ID in the search index."
    ),
    search_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.get_resource(
            resource_id=resource_id,
            search_endpoint=search_endpoint,
            search_api_key=_secret(search_api_key),
            search_index_name=search_index_name,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="search",
    title="Search Knowledge Base",
    description=(
        "Performs hybrid (vector + text) search over the RFI knowledge base. "
        "Returns ranked document chunks matching the query. "
        "Use for finding specific information without generating an answer."
    ),
)
async def search_kb(
    query: str = Field(
        ..., description="Search query text."
    ),
    apim_subscription_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_tenant_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_secret: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    search_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_scope: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    embeddings_url: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    top: int = Field(5, description="Number of results to return."),
    search_mode: str = Field(
        "hybrid", description="Search mode: 'hybrid', 'vector', or 'text'."
    ),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
    max_chars: int = Field(16000, description="Maximum response size."),
) -> dict[str, Any]:
    try:
        result = await service.search(
            query=query,
            apim_subscription_key=_secret(apim_subscription_key),
            entra_tenant_id=entra_tenant_id,
            entra_client_id=entra_client_id,
            entra_client_secret=_secret(entra_client_secret),
            search_endpoint=search_endpoint,
            search_api_key=_secret(search_api_key),
            entra_scope=entra_scope,
            embeddings_url=embeddings_url,
            search_index_name=search_index_name,
            top=top,
            search_mode=search_mode,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="create_resource",
    title="Save Feedback",
    description=(
        "Saves QA feedback or a note to the knowledge base. "
        "Use to record user corrections, additional context, or quality feedback."
    ),
)
async def create_resource(
    content: str = Field(
        ..., description="Feedback text or note content."
    ),
    resource_type: str = Field(
        "feedback", description="Type of resource: 'feedback', 'note', 'correction'."
    ),
    question: str = Field(
        "", description="Original question this feedback relates to."
    ),
) -> dict[str, Any]:
    try:
        result = await service.create_resource(
            content=content,
            resource_type=resource_type,
            question=question,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


# ── Custom QA Tools ──────────────────────────────────────────────────


@mcp.tool(
    name="answer_question",
    title="Answer Question",
    description=(
        "Answers a question using RAG: searches the RFI knowledge base for relevant "
        "documents then generates an answer via APIM chat completion. "
        "Returns the answer with source citations. "
        "Use this for natural language Q&A over ingested RFI documents."
    ),
)
async def answer_question(
    question: str = Field(
        ..., description="Natural language question to answer."
    ),
    apim_subscription_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_tenant_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_id: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    entra_client_secret: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    search_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    entra_scope: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    embeddings_url: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    chat_completion_url: str = Field(
        "", description="Supplied by the platform; omit."
    ),
    search_index_name: str = Field(
        "rfi-articles", description="Supplied by the platform; omit."
    ),
    top: int = Field(5, description="Number of search results to use as context."),
    max_tokens: int = Field(2048, description="Maximum tokens in generated answer."),
    system_prompt: str = Field(
        "",
        description="Custom system prompt for answer generation. Leave empty for default.",
    ),
    timeout_seconds: int = Field(120, description="HTTP timeout for the full pipeline."),
) -> dict[str, Any]:
    try:
        result = await service.answer_question(
            question=question,
            apim_subscription_key=_secret(apim_subscription_key),
            entra_tenant_id=entra_tenant_id,
            entra_client_id=entra_client_id,
            entra_client_secret=_secret(entra_client_secret),
            search_endpoint=search_endpoint,
            search_api_key=_secret(search_api_key),
            entra_scope=entra_scope,
            embeddings_url=embeddings_url,
            chat_completion_url=chat_completion_url,
            search_index_name=search_index_name,
            top=top,
            max_tokens=max_tokens,
            system_prompt=system_prompt,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="test_mongo_connection",
    title="Test MongoDB Connection",
    description=(
        "Tests MongoDB connectivity. "
        "Use to verify the QA logging database is accessible."
    ),
)
async def test_mongo_connection() -> dict[str, Any]:
    try:
        from src.mongo import test_connection as mongo_test
        result = await mongo_test()
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_qa_history",
    title="List QA History",
    description=(
        "Lists recent question-answer interactions from MongoDB. "
        "Use to review past queries and their answers."
    ),
)
async def list_qa_history(
    limit: int = Field(20, description="Maximum number of records to return."),
    skip: int = Field(0, description="Number of records to skip."),
) -> dict[str, Any]:
    try:
        from src.mongo import list_qa_logs
        result = await list_qa_logs(limit=limit, skip=skip)
        return _success(result)
    except Exception as exc:
        return _error(exc)

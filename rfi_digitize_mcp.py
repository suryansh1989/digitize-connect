"""FastMCP tool adapters for the RFI digitization server."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import Field, SecretStr

from src.result_budget import fit_result
from src.service import RfiDigitizeService

mcp = FastMCP("rfi-digitize")

_SECRET_SCHEMA = {"format": "password", "ui_type": "password"}

service = RfiDigitizeService()


def _secret_value(value: SecretStr) -> str:
    """Return the underlying secret value without exposing it."""

    return value.get_secret_value()


def _error(exc: Exception) -> dict[str, Any]:
    """Return a bounded failure envelope."""

    message = str(exc).strip() or "The tool call failed; check the supplied inputs and try again."
    if message[-1:] not in ".!?":
        message = f"{message}."
    return fit_result({"status": "failed", "message": message})


@mcp.tool(
    name="test_connection",
    title="Test Connection",
    description=(
        "Verifies Document Intelligence, embeddings, and Azure AI Search reachability for ingestion. "
        "Reports pass/fail per service and never returns keys or vectors."
    ),
)
async def test_connection(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    timeout_seconds: int = Field(30, description="Overall probe timeout."),
) -> dict[str, Any]:
    try:
        result = await service.test_connection(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            timeout_seconds=timeout_seconds,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="digitize_document",
    title="Digitize Document",
    description=(
        "Extracts one PDF, chunks it by section, embeds chunks, and writes mergeOrUpload rows to Azure AI Search. "
        "Use only for ingestion; it never returns vectors or file bytes."
    ),
)
async def digitize_document(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_id: str = Field(..., description="Stable document id."),
    document_name: str = Field(..., description="Human-readable document name."),
    sharepoint_url: str = Field(..., description="Source SharePoint URL."),
    last_modified: str = Field(..., description="Source last-modified timestamp."),
    access_groups: list[str] = Field(..., description="Groups allowed to access chunks."),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    file_base64: str = Field("", description="Base64 PDF content."),
    file_url: str = Field("", description="URL to source PDF."),
    doc_type: str = Field("", description="Optional document type."),
    department: str = Field("", description="Optional department."),
    force: bool = Field(False, description="Reingest matching content."),
    max_file_mb: float = Field(20, description="Maximum PDF size."),
    preview_max_chars: int = Field(6000, description="Maximum preview chars."),
    poll_timeout_seconds: int = Field(300, description="Analysis poll timeout."),
    batch_size: int = Field(16, description="Embedding batch size."),
) -> dict[str, Any]:
    try:
        result = await service.digitize_document(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            document_id=document_id,
            document_name=document_name,
            sharepoint_url=sharepoint_url,
            last_modified=last_modified,
            access_groups=access_groups,
            file_base64=file_base64,
            file_url=file_url,
            doc_type=doc_type,
            department=department,
            force=force,
            max_file_mb=max_file_mb,
            preview_max_chars=preview_max_chars,
            poll_timeout_seconds=poll_timeout_seconds,
            batch_size=batch_size,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_schemas",
    title="List Schemas",
    description=(
        "Lists the Azure AI Search schema metadata used by the ingestion pipeline. "
        "Use it to inspect available schema details without returning documents or vectors."
    ),
)
async def list_schemas(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    limit: int = Field(50, description="Maximum rows to return."),
    cursor: str | None = Field(None, description="Cursor from the previous page."),
    response_format: Literal["concise", "detailed"] = Field("concise", description="Amount of detail to return."),
) -> dict[str, Any]:
    try:
        result = await service.list_schemas(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            limit=limit,
            cursor=cursor,
            response_format=response_format,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_tables",
    title="List Tables",
    description=(
        "Lists searchable logical tables or indexes exposed by the configured Azure AI Search datasource. "
        "Use it before describing a table or running a bounded query."
    ),
)
async def list_tables(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    schema: str = Field(..., description="Schema name to list within."),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    limit: int = Field(50, description="Maximum rows to return."),
    cursor: str | None = Field(None, description="Cursor from the previous page."),
    response_format: Literal["concise", "detailed"] = Field("concise", description="Amount of detail to return."),
) -> dict[str, Any]:
    try:
        result = await service.list_tables(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            schema=schema,
            limit=limit,
            cursor=cursor,
            response_format=response_format,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="describe_table",
    title="Describe Table",
    description=(
        "Describes fields and key attributes for a logical table or Azure AI Search index. "
        "Use it to choose safe fields before running a query."
    ),
)
async def describe_table(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    schema: str = Field(..., description="Schema name containing the table."),
    table: str = Field(..., description="Table or index name to describe."),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    limit: int = Field(50, description="Maximum rows to return."),
    cursor: str | None = Field(None, description="Cursor from the previous page."),
    response_format: Literal["concise", "detailed"] = Field("concise", description="Amount of detail to return."),
) -> dict[str, Any]:
    try:
        result = await service.describe_table(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            schema=schema,
            table=table,
            limit=limit,
            cursor=cursor,
            response_format=response_format,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="execute_query",
    title="Execute Query",
    description=(
        "Runs a bounded query against the configured Azure AI Search index and returns a paged result. "
        "Use it to inspect indexed RFI chunks without returning vectors."
    ),
)
async def execute_query(
    document_intelligence_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    embedding_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_endpoint: str = Field(..., description="Supplied by the platform; omit."),
    search_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    embedding_api_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_SECRET_SCHEMA,
    ),
    query: str = Field(..., description="Search query to execute."),
    section_markers: list[str] = Field(default_factory=list, description="Supplied by the platform; omit."),
    document_model_id: str = Field("prebuilt-layout", description="Supplied by the platform; omit."),
    search_index_name: str = Field("rfi-articles", description="Supplied by the platform; omit."),
    search_api_version: str = Field("2024-07-01", description="Supplied by the platform; omit."),
    embedding_model_name: str = Field("text-embedding-3-large", description="Supplied by the platform; omit."),
    max_chunk_characters: float = Field(1800, description="Supplied by the platform; omit."),
    embedding_api_version: str = Field("2024-06-01", description="Supplied by the platform; omit."),
    embedding_auth_header: str = Field("Ocp-Apim-Subscription-Key", description="Supplied by the platform; omit."),
    chunk_overlap_characters: float = Field(200, description="Supplied by the platform; omit."),
    document_intelligence_api_version: str = Field("2024-11-30", description="Supplied by the platform; omit."),
    max_rows: int = Field(50, description="Maximum rows to return."),
    offset: int = Field(0, description="Zero-based result offset."),
    response_format: Literal["concise", "detailed"] = Field("concise", description="Amount of detail to return."),
) -> dict[str, Any]:
    try:
        result = await service.execute_query(
            document_intelligence_endpoint=document_intelligence_endpoint,
            embedding_endpoint=embedding_endpoint,
            search_endpoint=search_endpoint,
            section_markers=section_markers,
            document_model_id=document_model_id,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            embedding_model_name=embedding_model_name,
            max_chunk_characters=max_chunk_characters,
            embedding_api_version=embedding_api_version,
            embedding_auth_header=embedding_auth_header,
            chunk_overlap_characters=chunk_overlap_characters,
            document_intelligence_api_version=document_intelligence_api_version,
            search_api_key=_secret_value(search_api_key),
            embedding_api_key=_secret_value(embedding_api_key),
            document_intelligence_key=_secret_value(document_intelligence_key),
            query=query,
            max_rows=max_rows,
            offset=offset,
            response_format=response_format,
        )
        return fit_result({"status": "success", "data": result})
    except Exception as exc:
        return _error(exc)
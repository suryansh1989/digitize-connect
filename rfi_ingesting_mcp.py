"""FastMCP tools for the rfi-ingesting server."""

from __future__ import annotations

from typing import Any, Literal

from fastmcp import FastMCP
from pydantic import Field, SecretStr

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text
from src.service import RfiIngestingService

mcp = FastMCP("rfi-ingesting")

service = RfiIngestingService()

_PASSWORD_SCHEMA = {"format": "password", "ui_type": "password"}


def _secret(value: SecretStr) -> str:
    """Return the raw secret value for service-layer calls only."""
    return value.get_secret_value()


def _success(result: dict[str, Any]) -> dict[str, Any]:
    """Wrap a service result in the required status envelope."""
    envelope: dict[str, Any] = {"status": "success"}
    envelope.update({key: value for key, value in result.items() if key != "status"})
    return fit_result(envelope)


def _error(exc: Exception) -> dict[str, Any]:
    """Wrap an exception in the required failed status envelope."""
    message = " ".join(str(exc).split()).strip()
    if not message:
        message = "The request failed; check the supplied parameters and try again."
    return fit_result({"status": "failed", "message": message})


@mcp.tool(
    name="test_connection",
    title="Test Connection",
    description=(
        "Validates Azure AI Document Intelligence credentials and reachability. "
        "Use before processing PDFs or when diagnosing datasource configuration."
    ),
)
async def test_connection(
    document_intelligence_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    document_model_id: str = Field(
        "prebuilt-layout", description="Supplied by the platform; omit."
    ),
    document_intelligence_api_version: str = Field(
        "2024-11-30", description="Supplied by the platform; omit."
    ),
    timeout_seconds: int = Field(30, description="HTTP timeout per request."),
) -> dict[str, Any]:
    try:
        result = await service.test_connection(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=_secret(document_intelligence_key),
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="list_resources",
    title="List Resources",
    description=(
        "Lists stored digitization resources with cursor pagination. "
        "Use to discover documents, chunk sets, extractions, or status records before fetching details."
    ),
)
async def list_resources(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    resource_type: Literal[
        "documents", "chunk_sets", "extractions", "status_records"
    ] = Field(..., description="Resource category to list."),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    limit: int = Field(50, description="Maximum items to return."),
    cursor: str = Field("", description="Opaque cursor from a prior page."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.list_resources(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            resource_type=resource_type,
            chunk_store_prefix=chunk_store_prefix,
            limit=limit,
            cursor=cursor,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_resource",
    title="Get Resource",
    description=(
        "Fetches one stored digitization resource by id. "
        "Use after listing or searching when details for a document, extraction, chunk set, or status record are needed."
    ),
)
async def get_resource(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    resource_type: Literal["document", "chunk_set", "extraction", "status_record"] = (
        Field(..., description="Resource category to fetch.")
    ),
    resource_id: str = Field(..., description="document_id, chunk_set_id, or extraction_id."),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    max_chars: int = Field(16000, description="Maximum text characters returned."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.get_resource(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            resource_type=resource_type,
            resource_id=resource_id,
            chunk_store_prefix=chunk_store_prefix,
            max_chars=max_chars,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="search",
    title="Search",
    description=(
        "Searches stored digitization metadata and chunk text by free-text query. "
        "Use to find documents or chunks when the id is unknown."
    ),
)
async def search(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    query: str = Field(..., description="Free-text query."),
    resource_type: Literal[
        "documents", "chunk_sets", "chunks", "extractions", "status_records"
    ] = Field("chunks", description="Resource category to search."),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    limit: int = Field(20, description="Maximum matches to return."),
    cursor: str = Field("", description="Opaque cursor from a prior page."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.search(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            query=query,
            resource_type=resource_type,
            chunk_store_prefix=chunk_store_prefix,
            limit=limit,
            cursor=cursor,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="create_resource",
    title="Create Resource",
    description=(
        "Creates a digitization resource, either by processing a PDF or chunking existing extracted content. "
        "For ingested_pdf, resource requires pdf_upload with filename and content_base64 or signed_url."
    ),
)
async def create_resource(
    document_intelligence_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    resource_type: Literal["ingested_pdf", "chunk_set"] = Field(
        ..., description="Resource category to create."
    ),
    resource: dict[str, Any] = Field(
        ..., description="PDF upload or extracted content payload."
    ),
    document_model_id: str = Field(
        "prebuilt-layout", description="Supplied by the platform; omit."
    ),
    document_intelligence_api_version: str = Field(
        "2024-11-30", description="Supplied by the platform; omit."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    chunk_size_tokens: int = Field(800, description="Target tokens per chunk."),
    chunk_overlap_tokens: int = Field(100, description="Overlapping tokens per chunk."),
    max_poll_seconds: int = Field(180, description="Maximum analysis wait time."),
    timeout_seconds: int = Field(30, description="HTTP timeout per request."),
) -> dict[str, Any]:
    try:
        result = await service.create_resource(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=_secret(document_intelligence_key),
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            resource_type=resource_type,
            resource=resource,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            chunk_store_prefix=chunk_store_prefix,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout_seconds,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="extract_pdf",
    title="Extract PDF",
    description=(
        "Extracts layout, text, tables, and structure from an uploaded PDF into the shared blob store. "
        "Use when you need extraction details before creating chunks."
    ),
)
async def extract_pdf(
    document_intelligence_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    pdf_upload: dict[str, Any] = Field(
        ..., description="PDF upload object with filename and content_base64 or signed_url."
    ),
    document_model_id: str = Field(
        "prebuilt-layout", description="Supplied by the platform; omit."
    ),
    document_intelligence_api_version: str = Field(
        "2024-11-30", description="Supplied by the platform; omit."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    document_id: str = Field("", description="Stable document id; generated if omitted."),
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Document metadata to preserve."
    ),
    max_file_mb: int = Field(50, description="Maximum accepted PDF size."),
    max_poll_seconds: int = Field(180, description="Maximum analysis wait time."),
    timeout_seconds: int = Field(30, description="HTTP timeout per request."),
    max_chars: int = Field(16000, description="Maximum extracted text characters returned."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.extract_pdf(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=_secret(document_intelligence_key),
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            pdf_upload=pdf_upload,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            chunk_store_prefix=chunk_store_prefix,
            document_id=document_id,
            metadata=metadata,
            max_file_mb=max_file_mb,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout_seconds,
            max_chars=max_chars,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="create_chunks",
    title="Create Chunks",
    description=(
        "Creates section-aware chunks from extracted PDF content or a stored extraction. "
        "Use when downstream ingestion needs a chunk_set_id."
    ),
)
async def create_chunks(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    source: dict[str, Any] = Field(
        ..., description="Extracted content or document_id plus extraction_id."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    chunk_size_tokens: int = Field(800, description="Target tokens per chunk."),
    chunk_overlap_tokens: int = Field(100, description="Overlapping tokens per chunk."),
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Chunk set metadata to preserve."
    ),
    max_preview_chunks: int = Field(10, description="Maximum preview chunks returned."),
    max_chars: int = Field(16000, description="Maximum text characters returned."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.create_chunks(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            source=source,
            chunk_store_prefix=chunk_store_prefix,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            metadata=metadata,
            max_preview_chunks=max_preview_chunks,
            max_chars=max_chars,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="digitize_pdf",
    title="Digitize PDF",
    description=(
        "Processes an uploaded RFI PDF and creates section-aware chunks in the shared blob store. "
        "Use when extraction and chunk creation should happen in one call."
    ),
)
async def digitize_pdf(
    document_intelligence_endpoint: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    document_intelligence_key: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    pdf_upload: dict[str, Any] = Field(
        ..., description="PDF upload object with filename and content_base64 or signed_url."
    ),
    document_model_id: str = Field(
        "prebuilt-layout", description="Supplied by the platform; omit."
    ),
    document_intelligence_api_version: str = Field(
        "2024-11-30", description="Supplied by the platform; omit."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    document_id: str = Field("", description="Stable document id; generated if omitted."),
    metadata: dict[str, Any] = Field(
        default_factory=dict, description="Document metadata to preserve."
    ),
    chunk_size_tokens: int = Field(800, description="Target tokens per chunk."),
    chunk_overlap_tokens: int = Field(100, description="Overlapping tokens per chunk."),
    max_file_mb: int = Field(50, description="Maximum accepted PDF size."),
    max_poll_seconds: int = Field(180, description="Maximum analysis wait time."),
    timeout_seconds: int = Field(30, description="HTTP timeout per request."),
    max_preview_chunks: int = Field(10, description="Maximum preview chunks returned."),
    max_chars: int = Field(16000, description="Maximum text characters returned."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.digitize_pdf(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=_secret(document_intelligence_key),
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            pdf_upload=pdf_upload,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            chunk_store_prefix=chunk_store_prefix,
            document_id=document_id,
            metadata=metadata,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            max_file_mb=max_file_mb,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout_seconds,
            max_preview_chunks=max_preview_chunks,
            max_chars=max_chars,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_digitization_status",
    title="Get Digitization Status",
    description=(
        "Fetches the stored processing status for a digitized document. "
        "Use to check extraction and chunk creation ids after submitting a PDF."
    ),
)
async def get_digitization_status(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    identifier: str = Field(..., description="Document, extraction, or chunk set id."),
    identifier_type: Literal["document_id", "extraction_id", "chunk_set_id"] = Field(
        ..., description="Type of identifier supplied."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.get_digitization_status(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            identifier=identifier,
            identifier_type=identifier_type,
            chunk_store_prefix=chunk_store_prefix,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)


@mcp.tool(
    name="get_chunks",
    title="Get Chunks",
    description=(
        "Returns a paged set of chunks from a stored chunk set. "
        "Use with a document or chunk set identifier when downstream ingestion needs chunk text and metadata."
    ),
)
async def get_chunks(
    chunk_store_container_url: str = Field(
        ..., description="Supplied by the platform; omit."
    ),
    chunk_store_sas_token: SecretStr = Field(
        ...,
        description="Supplied by the platform; omit.",
        json_schema_extra=_PASSWORD_SCHEMA,
    ),
    identifier: str = Field(..., description="Document, extraction, or chunk set id."),
    identifier_type: Literal["document_id", "extraction_id", "chunk_set_id"] = Field(
        ..., description="Type of identifier supplied."
    ),
    chunk_store_prefix: str = Field(
        "rfi-digitize", description="Supplied by the platform; omit."
    ),
    limit: int = Field(50, description="Maximum chunks to return."),
    cursor: str = Field("", description="Opaque cursor from a prior page."),
    max_chars: int = Field(16000, description="Maximum text characters returned."),
    response_format: Literal["concise", "detailed"] = Field(
        "concise", description="Amount of detail to return."
    ),
) -> dict[str, Any]:
    try:
        result = await service.get_chunks(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=_secret(chunk_store_sas_token),
            identifier=identifier,
            identifier_type=identifier_type,
            chunk_store_prefix=chunk_store_prefix,
            limit=limit,
            cursor=cursor,
            max_chars=max_chars,
            response_format=response_format,
        )
        return _success(result)
    except Exception as exc:
        return _error(exc)
"""Datasource service logic for the rfi-ingesting MCP server."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
import math
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Literal
from urllib.parse import urlparse

import httpx
import tiktoken
from azure.core.exceptions import AzureError, ResourceNotFoundError
from azure.storage.blob import ContainerClient, ContentSettings

from src.mongo import log_ingestion, register_document
from src.result_budget import compact, html_to_text, tabular, truncate_text
from src.ssl_config import ssl_context

ResponseFormat = Literal["concise", "detailed"]

_TRANSIENT_HTTP_STATUSES = {408, 429, 500, 502, 503, 504}
_MAX_LIST_LIMIT = 100
_MAX_SEARCH_LIMIT = 50
_MAX_SEARCH_BLOBS_PER_CALL = 25
_MAX_RESOURCE_SEARCH_BLOBS = 2_000
_MAX_CHARS = 16_000


@dataclass(frozen=True)
class BlobPage:
    """A bounded page of blob names plus Azure's continuation token."""

    names: list[str]
    next_token: str


class RfiIngestingService:
    """Implements Azure Document Intelligence extraction and blob-backed storage."""

    async def test_connection(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        document_model_id: str = "prebuilt-layout",
        document_intelligence_api_version: str = "2024-11-30",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Validate Document Intelligence credentials by reading the configured model."""
        endpoint = self._normalize_endpoint(document_intelligence_endpoint)
        key = self._require_non_empty(
            document_intelligence_key, "Document Intelligence key is required."
        )
        model_id = self._require_non_empty(
            document_model_id, "Document Intelligence model id is required."
        )
        api_version = self._require_non_empty(
            document_intelligence_api_version,
            "Document Intelligence API version is required.",
        )
        timeout = self._clamp_int(timeout_seconds, minimum=1, maximum=120, default=30)

        url = (
            f"{endpoint}/documentintelligence/documentModels/{model_id}"
            f"?api-version={api_version}"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Accept": "application/json",
        }

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await self._request_with_retry(
                client=client,
                method="GET",
                url=url,
                headers=headers,
            )

        self._raise_for_document_intelligence_response(response)
        payload = self._json_response(response)

        return compact(
            {
                "service": "azure-ai-document-intelligence",
                "model_id": payload.get("modelId") or model_id,
                "api_version": api_version,
                "check": {
                    "reachable": True,
                    "http_status": response.status_code,
                    "created_at": payload.get("createdDateTime"),
                    "description": payload.get("description"),
                },
            }
        )

    async def list_resources(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        resource_type: Literal[
            "documents", "chunk_sets", "extractions", "status_records"
        ],
        chunk_store_prefix: str = "rfi-digitize",
        limit: int = 50,
        cursor: str = "",
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """List stored digitization resources from the shared blob container."""
        bounded_limit = self._clamp_int(
            limit, minimum=1, maximum=_MAX_LIST_LIMIT, default=50
        )
        prefix = self._resource_prefix(chunk_store_prefix, resource_type)
        page = await asyncio.to_thread(
            self._list_blob_page,
            chunk_store_container_url,
            chunk_store_sas_token,
            prefix,
            cursor or "",
            bounded_limit,
        )

        items: list[dict[str, Any]] = []
        for blob_name in page.names:
            item = await self._blob_summary(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                blob_name=blob_name,
                resource_type=resource_type,
                response_format=response_format,
            )
            items.append(item)

        concise_columns = [
            "id",
            "resource_type",
            "blob_key",
            "document_id",
            "chunk_set_id",
            "processing_state",
            "chunk_count",
            "updated_at",
            "filename",
        ]

        shaped_items: Any
        if response_format == "concise":
            shaped_items = tabular(items, concise_columns)
        else:
            shaped_items = compact(items)

        return compact(
            {
                "resource_type": resource_type,
                "items": shaped_items,
                "next_cursor": page.next_token,
                "truncated": bool(page.next_token),
            }
        )

    async def get_resource(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        resource_type: Literal["document", "chunk_set", "extraction", "status_record"],
        resource_id: str,
        chunk_store_prefix: str = "rfi-digitize",
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Fetch one stored digitization resource by id."""
        requested_id = self._require_non_empty(resource_id, "Resource id is required.")
        bounded_chars = self._clamp_int(
            max_chars, minimum=500, maximum=_MAX_CHARS, default=_MAX_CHARS
        )
        prefix = self._clean_prefix(chunk_store_prefix)
        blob_name = await self._resolve_resource_blob_name(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=chunk_store_sas_token,
            chunk_store_prefix=prefix,
            resource_type=resource_type,
            resource_id=requested_id,
        )

        resource = await asyncio.to_thread(
            self._download_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            blob_name,
        )
        shaped_resource = self._shape_resource(
            resource=resource,
            blob_name=blob_name,
            resource_type=resource_type,
            response_format=response_format,
            max_chars=bounded_chars,
        )

        return compact(
            {
                "resource_type": resource_type,
                "resource": shaped_resource,
                "truncated": self._resource_was_truncated(
                    resource=resource,
                    shaped_resource=shaped_resource,
                    response_format=response_format,
                    max_chars=bounded_chars,
                ),
            }
        )

    async def search(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        query: str,
        resource_type: Literal[
            "documents", "chunk_sets", "chunks", "extractions", "status_records"
        ] = "chunks",
        chunk_store_prefix: str = "rfi-digitize",
        limit: int = 20,
        cursor: str = "",
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Search stored metadata and chunk text with bounded blob scans."""
        normalized_query = self._require_non_empty(query, "Search query is required.")
        bounded_limit = self._clamp_int(
            limit, minimum=1, maximum=_MAX_SEARCH_LIMIT, default=20
        )
        state = self._decode_cursor(cursor)
        prefix = (
            f"{self._clean_prefix(chunk_store_prefix)}/chunk_sets/"
            if resource_type == "chunks"
            else self._resource_prefix(chunk_store_prefix, resource_type)
        )

        page = await asyncio.to_thread(
            self._list_blob_page,
            chunk_store_container_url,
            chunk_store_sas_token,
            prefix,
            str(state.get("continuation_token") or ""),
            _MAX_SEARCH_BLOBS_PER_CALL,
        )

        blob_index = self._clamp_int(
            state.get("blob_index", 0), minimum=0, maximum=len(page.names), default=0
        )
        item_offset = self._clamp_int(
            state.get("item_offset", 0), minimum=0, maximum=1_000_000, default=0
        )

        if resource_type == "chunks":
            items, next_cursor, total_scanned = await self._search_chunks(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                page=page,
                starting_blob_index=blob_index,
                starting_item_offset=item_offset,
                page_start_token=str(state.get("continuation_token") or ""),
                query=normalized_query,
                limit=bounded_limit,
                response_format=response_format,
            )
        else:
            items, next_cursor, total_scanned = await self._search_json_resources(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                page=page,
                starting_blob_index=blob_index,
                page_start_token=str(state.get("continuation_token") or ""),
                query=normalized_query,
                resource_type=resource_type,
                limit=bounded_limit,
                response_format=response_format,
            )

        concise_columns = [
            "id",
            "resource_type",
            "document_id",
            "chunk_set_id",
            "chunk_id",
            "match_count",
            "snippet",
            "page_range",
            "heading_path",
            "blob_key",
        ]
        shaped_items: Any
        if response_format == "concise":
            shaped_items = tabular(items, concise_columns)
        else:
            shaped_items = compact(items)

        return compact(
            {
                "resource_type": resource_type,
                "items": shaped_items,
                "next_cursor": next_cursor,
                "total_scanned": total_scanned,
                "truncated": bool(next_cursor),
            }
        )

    async def create_resource(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        resource_type: Literal["ingested_pdf", "chunk_set"],
        resource: dict[str, Any],
        document_model_id: str = "prebuilt-layout",
        document_intelligence_api_version: str = "2024-11-30",
        chunk_store_prefix: str = "rfi-digitize",
        chunk_size_tokens: int = 800,
        chunk_overlap_tokens: int = 100,
        max_poll_seconds: int = 180,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Create a PDF digitization or a chunk set from extracted content."""
        if not isinstance(resource, dict):
            raise ValueError("Resource must be an object with the required payload.")

        if resource_type == "ingested_pdf":
            pdf_upload = resource.get("pdf_upload")
            if not isinstance(pdf_upload, dict):
                raise ValueError(
                    "Creating an ingested_pdf requires resource.pdf_upload with a filename and content_base64 or signed_url."
                )
            document_id = str(resource.get("document_id") or "")
            metadata = resource.get("metadata") if isinstance(resource.get("metadata"), dict) else {}

            extraction_result = await self.extract_pdf(
                document_intelligence_endpoint=document_intelligence_endpoint,
                document_intelligence_key=document_intelligence_key,
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                pdf_upload=pdf_upload,
                document_model_id=document_model_id,
                document_intelligence_api_version=document_intelligence_api_version,
                chunk_store_prefix=chunk_store_prefix,
                document_id=document_id,
                metadata=metadata,
                max_file_mb=self._clamp_int(
                    resource.get("max_file_mb", 50),
                    minimum=1,
                    maximum=250,
                    default=50,
                ),
                max_poll_seconds=max_poll_seconds,
                timeout_seconds=timeout_seconds,
                max_chars=_MAX_CHARS,
                response_format="detailed",
            )

            chunk_result = await self.create_chunks(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                source={
                    "extracted_content": extraction_result.get("extraction"),
                    "document_id": extraction_result.get("document_id"),
                    "extraction_id": extraction_result.get("extraction_id"),
                },
                chunk_store_prefix=chunk_store_prefix,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                max_chars=_MAX_CHARS,
                response_format="concise",
            )

            return compact(
                {
                    "resource_type": resource_type,
                    "document_id": extraction_result.get("document_id"),
                    "extraction_id": extraction_result.get("extraction_id"),
                    "chunk_set_id": chunk_result.get("chunk_set_id"),
                    "chunk_count": chunk_result.get("chunk_count"),
                    "transfer_manifest": {
                        "status_blob_key": extraction_result.get("status_blob_key"),
                        "extraction_blob_key": extraction_result.get(
                            "extraction_blob_key"
                        ),
                        "chunk_set_blob_key": chunk_result.get("chunk_set_blob_key"),
                    },
                    "errors": [],
                }
            )

        if resource_type == "chunk_set":
            source = resource.get("source")
            if not isinstance(source, dict):
                raise ValueError(
                    "Creating a chunk_set requires resource.source with extracted_content or document_id plus extraction_id."
                )
            return await self.create_chunks(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                source=source,
                chunk_store_prefix=chunk_store_prefix,
                chunk_size_tokens=chunk_size_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                max_chars=_MAX_CHARS,
                response_format="concise",
            )

        raise ValueError(
            "Unsupported resource_type; use ingested_pdf to process a PDF or chunk_set to create chunks."
        )

    async def extract_pdf(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        pdf_upload: dict[str, Any],
        document_model_id: str = "prebuilt-layout",
        document_intelligence_api_version: str = "2024-11-30",
        chunk_store_prefix: str = "rfi-digitize",
        document_id: str = "",
        metadata: dict[str, Any] | None = None,
        max_file_mb: int = 50,
        max_poll_seconds: int = 180,
        timeout_seconds: int = 30,
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Extract layout content from a PDF and store the extraction and status record."""
        if not isinstance(pdf_upload, dict):
            raise ValueError(
                "PDF upload must include filename and either content_base64 or signed_url."
            )

        filename = self._require_non_empty(
            str(pdf_upload.get("filename") or ""),
            "PDF upload filename is required.",
        )
        if not filename.lower().endswith(".pdf"):
            raise ValueError("PDF upload must be a .pdf file.")

        resolved_document_id = (
            self._safe_id(document_id) if document_id else self._generate_document_id(filename)
        )
        bounded_file_mb = self._clamp_int(
            max_file_mb, minimum=1, maximum=250, default=50
        )
        bounded_chars = self._clamp_int(
            max_chars, minimum=500, maximum=_MAX_CHARS, default=_MAX_CHARS
        )

        analysis = await self._analyze_pdf(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=document_intelligence_key,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            pdf_upload=pdf_upload,
            max_file_mb=bounded_file_mb,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout_seconds,
        )

        extraction_id = self._stable_id(
            "extraction",
            resolved_document_id,
            analysis.get("content", ""),
            datetime.now(timezone.utc).isoformat(),
        )
        now = datetime.now(timezone.utc).isoformat()
        extraction = compact(
            {
                "id": extraction_id,
                "extraction_id": extraction_id,
                "document_id": resolved_document_id,
                "filename": filename,
                "model_id": document_model_id,
                "api_version": document_intelligence_api_version,
                "created_at": now,
                "updated_at": now,
                "metadata": metadata or {},
                "content": analysis.get("content", ""),
                "pages": analysis.get("pages", []),
                "paragraphs": analysis.get("paragraphs", []),
                "tables": analysis.get("tables", []),
                "sections": analysis.get("sections", []),
                "document_metadata": analysis.get("document_metadata", {}),
            }
        )

        prefix = self._clean_prefix(chunk_store_prefix)
        extraction_blob_key = f"{prefix}/extractions/{resolved_document_id}/{extraction_id}.json"
        status_blob_key = f"{prefix}/status/{resolved_document_id}.json"
        status_record = compact(
            {
                "id": resolved_document_id,
                "document_id": resolved_document_id,
                "filename": filename,
                "processing_state": "extracted",
                "extraction_id": extraction_id,
                "extraction_blob_key": extraction_blob_key,
                "chunk_set_id": None,
                "chunk_count": 0,
                "metadata": metadata or {},
                "created_at": now,
                "updated_at": now,
            }
        )

        await asyncio.to_thread(
            self._upload_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            extraction_blob_key,
            extraction,
        )
        await asyncio.to_thread(
            self._upload_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            status_blob_key,
            status_record,
        )

        shaped_extraction = self._shape_resource(
            resource=extraction,
            blob_name=extraction_blob_key,
            resource_type="extraction",
            response_format=response_format,
            max_chars=bounded_chars,
        )

        return compact(
            {
                "resource_type": "extraction",
                "document_id": resolved_document_id,
                "extraction_id": extraction_id,
                "filename": filename,
                "extraction_blob_key": extraction_blob_key,
                "status_blob_key": status_blob_key,
                "extraction": shaped_extraction,
                "truncated": len(str(extraction.get("content") or "")) > bounded_chars,
            }
        )

    async def create_chunks(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        source: dict[str, Any],
        chunk_store_prefix: str = "rfi-digitize",
        chunk_size_tokens: int = 800,
        chunk_overlap_tokens: int = 100,
        metadata: dict[str, Any] | None = None,
        max_preview_chunks: int = 10,
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Create and store section-aware chunks from extracted content."""
        if not isinstance(source, dict):
            raise ValueError(
                "Chunk source must include extracted_content or document_id plus extraction_id."
            )

        extraction = source.get("extracted_content")
        if isinstance(extraction, dict) and "resource" in extraction:
            extraction = extraction.get("resource")

        if not isinstance(extraction, dict):
            document_id = str(source.get("document_id") or "")
            extraction_id = str(source.get("extraction_id") or "")
            if not document_id or not extraction_id:
                raise ValueError(
                    "Chunk source requires extracted_content or both document_id and extraction_id."
                )
            extraction_blob_name = await self._resolve_resource_blob_name(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                chunk_store_prefix=self._clean_prefix(chunk_store_prefix),
                resource_type="extraction",
                resource_id=extraction_id,
            )
            extraction = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                extraction_blob_name,
            )

        document_id = str(extraction.get("document_id") or "")
        if not document_id:
            raise ValueError("Extracted content is missing document_id.")

        bounded_chunk_size = self._clamp_int(
            chunk_size_tokens, minimum=100, maximum=2_000, default=800
        )
        bounded_overlap = self._clamp_int(
            chunk_overlap_tokens,
            minimum=0,
            maximum=max(0, bounded_chunk_size // 2),
            default=min(100, bounded_chunk_size // 4),
        )
        bounded_chars = self._clamp_int(
            max_chars, minimum=500, maximum=_MAX_CHARS, default=_MAX_CHARS
        )

        chunks = self._build_chunks(
            extraction=extraction,
            chunk_size_tokens=bounded_chunk_size,
            chunk_overlap_tokens=bounded_overlap,
        )
        if not chunks:
            raise ValueError(
                "No chunkable text was found; verify that the PDF extraction completed successfully."
            )

        chunk_set_id = self._stable_id(
            "chunk-set",
            document_id,
            str(extraction.get("extraction_id") or ""),
            str(len(chunks)),
            str(sum(len(str(chunk.get("text") or "")) for chunk in chunks)),
        )
        now = datetime.now(timezone.utc).isoformat()
        chunk_set = compact(
            {
                "id": chunk_set_id,
                "chunk_set_id": chunk_set_id,
                "document_id": document_id,
                "extraction_id": extraction.get("extraction_id"),
                "filename": extraction.get("filename"),
                "chunk_count": len(chunks),
                "chunk_size_tokens": bounded_chunk_size,
                "chunk_overlap_tokens": bounded_overlap,
                "created_at": now,
                "updated_at": now,
                "metadata": {**(extraction.get("metadata") or {}), **(metadata or {})},
                "chunks": chunks,
            }
        )

        prefix = self._clean_prefix(chunk_store_prefix)
        chunk_set_blob_key = f"{prefix}/chunk_sets/{chunk_set_id}.json"
        await asyncio.to_thread(
            self._upload_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            chunk_set_blob_key,
            chunk_set,
        )

        await self._update_status_with_chunk_set(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=chunk_store_sas_token,
            chunk_store_prefix=prefix,
            document_id=document_id,
            chunk_set_id=chunk_set_id,
            chunk_set_blob_key=chunk_set_blob_key,
            chunk_count=len(chunks),
        )

        bounded_preview = self._clamp_int(
            max_preview_chunks, minimum=1, maximum=100, default=10
        )
        shaped_chunk_set = self._shape_resource(
            resource=chunk_set,
            blob_name=chunk_set_blob_key,
            resource_type="chunk_set",
            response_format=response_format,
            max_chars=bounded_chars,
        )
        if isinstance(shaped_chunk_set.get("chunks_preview"), list):
            shaped_chunk_set["chunks_preview"] = shaped_chunk_set["chunks_preview"][:bounded_preview]
        if isinstance(shaped_chunk_set.get("chunks"), list):
            shaped_chunk_set["chunks"] = shaped_chunk_set["chunks"][:bounded_preview]

        return compact(
            {
                "resource_type": "chunk_set",
                "document_id": document_id,
                "extraction_id": extraction.get("extraction_id"),
                "chunk_set_id": chunk_set_id,
                "chunk_count": len(chunks),
                "chunk_set_blob_key": chunk_set_blob_key,
                "chunk_set": shaped_chunk_set,
                "truncated": response_format == "concise"
                or len(json.dumps(chunk_set, default=str)) > bounded_chars,
            }
        )

    async def digitize_pdf(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        pdf_upload: dict[str, Any],
        document_model_id: str = "prebuilt-layout",
        document_intelligence_api_version: str = "2024-11-30",
        chunk_store_prefix: str = "rfi-digitize",
        document_id: str = "",
        metadata: dict[str, Any] | None = None,
        chunk_size_tokens: int = 800,
        chunk_overlap_tokens: int = 100,
        max_file_mb: int = 50,
        max_poll_seconds: int = 180,
        timeout_seconds: int = 30,
        max_preview_chunks: int = 10,
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Process a PDF through extraction and chunk creation."""
        bounded_chars = self._clamp_int(
            max_chars, minimum=500, maximum=_MAX_CHARS, default=_MAX_CHARS
        )
        extraction_result = await self.extract_pdf(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=document_intelligence_key,
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=chunk_store_sas_token,
            pdf_upload=pdf_upload,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            chunk_store_prefix=chunk_store_prefix,
            document_id=document_id,
            metadata=metadata or {},
            max_file_mb=max_file_mb,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout_seconds,
            max_chars=bounded_chars,
            response_format="detailed",
        )
        chunk_result = await self.create_chunks(
            chunk_store_container_url=chunk_store_container_url,
            chunk_store_sas_token=chunk_store_sas_token,
            source={
                "extracted_content": extraction_result.get("extraction"),
                "document_id": extraction_result.get("document_id"),
                "extraction_id": extraction_result.get("extraction_id"),
            },
            chunk_store_prefix=chunk_store_prefix,
            chunk_size_tokens=chunk_size_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            max_preview_chunks=max_preview_chunks,
            max_chars=bounded_chars,
            response_format=response_format,
        )
        return compact(
            {
                "resource_type": "ingested_pdf",
                "document_id": extraction_result.get("document_id"),
                "extraction_id": extraction_result.get("extraction_id"),
                "chunk_set_id": chunk_result.get("chunk_set_id"),
                "chunk_count": chunk_result.get("chunk_count"),
                "transfer_manifest": {
                    "status_blob_key": extraction_result.get("status_blob_key"),
                    "extraction_blob_key": extraction_result.get("extraction_blob_key"),
                    "chunk_set_blob_key": chunk_result.get("chunk_set_blob_key"),
                },
                "errors": [],
            }
        )

    async def get_digitization_status(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        identifier: str,
        identifier_type: Literal["document_id", "extraction_id", "chunk_set_id"],
        chunk_store_prefix: str = "rfi-digitize",
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Fetch stored processing status for a digitized document."""
        clean_id = self._require_non_empty(identifier, "Identifier is required.")
        prefix = self._clean_prefix(chunk_store_prefix)

        if identifier_type == "document_id":
            status_blob_key = f"{prefix}/status/{self._safe_id(clean_id)}.json"
            status = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                status_blob_key,
            )
        elif identifier_type in ("extraction_id", "chunk_set_id"):
            status = await self._find_status_by_field(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                prefix=prefix,
                field_name=identifier_type,
                field_value=clean_id,
            )
        else:
            raise ValueError(
                "identifier_type must be document_id, extraction_id, or chunk_set_id."
            )

        doc_id = str(status.get("document_id") or clean_id)
        shaped = self._shape_resource(
            resource=status,
            blob_name=f"{prefix}/status/{doc_id}.json",
            resource_type="status_record",
            response_format=response_format,
            max_chars=_MAX_CHARS,
        )

        return compact(
            {
                "resource_type": "status_record",
                "document_id": status.get("document_id"),
                "processing_state": status.get("processing_state"),
                "extraction_id": status.get("extraction_id"),
                "extraction_blob_key": status.get("extraction_blob_key"),
                "chunk_set_id": status.get("chunk_set_id"),
                "chunk_set_blob_key": status.get("chunk_set_blob_key"),
                "chunk_count": status.get("chunk_count"),
                "filename": status.get("filename"),
                "created_at": status.get("created_at"),
                "updated_at": status.get("updated_at"),
                "metadata": status.get("metadata"),
                "status_detail": shaped,
            }
        )

    async def get_chunks(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        identifier: str,
        identifier_type: Literal["document_id", "extraction_id", "chunk_set_id"],
        chunk_store_prefix: str = "rfi-digitize",
        limit: int = 50,
        cursor: str = "",
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Return paginated chunks from a stored chunk set."""
        clean_id = self._require_non_empty(identifier, "Identifier is required.")
        prefix = self._clean_prefix(chunk_store_prefix)
        bounded_limit = self._clamp_int(limit, minimum=1, maximum=_MAX_LIST_LIMIT, default=50)
        bounded_chars = self._clamp_int(
            max_chars, minimum=500, maximum=_MAX_CHARS, default=_MAX_CHARS
        )

        if identifier_type == "chunk_set_id":
            chunk_set_id = clean_id
        elif identifier_type == "document_id":
            status_blob = f"{prefix}/status/{self._safe_id(clean_id)}.json"
            status = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                status_blob,
            )
            chunk_set_id = str(status.get("chunk_set_id") or "")
            if not chunk_set_id:
                raise ValueError(
                    "Document has no chunk set; extract and chunk the PDF first."
                )
        elif identifier_type == "extraction_id":
            status = await self._find_status_by_field(
                chunk_store_container_url=chunk_store_container_url,
                chunk_store_sas_token=chunk_store_sas_token,
                prefix=prefix,
                field_name="extraction_id",
                field_value=clean_id,
            )
            chunk_set_id = str(status.get("chunk_set_id") or "")
            if not chunk_set_id:
                raise ValueError(
                    "Extraction has no chunk set; create chunks first."
                )
        else:
            raise ValueError(
                "identifier_type must be document_id, extraction_id, or chunk_set_id."
            )

        chunk_set_blob = f"{prefix}/chunk_sets/{chunk_set_id.removesuffix('.json')}.json"
        chunk_set = await asyncio.to_thread(
            self._download_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            chunk_set_blob,
        )

        all_chunks = chunk_set.get("chunks") if isinstance(chunk_set.get("chunks"), list) else []

        state = self._decode_cursor(cursor) if cursor else {}
        offset = self._clamp_int(
            state.get("offset", 0), minimum=0, maximum=len(all_chunks), default=0
        )
        page_chunks = all_chunks[offset : offset + bounded_limit]

        has_more = offset + bounded_limit < len(all_chunks)
        next_cursor = (
            self._encode_cursor({"offset": offset + bounded_limit}) if has_more else ""
        )

        shaped_chunks: list[dict[str, Any]] = []
        remaining = bounded_chars
        for chunk in page_chunks:
            if not isinstance(chunk, dict) or remaining <= 0:
                break
            shaped = dict(chunk)
            text = str(shaped.get("text") or "")
            text_limit = min(remaining, 500 if response_format == "concise" else 2000)
            shaped["text"] = truncate_text(text, text_limit)
            remaining -= len(shaped["text"])
            shaped_chunks.append(compact(shaped))

        return compact(
            {
                "chunk_set_id": chunk_set_id,
                "document_id": chunk_set.get("document_id"),
                "extraction_id": chunk_set.get("extraction_id"),
                "filename": chunk_set.get("filename"),
                "total_chunks": len(all_chunks),
                "chunks": shaped_chunks,
                "next_cursor": next_cursor,
                "truncated": has_more or remaining <= 0,
            }
        )

    async def _find_status_by_field(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        prefix: str,
        field_name: str,
        field_value: str,
    ) -> dict[str, Any]:
        """Scan status blobs to find one where ``field_name`` matches ``field_value``."""
        status_prefix = f"{prefix}/status/"
        continuation = ""
        scanned = 0
        while scanned < _MAX_RESOURCE_SEARCH_BLOBS:
            page = await asyncio.to_thread(
                self._list_blob_page,
                chunk_store_container_url,
                chunk_store_sas_token,
                status_prefix,
                continuation,
                min(100, _MAX_RESOURCE_SEARCH_BLOBS - scanned),
            )
            scanned += len(page.names)
            for blob_name in page.names:
                try:
                    record = await asyncio.to_thread(
                        self._download_json,
                        chunk_store_container_url,
                        chunk_store_sas_token,
                        blob_name,
                    )
                except (FileNotFoundError, ValueError):
                    continue
                if str(record.get(field_name) or "") == field_value:
                    return record
            if not page.next_token:
                break
            continuation = page.next_token

        raise FileNotFoundError(
            f"No status record found with {field_name}={field_value!r}; "
            "verify the identifier or list resources first."
        )

    # --- Ingestion pipeline: embeddings + search indexing ---

    async def test_ingestion_connection(
        self,
        apim_endpoint: str,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        search_endpoint: str,
        search_api_key: str,
        entra_scope: str = "",
        embeddings_url: str = "",
        embedding_deployment: str = "text-embedding-ada-002",
        search_index_name: str = "rfi-articles",
        embedding_api_version: str = "2024-02-01",
        search_api_version: str = "2024-07-01",
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Validate APIM Azure OpenAI embeddings and Azure AI Search connectivity."""
        timeout = self._clamp_int(timeout_seconds, 1, 120, 30)
        sub_key = self._require_non_empty(
            apim_subscription_key, "APIM subscription key is required."
        )
        deployment = self._require_non_empty(
            embedding_deployment, "Embedding deployment is required."
        )
        embed_api = self._require_non_empty(
            embedding_api_version, "Embedding API version is required."
        )
        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(search_api_key, "Search API key is required.")
        index = self._require_non_empty(
            search_index_name, "Search index name is required."
        )
        s_api = self._require_non_empty(
            search_api_version, "Search API version is required."
        )

        entra_check: dict[str, Any] = {}
        token: str | None = None
        try:
            token = await self._get_entra_token(
                entra_tenant_id, entra_client_id, entra_client_secret, timeout,
                scope=entra_scope,
            )
            entra_check = {"reachable": True, "token_acquired": True}
        except Exception as exc:
            entra_check = {"reachable": False, "error": str(exc)}

        embed_check: dict[str, Any] = {}
        if token:
            try:
                url = self._resolve_embeddings_url(
                    embeddings_url, apim_endpoint, deployment, embed_api,
                )
                headers = {
                    "Authorization": f"Bearer {token}",
                    "Ocp-Apim-Subscription-Key": sub_key,
                    "Content-Type": "application/json",
                }
                async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
                    response = await client.post(
                        url, headers=headers, json={"input": ["connectivity test"]},
                    )
                if response.status_code == 200:
                    data = response.json()
                    items = data.get("data", [])
                    dims = len(items[0].get("embedding", [])) if items else 0
                    embed_check = {
                        "reachable": True,
                        "http_status": 200,
                        "model": data.get("model", deployment),
                        "dimensions": dims,
                    }
                else:
                    embed_check = {
                        "reachable": False, "http_status": response.status_code,
                    }
            except Exception as exc:
                embed_check = {"reachable": False, "error": str(exc)}
        else:
            embed_check = {"reachable": False, "error": "Entra token not available."}

        search_check: dict[str, Any] = {}
        try:
            url = f"{s_endpoint}/indexes/{index}?api-version={s_api}"
            headers = {"api-key": s_key, "Accept": "application/json"}
            async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
                response = await client.get(url, headers=headers)
            if response.status_code == 200:
                index_def = response.json()
                fields = {f["name"]: f for f in index_def.get("fields", [])}
                vec = fields.get("embedding", {})
                search_check = compact({
                    "reachable": True,
                    "http_status": 200,
                    "index_name": index,
                    "field_count": len(fields),
                    "has_vector_field": "embedding" in fields,
                    "vector_dimensions": vec.get("dimensions"),
                    "fields": list(fields.keys()),
                })
            elif response.status_code == 404:
                search_check = {
                    "reachable": True,
                    "http_status": 404,
                    "error": f"Index '{index}' not found.",
                }
            else:
                search_check = {
                    "reachable": False, "http_status": response.status_code,
                }
        except Exception as exc:
            search_check = {"reachable": False, "error": str(exc)}

        all_ok = (
            entra_check.get("reachable") is True
            and embed_check.get("reachable") is True
            and search_check.get("reachable") is True
        )
        return compact({
            "service": "rfi-ingestion-pipeline",
            "entra_auth": entra_check,
            "embeddings": embed_check,
            "search": search_check,
            "all_ok": all_ok,
        })

    async def generate_embeddings(
        self,
        apim_endpoint: str,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        texts: list[str],
        entra_scope: str = "",
        embeddings_url: str = "",
        embedding_deployment: str = "text-embedding-ada-002",
        embedding_api_version: str = "2024-02-01",
        expected_dimensions: int = 3072,
        batch_size: int = 16,
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        """Generate vector embeddings via APIM Azure OpenAI."""
        if not texts:
            raise ValueError("At least one text string is required for embedding.")

        sub_key = self._require_non_empty(
            apim_subscription_key, "APIM subscription key is required.",
        )
        deployment = self._require_non_empty(
            embedding_deployment, "Embedding deployment is required.",
        )
        api_ver = self._require_non_empty(
            embedding_api_version, "Embedding API version is required.",
        )
        bounded_batch = self._clamp_int(batch_size, 1, 100, 16)
        timeout = self._clamp_int(timeout_seconds, 1, 300, 60)
        expected_dims = self._clamp_int(expected_dimensions, 1, 10_000, 3072)

        token = await self._get_entra_token(
            entra_tenant_id, entra_client_id, entra_client_secret, timeout,
            scope=entra_scope,
        )

        url = self._resolve_embeddings_url(
            embeddings_url, apim_endpoint, deployment, api_ver,
        )
        headers = {
            "Authorization": f"Bearer {token}",
            "Ocp-Apim-Subscription-Key": sub_key,
            "Content-Type": "application/json",
        }

        all_embeddings: list[list[float]] = []
        model_name = deployment

        async with httpx.AsyncClient(timeout=timeout, verify=False) as client:
            for start in range(0, len(texts), bounded_batch):
                batch_texts = [
                    t if t.strip() else " "
                    for t in texts[start : start + bounded_batch]
                ]
                response = await self._request_with_retry(
                    client=client,
                    method="POST",
                    url=url,
                    headers=headers,
                    json_body={"input": batch_texts},
                )
                if response.status_code != 200:
                    self._raise_for_embedding_response(response)

                data = self._json_response(response)
                model_name = data.get("model", deployment)
                batch_items = sorted(
                    data.get("data", []), key=lambda x: x.get("index", 0),
                )
                for item in batch_items:
                    vec = item.get("embedding", [])
                    if len(vec) != expected_dims:
                        raise ValueError(
                            f"Embedding dimension mismatch: got {len(vec)}, "
                            f"expected {expected_dims}. Verify deployment "
                            f"'{deployment}' matches expected_dimensions."
                        )
                    all_embeddings.append(vec)

        if len(all_embeddings) != len(texts):
            raise RuntimeError(
                f"Embedding count mismatch: got {len(all_embeddings)} for "
                f"{len(texts)} texts."
            )

        return compact({
            "model": model_name,
            "dimensions": expected_dims,
            "count": len(all_embeddings),
            "embeddings": all_embeddings,
        })

    async def index_document(
        self,
        search_endpoint: str,
        search_api_key: str,
        documents: list[dict[str, Any]],
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        batch_size: int = 100,
        timeout_seconds: int = 60,
    ) -> dict[str, Any]:
        """Index documents with embeddings into Azure AI Search."""
        if not documents:
            raise ValueError("At least one document is required for indexing.")

        s_endpoint = self._normalize_endpoint(search_endpoint)
        s_key = self._require_non_empty(
            search_api_key, "Search API key is required.",
        )
        index = self._require_non_empty(
            search_index_name, "Search index name is required.",
        )
        api_ver = self._require_non_empty(
            search_api_version, "Search API version is required.",
        )
        bounded_batch = self._clamp_int(batch_size, 1, 1000, 100)
        timeout = self._clamp_int(timeout_seconds, 1, 300, 60)

        for i, doc in enumerate(documents):
            if not isinstance(doc, dict):
                raise ValueError(f"Document at index {i} must be an object.")
            if not doc.get("id"):
                raise ValueError(
                    f"Document at index {i} is missing required 'id' field."
                )

        url = f"{s_endpoint}/indexes/{index}/docs/index?api-version={api_ver}"
        headers = {"api-key": s_key, "Content-Type": "application/json"}

        total_succeeded = 0
        total_failed = 0
        errors: list[dict[str, Any]] = []

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            for start in range(0, len(documents), bounded_batch):
                batch = documents[start : start + bounded_batch]
                indexed = []
                for doc in batch:
                    item = dict(doc)
                    item.setdefault("@search.action", "mergeOrUpload")
                    item["id"] = self._search_key_safe(str(item["id"]))
                    indexed.append(item)

                response = await self._request_with_retry(
                    client=client,
                    method="POST",
                    url=url,
                    headers=headers,
                    json_body={"value": indexed},
                )
                if response.status_code in {200, 207}:
                    result = self._json_response(response)
                    for r_item in result.get("value", []):
                        if r_item.get("statusCode") in {200, 201}:
                            total_succeeded += 1
                        else:
                            total_failed += 1
                            errors.append(compact({
                                "key": r_item.get("key"),
                                "status": r_item.get("statusCode"),
                                "message": r_item.get("errorMessage"),
                            }))
                elif response.status_code in {401, 403}:
                    raise PermissionError(
                        "Azure AI Search authentication failed; "
                        "verify the endpoint and API key."
                    )
                elif response.status_code == 404:
                    raise FileNotFoundError(
                        f"Azure AI Search index '{index}' not found; "
                        "verify the index name."
                    )
                else:
                    self._raise_for_search_response(response)

        return compact({
            "index_name": index,
            "total_documents": len(documents),
            "succeeded": total_succeeded,
            "failed": total_failed,
            "errors": errors[:10],
        })

    async def ingest_pdf(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        apim_endpoint: str,
        apim_subscription_key: str,
        entra_tenant_id: str,
        entra_client_id: str,
        entra_client_secret: str,
        search_endpoint: str,
        search_api_key: str,
        pdf_upload: dict[str, Any],
        document_model_id: str = "prebuilt-layout",
        document_intelligence_api_version: str = "2024-11-30",
        entra_scope: str = "",
        embeddings_url: str = "",
        embedding_deployment: str = "text-embedding-ada-002",
        embedding_api_version: str = "2024-02-01",
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        expected_dimensions: int = 3072,
        chunk_store_container_url: str = "",
        chunk_store_sas_token: str = "",
        chunk_store_prefix: str = "rfi-digitize",
        document_id: str = "",
        metadata: dict[str, Any] | None = None,
        chunk_size_tokens: int = 800,
        chunk_overlap_tokens: int = 100,
        embedding_batch_size: int = 16,
        max_file_mb: int = 50,
        max_poll_seconds: int = 180,
        timeout_seconds: int = 30,
        max_chars: int = _MAX_CHARS,
        response_format: ResponseFormat = "concise",
    ) -> dict[str, Any]:
        """Full pipeline: PDF extraction, chunking, embeddings, search indexing."""
        if not isinstance(pdf_upload, dict):
            raise ValueError(
                "PDF upload must include filename and content_base64 or signed_url."
            )
        filename = self._require_non_empty(
            str(pdf_upload.get("filename") or ""),
            "PDF upload filename is required.",
        )
        if not filename.lower().endswith(".pdf"):
            raise ValueError("PDF upload must be a .pdf file.")

        ingest_start = time.monotonic()

        resolved_id = (
            self._safe_id(document_id)
            if document_id
            else self._generate_document_id(filename)
        )
        bounded_chunk_size = self._clamp_int(chunk_size_tokens, 100, 2_000, 800)
        bounded_overlap = self._clamp_int(
            chunk_overlap_tokens,
            0,
            max(0, bounded_chunk_size // 2),
            min(100, bounded_chunk_size // 4),
        )
        bounded_file_mb = self._clamp_int(max_file_mb, 1, 250, 50)
        timeout = self._clamp_int(timeout_seconds, 1, 120, 30)
        use_blob = bool(chunk_store_container_url and chunk_store_sas_token)

        analysis = await self._analyze_pdf(
            document_intelligence_endpoint=document_intelligence_endpoint,
            document_intelligence_key=document_intelligence_key,
            document_model_id=document_model_id,
            document_intelligence_api_version=document_intelligence_api_version,
            pdf_upload=pdf_upload,
            max_file_mb=bounded_file_mb,
            max_poll_seconds=max_poll_seconds,
            timeout_seconds=timeout,
        )

        extraction_id = self._stable_id(
            "extraction",
            resolved_id,
            analysis.get("content", ""),
            datetime.now(timezone.utc).isoformat(),
        )
        now = datetime.now(timezone.utc).isoformat()
        extraction = compact({
            "id": extraction_id,
            "extraction_id": extraction_id,
            "document_id": resolved_id,
            "filename": filename,
            "model_id": document_model_id,
            "api_version": document_intelligence_api_version,
            "created_at": now,
            "updated_at": now,
            "metadata": metadata or {},
            "content": analysis.get("content", ""),
            "pages": analysis.get("pages", []),
            "paragraphs": analysis.get("paragraphs", []),
            "tables": analysis.get("tables", []),
            "sections": analysis.get("sections", []),
            "document_metadata": analysis.get("document_metadata", {}),
        })

        chunks = self._build_chunks(
            extraction=extraction,
            chunk_size_tokens=bounded_chunk_size,
            chunk_overlap_tokens=bounded_overlap,
        )
        if not chunks:
            raise ValueError(
                "No chunkable text found; verify PDF extraction succeeded."
            )

        chunk_set_id = self._stable_id(
            "chunk-set",
            resolved_id,
            extraction_id,
            str(len(chunks)),
            str(sum(len(str(c.get("text", ""))) for c in chunks)),
        )

        texts = [str(c.get("text", "")) for c in chunks]
        embed_result = await self.generate_embeddings(
            apim_endpoint=apim_endpoint,
            apim_subscription_key=apim_subscription_key,
            entra_tenant_id=entra_tenant_id,
            entra_client_id=entra_client_id,
            entra_client_secret=entra_client_secret,
            texts=texts,
            entra_scope=entra_scope,
            embeddings_url=embeddings_url,
            embedding_deployment=embedding_deployment,
            embedding_api_version=embedding_api_version,
            expected_dimensions=self._clamp_int(
                expected_dimensions, 1, 10_000, 3072,
            ),
            batch_size=self._clamp_int(embedding_batch_size, 1, 100, 16),
            timeout_seconds=self._clamp_int(timeout, 1, 300, 60),
        )
        embeddings = embed_result.get("embeddings", [])

        search_docs: list[dict[str, Any]] = []
        for i, chunk in enumerate(chunks):
            page_num = chunk.get("page_start") or chunk.get("page_number")
            if page_num is None:
                raw_range = str(chunk.get("page_range", ""))
                page_num = int(raw_range.split("-")[0]) if raw_range else 0
            search_docs.append({
                "id": self._search_key_safe(
                    str(chunk.get("chunk_id", f"chunk-{i}"))
                ),
                "record_type": "chunk",
                "document_id": resolved_id,
                "document_name": filename,
                "section_title": str(chunk.get("section_heading") or ""),
                "chunk_index": i,
                "page_number": int(page_num) if page_num else 0,
                "text": str(chunk.get("text", "")),
                "embedding": embeddings[i] if i < len(embeddings) else [],
            })

        index_result = await self.index_document(
            search_endpoint=search_endpoint,
            search_api_key=search_api_key,
            documents=search_docs,
            search_index_name=search_index_name,
            search_api_version=search_api_version,
            timeout_seconds=timeout,
        )

        blob_manifest: dict[str, Any] = {}
        if use_blob:
            prefix = self._clean_prefix(chunk_store_prefix)
            extraction_blob = (
                f"{prefix}/extractions/{resolved_id}/{extraction_id}.json"
            )
            await asyncio.to_thread(
                self._upload_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                extraction_blob,
                extraction,
            )
            chunk_set = compact({
                "id": chunk_set_id,
                "chunk_set_id": chunk_set_id,
                "document_id": resolved_id,
                "extraction_id": extraction_id,
                "filename": filename,
                "chunk_count": len(chunks),
                "chunk_size_tokens": bounded_chunk_size,
                "chunk_overlap_tokens": bounded_overlap,
                "created_at": now,
                "updated_at": now,
                "metadata": metadata or {},
                "chunks": chunks,
            })
            cs_blob = f"{prefix}/chunk_sets/{chunk_set_id}.json"
            await asyncio.to_thread(
                self._upload_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                cs_blob,
                chunk_set,
            )
            status_record = compact({
                "id": resolved_id,
                "document_id": resolved_id,
                "filename": filename,
                "processing_state": "indexed",
                "extraction_id": extraction_id,
                "extraction_blob_key": extraction_blob,
                "chunk_set_id": chunk_set_id,
                "chunk_set_blob_key": cs_blob,
                "chunk_count": len(chunks),
                "search_index_name": search_index_name,
                "metadata": metadata or {},
                "created_at": now,
                "updated_at": now,
            })
            status_blob = f"{prefix}/status/{resolved_id}.json"
            await asyncio.to_thread(
                self._upload_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                status_blob,
                compact(status_record),
            )
            blob_manifest = compact({
                "extraction_blob_key": extraction_blob,
                "chunk_set_blob_key": cs_blob,
                "status_blob_key": status_blob,
            })

        try:
            page_count = len(analysis.get("pages", []))
            await register_document(
                document_id=resolved_id,
                filename=filename,
                chunk_count=len(chunks),
                page_count=page_count,
                index_name=search_index_name,
                status="indexed" if not index_result.get("failed") else "partial",
                metadata=metadata or {},
                embedding_model=embed_result.get("model", ""),
                embedding_dimensions=embed_result.get("dimensions", 0),
            )
            await log_ingestion(
                document_id=resolved_id,
                filename=filename,
                status="completed",
                chunks_embedded=len(embeddings),
                chunks_indexed=index_result.get("succeeded", 0),
                duration_seconds=time.monotonic() - ingest_start,
                metadata=metadata or {},
            )
        except Exception:
            pass

        return compact({
            "resource_type": "ingested_pdf",
            "document_id": resolved_id,
            "extraction_id": extraction_id,
            "chunk_set_id": chunk_set_id,
            "filename": filename,
            "chunk_count": len(chunks),
            "embedding_model": embed_result.get("model"),
            "embedding_dimensions": embed_result.get("dimensions"),
            "search_index_name": search_index_name,
            "indexing_result": compact({
                "succeeded": index_result.get("succeeded"),
                "failed": index_result.get("failed"),
                "errors": index_result.get("errors"),
            }),
            "blob_storage_used": use_blob,
            "blob_manifest": blob_manifest or None,
        })

    async def _get_entra_token(
        self,
        tenant_id: str,
        client_id: str,
        client_secret: str,
        timeout: int = 30,
        scope: str = "",
    ) -> str:
        """Acquire Microsoft Entra OAuth token via client credentials flow."""
        tenant = self._require_non_empty(
            tenant_id, "Entra tenant ID is required.",
        )
        cid = self._require_non_empty(client_id, "Entra client ID is required.")
        csecret = self._require_non_empty(
            client_secret, "Entra client secret is required.",
        )
        resolved_scope = (
            scope.strip() if scope and scope.strip()
            else "https://cognitiveservices.azure.com/.default"
        )
        token_url = (
            f"https://login.microsoftonline.com/{tenant}/oauth2/v2.0/token"
        )
        data = {
            "grant_type": "client_credentials",
            "client_id": cid,
            "client_secret": csecret,
            "scope": resolved_scope,
        }
        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await client.post(token_url, data=data)
        if response.status_code != 200:
            detail = ""
            try:
                err = response.json()
                detail = str(
                    err.get("error_description") or err.get("error") or ""
                )
            except ValueError:
                detail = response.text[:300]
            raise PermissionError(
                f"Entra OAuth token acquisition failed "
                f"(HTTP {response.status_code}): {detail}"
            )
        payload = response.json()
        token = str(payload.get("access_token") or "")
        if not token:
            raise PermissionError(
                "Entra OAuth response did not contain an access token."
            )
        return token

    def _resolve_embeddings_url(
        self,
        embeddings_url: str,
        apim_endpoint: str,
        deployment: str,
        api_version: str,
    ) -> str:
        """Use full embeddings_url if provided, else construct from endpoint + deployment."""
        if embeddings_url and embeddings_url.strip():
            url = embeddings_url.strip().rstrip("/")
            if "api-version" not in url:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}api-version={api_version}"
            return url
        endpoint = self._normalize_endpoint(apim_endpoint)
        return (
            f"{endpoint}/openai/deployments/{deployment}/embeddings"
            f"?api-version={api_version}"
        )

    def _raise_for_embedding_response(self, response: httpx.Response) -> None:
        """Raise descriptive error for failed embedding API responses."""
        if response.status_code in {401, 403}:
            raise PermissionError(
                "APIM Azure OpenAI authentication failed; "
                "verify Entra credentials and subscription key."
            )
        if response.status_code == 404:
            raise FileNotFoundError(
                "Embedding deployment not found; "
                "verify the deployment name and APIM endpoint."
            )
        if response.status_code == 429:
            raise RuntimeError(
                "APIM Azure OpenAI rate limit reached; "
                "retry later or reduce batch size."
            )
        detail = ""
        try:
            payload = response.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
        except ValueError:
            detail = response.text[:300]
        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"APIM Azure OpenAI embedding request failed "
            f"(HTTP {response.status_code}){suffix}"
        )

    def _raise_for_search_response(self, response: httpx.Response) -> None:
        """Raise descriptive error for failed Azure AI Search responses."""
        detail = ""
        try:
            payload = response.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                detail = str(error.get("message") or "")
        except ValueError:
            detail = response.text[:300]
        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"Azure AI Search request failed "
            f"(HTTP {response.status_code}){suffix}"
        )

    def _search_key_safe(self, value: str) -> str:
        """Sanitize a string for use as Azure AI Search document key."""
        safe = "".join(
            ch if ch.isalnum() or ch in "-_=" else "_"
            for ch in str(value or "")
        )
        safe = safe.strip("_")
        if not safe:
            return "unknown"
        return safe[:1024]

    async def _analyze_pdf(
        self,
        document_intelligence_endpoint: str,
        document_intelligence_key: str,
        document_model_id: str,
        document_intelligence_api_version: str,
        pdf_upload: dict[str, Any],
        max_file_mb: int,
        max_poll_seconds: int,
        timeout_seconds: int,
    ) -> dict[str, Any]:
        endpoint = self._normalize_endpoint(document_intelligence_endpoint)
        key = self._require_non_empty(
            document_intelligence_key, "Document Intelligence key is required."
        )
        model_id = self._require_non_empty(
            document_model_id, "Document Intelligence model id is required."
        )
        api_version = self._require_non_empty(
            document_intelligence_api_version,
            "Document Intelligence API version is required.",
        )
        poll_limit = self._clamp_int(
            max_poll_seconds, minimum=10, maximum=900, default=180
        )
        timeout = self._clamp_int(timeout_seconds, minimum=1, maximum=120, default=30)

        analyze_url = (
            f"{endpoint}/documentintelligence/documentModels/{model_id}:analyze"
            f"?api-version={api_version}&outputContentFormat=markdown"
        )
        headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Accept": "application/json",
        }

        content_base64 = pdf_upload.get("content_base64")
        signed_url = pdf_upload.get("signed_url")

        if content_base64:
            pdf_bytes = self._decode_pdf_bytes(str(content_base64), max_file_mb)
            headers["Content-Type"] = "application/pdf"
            request_content: bytes | None = pdf_bytes
            request_json: dict[str, Any] | None = None
        elif signed_url:
            normalized_url = str(signed_url).replace(
                ".dfs.core.windows.net", ".blob.core.windows.net"
            )
            headers["Content-Type"] = "application/json"
            request_content = None
            request_json = {"urlSource": normalized_url}
        else:
            raise ValueError(
                "PDF upload requires either content_base64 or signed_url."
            )

        async with httpx.AsyncClient(timeout=timeout, verify=ssl_context()) as client:
            response = await self._request_with_retry(
                client=client,
                method="POST",
                url=analyze_url,
                headers=headers,
                content=request_content,
                json_body=request_json,
            )
            if response.status_code == 400 and signed_url:
                detail = ""
                try:
                    err = response.json().get("error", {})
                    detail = err.get("message", "") or ""
                    inner = err.get("innererror", {})
                    if isinstance(inner, dict) and inner.get("message"):
                        detail = f"{detail}; {inner['message']}"
                except (ValueError, AttributeError):
                    detail = response.text[:500]
                raise RuntimeError(
                    f"Document Intelligence could not fetch PDF from signed_url (HTTP 400): {detail}. "
                    "Common causes: SAS token expired, blob storage firewall blocks Document Intelligence, "
                    "or blob is on a private endpoint. Retry with content_base64 or regenerate SAS token."
                )
            self._raise_for_document_intelligence_response(response)

            if response.status_code == 200:
                result = self._json_response(response)
            else:
                operation_url = response.headers.get("operation-location") or response.headers.get(
                    "Operation-Location"
                )
                if not operation_url:
                    raise RuntimeError(
                        "Document analysis did not return an operation URL; retry the PDF extraction."
                    )
                result = await self._poll_analysis_operation(
                    client=client,
                    operation_url=operation_url,
                    key=key,
                    max_poll_seconds=poll_limit,
                )

        analyze_result = result.get("analyzeResult", result)
        return self._normalize_analysis_result(analyze_result)

    async def _poll_analysis_operation(
        self,
        client: httpx.AsyncClient,
        operation_url: str,
        key: str,
        max_poll_seconds: int,
    ) -> dict[str, Any]:
        deadline = time.monotonic() + max_poll_seconds
        delay = 1.0
        headers = {
            "Ocp-Apim-Subscription-Key": key,
            "Accept": "application/json",
        }

        while time.monotonic() < deadline:
            await asyncio.sleep(delay)
            response = await self._request_with_retry(
                client=client,
                method="GET",
                url=operation_url,
                headers=headers,
            )
            self._raise_for_document_intelligence_response(response)
            payload = self._json_response(response)
            status = str(payload.get("status") or "").lower()
            if status == "succeeded":
                return payload
            if status in {"failed", "canceled", "cancelled"}:
                error = payload.get("error") or {}
                message = error.get("message") or "Document analysis failed."
                raise RuntimeError(
                    f"Document analysis failed; verify the PDF is readable and supported: {message}"
                )
            delay = min(delay * 1.5, 5.0)

        raise TimeoutError(
            "Document analysis timed out; increase max_poll_seconds or retry with a smaller PDF."
        )

    async def _request_with_retry(
        self,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        headers: dict[str, str],
        content: bytes | None = None,
        json_body: dict[str, Any] | None = None,
    ) -> httpx.Response:
        last_response: httpx.Response | None = None
        last_error: Exception | None = None

        for attempt in range(4):
            try:
                response = await client.request(
                    method,
                    url,
                    headers=headers,
                    content=content,
                    json=json_body,
                )
                last_response = response
                if response.status_code not in _TRANSIENT_HTTP_STATUSES:
                    return response
            except httpx.RequestError as exc:
                last_error = exc

            if attempt < 3:
                await asyncio.sleep(min(0.75 * (2**attempt), 4.0))

        if last_response is not None:
            return last_response
        raise ConnectionError(
            "Document Intelligence is unreachable; verify the endpoint URL and network access."
        ) from last_error

    def _raise_for_document_intelligence_response(self, response: httpx.Response) -> None:
        if response.status_code < 400:
            return
        if response.status_code in {401, 403}:
            raise PermissionError(
                "Document Intelligence authentication failed; verify the endpoint and key."
            )
        if response.status_code == 404:
            raise FileNotFoundError(
                "Document Intelligence model was not found; verify the model id and API version."
            )
        if response.status_code == 429:
            raise RuntimeError(
                "Document Intelligence rate limit was reached; retry later or reduce concurrency."
            )

        detail = ""
        try:
            payload = response.json()
            error = payload.get("error") if isinstance(payload, dict) else None
            if isinstance(error, dict):
                parts = []
                msg = error.get("message")
                if msg:
                    parts.append(str(msg))
                code = error.get("code")
                if code:
                    parts.append(f"code={code}")
                inner = error.get("innererror")
                if isinstance(inner, dict):
                    inner_msg = inner.get("message")
                    if inner_msg:
                        parts.append(str(inner_msg))
                for d in error.get("details") or []:
                    if isinstance(d, dict) and d.get("message"):
                        parts.append(str(d["message"]))
                detail = "; ".join(parts)
        except ValueError:
            detail = response.text[:500]

        suffix = f": {detail}" if detail else "."
        raise RuntimeError(
            f"Document Intelligence request failed with HTTP {response.status_code}{suffix}"
        )

    def _normalize_analysis_result(self, analyze_result: dict[str, Any]) -> dict[str, Any]:
        content = str(analyze_result.get("content") or "")
        pages = []
        for page in analyze_result.get("pages") or []:
            if not isinstance(page, dict):
                continue
            page_number = page.get("pageNumber")
            lines = [
                str(line.get("content") or "")
                for line in page.get("lines") or []
                if isinstance(line, dict) and line.get("content")
            ]
            pages.append(
                compact(
                    {
                        "page_number": page_number,
                        "width": page.get("width"),
                        "height": page.get("height"),
                        "unit": page.get("unit"),
                        "text_preview": truncate_text("\n".join(lines), 1_000),
                    }
                )
            )

        paragraphs = []
        sections = []
        heading_path: list[str] = []
        for paragraph in analyze_result.get("paragraphs") or []:
            if not isinstance(paragraph, dict):
                continue
            text = str(paragraph.get("content") or "")
            if not text:
                continue
            role = paragraph.get("role")
            page_number = self._first_page_number(paragraph)
            if role in {"title", "sectionHeading"}:
                heading = text.strip()
                if role == "title":
                    heading_path = [heading]
                else:
                    if heading_path:
                        heading_path = heading_path[:1] + [heading]
                    else:
                        heading_path = [heading]
                sections.append(
                    compact(
                        {
                            "heading": heading,
                            "heading_path": list(heading_path),
                            "page_number": page_number,
                        }
                    )
                )
            paragraphs.append(
                compact(
                    {
                        "content": text,
                        "role": role,
                        "page_number": page_number,
                        "heading_path": list(heading_path),
                    }
                )
            )

        tables = []
        for index, table in enumerate(analyze_result.get("tables") or []):
            if not isinstance(table, dict):
                continue
            cells = table.get("cells") or []
            row_count = int(table.get("rowCount") or 0)
            column_count = int(table.get("columnCount") or 0)
            matrix = [["" for _ in range(column_count)] for _ in range(row_count)]
            for cell in cells:
                if not isinstance(cell, dict):
                    continue
                row_index = int(cell.get("rowIndex") or 0)
                column_index = int(cell.get("columnIndex") or 0)
                if 0 <= row_index < row_count and 0 <= column_index < column_count:
                    matrix[row_index][column_index] = html_to_text(
                        str(cell.get("content") or "")
                    )
            tables.append(
                compact(
                    {
                        "table_id": f"table-{index + 1}",
                        "page_number": self._first_page_number(table),
                        "row_count": row_count,
                        "column_count": column_count,
                        "rows": matrix,
                    }
                )
            )

        return compact(
            {
                "content": content,
                "pages": pages,
                "paragraphs": paragraphs,
                "tables": tables,
                "sections": sections,
                "document_metadata": {
                    "page_count": len(pages),
                    "paragraph_count": len(paragraphs),
                    "table_count": len(tables),
                },
            }
        )

    def _build_chunks(
        self,
        extraction: dict[str, Any],
        chunk_size_tokens: int,
        chunk_overlap_tokens: int,
    ) -> list[dict[str, Any]]:
        encoder = tiktoken.get_encoding("cl100k_base")
        segments = self._segments_from_extraction(extraction)
        chunks: list[dict[str, Any]] = []
        chunk_number = 1

        for segment_index, segment in enumerate(segments):
            text = str(segment.get("text") or "").strip()
            if not text:
                continue
            tokens = encoder.encode(text)
            if not tokens:
                continue

            step = max(1, chunk_size_tokens - chunk_overlap_tokens)
            split_count = max(1, math.ceil(max(1, len(tokens) - chunk_overlap_tokens) / step))
            for split_index, start in enumerate(range(0, len(tokens), step)):
                token_slice = tokens[start : start + chunk_size_tokens]
                if not token_slice:
                    continue
                chunk_text = encoder.decode(token_slice).strip()
                if not chunk_text:
                    continue
                if start + chunk_size_tokens >= len(tokens):
                    is_last = True
                else:
                    is_last = False

                chunk_id = self._stable_id(
                    "chunk",
                    str(extraction.get("document_id") or ""),
                    str(extraction.get("extraction_id") or ""),
                    str(segment_index),
                    str(split_index),
                    chunk_text[:500],
                )
                page_start = segment.get("page_start")
                page_end = segment.get("page_end") or page_start
                chunks.append(
                    compact(
                        {
                            "id": chunk_id,
                            "chunk_id": chunk_id,
                            "chunk_number": chunk_number,
                            "document_id": extraction.get("document_id"),
                            "extraction_id": extraction.get("extraction_id"),
                            "filename": extraction.get("filename"),
                            "text": chunk_text,
                            "token_count": len(token_slice),
                            "page_start": page_start,
                            "page_end": page_end,
                            "page_range": self._page_range(page_start, page_end),
                            "heading_path": segment.get("heading_path", []),
                            "section_heading": segment.get("section_heading"),
                            "metadata": extraction.get("metadata", {}),
                        }
                    )
                )
                chunk_number += 1
                if is_last:
                    break

            if split_count <= 0:
                continue

        return chunks

    def _segments_from_extraction(self, extraction: dict[str, Any]) -> list[dict[str, Any]]:
        segments: list[dict[str, Any]] = []
        paragraphs = extraction.get("paragraphs")
        if isinstance(paragraphs, list) and paragraphs:
            current_heading: list[str] = []
            for paragraph in paragraphs:
                if not isinstance(paragraph, dict):
                    continue
                text = str(paragraph.get("content") or "").strip()
                if not text:
                    continue
                role = paragraph.get("role")
                heading_path = paragraph.get("heading_path")
                if isinstance(heading_path, list) and heading_path:
                    current_heading = [str(part) for part in heading_path if str(part)]
                if role in {"title", "sectionHeading"}:
                    current_heading = [str(part) for part in current_heading if part]
                    continue
                segments.append(
                    compact(
                        {
                            "text": text,
                            "page_start": paragraph.get("page_number"),
                            "page_end": paragraph.get("page_number"),
                            "heading_path": current_heading,
                            "section_heading": current_heading[-1]
                            if current_heading
                            else None,
                        }
                    )
                )

        tables = extraction.get("tables")
        if isinstance(tables, list):
            for table in tables:
                if not isinstance(table, dict):
                    continue
                rows = table.get("rows") or []
                table_lines = [
                    " | ".join(str(cell) for cell in row)
                    for row in rows
                    if isinstance(row, list)
                ]
                text = "\n".join(table_lines).strip()
                if text:
                    segments.append(
                        compact(
                            {
                                "text": text,
                                "page_start": table.get("page_number"),
                                "page_end": table.get("page_number"),
                                "heading_path": ["Tables"],
                                "section_heading": "Tables",
                            }
                        )
                    )

        if not segments:
            content = str(extraction.get("content") or "").strip()
            if content:
                segments.append(
                    {
                        "text": content,
                        "page_start": 1,
                        "page_end": None,
                        "heading_path": [],
                    }
                )
        return segments

    async def _update_status_with_chunk_set(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        chunk_store_prefix: str,
        document_id: str,
        chunk_set_id: str,
        chunk_set_blob_key: str,
        chunk_count: int,
    ) -> None:
        status_blob_key = f"{chunk_store_prefix}/status/{document_id}.json"
        try:
            status_record = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                status_blob_key,
            )
        except FileNotFoundError:
            status_record = {"id": document_id, "document_id": document_id}

        status_record.update(
            {
                "processing_state": "chunked",
                "chunk_set_id": chunk_set_id,
                "chunk_set_blob_key": chunk_set_blob_key,
                "chunk_count": chunk_count,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            }
        )
        await asyncio.to_thread(
            self._upload_json,
            chunk_store_container_url,
            chunk_store_sas_token,
            status_blob_key,
            compact(status_record),
        )

    async def _blob_summary(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        blob_name: str,
        resource_type: str,
        response_format: ResponseFormat,
    ) -> dict[str, Any]:
        try:
            payload = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                blob_name,
            )
        except Exception:
            payload = {}

        summary = self._summary_from_payload(payload, blob_name, resource_type)
        if response_format == "detailed":
            summary["metadata"] = payload.get("metadata")
            summary["created_at"] = payload.get("created_at")
            summary["content_preview"] = truncate_text(str(payload.get("content") or ""), 1_000)
        return compact(summary)

    def _summary_from_payload(
        self, payload: dict[str, Any], blob_name: str, resource_type: str
    ) -> dict[str, Any]:
        fallback_id = blob_name.rsplit("/", 1)[-1].removesuffix(".json")
        return compact(
            {
                "id": payload.get("id")
                or payload.get("document_id")
                or payload.get("chunk_set_id")
                or payload.get("extraction_id")
                or fallback_id,
                "resource_type": resource_type,
                "blob_key": blob_name,
                "document_id": payload.get("document_id"),
                "chunk_set_id": payload.get("chunk_set_id"),
                "extraction_id": payload.get("extraction_id"),
                "processing_state": payload.get("processing_state"),
                "chunk_count": payload.get("chunk_count"),
                "updated_at": payload.get("updated_at"),
                "filename": payload.get("filename"),
            }
        )

    def _shape_resource(
        self,
        resource: dict[str, Any],
        blob_name: str,
        resource_type: str,
        response_format: ResponseFormat,
        max_chars: int,
    ) -> dict[str, Any]:
        summary = self._summary_from_payload(resource, blob_name, resource_type)

        if response_format == "concise":
            preview = ""
            if resource_type == "chunk_set":
                chunks = resource.get("chunks") if isinstance(resource.get("chunks"), list) else []
                preview = "\n\n".join(
                    str(chunk.get("text") or "") for chunk in chunks[:3] if isinstance(chunk, dict)
                )
                summary["chunks_preview"] = [
                    compact(
                        {
                            "chunk_id": chunk.get("chunk_id"),
                            "chunk_number": chunk.get("chunk_number"),
                            "page_range": chunk.get("page_range"),
                            "heading_path": chunk.get("heading_path"),
                            "text": truncate_text(str(chunk.get("text") or ""), 500),
                        }
                    )
                    for chunk in chunks[:5]
                    if isinstance(chunk, dict)
                ]
            else:
                preview = str(resource.get("content") or "")
                if not preview and resource.get("processing_state"):
                    preview = json.dumps(resource, default=str)
            summary["content_preview"] = truncate_text(preview, min(max_chars, 2_000))
            return compact(summary)

        detailed = dict(resource)
        if "content" in detailed:
            detailed["content"] = truncate_text(str(detailed["content"]), max_chars)
        if resource_type == "chunk_set" and isinstance(detailed.get("chunks"), list):
            shaped_chunks = []
            remaining = max_chars
            for chunk in detailed["chunks"]:
                if not isinstance(chunk, dict) or remaining <= 0:
                    break
                shaped = dict(chunk)
                text = str(shaped.get("text") or "")
                shaped["text"] = truncate_text(text, min(remaining, 2_000))
                remaining -= len(shaped["text"])
                shaped_chunks.append(compact(shaped))
            detailed["chunks"] = shaped_chunks
        return compact({**summary, **detailed, "blob_key": blob_name})

    def _resource_was_truncated(
        self,
        resource: dict[str, Any],
        shaped_resource: dict[str, Any],
        response_format: ResponseFormat,
        max_chars: int,
    ) -> bool:
        if response_format == "concise":
            return True
        original_size = len(json.dumps(resource, default=str))
        shaped_size = len(json.dumps(shaped_resource, default=str))
        return original_size > max_chars or shaped_size < original_size

    async def _resolve_resource_blob_name(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        chunk_store_prefix: str,
        resource_type: Literal["document", "chunk_set", "extraction", "status_record"],
        resource_id: str,
    ) -> str:
        prefix = self._clean_prefix(chunk_store_prefix)
        clean_id = resource_id.strip().lstrip("/")

        if resource_type in {"document", "status_record"}:
            return f"{prefix}/status/{clean_id.removesuffix('.json')}.json"

        if resource_type == "chunk_set":
            return f"{prefix}/chunk_sets/{clean_id.removesuffix('.json')}.json"

        direct_candidates = []
        if clean_id.startswith(f"{prefix}/extractions/"):
            direct_candidates.append(clean_id)
        direct_candidates.append(f"{prefix}/extractions/{clean_id.removesuffix('.json')}.json")

        for candidate in direct_candidates:
            if await asyncio.to_thread(
                self._blob_exists,
                chunk_store_container_url,
                chunk_store_sas_token,
                candidate,
            ):
                return candidate

        extraction_prefix = f"{prefix}/extractions/"
        continuation = ""
        scanned = 0
        while scanned < _MAX_RESOURCE_SEARCH_BLOBS:
            page = await asyncio.to_thread(
                self._list_blob_page,
                chunk_store_container_url,
                chunk_store_sas_token,
                extraction_prefix,
                continuation,
                min(100, _MAX_RESOURCE_SEARCH_BLOBS - scanned),
            )
            scanned += len(page.names)
            for name in page.names:
                if (
                    name.endswith(f"/{clean_id}.json")
                    or name.endswith(f"/{clean_id}")
                    or name.rsplit("/", 1)[-1].removesuffix(".json") == clean_id
                ):
                    return name
            if not page.next_token:
                break
            continuation = page.next_token

        raise FileNotFoundError(
            "Requested extraction was not found; verify the extraction_id or list resources first."
        )

    async def _search_chunks(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        page: BlobPage,
        starting_blob_index: int,
        starting_item_offset: int,
        page_start_token: str,
        query: str,
        limit: int,
        response_format: ResponseFormat,
    ) -> tuple[list[dict[str, Any]], str, int]:
        lowered_query = query.casefold()
        matches: list[dict[str, Any]] = []
        total_scanned = 0

        for blob_index in range(starting_blob_index, len(page.names)):
            blob_name = page.names[blob_index]
            payload = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                blob_name,
            )
            chunks = payload.get("chunks") if isinstance(payload.get("chunks"), list) else []
            offset = starting_item_offset if blob_index == starting_blob_index else 0

            for item_index in range(offset, len(chunks)):
                chunk = chunks[item_index]
                if not isinstance(chunk, dict):
                    continue
                total_scanned += 1
                haystack_parts = [
                    chunk.get("text"),
                    chunk.get("chunk_id"),
                    chunk.get("document_id"),
                    chunk.get("filename"),
                    " ".join(str(part) for part in chunk.get("heading_path") or []),
                    json.dumps(chunk.get("metadata") or {}, default=str),
                ]
                haystack = " ".join(str(part or "") for part in haystack_parts)
                match_count = haystack.casefold().count(lowered_query)
                if match_count <= 0:
                    continue
                matches.append(
                    self._shape_search_match(
                        payload=payload,
                        item=chunk,
                        blob_name=blob_name,
                        resource_type="chunks",
                        query=query,
                        match_count=match_count,
                        response_format=response_format,
                    )
                )
                if len(matches) >= limit:
                    next_cursor = self._encode_cursor(
                        {
                            "continuation_token": page_start_token,
                            "blob_index": blob_index,
                            "item_offset": item_index + 1,
                        }
                    )
                    return matches, next_cursor, total_scanned

        next_cursor = (
            self._encode_cursor(
                {
                    "continuation_token": page.next_token,
                    "blob_index": 0,
                    "item_offset": 0,
                }
            )
            if page.next_token
            else ""
        )
        return matches, next_cursor, total_scanned

    async def _search_json_resources(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        page: BlobPage,
        starting_blob_index: int,
        page_start_token: str,
        query: str,
        resource_type: str,
        limit: int,
        response_format: ResponseFormat,
    ) -> tuple[list[dict[str, Any]], str, int]:
        lowered_query = query.casefold()
        matches: list[dict[str, Any]] = []
        total_scanned = 0

        for blob_index in range(starting_blob_index, len(page.names)):
            blob_name = page.names[blob_index]
            payload = await asyncio.to_thread(
                self._download_json,
                chunk_store_container_url,
                chunk_store_sas_token,
                blob_name,
            )
            total_scanned += 1
            haystack = json.dumps(payload, default=str)
            match_count = haystack.casefold().count(lowered_query)
            if match_count <= 0:
                continue
            matches.append(
                self._shape_search_match(
                    payload=payload,
                    item=payload,
                    blob_name=blob_name,
                    resource_type=resource_type,
                    query=query,
                    match_count=match_count,
                    response_format=response_format,
                )
            )
            if len(matches) >= limit:
                next_cursor = self._encode_cursor(
                    {
                        "continuation_token": page_start_token,
                        "blob_index": blob_index + 1,
                        "item_offset": 0,
                    }
                )
                return matches, next_cursor, total_scanned

        next_cursor = (
            self._encode_cursor(
                {
                    "continuation_token": page.next_token,
                    "blob_index": 0,
                    "item_offset": 0,
                }
            )
            if page.next_token
            else ""
        )
        return matches, next_cursor, total_scanned

    def _shape_search_match(
        self,
        payload: dict[str, Any],
        item: dict[str, Any],
        blob_name: str,
        resource_type: str,
        query: str,
        match_count: int,
        response_format: ResponseFormat,
    ) -> dict[str, Any]:
        text = str(item.get("text") or item.get("content") or json.dumps(item, default=str))
        snippet = self._snippet(text, query)
        match = compact(
            {
                "id": item.get("id")
                or item.get("chunk_id")
                or payload.get("id")
                or payload.get("document_id")
                or payload.get("chunk_set_id")
                or payload.get("extraction_id"),
                "resource_type": resource_type,
                "document_id": item.get("document_id") or payload.get("document_id"),
                "chunk_set_id": payload.get("chunk_set_id"),
                "chunk_id": item.get("chunk_id"),
                "match_count": match_count,
                "snippet": snippet,
                "page_range": item.get("page_range")
                or self._page_range(item.get("page_start"), item.get("page_end")),
                "heading_path": item.get("heading_path"),
                "blob_key": blob_name,
                "filename": item.get("filename") or payload.get("filename"),
            }
        )
        if response_format == "detailed":
            match["item"] = compact(item)
        return compact(match)

    def _list_blob_page(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        prefix: str,
        continuation_token: str,
        limit: int,
    ) -> BlobPage:
        client = self._container_client(
            chunk_store_container_url, chunk_store_sas_token
        )
        try:
            pager = client.list_blobs(
                name_starts_with=prefix
            ).by_page(
                continuation_token=continuation_token or None,
                results_per_page=limit,
            )
            try:
                page = next(pager)
            except StopIteration:
                return BlobPage(names=[], next_token="")
            names = [blob.name for blob in page]
            next_token = str(getattr(pager, "continuation_token", "") or "")
            return BlobPage(names=names, next_token=next_token)
        except AzureError as exc:
            raise RuntimeError(
                "Blob chunk store listing failed; verify the container URL and SAS permissions."
            ) from exc
        finally:
            client.close()

    def _download_json(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        blob_name: str,
    ) -> dict[str, Any]:
        client = self._container_client(
            chunk_store_container_url, chunk_store_sas_token
        )
        try:
            blob_client = client.get_blob_client(blob_name)
            raw = blob_client.download_blob().readall()
            payload = json.loads(raw.decode("utf-8"))
            if not isinstance(payload, dict):
                raise ValueError("Stored JSON payload is not an object.")
            return payload
        except ResourceNotFoundError as exc:
            raise FileNotFoundError(
                "Requested blob resource was not found; verify the id or list resources first."
            ) from exc
        except json.JSONDecodeError as exc:
            raise ValueError(
                "Stored blob resource is not valid JSON; recreate the digitization record."
            ) from exc
        except AzureError as exc:
            raise RuntimeError(
                "Blob chunk store read failed; verify the container URL and SAS permissions."
            ) from exc
        finally:
            client.close()

    def _upload_json(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        blob_name: str,
        payload: dict[str, Any],
    ) -> None:
        client = self._container_client(
            chunk_store_container_url, chunk_store_sas_token
        )
        try:
            data = json.dumps(compact(payload), ensure_ascii=False, separators=(",", ":")).encode(
                "utf-8"
            )
            blob_client = client.get_blob_client(blob_name)
            blob_client.upload_blob(
                data,
                overwrite=True,
                content_settings=ContentSettings(content_type="application/json"),
            )
        except AzureError as exc:
            raise RuntimeError(
                "Blob chunk store write failed; verify the SAS has create and write permissions."
            ) from exc
        finally:
            client.close()

    def upload_pdf(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        source_url: str,
        filename: str = "",
        timeout_seconds: int = 120,
    ) -> dict[str, Any]:
        """Download PDF from source_url and upload to RFI blob storage.

        Returns a signed_url suitable for extract_pdf.
        """
        import re

        src = self._require_non_empty(source_url, "source_url is required.")
        container_url = self._require_non_empty(
            chunk_store_container_url, "Blob container URL is required."
        ).rstrip("/")
        sas_token = self._require_non_empty(
            chunk_store_sas_token, "Blob SAS token is required."
        ).lstrip("?")
        timeout = self._clamp_int(timeout_seconds, 1, 300, 120)

        if not filename:
            path = urlparse(src).path
            filename = path.rsplit("/", 1)[-1] if "/" in path else "upload.pdf"
        filename = re.sub(r"[^\w.\-]", "_", filename)

        import httpx as _httpx

        with _httpx.Client(timeout=timeout) as http:
            resp = http.get(src)
            if resp.status_code >= 400:
                raise RuntimeError(
                    f"Failed to download PDF from source_url (HTTP {resp.status_code})."
                )
            pdf_bytes = resp.content

        if len(pdf_bytes) < 4 or b"%PDF" not in pdf_bytes[:1024]:
            raise ValueError("Downloaded content does not appear to be a PDF.")

        blob_name = f"uploads/{filename}"
        client = self._container_client(container_url, sas_token)
        try:
            blob_client = client.get_blob_client(blob_name)
            blob_client.upload_blob(
                pdf_bytes,
                overwrite=True,
                content_settings=ContentSettings(content_type="application/pdf"),
            )
        except AzureError as exc:
            raise RuntimeError(
                "Blob upload failed; verify SAS has create and write permissions."
            ) from exc
        finally:
            client.close()

        signed_url = f"{container_url}/{blob_name}?{sas_token}"

        return compact({
            "blob_name": blob_name,
            "signed_url": signed_url,
            "size_bytes": len(pdf_bytes),
            "filename": filename,
        })

    def _blob_exists(
        self,
        chunk_store_container_url: str,
        chunk_store_sas_token: str,
        blob_name: str,
    ) -> bool:
        client = self._container_client(
            chunk_store_container_url, chunk_store_sas_token
        )
        try:
            return bool(client.get_blob_client(blob_name).exists())
        except AzureError as exc:
            raise RuntimeError(
                "Blob chunk store lookup failed; verify the container URL and SAS permissions."
            ) from exc
        finally:
            client.close()

    def _container_client(
        self, chunk_store_container_url: str, chunk_store_sas_token: str
    ) -> ContainerClient:
        container_url = self._require_non_empty(
            chunk_store_container_url, "Blob container URL is required."
        ).rstrip()
        sas_token = self._require_non_empty(
            chunk_store_sas_token, "Blob chunk store SAS token is required."
        ).lstrip("?")

        parsed = urlparse(container_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "Blob container URL is invalid; provide the Azure container URL."
            )

        separator = "&" if "?" in container_url else "?"
        full_url = f"{container_url}{separator}{sas_token}"
        return ContainerClient.from_container_url(full_url)

    def _resource_prefix(self, chunk_store_prefix: str, resource_type: str) -> str:
        prefix = self._clean_prefix(chunk_store_prefix)
        if resource_type in {"documents", "status_records"}:
            return f"{prefix}/status/"
        if resource_type == "chunk_sets":
            return f"{prefix}/chunk_sets/"
        if resource_type == "extractions":
            return f"{prefix}/extractions/"
        raise ValueError(
            "Unsupported resource_type; choose documents, chunk_sets, extractions, status_records, or chunks."
        )

    def _decode_pdf_bytes(self, content_base64: str, max_file_mb: int) -> bytes:
        try:
            pdf_bytes = base64.b64decode(content_base64, validate=True)
        except ValueError as exc:
            raise ValueError(
                "PDF content_base64 is invalid; upload valid base64-encoded PDF bytes."
            ) from exc

        max_bytes = max_file_mb * 1024 * 1024
        if len(pdf_bytes) > max_bytes:
            raise ValueError(
                "PDF upload exceeds max_file_mb; reduce the file size or increase the limit."
            )
        if not pdf_bytes.startswith(b"%PDF"):
            raise ValueError("Uploaded content is not a PDF; provide valid PDF bytes.")
        return pdf_bytes

    def _json_response(self, response: httpx.Response) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise ValueError(
                "Document Intelligence returned invalid JSON; retry the request."
            ) from exc
        if not isinstance(payload, dict):
            raise ValueError(
                "Document Intelligence returned an unexpected response; retry the request."
            )
        return payload

    def _normalize_endpoint(self, endpoint: str) -> str:
        normalized = self._require_non_empty(
            endpoint, "Document Intelligence endpoint is required."
        ).rstrip("/")
        parsed = urlparse(normalized)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError(
                "Document Intelligence endpoint is invalid; provide the HTTPS endpoint URL."
            )
        return normalized

    def _clean_prefix(self, prefix: str) -> str:
        cleaned = str(prefix or "rfi-digitize").strip().strip("/")
        if not cleaned:
            return "rfi-digitize"
        return "/".join(part for part in cleaned.split("/") if part)

    def _require_non_empty(self, value: str, message: str) -> str:
        if value is None:
            raise ValueError(message)
        text = str(value).strip()
        if not text:
            raise ValueError(message)
        return text

    def _clamp_int(
        self, value: Any, minimum: int, maximum: int, default: int
    ) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError):
            parsed = default
        return max(minimum, min(maximum, parsed))

    def _first_page_number(self, item: dict[str, Any]) -> int | None:
        regions = item.get("boundingRegions")
        if isinstance(regions, list) and regions:
            first = regions[0]
            if isinstance(first, dict) and first.get("pageNumber") is not None:
                try:
                    return int(first.get("pageNumber"))
                except (TypeError, ValueError):
                    return None
        return None

    def _page_range(self, page_start: Any, page_end: Any) -> str:
        if page_start is None and page_end is None:
            return ""
        if page_end is None or page_start == page_end:
            return str(page_start)
        return f"{page_start}-{page_end}"

    def _generate_document_id(self, filename: str) -> str:
        return self._stable_id("document", filename, str(uuid.uuid4()))

    def _stable_id(self, *parts: str) -> str:
        digest = hashlib.sha256(
            "|".join(str(part) for part in parts).encode("utf-8")
        ).hexdigest()[:24]
        label = self._safe_id(str(parts[0] or "id")) if parts else "id"
        return f"{label}-{digest}"

    def _safe_id(self, value: str) -> str:
        text = str(value or "").strip()
        safe = "".join(ch if ch.isalnum() or ch in {"-", "_", "."} else "-" for ch in text)
        safe = safe.strip(".-_")
        if not safe:
            raise ValueError("Identifier cannot be empty.")
        return safe[:160]

    def _encode_cursor(self, state: dict[str, Any]) -> str:
        raw = json.dumps(compact(state), separators=(",", ":")).encode("utf-8")
        return base64.urlsafe_b64encode(raw).decode("ascii").rstrip("=")

    def _decode_cursor(self, cursor: str) -> dict[str, Any]:
        if not cursor:
            return {}
        try:
            padded = cursor + "=" * (-len(cursor) % 4)
            decoded = base64.urlsafe_b64decode(padded.encode("ascii"))
            payload = json.loads(decoded.decode("utf-8"))
            return payload if isinstance(payload, dict) else {}
        except (ValueError, json.JSONDecodeError):
            raise ValueError(
                "Cursor is invalid; omit it or use the next_cursor from the previous response."
            )

    def _snippet(self, text: str, query: str, max_chars: int = 500) -> str:
        if not text:
            return ""
        lowered = text.casefold()
        needle = query.casefold()
        index = lowered.find(needle)
        if index < 0:
            return truncate_text(text, max_chars)
        half = max_chars // 2
        start = max(0, index - half)
        end = min(len(text), index + len(query) + half)
        snippet = text[start:end]
        if start > 0:
            snippet = f"...{snippet}"
        if end < len(text):
            snippet = f"{snippet}..."
        return snippet


service = RfiIngestingService()
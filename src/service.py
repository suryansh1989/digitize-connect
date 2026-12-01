"""Datasource service logic for the RFI digitization MCP server."""

from __future__ import annotations

import asyncio
import base64
import binascii
import hashlib
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from typing import Any, Iterable, Literal, Mapping, Sequence
from urllib.parse import parse_qsl, urlencode, urljoin, urlparse, urlunparse

import httpx

from src.result_budget import compact, fit_result, html_to_text, tabular, truncate_text


@dataclass(frozen=True)
class _Chunk:
    """Internal representation of a searchable document chunk."""

    chunk_id: str
    chunk_index: int
    section_title: str
    page_number: int | None
    text: str
    tables: str


class RfiDigitizeService:
    """Service layer for Azure Document Intelligence, embeddings, and Search."""

    async def test_connection(
        self,
        *,
        document_intelligence_endpoint: str,
        embedding_endpoint: str,
        search_endpoint: str,
        section_markers: Sequence[str] | None = None,
        document_model_id: str = "prebuilt-layout",
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_model_name: str = "text-embedding-3-large",
        max_chunk_characters: int | float = 1800,
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        chunk_overlap_characters: int | float = 200,
        document_intelligence_api_version: str = "2024-11-30",
        search_api_key: str,
        embedding_api_key: str,
        document_intelligence_key: str,
        timeout_seconds: int = 30,
    ) -> dict[str, Any]:
        """Probe all required remote services without returning secrets or vectors."""

        del section_markers, document_model_id, embedding_model_name
        del max_chunk_characters, chunk_overlap_characters

        timeout = self._clamp_int(timeout_seconds, minimum=1, maximum=120, name="timeout_seconds")
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout)) as client:
            document_probe = await self._probe_document_intelligence(
                client=client,
                endpoint=document_intelligence_endpoint,
                api_key=document_intelligence_key,
                api_version=document_intelligence_api_version,
            )
            embedding_probe = await self._probe_embeddings(
                client=client,
                endpoint=embedding_endpoint,
                api_key=embedding_api_key,
                api_version=embedding_api_version,
                auth_header=embedding_auth_header,
            )
            search_probe = await self._probe_search(
                client=client,
                endpoint=search_endpoint,
                api_key=search_api_key,
                index_name=search_index_name,
                api_version=search_api_version,
            )

        services = {
            "document_intelligence": document_probe,
            "embeddings": embedding_probe,
            "search": search_probe,
        }
        return compact(
            {
                "overall_passed": all(bool(service.get("passed")) for service in services.values()),
                "services": services,
            }
        )

    async def digitize_document(
        self,
        *,
        document_intelligence_endpoint: str,
        embedding_endpoint: str,
        search_endpoint: str,
        section_markers: Sequence[str] | None = None,
        document_model_id: str = "prebuilt-layout",
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_model_name: str = "text-embedding-3-large",
        max_chunk_characters: int | float = 1800,
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        chunk_overlap_characters: int | float = 200,
        document_intelligence_api_version: str = "2024-11-30",
        search_api_key: str,
        embedding_api_key: str,
        document_intelligence_key: str,
        document_id: str,
        document_name: str,
        sharepoint_url: str,
        last_modified: str,
        access_groups: Sequence[str],
        file_base64: str = "",
        file_url: str = "",
        doc_type: str = "",
        department: str = "",
        force: bool = False,
        max_file_mb: int | float = 20,
        preview_max_chars: int = 6000,
        poll_timeout_seconds: int = 300,
        batch_size: int = 16,
    ) -> dict[str, Any]:
        """Extract, chunk, embed, and index one PDF document."""

        self._validate_document_inputs(
            document_id=document_id,
            document_name=document_name,
            sharepoint_url=sharepoint_url,
            last_modified=last_modified,
            access_groups=access_groups,
            file_base64=file_base64,
            file_url=file_url,
        )

        max_file_bytes = self._max_file_bytes(max_file_mb)
        max_chunk_chars = self._clamp_int(
            max_chunk_characters,
            minimum=300,
            maximum=12000,
            name="max_chunk_characters",
        )
        overlap_chars = self._clamp_int(
            chunk_overlap_characters,
            minimum=0,
            maximum=min(2000, max_chunk_chars // 2),
            name="chunk_overlap_characters",
        )
        embed_batch_size = self._clamp_int(batch_size, minimum=1, maximum=64, name="batch_size")
        preview_chars = self._clamp_int(
            preview_max_chars,
            minimum=200,
            maximum=12000,
            name="preview_max_chars",
        )
        poll_timeout = self._clamp_int(
            poll_timeout_seconds,
            minimum=15,
            maximum=1800,
            name="poll_timeout_seconds",
        )

        source_payload: dict[str, str]
        content_hash_source = ""
        if file_base64:
            file_bytes = self._decode_base64_pdf(file_base64, max_file_bytes=max_file_bytes)
            content_hash_source = hashlib.sha256(file_bytes).hexdigest()
            source_payload = {"base64Source": file_base64}
            del file_bytes
        else:
            async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as verify_client:
                content_hash_source = await self._verify_file_url_size(
                    client=verify_client,
                    file_url=file_url,
                    max_file_bytes=max_file_bytes,
                )
            source_payload = {"urlSource": file_url}

        async with httpx.AsyncClient(timeout=httpx.Timeout(60.0)) as client:
            analysis = await self._analyze_pdf(
                client=client,
                endpoint=document_intelligence_endpoint,
                api_key=document_intelligence_key,
                model_id=document_model_id,
                api_version=document_intelligence_api_version,
                source_payload=source_payload,
                poll_timeout_seconds=poll_timeout,
            )

            extracted = self._extract_analysis_content(analysis)
            text = extracted["content"]
            if not text.strip():
                raise RuntimeError(
                    "Document Intelligence returned no text; use a readable PDF or check the model and source file."
                )

            content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            chunks = self._chunk_content(
                document_id=document_id,
                content=text,
                page_spans=extracted["page_spans"],
                section_markers=section_markers or (),
                max_chunk_characters=max_chunk_chars,
                chunk_overlap_characters=overlap_chars,
            )
            if not chunks:
                raise RuntimeError(
                    "No chunks were produced from the extracted document; use a PDF with extractable text."
                )

            existing_chunks = await self._find_existing_chunks(
                client=client,
                search_endpoint=search_endpoint,
                search_api_key=search_api_key,
                search_index_name=search_index_name,
                search_api_version=search_api_version,
                document_id=document_id,
                max_rows=1000,
            )

            if (
                not force
                and existing_chunks
                and all(item.get("content_hash") == content_hash for item in existing_chunks)
            ):
                return compact(
                    {
                        "document_id": document_id,
                        "status": "unchanged",
                        "page_count": extracted["page_count"],
                        "chunk_count": len(chunks),
                        "content_hash": content_hash,
                        "source_content_hash": content_hash_source,
                        "section_titles": self._section_titles(chunks),
                        "cleanup_failed": False,
                        "preview": truncate_text(text, max_chars=preview_chars),
                    }
                )

            embedding_inputs = [
                self._embedding_input(
                    document_name=document_name,
                    section_title=chunk.section_title,
                    text=chunk.text,
                    tables=chunk.tables,
                )
                for chunk in chunks
            ]
            embeddings = await self._embed_texts(
                client=client,
                endpoint=embedding_endpoint,
                api_key=embedding_api_key,
                api_version=embedding_api_version,
                auth_header=embedding_auth_header,
                texts=embedding_inputs,
                batch_size=embed_batch_size,
            )

            documents = self._search_documents(
                chunks=chunks,
                embeddings=embeddings,
                document_id=document_id,
                document_name=document_name,
                sharepoint_url=sharepoint_url,
                last_modified=last_modified,
                access_groups=list(access_groups),
                doc_type=doc_type,
                department=department,
                content_hash=content_hash,
                embedding_model_name=embedding_model_name,
            )

            await self._upload_documents(
                client=client,
                search_endpoint=search_endpoint,
                search_api_key=search_api_key,
                search_index_name=search_index_name,
                search_api_version=search_api_version,
                documents=documents,
            )

            cleanup_failed = False
            old_ids = {str(item.get("id")) for item in existing_chunks if item.get("id")}
            new_ids = {chunk.chunk_id for chunk in chunks}
            stale_ids = sorted(old_ids - new_ids)
            if stale_ids:
                try:
                    await self._delete_documents(
                        client=client,
                        search_endpoint=search_endpoint,
                        search_api_key=search_api_key,
                        search_index_name=search_index_name,
                        search_api_version=search_api_version,
                        document_ids=stale_ids,
                    )
                except Exception:
                    cleanup_failed = True

        return compact(
            {
                "document_id": document_id,
                "status": "ingested",
                "page_count": extracted["page_count"],
                "chunk_count": len(chunks),
                "content_hash": content_hash,
                "source_content_hash": content_hash_source,
                "section_titles": self._section_titles(chunks),
                "cleanup_failed": cleanup_failed,
                "preview": truncate_text(text, max_chars=preview_chars),
            }
        )

    async def list_schemas(
        self,
        *,
        document_intelligence_endpoint: str,
        embedding_endpoint: str,
        search_endpoint: str,
        section_markers: Sequence[str] | None = None,
        document_model_id: str = "prebuilt-layout",
        search_index_name: str = "rfi-articles",
        search_api_version: str = "2024-07-01",
        embedding_model_name: str = "text-embedding-3-large",
        max_chunk_characters: int | float = 1800,
        embedding_api_version: str = "2024-06-01",
        embedding_auth_header: str = "Ocp-Apim-Subscription-Key",
        chunk_overlap_characters: int | float = 200,
        document_intelligence_api_version: str = "2024-11-30",
        search_api_key: str,
        embedding_api_key: str,
        document_intelligence_key: str,
        limit: int = 50,
        cursor: str | None = None,
        response_format: Literal["concise", "detailed"] = "concise",
    ) -> dict[str, Any]:
        """Return a paged view of the Azure AI Search index schema."""

        del document_intelligence_endpoint, embedding_endpoint, section_markers
        del document_model_id, embedding_model_name, max_chunk_characters
        del embedding_api_version, embedding_auth_header, chunk_overlap_characters
        del document_intelligence_api_version, embedding_api_key, document_intelligence_key

        page_size = self._clamp_int(limit, minimum=1, maximum=200, name="limit")
        offset = self._cursor_to_offset(cursor)
        async with httpx.AsyncClient(timeout=httpx.Timeout(30.0)) as client:
            index = await self._get_search_index(
                client=client,
                endpoint=search_endpoint,
                api_key=search_api_key,
                index_name=search_index_name,
                api_version=search_api_version,
            )

        fields = list(index.get("fields") or [])
        page = fields[offset : offset + page_size + 1]
        has_more = len(page) > page_size
        visible = page[:page_size]
        next_cursor = str(offset + page_size) if has_more else None

        rows = [
            self._schema_field_row(field, response_format=response_format)
            for field in visible
            if isinstance(field, Mapping)
        ]
        columns = (
            [
                "name",
                "type",
                "key",
                "searchable",
                "filterable",
                "sortable",
                "facetable",
                "dimensions",
            ]
            if response_format == "concise"
            else None
        )

        return compact(
            {
                "index_name": search_index_name,
                "total": len(fields),
                "next_cursor": next_cursor,
                "truncated": has_more,
                "fields": tabular(rows, columns=columns),
            }
        )

    async def _probe_document_intelligence(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        api_version: str,
    ) -> dict[str, Any]:
        try:
            base = self._normalize_endpoint(endpoint)
            headers = {"Ocp-Apim-Subscription-Key": self._required_secret(api_key, "document_intelligence_key")}
            primary_url = self._with_query(
                self._join_url(base, "/documentintelligence/info"),
                {"api-version": api_version or "2024-11-30"},
            )
            response = await self._request_with_retries(
                client=client,
                method="GET",
                url=primary_url,
                headers=headers,
            )
            route_used = "documentintelligence/info"
            if response.status_code == 404:
                fallback_url = self._with_query(
                    self._join_url(base, "/formrecognizer/info"),
                    {"api-version": "2023-07-31"},
                )
                response = await self._request_with_retries(
                    client=client,
                    method="GET",
                    url=fallback_url,
                    headers=headers,
                )
                route_used = "formrecognizer/info"

            if 200 <= response.status_code < 300:
                return {"passed": True, "route_used": route_used}

            return {
                "passed": False,
                "route_used": route_used,
                "message": (
                    f"Document Intelligence returned HTTP {response.status_code}; "
                    "check the endpoint, API version, and key."
                ),
            }
        except Exception as exc:
            return {
                "passed": False,
                "message": self._friendly_exception(
                    exc,
                    "Document Intelligence could not be reached; check the endpoint and key.",
                ),
            }

    async def _probe_embeddings(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        api_version: str,
        auth_header: str,
    ) -> dict[str, Any]:
        try:
            url = self._embedding_url(endpoint, api_version)
            header_name = self._safe_header_name(auth_header)
            headers = {
                header_name: self._required_secret(api_key, "embedding_api_key"),
                "Content-Type": "application/json",
            }
            response = await self._request_with_retries(
                client=client,
                method="POST",
                url=url,
                headers=headers,
                json={"input": "connection test"},
            )
            if not 200 <= response.status_code < 300:
                return {
                    "passed": False,
                    "route_used": "embeddings",
                    "message": (
                        f"Embeddings returned HTTP {response.status_code}; "
                        "check the endpoint, API version, header name, and key."
                    ),
                }

            data = self._json(response, service_name="Embeddings")
            embedding = self._first_embedding(data)
            dimensions = len(embedding)
            if dimensions != 3072:
                return {
                    "passed": False,
                    "route_used": "embeddings",
                    "embedding_dimensions": dimensions,
                    "message": "Embeddings returned the wrong vector size; use a 3072-dimension embedding deployment.",
                }
            return {
                "passed": True,
                "route_used": "embeddings",
                "embedding_dimensions": dimensions,
            }
        except Exception as exc:
            return {
                "passed": False,
                "message": self._friendly_exception(
                    exc,
                    "Embeddings could not be reached; check the endpoint, header name, and key.",
                ),
            }

    async def _probe_search(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
        api_version: str,
    ) -> dict[str, Any]:
        try:
            index = await self._get_search_index(
                client=client,
                endpoint=endpoint,
                api_key=api_key,
                index_name=index_name,
                api_version=api_version,
            )
            dimensions = self._embedding_dimensions_from_index(index)
            if dimensions != 3072:
                return {
                    "passed": False,
                    "route_used": "indexes/get",
                    "search_embedding_dimensions": dimensions,
                    "message": "Azure AI Search index has the wrong embedding dimensions; use a 3072-dimension embedding field.",
                }
            return {
                "passed": True,
                "route_used": "indexes/get",
                "search_embedding_dimensions": dimensions,
            }
        except Exception as exc:
            return {
                "passed": False,
                "message": self._friendly_exception(
                    exc,
                    "Azure AI Search could not be reached; check the search endpoint, index name, and admin key.",
                ),
            }

    async def _analyze_pdf(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        model_id: str,
        api_version: str,
        source_payload: Mapping[str, str],
        poll_timeout_seconds: int,
    ) -> dict[str, Any]:
        base = self._normalize_endpoint(endpoint)
        model = self._safe_path_part(model_id or "prebuilt-layout", "document_model_id")
        headers = {
            "Ocp-Apim-Subscription-Key": self._required_secret(api_key, "document_intelligence_key"),
            "Content-Type": "application/json",
        }

        primary_url = self._with_query(
            self._join_url(base, f"/documentintelligence/documentModels/{model}:analyze"),
            {
                "api-version": api_version or "2024-11-30",
                "outputContentFormat": "markdown",
            },
        )
        response = await self._request_with_retries(
            client=client,
            method="POST",
            url=primary_url,
            headers=headers,
            json=dict(source_payload),
        )

        if response.status_code == 404:
            fallback_url = self._with_query(
                self._join_url(base, f"/formrecognizer/documentModels/{model}:analyze"),
                {"api-version": "2023-07-31"},
            )
            response = await self._request_with_retries(
                client=client,
                method="POST",
                url=fallback_url,
                headers=headers,
                json=dict(source_payload),
            )

        if response.status_code not in (200, 201, 202):
            raise RuntimeError(
                f"Document Intelligence returned HTTP {response.status_code}; check the endpoint, model, API version, key, and PDF source."
            )

        operation_location = response.headers.get("Operation-Location") or response.headers.get("operation-location")
        if not operation_location:
            if response.status_code == 200:
                return self._json(response, service_name="Document Intelligence")
            raise RuntimeError(
                "Document Intelligence did not return an operation location; check the model and API version."
            )

        deadline = time.monotonic() + poll_timeout_seconds
        while time.monotonic() < deadline:
            await asyncio.sleep(2.0)
            poll_response = await self._request_with_retries(
                client=client,
                method="GET",
                url=operation_location,
                headers={"Ocp-Apim-Subscription-Key": self._required_secret(api_key, "document_intelligence_key")},
            )
            if not 200 <= poll_response.status_code < 300:
                raise RuntimeError(
                    f"Document Intelligence polling returned HTTP {poll_response.status_code}; check the key and operation URL."
                )
            payload = self._json(poll_response, service_name="Document Intelligence")
            status = str(payload.get("status", "")).lower()
            if status == "succeeded":
                return payload
            if status == "failed":
                raise RuntimeError(
                    "Document Intelligence analysis failed; use a valid readable PDF and check the selected model."
                )

        raise RuntimeError(
            "Document Intelligence analysis timed out; increase poll_timeout_seconds or use a smaller PDF."
        )

    async def _get_search_index(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        index_name: str,
        api_version: str,
    ) -> dict[str, Any]:
        base = self._normalize_endpoint(endpoint)
        index = self._safe_path_part(index_name or "rfi-articles", "search_index_name")
        url = self._with_query(
            self._join_url(base, f"/indexes/{index}"),
            {"api-version": api_version or "2024-07-01"},
        )
        response = await self._request_with_retries(
            client=client,
            method="GET",
            url=url,
            headers={"api-key": self._required_secret(api_key, "search_api_key")},
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError(
                f"Azure AI Search returned HTTP {response.status_code}; check the search endpoint, API version, index name, and admin key."
            )
        return self._json(response, service_name="Azure AI Search")

    async def _find_existing_chunks(
        self,
        *,
        client: httpx.AsyncClient,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str,
        search_api_version: str,
        document_id: str,
        max_rows: int,
    ) -> list[dict[str, Any]]:
        base = self._normalize_endpoint(search_endpoint)
        index = self._safe_path_part(search_index_name or "rfi-articles", "search_index_name")
        url = self._with_query(
            self._join_url(base, f"/indexes/{index}/docs/search"),
            {"api-version": search_api_version or "2024-07-01"},
        )
        response = await self._request_with_retries(
            client=client,
            method="POST",
            url=url,
            headers={
                "api-key": self._required_secret(search_api_key, "search_api_key"),
                "Content-Type": "application/json",
            },
            json={
                "search": "*",
                "filter": f"document_id eq '{self._odata_string(document_id)}' and is_active eq true",
                "select": "id,content_hash",
                "top": self._clamp_int(max_rows, minimum=1, maximum=1000, name="max_rows"),
            },
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError(
                f"Azure AI Search lookup returned HTTP {response.status_code}; check the index schema and admin key."
            )
        payload = self._json(response, service_name="Azure AI Search")
        values = payload.get("value")
        if not isinstance(values, list):
            return []
        return [item for item in values if isinstance(item, dict)]

    async def _embed_texts(
        self,
        *,
        client: httpx.AsyncClient,
        endpoint: str,
        api_key: str,
        api_version: str,
        auth_header: str,
        texts: Sequence[str],
        batch_size: int,
    ) -> list[list[float]]:
        embeddings: list[list[float]] = []
        url = self._embedding_url(endpoint, api_version)
        header_name = self._safe_header_name(auth_header)
        headers = {
            header_name: self._required_secret(api_key, "embedding_api_key"),
            "Content-Type": "application/json",
        }

        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            response = await self._request_with_retries(
                client=client,
                method="POST",
                url=url,
                headers=headers,
                json={"input": batch},
            )
            if not 200 <= response.status_code < 300:
                raise RuntimeError(
                    f"Embeddings returned HTTP {response.status_code}; check the embeddings endpoint, API version, header name, and key."
                )
            payload = self._json(response, service_name="Embeddings")
            batch_embeddings = self._embeddings_from_payload(payload, expected_count=len(batch))
            for embedding in batch_embeddings:
                if len(embedding) != 3072:
                    raise RuntimeError(
                        "Embeddings returned the wrong vector size; use a 3072-dimension embedding deployment."
                    )
            embeddings.extend(batch_embeddings)

        return embeddings

    async def _upload_documents(
        self,
        *,
        client: httpx.AsyncClient,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str,
        search_api_version: str,
        documents: Sequence[Mapping[str, Any]],
    ) -> None:
        for start in range(0, len(documents), 500):
            batch = list(documents[start : start + 500])
            await self._post_search_actions(
                client=client,
                search_endpoint=search_endpoint,
                search_api_key=search_api_key,
                search_index_name=search_index_name,
                search_api_version=search_api_version,
                actions=[{"@search.action": "mergeOrUpload", **dict(document)} for document in batch],
                failure_message="Azure AI Search upload failed; check the index schema, vector field, and admin key.",
            )

    async def _delete_documents(
        self,
        *,
        client: httpx.AsyncClient,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str,
        search_api_version: str,
        document_ids: Sequence[str],
    ) -> None:
        for start in range(0, len(document_ids), 500):
            batch = list(document_ids[start : start + 500])
            await self._post_search_actions(
                client=client,
                search_endpoint=search_endpoint,
                search_api_key=search_api_key,
                search_index_name=search_index_name,
                search_api_version=search_api_version,
                actions=[{"@search.action": "delete", "id": item_id} for item_id in batch],
                failure_message="Azure AI Search cleanup failed; check that the id field is the index key.",
            )

    async def _post_search_actions(
        self,
        *,
        client: httpx.AsyncClient,
        search_endpoint: str,
        search_api_key: str,
        search_index_name: str,
        search_api_version: str,
        actions: Sequence[Mapping[str, Any]],
        failure_message: str,
    ) -> None:
        base = self._normalize_endpoint(search_endpoint)
        index = self._safe_path_part(search_index_name or "rfi-articles", "search_index_name")
        url = self._with_query(
            self._join_url(base, f"/indexes/{index}/docs/index"),
            {"api-version": search_api_version or "2024-07-01"},
        )
        response = await self._request_with_retries(
            client=client,
            method="POST",
            url=url,
            headers={
                "api-key": self._required_secret(search_api_key, "search_api_key"),
                "Content-Type": "application/json",
            },
            json={"value": list(actions)},
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError(f"{failure_message} Azure AI Search returned HTTP {response.status_code}.")
        payload = self._json(response, service_name="Azure AI Search")
        values = payload.get("value")
        if isinstance(values, list):
            failed = [
                item
                for item in values
                if isinstance(item, Mapping) and item.get("status") is False
            ]
            if failed:
                raise RuntimeError(failure_message)

    async def _request_with_retries(
        self,
        *,
        client: httpx.AsyncClient,
        method: str,
        url: str,
        headers: Mapping[str, str] | None = None,
        json: Any | None = None,
    ) -> httpx.Response:
        attempts = 4
        last_response: httpx.Response | None = None
        for attempt in range(attempts):
            try:
                response = await client.request(
                    method=method,
                    url=url,
                    headers=dict(headers or {}),
                    json=json,
                )
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout) as exc:
                if attempt == attempts - 1:
                    raise RuntimeError("The remote service was unreachable; check the endpoint and network access.") from exc
                await asyncio.sleep(0.5 * (2**attempt))
                continue
            except httpx.HTTPError as exc:
                raise RuntimeError("The remote service request failed; check the endpoint and credentials.") from exc

            if response.status_code not in (429, 503, 504):
                return response

            last_response = response
            if attempt == attempts - 1:
                return response
            await asyncio.sleep(self._retry_delay(response, attempt))

        if last_response is None:
            raise RuntimeError("The remote service request failed; check the endpoint and credentials.")
        return last_response

    async def _verify_file_url_size(
        self,
        *,
        client: httpx.AsyncClient,
        file_url: str,
        max_file_bytes: int,
    ) -> str:
        parsed = urlparse(file_url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("file_url must be an absolute HTTP or HTTPS URL.")

        response = await self._request_with_retries(
            client=client,
            method="GET",
            url=file_url,
            headers={"Accept": "application/pdf,*/*"},
        )
        if not 200 <= response.status_code < 300:
            raise RuntimeError(
                f"The file URL returned HTTP {response.status_code}; provide a reachable PDF URL or file_base64."
            )

        content_length = response.headers.get("Content-Length")
        if content_length:
            try:
                if int(content_length) > max_file_bytes:
                    raise ValueError(
                        "The PDF is larger than max_file_mb; reduce the file size or increase max_file_mb up to 100."
                    )
            except ValueError as exc:
                if "larger" in str(exc):
                    raise
                raise ValueError("The file URL returned an invalid Content-Length; provide file_base64 instead.") from exc

        content = response.content
        if len(content) > max_file_bytes:
            raise ValueError(
                "The PDF is larger than max_file_mb; reduce the file size or increase max_file_mb up to 100."
            )
        digest = hashlib.sha256(content).hexdigest()
        del content
        return digest

    def _extract_analysis_content(self, analysis: Mapping[str, Any]) -> dict[str, Any]:
        analyze_result = analysis.get("analyzeResult") if isinstance(analysis, Mapping) else None
        if not isinstance(analyze_result, Mapping):
            analyze_result = analysis

        content = str(analyze_result.get("content") or "")
        if self._looks_like_html(content):
            content = html_to_text(content)

        pages = analyze_result.get("pages")
        page_spans: list[dict[str, int]] = []
        if isinstance(pages, list):
            for idx, page in enumerate(pages):
                if not isinstance(page, Mapping):
                    continue
                page_number = self._safe_int(page.get("pageNumber"), default=idx + 1)
                spans = page.get("spans")
                if isinstance(spans, list):
                    for span in spans:
                        if not isinstance(span, Mapping):
                            continue
                        offset = self._safe_int(span.get("offset"), default=-1)
                        length = self._safe_int(span.get("length"), default=0)
                        if offset >= 0 and length > 0:
                            page_spans.append(
                                {
                                    "page_number": page_number,
                                    "offset": offset,
                                    "end": offset + length,
                                }
                            )

        return {
            "content": content,
            "page_count": len(pages) if isinstance(pages, list) else None,
            "page_spans": page_spans,
        }

    def _chunk_content(
        self,
        *,
        document_id: str,
        content: str,
        page_spans: Sequence[Mapping[str, int]],
        section_markers: Sequence[str],
        max_chunk_characters: int,
        chunk_overlap_characters: int,
    ) -> list[_Chunk]:
        sections = self._sections(content, section_markers)
        chunks: list[_Chunk] = []
        for title, start, section_text in sections:
            for part_text, part_start in self._split_section(
                section_text,
                section_start=start,
                max_chunk_characters=max_chunk_characters,
                chunk_overlap_characters=chunk_overlap_characters,
            ):
                clean_text = part_text.strip()
                if not clean_text:
                    continue
                chunk_index = len(chunks)
                chunks.append(
                    _Chunk(
                        chunk_id=self._chunk_id(document_id=document_id, chunk_index=chunk_index),
                        chunk_index=chunk_index,
                        section_title=truncate_text(title.strip() or "Document", max_chars=200),
                        page_number=self._page_for_offset(page_spans, part_start),
                        text=clean_text,
                        tables="",
                    )
                )
        return chunks

    def _sections(
        self,
        content: str,
        section_markers: Sequence[str],
    ) -> list[tuple[str, int, str]]:
        markers = [marker.strip().lower() for marker in section_markers if str(marker).strip()]
        starts: list[tuple[int, str]] = [(0, "Document")]
        line_start = 0
        for line in content.splitlines(keepends=True):
            stripped = line.strip()
            lower = stripped.lower()
            is_heading = stripped.startswith("#") and len(stripped.lstrip("#").strip()) > 0
            is_marker = any(lower.startswith(marker) or marker in lower for marker in markers)
            if (is_heading or is_marker) and line_start != 0:
                title = stripped.lstrip("#").strip() or "Section"
                starts.append((line_start, title))
            line_start += len(line)

        starts = sorted(set(starts), key=lambda item: item[0])
        sections: list[tuple[str, int, str]] = []
        for idx, (start, title) in enumerate(starts):
            end = starts[idx + 1][0] if idx + 1 < len(starts) else len(content)
            section_text = content[start:end]
            if section_text.strip():
                sections.append((title, start, section_text))
        return sections

    def _split_section(
        self,
        section_text: str,
        *,
        section_start: int,
        max_chunk_characters: int,
        chunk_overlap_characters: int,
    ) -> Iterable[tuple[str, int]]:
        text = section_text.strip()
        if len(text) <= max_chunk_characters:
            yield text, section_start
            return

        local_start = 0
        while local_start < len(text):
            local_end = min(len(text), local_start + max_chunk_characters)
            if local_end < len(text):
                paragraph_break = text.rfind("\n\n", local_start, local_end)
                line_break = text.rfind("\n", local_start, local_end)
                sentence_break = text.rfind(". ", local_start, local_end)
                best_break = max(paragraph_break, line_break, sentence_break)
                if best_break > local_start + max_chunk_characters // 2:
                    local_end = best_break + (2 if best_break == sentence_break else 1)

            yield text[local_start:local_end], section_start + local_start
            if local_end >= len(text):
                break
            local_start = max(local_end - chunk_overlap_characters, local_start + 1)

    def _search_documents(
        self,
        *,
        chunks: Sequence[_Chunk],
        embeddings: Sequence[Sequence[float]],
        document_id: str,
        document_name: str,
        sharepoint_url: str,
        last_modified: str,
        access_groups: list[str],
        doc_type: str,
        department: str,
        content_hash: str,
        embedding_model_name: str,
    ) -> list[dict[str, Any]]:
        if len(chunks) != len(embeddings):
            raise RuntimeError("Embedding count did not match chunk count; retry ingestion.")

        documents: list[dict[str, Any]] = []
        for chunk, embedding in zip(chunks, embeddings):
            documents.append(
                compact(
                    {
                        "id": chunk.chunk_id,
                        "document_id": document_id,
                        "document_name": document_name,
                        "sharepoint_url": sharepoint_url,
                        "last_modified": last_modified,
                        "access_groups": access_groups,
                        "doc_type": doc_type,
                        "department": department,
                        "content_hash": content_hash,
                        "chunk_index": chunk.chunk_index,
                        "section_title": chunk.section_title,
                        "page_number": chunk.page_number,
                        "content": chunk.text,
                        "tables": chunk.tables,
                        "embedding": list(embedding),
                        "embedding_model_name": embedding_model_name,
                        "is_active": True,
                    }
                )
            )
        return documents

    def _schema_field_row(
        self,
        field: Mapping[str, Any],
        *,
        response_format: Literal["concise", "detailed"],
    ) -> dict[str, Any]:
        dimensions = field.get("vectorSearchDimensions")
        if dimensions is None:
            dimensions = field.get("dimensions")

        row = {
            "name": field.get("name"),
            "type": field.get("type"),
            "key": field.get("key"),
            "searchable": field.get("searchable"),
            "filterable": field.get("filterable"),
            "sortable": field.get("sortable"),
            "facetable": field.get("facetable"),
            "dimensions": dimensions,
        }
        if response_format == "detailed":
            row.update(
                {
                    "retrievable": field.get("retrievable"),
                    "analyzer": field.get("analyzer"),
                    "searchAnalyzer": field.get("searchAnalyzer"),
                    "indexAnalyzer": field.get("indexAnalyzer"),
                    "vectorSearchProfile": field.get("vectorSearchProfile"),
                    "fields": field.get("fields"),
                }
            )
        return compact(row)

    def _embedding_input(
        self,
        *,
        document_name: str,
        section_title: str,
        text: str,
        tables: str,
    ) -> str:
        return f"Document: {document_name} | Section: {section_title}\n{text}\n{tables or ''}"

    def _embeddings_from_payload(
        self,
        payload: Mapping[str, Any],
        *,
        expected_count: int,
    ) -> list[list[float]]:
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError("Embeddings response was missing data; check the endpoint contract.")

        sorted_items = sorted(
            [item for item in data if isinstance(item, Mapping)],
            key=lambda item: self._safe_int(item.get("index"), default=0),
        )
        embeddings: list[list[float]] = []
        for item in sorted_items:
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise RuntimeError("Embeddings response was missing a vector; check the endpoint contract.")
            embeddings.append(embedding)

        if len(embeddings) != expected_count:
            raise RuntimeError("Embeddings response count did not match input count; retry ingestion.")
        return embeddings

    def _first_embedding(self, payload: Mapping[str, Any]) -> list[Any]:
        embeddings = self._embeddings_from_payload(payload, expected_count=1)
        return embeddings[0]

    def _embedding_dimensions_from_index(self, index: Mapping[str, Any]) -> int | None:
        fields = index.get("fields")
        if not isinstance(fields, list):
            return None

        def walk(items: Sequence[Any]) -> int | None:
            for item in items:
                if not isinstance(item, Mapping):
                    continue
                name = str(item.get("name") or "").lower()
                if name == "embedding":
                    dimensions = item.get("vectorSearchDimensions", item.get("dimensions"))
                    parsed = self._safe_int(dimensions, default=-1)
                    return parsed if parsed > 0 else None
                child_fields = item.get("fields")
                if isinstance(child_fields, list):
                    child_result = walk(child_fields)
                    if child_result is not None:
                        return child_result
            return None

        return walk(fields)

    def _validate_document_inputs(
        self,
        *,
        document_id: str,
        document_name: str,
        sharepoint_url: str,
        last_modified: str,
        access_groups: Sequence[str],
        file_base64: str,
        file_url: str,
    ) -> None:
        if not re.fullmatch(r"[A-Za-z0-9_\-=]+", document_id or ""):
            raise ValueError("document_id must contain only letters, numbers, underscore, hyphen, or equals.")
        if not document_name.strip():
            raise ValueError("document_name is required.")
        if not sharepoint_url.strip():
            raise ValueError("sharepoint_url is required.")
        if not last_modified.strip():
            raise ValueError("last_modified is required.")
        if not isinstance(access_groups, Sequence) or isinstance(access_groups, (str, bytes)):
            raise ValueError("access_groups must be a list of group names.")
        if not all(isinstance(group, str) and group.strip() for group in access_groups):
            raise ValueError("access_groups must contain only non-empty strings.")
        if bool(file_base64) == bool(file_url):
            raise ValueError("Provide exactly one of file_base64 or file_url.")

    def _decode_base64_pdf(self, value: str, *, max_file_bytes: int) -> bytes:
        try:
            data = base64.b64decode(value, validate=True)
        except (binascii.Error, ValueError) as exc:
            raise ValueError("file_base64 must be valid base64 PDF content.") from exc
        if len(data) > max_file_bytes:
            raise ValueError(
                "The PDF is larger than max_file_mb; reduce the file size or increase max_file_mb up to 100."
            )
        return data

    def _max_file_bytes(self, max_file_mb: int | float) -> int:
        try:
            mb = float(max_file_mb)
        except (TypeError, ValueError) as exc:
            raise ValueError("max_file_mb must be a positive number no greater than 100.") from exc
        if mb <= 0:
            raise ValueError("max_file_mb must be a positive number no greater than 100.")
        return int(min(mb, 100.0) * 1024 * 1024)

    def _section_titles(self, chunks: Sequence[_Chunk]) -> list[str]:
        titles: list[str] = []
        seen: set[str] = set()
        for chunk in chunks:
            if chunk.section_title not in seen:
                seen.add(chunk.section_title)
                titles.append(chunk.section_title)
        return titles[:50]

    def _page_for_offset(
        self,
        page_spans: Sequence[Mapping[str, int]],
        offset: int,
    ) -> int | None:
        for span in page_spans:
            start = self._safe_int(span.get("offset"), default=-1)
            end = self._safe_int(span.get("end"), default=-1)
            if start <= offset < end:
                return self._safe_int(span.get("page_number"), default=0) or None
        return None

    def _chunk_id(self, *, document_id: str, chunk_index: int) -> str:
        return f"{document_id}-{chunk_index:06d}"

    def _normalize_endpoint(self, endpoint: str) -> str:
        parsed = urlparse((endpoint or "").strip())
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            raise ValueError("Endpoint must be an absolute HTTP or HTTPS URL.")
        return urlunparse((parsed.scheme, parsed.netloc, parsed.path.rstrip("/"), "", "", ""))

    def _join_url(self, endpoint: str, path: str) -> str:
        return urljoin(endpoint.rstrip("/") + "/", path.lstrip("/"))

    def _with_query(self, url: str, params: Mapping[str, str]) -> str:
        parsed = urlparse(url)
        query = dict(parse_qsl(parsed.query, keep_blank_values=True))
        for key, value in params.items():
            if value and key not in query:
                query[key] = value
        return urlunparse(parsed._replace(query=urlencode(query)))

    def _embedding_url(self, endpoint: str, api_version: str) -> str:
        base = self._normalize_endpoint(endpoint)
        parsed_original = urlparse(endpoint.strip())
        original = urlunparse(
            (
                parsed_original.scheme,
                parsed_original.netloc,
                parsed_original.path,
                "",
                parsed_original.query,
                "",
            )
        )
        if "api-version=" in parsed_original.query:
            return original
        return self._with_query(base if not parsed_original.path else original, {"api-version": api_version or "2024-06-01"})

    def _safe_path_part(self, value: str, name: str) -> str:
        text = (value or "").strip()
        if not text or "/" in text or "?" in text or "#" in text:
            raise ValueError(f"{name} must be a single path segment.")
        return text

    def _safe_header_name(self, value: str) -> str:
        header = (value or "").strip()
        if not re.fullmatch(r"[A-Za-z0-9!#$%&'*+.^_`|~-]+", header):
            raise ValueError("embedding_auth_header must be a valid HTTP header name.")
        return header

    def _required_secret(self, value: str, name: str) -> str:
        if not isinstance(value, str) or not value:
            raise ValueError(f"{name} is required.")
        return value

    def _json(self, response: httpx.Response, *, service_name: str) -> dict[str, Any]:
        try:
            payload = response.json()
        except ValueError as exc:
            raise RuntimeError(f"{service_name} returned invalid JSON; check the endpoint and API version.") from exc
        if not isinstance(payload, dict):
            raise RuntimeError(f"{service_name} returned an unexpected response; check the endpoint and API version.")
        return payload

    def _retry_delay(self, response: httpx.Response, attempt: int) -> float:
        retry_after = response.headers.get("Retry-After")
        if retry_after:
            try:
                return max(0.0, min(float(retry_after), 30.0))
            except ValueError:
                try:
                    retry_at = parsedate_to_datetime(retry_after)
                    if retry_at.tzinfo is None:
                        retry_at = retry_at.replace(tzinfo=timezone.utc)
                    return max(0.0, min((retry_at - datetime.now(timezone.utc)).total_seconds(), 30.0))
                except (TypeError, ValueError, OverflowError):
                    pass
        return min(0.5 * (2**attempt), 8.0)

    def _friendly_exception(self, exc: Exception, fallback: str) -> str:
        message = str(exc).strip()
        if not message:
            return fallback
        if len(message) > 240:
            return fallback
        return message if message.endswith(".") else f"{message}."

    def _cursor_to_offset(self, cursor: str | None) -> int:
        if cursor in (None, ""):
            return 0
        try:
            offset = int(str(cursor))
        except ValueError as exc:
            raise ValueError("cursor must be the next_cursor returned by the previous call.") from exc
        if offset < 0:
            raise ValueError("cursor must be the next_cursor returned by the previous call.")
        return offset

    def _clamp_int(
        self,
        value: int | float,
        *,
        minimum: int,
        maximum: int,
        name: str,
    ) -> int:
        try:
            parsed = int(value)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer between {minimum} and {maximum}.") from exc
        if parsed < minimum:
            raise ValueError(f"{name} must be at least {minimum}.")
        return min(parsed, maximum)

    def _safe_int(self, value: Any, *, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    def _odata_string(self, value: str) -> str:
        return value.replace("'", "''")

    def _looks_like_html(self, text: str) -> bool:
        sample = text[:500].lower()
        return "<html" in sample or "<body" in sample or "</p>" in sample


service = RfiDigitizeService()
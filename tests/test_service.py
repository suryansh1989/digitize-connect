"""Service-layer unit tests with mocked Azure dependencies.

Covers chunking logic, extraction normalization, cursor encoding,
PDF validation, and the get_digitization_status / get_chunks methods.
"""

from __future__ import annotations

import base64
import json
import math
from typing import Any
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from src.service import RfiIngestingService


@pytest.fixture
def svc() -> RfiIngestingService:
    return RfiIngestingService()


class TestChunking:
    """Section-aware chunk building."""

    def test_build_chunks_from_paragraphs(self, svc: RfiIngestingService) -> None:
        extraction = {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "test.pdf",
            "content": "Hello world paragraph text for chunking test purposes.",
            "paragraphs": [
                {"content": "Introduction", "role": "sectionHeading", "page_number": 1, "heading_path": ["Introduction"]},
                {"content": "First paragraph with enough text to be chunked properly.", "role": None, "page_number": 1, "heading_path": ["Introduction"]},
                {"content": "Second paragraph under same heading.", "role": None, "page_number": 2, "heading_path": ["Introduction"]},
            ],
            "tables": [],
            "metadata": {},
        }
        chunks = svc._build_chunks(extraction, chunk_size_tokens=50, chunk_overlap_tokens=5)
        assert len(chunks) >= 2
        for chunk in chunks:
            assert chunk["document_id"] == "doc-1"
            assert chunk["chunk_id"]
            assert chunk["text"]
            assert chunk["token_count"] > 0
            assert chunk["token_count"] <= 50

    def test_build_chunks_from_tables(self, svc: RfiIngestingService) -> None:
        extraction = {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "test.pdf",
            "content": "",
            "paragraphs": [],
            "tables": [
                {
                    "table_id": "table-1",
                    "page_number": 1,
                    "row_count": 2,
                    "column_count": 2,
                    "rows": [["Header A", "Header B"], ["Value 1", "Value 2"]],
                }
            ],
            "metadata": {},
        }
        chunks = svc._build_chunks(extraction, chunk_size_tokens=200, chunk_overlap_tokens=10)
        assert len(chunks) >= 1
        assert "Header A" in chunks[0]["text"]
        assert chunks[0]["heading_path"] == ["Tables"]

    def test_build_chunks_fallback_to_content(self, svc: RfiIngestingService) -> None:
        extraction = {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "test.pdf",
            "content": "Fallback content when no paragraphs or tables exist.",
            "paragraphs": [],
            "tables": [],
            "metadata": {},
        }
        chunks = svc._build_chunks(extraction, chunk_size_tokens=200, chunk_overlap_tokens=10)
        assert len(chunks) >= 1
        assert "Fallback" in chunks[0]["text"]

    def test_build_chunks_overlap(self, svc: RfiIngestingService) -> None:
        long_text = " ".join(f"word{i}" for i in range(500))
        extraction = {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "test.pdf",
            "content": long_text,
            "paragraphs": [
                {"content": long_text, "role": None, "page_number": 1, "heading_path": []},
            ],
            "tables": [],
            "metadata": {},
        }
        chunks = svc._build_chunks(extraction, chunk_size_tokens=100, chunk_overlap_tokens=20)
        assert len(chunks) > 1
        for chunk in chunks:
            assert chunk["token_count"] <= 100

    def test_empty_extraction_returns_no_chunks(self, svc: RfiIngestingService) -> None:
        extraction = {
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "content": "",
            "paragraphs": [],
            "tables": [],
        }
        chunks = svc._build_chunks(extraction, chunk_size_tokens=200, chunk_overlap_tokens=10)
        assert chunks == []


class TestNormalizeAnalysisResult:
    """Document Intelligence response normalization."""

    def test_paragraphs_with_headings(self, svc: RfiIngestingService) -> None:
        analyze_result = {
            "content": "Full text",
            "pages": [
                {"pageNumber": 1, "width": 8.5, "height": 11, "unit": "inch", "lines": [{"content": "Line 1"}]},
            ],
            "paragraphs": [
                {"content": "Title", "role": "title", "boundingRegions": [{"pageNumber": 1}]},
                {"content": "Section A", "role": "sectionHeading", "boundingRegions": [{"pageNumber": 1}]},
                {"content": "Body text", "role": None, "boundingRegions": [{"pageNumber": 1}]},
            ],
            "tables": [],
        }
        result = svc._normalize_analysis_result(analyze_result)
        assert result["content"] == "Full text"
        assert len(result["pages"]) == 1
        assert len(result["paragraphs"]) == 3
        assert len(result["sections"]) == 2
        assert result["sections"][0]["heading"] == "Title"
        assert result["sections"][1]["heading"] == "Section A"
        assert result["paragraphs"][2]["heading_path"] == ["Title", "Section A"]

    def test_tables_extraction(self, svc: RfiIngestingService) -> None:
        analyze_result = {
            "content": "",
            "pages": [],
            "paragraphs": [],
            "tables": [
                {
                    "rowCount": 2,
                    "columnCount": 2,
                    "boundingRegions": [{"pageNumber": 3}],
                    "cells": [
                        {"rowIndex": 0, "columnIndex": 0, "content": "A1"},
                        {"rowIndex": 0, "columnIndex": 1, "content": "B1"},
                        {"rowIndex": 1, "columnIndex": 0, "content": "A2"},
                        {"rowIndex": 1, "columnIndex": 1, "content": "B2"},
                    ],
                }
            ],
        }
        result = svc._normalize_analysis_result(analyze_result)
        assert len(result["tables"]) == 1
        table = result["tables"][0]
        assert table["table_id"] == "table-1"
        assert table["page_number"] == 3
        assert table["rows"][0] == ["A1", "B1"]
        assert table["rows"][1] == ["A2", "B2"]


class TestCursorEncoding:
    """Base64 cursor round-trip."""

    def test_encode_decode_roundtrip(self, svc: RfiIngestingService) -> None:
        state = {"continuation_token": "abc123", "blob_index": 5, "item_offset": 10}
        cursor = svc._encode_cursor(state)
        decoded = svc._decode_cursor(cursor)
        assert decoded["continuation_token"] == "abc123"
        assert decoded["blob_index"] == 5
        assert decoded["item_offset"] == 10

    def test_decode_empty_cursor(self, svc: RfiIngestingService) -> None:
        assert svc._decode_cursor("") == {}

    def test_decode_invalid_cursor_raises(self, svc: RfiIngestingService) -> None:
        with pytest.raises(ValueError, match="Cursor is invalid"):
            svc._decode_cursor("not-valid-base64!!!")


class TestPdfValidation:
    """PDF upload validation."""

    def test_valid_pdf_bytes(self, svc: RfiIngestingService) -> None:
        pdf_content = b"%PDF-1.4\ntest content"
        b64 = base64.b64encode(pdf_content).decode()
        result = svc._decode_pdf_bytes(b64, max_file_mb=1)
        assert result == pdf_content

    def test_invalid_base64_raises(self, svc: RfiIngestingService) -> None:
        with pytest.raises(ValueError, match="content_base64 is invalid"):
            svc._decode_pdf_bytes("not-valid!!!base64", max_file_mb=1)

    def test_non_pdf_content_raises(self, svc: RfiIngestingService) -> None:
        non_pdf = base64.b64encode(b"This is not a PDF file").decode()
        with pytest.raises(ValueError, match="not a PDF"):
            svc._decode_pdf_bytes(non_pdf, max_file_mb=1)

    def test_oversized_pdf_raises(self, svc: RfiIngestingService) -> None:
        pdf_content = b"%PDF-1.4" + b"\x00" * (2 * 1024 * 1024)
        b64 = base64.b64encode(pdf_content).decode()
        with pytest.raises(ValueError, match="exceeds max_file_mb"):
            svc._decode_pdf_bytes(b64, max_file_mb=1)


class TestHelpers:
    """Utility method tests."""

    def test_normalize_endpoint(self, svc: RfiIngestingService) -> None:
        assert svc._normalize_endpoint("https://example.com/") == "https://example.com"
        assert svc._normalize_endpoint("https://example.com") == "https://example.com"

    def test_normalize_endpoint_invalid_raises(self, svc: RfiIngestingService) -> None:
        with pytest.raises(ValueError, match="endpoint is invalid"):
            svc._normalize_endpoint("not-a-url")

    def test_normalize_endpoint_empty_raises(self, svc: RfiIngestingService) -> None:
        with pytest.raises(ValueError, match="endpoint is required"):
            svc._normalize_endpoint("")

    def test_clean_prefix(self, svc: RfiIngestingService) -> None:
        assert svc._clean_prefix("rfi-digitize") == "rfi-digitize"
        assert svc._clean_prefix("/rfi-digitize/") == "rfi-digitize"
        assert svc._clean_prefix("") == "rfi-digitize"

    def test_safe_id(self, svc: RfiIngestingService) -> None:
        assert svc._safe_id("hello-world") == "hello-world"
        assert svc._safe_id("hello world!") == "hello-world"

    def test_safe_id_empty_raises(self, svc: RfiIngestingService) -> None:
        with pytest.raises(ValueError, match="cannot be empty"):
            svc._safe_id("")

    def test_stable_id_deterministic(self, svc: RfiIngestingService) -> None:
        id1 = svc._stable_id("chunk", "doc-1", "ext-1")
        id2 = svc._stable_id("chunk", "doc-1", "ext-1")
        assert id1 == id2
        assert id1.startswith("chunk-")

    def test_page_range(self, svc: RfiIngestingService) -> None:
        assert svc._page_range(1, 1) == "1"
        assert svc._page_range(1, 3) == "1-3"
        assert svc._page_range(None, None) == ""
        assert svc._page_range(5, None) == "5"

    def test_clamp_int(self, svc: RfiIngestingService) -> None:
        assert svc._clamp_int(50, 1, 100, 50) == 50
        assert svc._clamp_int(-5, 1, 100, 50) == 1
        assert svc._clamp_int(500, 1, 100, 50) == 100
        assert svc._clamp_int("bad", 1, 100, 50) == 50

    def test_snippet(self, svc: RfiIngestingService) -> None:
        text = "The quick brown fox jumps over the lazy dog"
        assert "fox" in svc._snippet(text, "fox", max_chars=20)

    def test_snippet_no_match(self, svc: RfiIngestingService) -> None:
        text = "Hello world"
        result = svc._snippet(text, "xyz", max_chars=100)
        assert result == "Hello world"


class TestGetDigitizationStatus:
    """get_digitization_status with mocked blob storage."""

    @pytest.fixture
    def status_record(self) -> dict[str, Any]:
        return {
            "id": "doc-1",
            "document_id": "doc-1",
            "filename": "test.pdf",
            "processing_state": "chunked",
            "extraction_id": "ext-1",
            "extraction_blob_key": "rfi-digitize/extractions/doc-1/ext-1.json",
            "chunk_set_id": "cs-1",
            "chunk_set_blob_key": "rfi-digitize/chunk_sets/cs-1.json",
            "chunk_count": 5,
            "created_at": "2026-01-01T00:00:00Z",
            "updated_at": "2026-01-01T00:00:00Z",
        }

    async def test_by_document_id(self, svc: RfiIngestingService, status_record: dict) -> None:
        with patch.object(svc, "_download_json", return_value=status_record) as mock_dl:
            result = await svc.get_digitization_status(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="doc-1",
                identifier_type="document_id",
            )
        assert result["document_id"] == "doc-1"
        assert result["processing_state"] == "chunked"
        assert result["chunk_set_id"] == "cs-1"
        assert result["chunk_count"] == 5

    async def test_by_extraction_id(self, svc: RfiIngestingService, status_record: dict) -> None:
        from src.service import BlobPage
        mock_page = BlobPage(names=["rfi-digitize/status/doc-1.json"], next_token="")
        with patch.object(svc, "_list_blob_page", return_value=mock_page), \
             patch.object(svc, "_download_json", return_value=status_record):
            result = await svc.get_digitization_status(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="ext-1",
                identifier_type="extraction_id",
            )
        assert result["document_id"] == "doc-1"
        assert result["extraction_id"] == "ext-1"

    async def test_not_found_raises(self, svc: RfiIngestingService) -> None:
        with patch.object(svc, "_download_json", side_effect=FileNotFoundError("not found")):
            with pytest.raises(FileNotFoundError):
                await svc.get_digitization_status(
                    chunk_store_container_url="https://storage.example/container",
                    chunk_store_sas_token="sas",
                    identifier="nonexistent",
                    identifier_type="document_id",
                )


class TestGetChunks:
    """get_chunks with mocked blob storage."""

    @pytest.fixture
    def chunk_set(self) -> dict[str, Any]:
        return {
            "chunk_set_id": "cs-1",
            "document_id": "doc-1",
            "extraction_id": "ext-1",
            "filename": "test.pdf",
            "chunks": [
                {"chunk_id": f"c-{i}", "text": f"Chunk text {i}", "page_start": i, "heading_path": ["Section"]}
                for i in range(10)
            ],
        }

    @pytest.fixture
    def status_record(self) -> dict[str, Any]:
        return {
            "document_id": "doc-1",
            "chunk_set_id": "cs-1",
            "processing_state": "chunked",
        }

    async def test_by_chunk_set_id(self, svc: RfiIngestingService, chunk_set: dict) -> None:
        with patch.object(svc, "_download_json", return_value=chunk_set):
            result = await svc.get_chunks(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="cs-1",
                identifier_type="chunk_set_id",
                limit=5,
            )
        assert result["chunk_set_id"] == "cs-1"
        assert result["total_chunks"] == 10
        assert len(result["chunks"]) == 5
        assert result["truncated"] is True
        assert result["next_cursor"]

    async def test_by_document_id(self, svc: RfiIngestingService, chunk_set: dict, status_record: dict) -> None:
        def mock_download(url, sas, blob_name):
            if "status" in blob_name:
                return status_record
            return chunk_set

        with patch.object(svc, "_download_json", side_effect=mock_download):
            result = await svc.get_chunks(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="doc-1",
                identifier_type="document_id",
            )
        assert result["chunk_set_id"] == "cs-1"
        assert len(result["chunks"]) == 10

    async def test_pagination_cursor(self, svc: RfiIngestingService, chunk_set: dict) -> None:
        with patch.object(svc, "_download_json", return_value=chunk_set):
            page1 = await svc.get_chunks(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="cs-1",
                identifier_type="chunk_set_id",
                limit=3,
            )
        assert len(page1["chunks"]) == 3
        assert page1["next_cursor"]

        with patch.object(svc, "_download_json", return_value=chunk_set):
            page2 = await svc.get_chunks(
                chunk_store_container_url="https://storage.example/container",
                chunk_store_sas_token="sas",
                identifier="cs-1",
                identifier_type="chunk_set_id",
                limit=3,
                cursor=page1["next_cursor"],
            )
        assert len(page2["chunks"]) == 3
        assert page2["chunks"][0]["chunk_id"] != page1["chunks"][0]["chunk_id"]

    async def test_no_chunk_set_raises(self, svc: RfiIngestingService) -> None:
        status = {"document_id": "doc-1", "chunk_set_id": None}
        with patch.object(svc, "_download_json", return_value=status):
            with pytest.raises(ValueError, match="no chunk set"):
                await svc.get_chunks(
                    chunk_store_container_url="https://storage.example/container",
                    chunk_store_sas_token="sas",
                    identifier="doc-1",
                    identifier_type="document_id",
                )

"""Tests for src/mongo.py using mocked motor client."""

from __future__ import annotations

import os
from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest


@pytest.fixture(autouse=True)
def _reset_client():
    """Reset the module-level _client before each test."""
    import src.mongo as mongo_mod
    mongo_mod._client = None
    yield
    mongo_mod._client = None


@pytest.fixture
def mock_collection():
    col = MagicMock()
    col.update_one = AsyncMock(return_value=MagicMock(upserted_id="new-id"))
    col.insert_one = AsyncMock(return_value=MagicMock(inserted_id="log-id"))
    col.find_one = AsyncMock(return_value={"document_id": "doc-1", "filename": "test.pdf"})
    cursor = MagicMock()
    cursor.sort = MagicMock(return_value=cursor)
    cursor.limit = MagicMock(return_value=cursor)
    cursor.to_list = AsyncMock(return_value=[{"document_id": "doc-1", "filename": "test.pdf"}])
    col.find = MagicMock(return_value=cursor)
    return col


@pytest.fixture
def mock_db(mock_collection):
    db = MagicMock()
    db.__getitem__ = MagicMock(return_value=mock_collection)
    db.list_collection_names = AsyncMock(return_value=["aos_rfi_doc_registry", "aos_rfi_ingestion_logs"])
    return db


@pytest.fixture
def mock_motor_client(mock_db):
    client = MagicMock()
    client.__getitem__ = MagicMock(return_value=mock_db)
    client.admin.command = AsyncMock(return_value={"ok": 1})
    return client


@pytest.mark.asyncio
async def test_register_document(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.register_document(
            document_id="doc-1",
            filename="test.pdf",
            chunk_count=10,
            page_count=3,
            index_name="rfi-articles",
        )

        assert result["document_id"] == "doc-1"
        assert result["filename"] == "test.pdf"
        assert result["chunk_count"] == 10
        assert result["_upserted"] is True
        mock_collection.update_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_log_ingestion(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.log_ingestion(
            document_id="doc-1",
            filename="test.pdf",
            status="completed",
            chunks_embedded=10,
            chunks_indexed=10,
            duration_seconds=5.123,
        )

        assert result == "log-id"
        mock_collection.insert_one.assert_awaited_once()
        call_args = mock_collection.insert_one.call_args[0][0]
        assert call_args["document_id"] == "doc-1"
        assert call_args["status"] == "completed"
        assert call_args["duration_seconds"] == 5.12


@pytest.mark.asyncio
async def test_list_documents(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        docs = await mongo_mod.list_documents(limit=10)

        assert len(docs) == 1
        assert docs[0]["document_id"] == "doc-1"
        mock_collection.find.assert_called_once()


@pytest.mark.asyncio
async def test_get_document(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        doc = await mongo_mod.get_document("doc-1")

        assert doc is not None
        assert doc["document_id"] == "doc-1"
        mock_collection.find_one.assert_awaited_once()


@pytest.mark.asyncio
async def test_get_ingestion_logs(mock_motor_client, mock_collection):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        logs = await mongo_mod.get_ingestion_logs(document_id="doc-1")

        assert len(logs) == 1
        mock_collection.find.assert_called_once()


@pytest.mark.asyncio
async def test_test_connection(mock_motor_client, mock_db):
    with patch.dict(os.environ, {"MONGO_URL": "mongodb://localhost/RFI"}):
        import src.mongo as mongo_mod
        mongo_mod._client = mock_motor_client

        result = await mongo_mod.test_connection()

        assert result["status"] == "connected"
        assert result["database"] == "RFI"
        assert "aos_rfi_doc_registry" in result["collections"]


@pytest.mark.asyncio
async def test_missing_mongo_url():
    with patch.dict(os.environ, {}, clear=True):
        os.environ.pop("MONGO_URL", None)
        import src.mongo as mongo_mod
        mongo_mod._client = None

        with pytest.raises(RuntimeError, match="MONGO_URL"):
            mongo_mod._get_client()
